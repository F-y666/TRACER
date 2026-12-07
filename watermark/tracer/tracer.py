import math
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from watermark.base import BaseWatermark, BaseConfig
from utils.net_secret import get_net_secret_bit_length, resolve_net_secret_bits
from utils.transformers_config import TransformersConfig

from .core_policy import ACFatalError
from .core_bucket import BucketPRF
from .core_frame import FrameCodec
from .core_ac import BucketCountACCore
from .core_detect import AssemblyResult, DetectionScore, MultiFrameDetector
from .core_extract import search_best_multiframe_start
from .core_syncblock import (
    BlockDecodeResultV5,
    DetectedBlockResultV5,
    LogicalSymbolRecordV5,
    PhysicalBlockRecordV5,
    decode_block_after_anchor,
)
from .core_indexed_frame import FrameCodecV2, FrameLayout, FrameRecord, ParsedFrame
from .core_layout import build_layout_state, build_nominal_centers, finalize_tail_gap, plan_next_gap
from .core_payload import (
    SYNCBLOCK_PAYLOAD_LENGTHS,
    SYNCBLOCK_PROFILES,
    DecodedPayloadResult,
    PayloadCodec,
    PayloadPlan,
)
from .core_anchor import AnchorCandidateV5, select_anchor_path, scan_anchor_candidates


class TracerConfig(BaseConfig):
    def __init__(self, algorithm_config_path: str, transformers_config: TransformersConfig, *args, **kwargs):
        super().__init__(algorithm_config_path, transformers_config, *args, **kwargs)

    def initialize_parameters(self) -> None:
        cfg = self.config_dict

        net_secret_bit_length = get_net_secret_bit_length(cfg)
        if net_secret_bit_length is not None:
            cfg["payload_bits"] = resolve_net_secret_bits(cfg, net_secret_bit_length)
        self.net_secret_bit_length: Optional[int] = net_secret_bit_length

        self.M: int = int(cfg.get("M", 64))
        self.alpha: float = float(cfg.get("alpha", 1.0))

        self.K0: int = int(cfg.get("K0", cfg.get("K_init", 50)))
        self.Kmax: int = int(cfg.get("Kmax", cfg.get("K_max", 400)))
        self.bucket_sampling_strategy: str = str(
            cfg.get("bucket_sampling_strategy", cfg.get("lm_sampling_strategy", "top_k"))
        ).strip().lower()
        self.bucket_top_p: float = float(
            cfg.get("bucket_top_p", cfg.get("lm_sampling_top_p", 0.95))
        )
        self.bucket_top_p_min_bucket_candidates: int = int(
            cfg.get(
                "bucket_top_p_min_bucket_candidates",
                cfg.get("lm_sampling_top_p_min_bucket_candidates", 2),
            )
        )
        self.bucket_top_p_max_k: int = int(
            cfg.get("bucket_top_p_max_k", cfg.get("lm_sampling_top_p_max_k", self.Kmax))
        )

        self.H_target_bits: float = float(cfg.get("H_target_bits", cfg.get("H_target", 5.5)))
        self.use_legacy_fixed_entropy_target: bool = bool(cfg.get("use_legacy_fixed_entropy_target", False))
        self.ac_prob_mode: str = str(cfg.get("ac_prob_mode", "adaptive")).strip().lower().replace("-", "_")
        self.ac_fixed_lambda: float = float(cfg.get("ac_fixed_lambda", 0.5))
        self.entropy_tol_bits: float = float(cfg.get("entropy_tol_bits", 1e-6))
        self.entropy_max_iter: int = int(cfg.get("entropy_max_iter", 80))

        self.precision_B: int = int(cfg.get("precision_B", 32))
        self._ensure_generation_min_length()

        key = cfg.get("key", "default-key")
        if isinstance(key, str):
            self.key: bytes = key.encode("utf-8")
        else:
            self.key = bytes(key)

        self.theta_prefix_len: int = int(cfg.get("theta_prefix_len", 16))

        self.tau: float = float(cfg.get("tau", 0.55))
        self.max_detect_tokens: int = int(cfg.get("max_detect_tokens", 0))
        self.bit_match_tau: float = float(cfg.get("bit_match_tau", cfg.get("tau", 0.55)))
        self.print_step_stats: bool = bool(cfg.get("print_step_stats", True))
        self.print_topk_attempts: bool = bool(cfg.get("print_topk_attempts", False))
        self.ac_diagnostics_enable: bool = bool(cfg.get("ac_diagnostics_enable", False))
        self.ac_diagnostics_output_dir: Optional[str] = cfg.get("ac_diagnostics_output_dir", None)
        self.ac_diagnostics_run_id: Optional[str] = cfg.get("ac_diagnostics_run_id", None)
        self.ac_diagnostics_dataset: Optional[str] = cfg.get("ac_diagnostics_dataset", None)
        self.ac_diagnostics_sample_id: Optional[int] = cfg.get("ac_diagnostics_sample_id", None)
        self.extract_sync_enable: bool = bool(cfg.get("extract_sync_enable", True))
        self.extract_sync_max_start_tokens: int = int(cfg.get("extract_sync_max_start_tokens", 64))
        self.extract_sync_stride: int = int(cfg.get("extract_sync_stride", 1))
        self.extract_sync_stop_on_first_valid: bool = bool(cfg.get("extract_sync_stop_on_first_valid", False))
        self.extract_select_mode: str = str(cfg.get("extract_select_mode", "start0_then_best"))
        self.detect_score_threshold: float = float(cfg.get("detect_score_threshold", 0.68))
        self.ac_variant: str = str(cfg.get("ac_variant", "profiled_robust")).strip().lower()
        self.ac_profile: str = str(cfg.get("ac_profile", "auto")).strip().lower()
        self.ac_robust_ablation: str = str(cfg.get("ac_robust_ablation", "full")).strip().lower().replace("-", "_")
        self.replica_count: int = int(cfg.get("replica_count", 2))
        self.watermark_token_ratio: float = float(cfg.get("watermark_token_ratio", 0.4))
        self.min_watermark_tokens: int = int(cfg.get("min_watermark_tokens", 64))
        self.replica_window_mode: str = str(cfg.get("replica_window_mode", "contiguous")).strip().lower()
        self.replica0_window_ratio: float = float(cfg.get("replica0_window_ratio", 0.4))
        self.guard_window_ratio: float = float(cfg.get("guard_window_ratio", 0.2))
        self.extract_window_margin: int = int(cfg.get("extract_window_margin", 12))
        self.v5_auto_length_params: bool = bool(cfg.get("v5_auto_length_params", True))
        v5_length_defaults = (
            self._v5_length_defaults(int(self.net_secret_bit_length))
            if self.v5_auto_length_params
            and self.ac_profile in SYNCBLOCK_PROFILES
            and self.net_secret_bit_length in SYNCBLOCK_PAYLOAD_LENGTHS
            else {}
        )
        self.v5_symbol_bits: int = int(v5_length_defaults.get("block_symbol_bits", cfg.get("block_symbol_bits", 4)))
        self.v5_outer_code_k: int = int(v5_length_defaults.get("v5_outer_code_k", cfg.get("v5_outer_code_k", 4)))
        self.v5_outer_code_n: int = int(v5_length_defaults.get("v5_outer_code_n", cfg.get("v5_outer_code_n", 12)))
        self.block_replicas: int = int(v5_length_defaults.get("block_replicas", cfg.get("block_replicas", 2)))
        if self.ac_robust_ablation == "no_replica":
            self.block_replicas = 1
        self.anchor_length: int = int(v5_length_defaults.get("anchor_length", cfg.get("anchor_length", 8)))
        self.anchor_min_match_ratio: float = float(cfg.get("anchor_min_match_ratio", 0.75))
        self.anchor_candidate_topk: int = int(cfg.get("anchor_candidate_topk", 4))
        self.block_local_crc_bits: int = int(
            v5_length_defaults.get("block_local_crc_bits", cfg.get("block_local_crc_bits", 6))
        )
        self.block_local_check_type: str = str(cfg.get("block_local_check_type", "hmac")).strip().lower()
        self.block_decode_mode: str = str(cfg.get("block_decode_mode", "exact_or_erasure")).strip().lower()
        self.interleave_mode: str = str(cfg.get("interleave_mode", "spread_far")).strip().lower()
        self.use_cached_ids_for_clean_detect: bool = bool(cfg.get("use_cached_ids_for_clean_detect", False))
        self.v5_layout_mode: str = str(cfg.get("v5_layout_mode", "spread_planned")).strip().lower()
        self.v5_layout_estimated_block_tokens: int = int(
            v5_length_defaults.get("v5_layout_estimated_block_tokens", cfg.get("v5_layout_estimated_block_tokens", 32))
        )
        self.v5_layout_jitter_tokens: int = int(
            v5_length_defaults.get("v5_layout_jitter_tokens", cfg.get("v5_layout_jitter_tokens", 6))
        )
        self.v5_layout_min_gap_tokens: int = int(cfg.get("v5_layout_min_gap_tokens", 0))
        self.v5_layout_search_radius: int = int(cfg.get("v5_layout_search_radius", 48))
        self.v5_layout_fallback_radius: int = int(cfg.get("v5_layout_fallback_radius", 96))
        if self.bucket_sampling_strategy not in {"top_k", "top_p", "nucleus"}:
            raise ValueError("bucket_sampling_strategy must be one of {'top_k', 'top_p', 'nucleus'}.")
        if self.ac_prob_mode not in {"adaptive", "count_only", "uniform", "fixed"}:
            raise ValueError("ac_prob_mode must be one of {'adaptive', 'count_only', 'uniform', 'fixed'}.")
        if not (0.0 <= self.ac_fixed_lambda <= 1.0):
            raise ValueError("ac_fixed_lambda must be in [0, 1].")
        if self.bucket_top_p <= 0.0 or self.bucket_top_p > 1.0:
            raise ValueError("bucket_top_p must be in (0, 1].")
        if self.bucket_top_p_min_bucket_candidates <= 0:
            raise ValueError("bucket_top_p_min_bucket_candidates must be positive.")
        if self.bucket_top_p_max_k <= 0:
            raise ValueError("bucket_top_p_max_k must be positive.")
        if self.ac_variant not in {"raw_bits", "profiled_robust"}:
            raise ValueError("ac_variant must be one of {'raw_bits', 'profiled_robust'}.")
        if self.ac_robust_ablation not in {"full", "global_ac", "no_search", "no_check", "no_replica", "no_outer"}:
            raise ValueError(
                "ac_robust_ablation must be one of "
                "{'full', 'global_ac', 'no_search', 'no_check', 'no_replica', 'no_outer'}."
            )
        if self.replica_count <= 0:
            raise ValueError("replica_count must be positive.")
        if self.watermark_token_ratio <= 0.0 or self.watermark_token_ratio > 1.0:
            raise ValueError("watermark_token_ratio must be in (0, 1].")
        if self.min_watermark_tokens < 0:
            raise ValueError("min_watermark_tokens must be >= 0.")
        if self.replica_window_mode not in {"contiguous", "spaced"}:
            raise ValueError("replica_window_mode must be one of {'contiguous', 'spaced'}.")
        if self.replica0_window_ratio <= 0.0 or self.replica0_window_ratio >= 1.0:
            raise ValueError("replica0_window_ratio must be in (0, 1).")
        if self.guard_window_ratio < 0.0 or self.guard_window_ratio >= 1.0:
            raise ValueError("guard_window_ratio must be in [0, 1).")
        if (self.replica0_window_ratio + self.guard_window_ratio) >= 1.0:
            raise ValueError("replica0_window_ratio + guard_window_ratio must be < 1.0.")
        if self.extract_window_margin < 0:
            raise ValueError("extract_window_margin must be >= 0.")
        if self.v5_symbol_bits <= 0:
            raise ValueError("block_symbol_bits must be positive.")
        if self.v5_symbol_bits not in {4, 8}:
            raise ValueError("V5 block_symbol_bits must be 4 (GF16) or 8 (GF256).")
        if self.v5_outer_code_k <= 0 or self.v5_outer_code_n <= 0:
            raise ValueError("v5_outer_code_k and v5_outer_code_n must be positive.")
        if self.v5_outer_code_n < self.v5_outer_code_k:
            raise ValueError("v5_outer_code_n must be >= v5_outer_code_k.")
        if self.block_replicas <= 0:
            raise ValueError("block_replicas must be positive.")
        if self.anchor_length <= 0:
            raise ValueError("anchor_length must be positive.")
        if not (0.0 <= self.anchor_min_match_ratio <= 1.0):
            raise ValueError("anchor_min_match_ratio must be in [0, 1].")
        if self.anchor_candidate_topk <= 0:
            raise ValueError("anchor_candidate_topk must be positive.")
        if self.block_local_crc_bits <= 0:
            raise ValueError("block_local_crc_bits must be positive.")
        if self.block_local_check_type not in {"hmac", "crc8"}:
            raise ValueError("block_local_check_type must be 'hmac' or 'crc8'.")
        if self.block_local_check_type == "crc8" and self.block_local_crc_bits != 8:
            raise ValueError("block_local_crc_bits must be 8 when block_local_check_type='crc8'.")
        if self.block_decode_mode not in {"exact_or_erasure"}:
            raise ValueError("block_decode_mode must be 'exact_or_erasure'.")
        if self.interleave_mode not in {"spread_far"}:
            raise ValueError("interleave_mode must be 'spread_far'.")
        if self.v5_layout_mode not in {"spread_planned"}:
            raise ValueError("v5_layout_mode must be 'spread_planned'.")
        if self.v5_layout_estimated_block_tokens <= 0:
            raise ValueError("v5_layout_estimated_block_tokens must be positive.")
        if self.v5_layout_jitter_tokens < 0:
            raise ValueError("v5_layout_jitter_tokens must be non-negative.")
        if self.v5_layout_min_gap_tokens < 0:
            raise ValueError("v5_layout_min_gap_tokens must be non-negative.")
        if self.v5_layout_search_radius < 0:
            raise ValueError("v5_layout_search_radius must be non-negative.")
        if self.v5_layout_fallback_radius < self.v5_layout_search_radius:
            raise ValueError("v5_layout_fallback_radius must be >= v5_layout_search_radius.")

        # Minimal required payload config: payload_bits
        payload_bits = cfg.get("payload_bits", cfg.get("secret_bits", cfg.get("net_secret_bits", None)))
        if payload_bits is None:
            raise ValueError("Tracer requires `payload_bits` in config.")
        if isinstance(payload_bits, list):
            self.secret_bits: List[int] = [int(x) for x in payload_bits]
        else:
            s = str(payload_bits).strip()
            if any(ch not in "01" for ch in s):
                raise ValueError("payload_bits must be a bitstring of '0'/'1' or a list of 0/1.")
            self.secret_bits = [1 if ch == "1" else 0 for ch in s]

        self.net_secret_bit_length = len(self.secret_bits) if self.net_secret_bit_length is None else int(self.net_secret_bit_length)

        # Keep legacy framing fields for compatibility and debugging.
        prefix_bits = cfg.get("preamble_bits", "11")
        if isinstance(prefix_bits, list):
            self.secret_prefix_bits: List[int] = [int(x) for x in prefix_bits]
        else:
            s = str(prefix_bits).strip()
            if s != "" and any(ch not in "01" for ch in s):
                raise ValueError("preamble_bits must be a bitstring of '0'/'1'.")
            self.secret_prefix_bits = [1 if ch == "1" else 0 for ch in s] if s else []

        auto_len_bits = max(1, int(len(self.secret_bits)).bit_length())
        self.secret_length_bits: int = int(cfg.get("frame_length_bits", auto_len_bits))
        self.secret_crc_bits: int = int(cfg.get("crc_bits", cfg.get("secret_crc_bits", 32)))
        self.embed_full_frame_only: bool = bool(cfg.get("embed_full_frame_only", False))
        self.stop_when_frame_finished: bool = bool(cfg.get("stop_when_frame_finished", False))
        self.secret_bits_pad: int = int(cfg.get("secret_bits_pad", 0))
        if self.secret_bits_pad not in (0, 1):
            raise ValueError("secret_bits_pad must be 0 or 1.")
        if self.secret_length_bits <= 0:
            raise ValueError("secret_length_bits must be positive.")
        if self.secret_crc_bits not in (8, 16, 24, 32):
            raise ValueError("secret_crc_bits must be one of {8,16,24,32}.")

        max_payload_bits = (1 << self.secret_length_bits) - 1
        if len(self.secret_bits) > max_payload_bits:
            raise ValueError(
                f"secret_bits too long ({len(self.secret_bits)} bits), max supported by "
                f"secret_length_bits={self.secret_length_bits} is {max_payload_bits}."
            )

        self.frame_data_bits_requested: int = int(cfg.get("frame_data_bits", 32))
        self.frame_data_bits: int = int(self.frame_data_bits_requested)
        self.frame_data_bits_effective: int = int(self.frame_data_bits_requested)
        self.frame_sync_bits: int = int(cfg.get("frame_sync_bits", 8))
        self.frame_tag_bits: int = int(cfg.get("frame_tag_bits", 8))
        self.ecc_scheme: str = str(cfg.get("ecc_scheme", "auto")).strip().lower()
        self.ecc_repetition: int = int(cfg.get("ecc_repetition", 3))
        self.ecc_symbol_bits: int = int(cfg.get("ecc_symbol_bits", 8))
        self.ecc_max_symbol_bits: int = int(cfg.get("ecc_max_symbol_bits", self.ecc_symbol_bits))
        self.ecc_min_parity_symbols: int = int(cfg.get("ecc_min_parity_symbols", 2))
        self.ecc_redundancy_ratio: float = float(cfg.get("ecc_redundancy_ratio", 1.5))
        self.interleave_enable: bool = bool(cfg.get("interleave_enable", True))
        self.interleave_stride: int = int(cfg.get("interleave_stride", 5))

        if self.ac_variant == "raw_bits":
            self.ac_profile = "raw_bits"
            self.replica_count = 1
            self.frame_sync_bits = 0
            self.frame_tag_bits = 0
            self.ecc_scheme = "none"
            self.interleave_enable = False
        elif self.ac_profile in SYNCBLOCK_PROFILES:
            if self.net_secret_bit_length not in SYNCBLOCK_PAYLOAD_LENGTHS:
                raise ValueError("TRACER syncblocks support 16-, 32-, 64-, and 128-bit payloads.")
            self.ac_profile = "short16_v5_syncblock"
            self.replica_count = 1
            self.frame_sync_bits = 0
            self.frame_tag_bits = 0
            self.ecc_scheme = "none"
            self.interleave_enable = False
        elif self.ac_profile not in {"auto", "default"}:
            raise ValueError(f"Unsupported Tracer profile {self.ac_profile!r}. Use v5_syncblock for TRACER.")

        if self.frame_data_bits <= 0:
            raise ValueError("frame_data_bits must be positive.")
        if self.frame_sync_bits < 0:
            raise ValueError("frame_sync_bits must be non-negative.")
        if self.frame_tag_bits < 0:
            raise ValueError("frame_tag_bits must be non-negative.")
        if self.ecc_scheme not in {"none", "repeat", "rs", "auto"}:
            raise ValueError("ecc_scheme must be one of {'none', 'repeat', 'rs', 'auto'}.")
        if self.ecc_repetition <= 0 or self.ecc_repetition % 2 == 0:
            raise ValueError("ecc_repetition must be a positive odd integer.")
        if self.ecc_symbol_bits <= 0:
            raise ValueError("ecc_symbol_bits must be positive.")
        if self.ecc_max_symbol_bits <= 0:
            raise ValueError("ecc_max_symbol_bits must be positive.")
        if self.ecc_min_parity_symbols < 0:
            raise ValueError("ecc_min_parity_symbols must be >= 0.")
        if self.ecc_redundancy_ratio < 1.0:
            raise ValueError("ecc_redundancy_ratio must be >= 1.0.")

        self.framed_secret_bits: List[int] = []
        self.framed_secret_bitstring: str = ""

    def _ensure_generation_min_length(self) -> None:
        max_new_tokens = int(self.gen_kwargs.get("max_new_tokens", 200) or 200)
        default_min_length = int(min(250, max_new_tokens))
        if self.gen_kwargs.get("min_length", None) is None:
            self.gen_kwargs["min_length"] = default_min_length

        self.min_length: int = int(self.gen_kwargs.get("min_length", default_min_length))
        if self.min_length < 0:
            raise ValueError("min_length must be >= 0.")

    @staticmethod
    def _v5_length_defaults(net_secret_bit_length: int) -> Dict[str, int]:
        defaults = {
            16: {
                "block_symbol_bits": 8,
                "v5_outer_code_k": 2,
                "v5_outer_code_n": 4,
                "block_replicas": 1,
                "anchor_length": 5,
                "block_local_crc_bits": 4,
                "v5_layout_estimated_block_tokens": 22,
                "v5_layout_jitter_tokens": 4,
            },
            32: {
                "block_symbol_bits": 8,
                "v5_outer_code_k": 4,
                "v5_outer_code_n": 8,
                "block_replicas": 1,
                "anchor_length": 4,
                "block_local_crc_bits": 3,
                "v5_layout_estimated_block_tokens": 18,
                "v5_layout_jitter_tokens": 3,
            },
            64: {
                "block_symbol_bits": 8,
                "v5_outer_code_k": 8,
                "v5_outer_code_n": 12,
                "block_replicas": 1,
                "anchor_length": 4,
                "block_local_crc_bits": 3,
                "v5_layout_estimated_block_tokens": 24,
                "v5_layout_jitter_tokens": 3,
            },
            128: {
                "block_symbol_bits": 8,
                "v5_outer_code_k": 16,
                "v5_outer_code_n": 24,
                "block_replicas": 1,
                "anchor_length": 3,
                "block_local_crc_bits": 2,
                "v5_layout_estimated_block_tokens": 18,
                "v5_layout_jitter_tokens": 2,
            },
        }
        if int(net_secret_bit_length) not in defaults:
            raise ValueError("V5 syncblock supports net_secret_bit_length in {16, 32, 64, 128}.")
        return dict(defaults[int(net_secret_bit_length)])

    @property
    def algorithm_name(self) -> str:
        return "tracer"


class TracerUtils:
    def __init__(self, config: TracerConfig):
        self.cfg = config
        self.bucket_prf = BucketPRF(key=self.cfg.key, M=self.cfg.M)

        self.legacy_frame_codec = FrameCodec(
            prefix_bits=self.cfg.secret_prefix_bits or [1, 1],
            length_bits=self.cfg.secret_length_bits,
            crc_bits=self.cfg.secret_crc_bits,
            pad_bit=self.cfg.secret_bits_pad,
        )
        self.payload_codec = PayloadCodec(
            net_secret_bit_length=len(self.cfg.secret_bits),
            frame_data_bits=self.cfg.frame_data_bits_requested,
            ac_variant=self.cfg.ac_variant,
            ac_profile=self.cfg.ac_profile,
            replica_count=self.cfg.replica_count,
            ecc_scheme=self.cfg.ecc_scheme,
            ecc_repetition=self.cfg.ecc_repetition,
            ecc_symbol_bits=self.cfg.ecc_symbol_bits,
            ecc_max_symbol_bits=self.cfg.ecc_max_symbol_bits,
            ecc_min_parity_symbols=self.cfg.ecc_min_parity_symbols,
            ecc_redundancy_ratio=self.cfg.ecc_redundancy_ratio,
            interleave_enable=self.cfg.interleave_enable,
            interleave_stride=self.cfg.interleave_stride,
            key=self.cfg.key,
            bucket_count=self.cfg.M,
            v5_symbol_bits=self.cfg.v5_symbol_bits,
            v5_outer_code_n=self.cfg.v5_outer_code_n,
            v5_outer_code_k=self.cfg.v5_outer_code_k,
            v5_block_replicas=self.cfg.block_replicas,
            v5_anchor_length=self.cfg.anchor_length,
            v5_block_local_check_bits=self.cfg.block_local_crc_bits,
            v5_block_local_check_type=self.cfg.block_local_check_type,
            v5_anchor_min_match_ratio=self.cfg.anchor_min_match_ratio,
            v5_block_decode_mode=self.cfg.block_decode_mode,
            v5_interleave_mode=self.cfg.interleave_mode,
            robust_ablation=self.cfg.ac_robust_ablation,
        )
        self.payload_plan: PayloadPlan = self.payload_codec.build_plan(self.cfg.secret_bits)
        self.cfg.ac_effective_variant = self.payload_plan.strategy_meta.get("resolved_variant", self.cfg.ac_variant)
        self.cfg.ac_effective_profile = self.payload_plan.strategy_meta.get("resolved_profile", self.cfg.ac_profile)
        self.cfg.replica_count_effective = int(self.payload_plan.replica_count)
        self.cfg.frame_data_bits_requested = self.payload_plan.ecc_meta.get(
            "requested_frame_data_bits",
            self.cfg.frame_data_bits_requested,
        )
        self.cfg.frame_data_bits_effective = int(self.payload_plan.frame_data_bits)
        self.cfg.frame_data_bits = int(self.payload_plan.frame_data_bits)
        self.cfg.ecc_effective_scheme = self.payload_plan.ecc_meta.get("resolved_scheme", self.cfg.ecc_scheme)
        self.cfg.ecc_requested_scheme = self.payload_plan.ecc_meta.get("requested_scheme", self.cfg.ecc_scheme)
        self.cfg.ecc_symbol_bits_effective = self.payload_plan.ecc_meta.get("symbol_bits", 0)
        self.cfg.ecc_payload_symbols = self.payload_plan.ecc_meta.get("payload_symbols", 0)
        self.cfg.ecc_codeword_symbols = self.payload_plan.ecc_meta.get("codeword_symbols", 0)
        self.cfg.ecc_nominal_codeword_symbols = self.payload_plan.ecc_meta.get(
            "nominal_codeword_symbols",
            self.payload_plan.ecc_meta.get("codeword_symbols", 0),
        )
        self.cfg.ecc_parity_symbols = self.payload_plan.ecc_meta.get("parity_symbols", 0)
        self.cfg.net_secret_padding_bits = self.payload_plan.ecc_meta.get("net_padding_bits", 0)
        self.cfg.payload_bitwidth = self.payload_plan.ecc_meta.get("payload_bitwidth", len(self.cfg.secret_bits))
        self.cfg.ecc_fallback_reason = self.payload_plan.ecc_meta.get("fallback_reason", None)
        self.cfg.block_count_effective = int(self.payload_plan.block_count)
        self.cfg.block_anchor_length_effective = int(self.payload_plan.block_anchor_length)
        self.cfg.block_payload_bit_length_effective = int(self.payload_plan.block_payload_bit_length)
        self.cfg.block_symbol_bits_effective = int(self.payload_plan.block_symbol_bits)
        self.cfg.block_local_crc_bits_effective = int(self.payload_plan.block_local_check_bits)
        self.cfg.block_replicas_effective = int(self.payload_plan.block_replicas)
        self.cfg.outer_code_symbol_count = int(self.payload_plan.symbol_count)
        self.cfg.outer_code_meta = dict(self.payload_plan.outer_code_meta or {})
        self.uses_syncblock_profile = bool(str(self.payload_plan.unit_kind).strip().lower() == "syncblock")
        self.logical_symbol_records: list[LogicalSymbolRecordV5] = list(self.payload_plan.logical_symbol_records or [])
        self.physical_block_records: list[PhysicalBlockRecordV5] = list(self.payload_plan.physical_block_records or [])
        self.frame_layout = FrameLayout(
            frame_count=int(self.payload_plan.frame_count),
            frame_index_bits=int(self.payload_plan.frame_index_bits),
            frame_data_bits=int(self.payload_plan.frame_data_bits),
            frame_sync_bits=int(self.cfg.frame_sync_bits if not self.uses_syncblock_profile else 0),
            frame_tag_bits=int(self.cfg.frame_tag_bits if not self.uses_syncblock_profile else 0),
            frame_total_bits=int(
                (self.cfg.frame_sync_bits if not self.uses_syncblock_profile else 0)
                + self.payload_plan.frame_index_bits
                + self.payload_plan.frame_data_bits
                + (self.cfg.frame_tag_bits if not self.uses_syncblock_profile else 0)
            ),
        )
        if self.uses_syncblock_profile:
            self.frame_codec_v2 = None
            self.frame_records = [
                FrameRecord(
                    frame_index=int(record.block_index),
                    sync_bits="",
                    idx_bits="",
                    data_bits=str(record.payload_bits),
                    tag_bits="",
                    frame_bits=str(record.payload_bits),
                )
                for record in self.physical_block_records
            ]
        else:
            self.frame_codec_v2 = FrameCodecV2(key=self.cfg.key, layout=self.frame_layout)
            self.frame_records = self.frame_codec_v2.build_all_frames(self.payload_plan.frame_data_chunks)
        self.detector = MultiFrameDetector()

        all_frame_bits = "".join(record.frame_bits for record in self.frame_records)
        self.cfg.framed_secret_bits = self.bitstring_to_bits(all_frame_bits)
        self.cfg.framed_secret_bitstring = all_frame_bits
        self.default_ac_core = self.make_frame_ac_core(self.frame_records[0].frame_bits)

    def compute_watermark_token_budget(self, max_new_tokens: int) -> int:
        cfg = self.cfg
        max_new = max(0, int(max_new_tokens))
        planned = max(int(cfg.min_watermark_tokens), int(math.ceil(max_new * float(cfg.watermark_token_ratio))))
        return int(min(max_new, planned))

    def replica_windows(self, token_budget: int) -> list[dict[str, int]]:
        budget = max(0, int(token_budget))
        if budget <= 0:
            return []




        if self.frame_count <= 0:
            return []
        per_frame = max(1, int(math.ceil(budget / float(self.frame_count))))
        windows: list[dict[str, int]] = []
        cursor = 0
        for frame_index in range(self.frame_count):
            start = cursor
            end = budget if frame_index == (self.frame_count - 1) else min(budget, cursor + per_frame)
            windows.append({"frame_index": int(frame_index), "start": int(start), "end": int(end)})
            cursor = end
        return windows

    # -------- bit/frame helpers --------
    @staticmethod
    def bits_to_bitstring(bits: Sequence[int]) -> str:
        return FrameCodec.bits_to_bitstring(bits)

    @staticmethod
    def bitstring_to_bits(s: str) -> List[int]:
        return FrameCodec.bitstring_to_bits(s)

    @staticmethod
    def int_to_bits(value: int, width: int) -> List[int]:
        return FrameCodec.int_to_bits(value, width)

    @staticmethod
    def bits_to_int_msb_first(bits: Sequence[int]) -> int:
        return FrameCodec.bits_to_int_msb(bits)

    def compute_crc_bits(self, payload_bits: Sequence[int]) -> List[int]:
        return self.legacy_frame_codec.compute_crc_bits(payload_bits)

    def build_framed_message_bits(self, payload_bits: Sequence[int]) -> List[int]:
        return self.legacy_frame_codec.build_frame(payload_bits)

    @property
    def frame_header_bits(self) -> int:
        return int(self.frame_layout.frame_sync_bits + self.frame_layout.frame_index_bits)

    @property
    def min_complete_frame_bits(self) -> int:
        return int(self.frame_layout.frame_total_bits)

    @property
    def frame_total_bits(self) -> int:
        return int(self.frame_layout.frame_total_bits)

    @property
    def frame_count(self) -> int:
        return int(self.frame_layout.frame_count)

    @property
    def replica_count(self) -> int:
        return int(self.payload_plan.replica_count)

    def make_frame_ac_core(self, frame_bits: Sequence[int] | str) -> BucketCountACCore:
        normalized_bits = (
            self.bitstring_to_bits(frame_bits) if isinstance(frame_bits, str) else [int(x) for x in frame_bits]
        )
        return BucketCountACCore(
            M=self.cfg.M,
            alpha=self.cfg.alpha,
            precision_B=self.cfg.precision_B,
            entropy_tol_bits=self.cfg.entropy_tol_bits,
            entropy_max_iter=self.cfg.entropy_max_iter,
            H_target_bits=self.cfg.H_target_bits,
            use_legacy_fixed_entropy_target=self.cfg.use_legacy_fixed_entropy_target,
            frame_bits=normalized_bits,
            pad_bit=self.cfg.secret_bits_pad,
            prob_mode=self.cfg.ac_prob_mode,
            fixed_lambda=self.cfg.ac_fixed_lambda,
        )

    def get_frame_record(self, frame_index: int) -> FrameRecord:
        return self.frame_records[int(frame_index)]

    def parse_fixed_frame_bits(self, frame_bits: str) -> ParsedFrame:
        if self.frame_codec_v2 is None:
            raise RuntimeError("parse_fixed_frame_bits is unavailable for slot-based or segment-based profiles.")
        return self.frame_codec_v2.parse_fixed_frame(frame_bits)




    def get_block_record(self, block_index: int) -> PhysicalBlockRecordV5:
        if not self.uses_syncblock_profile:
            raise RuntimeError("get_block_record is only available for syncblock-based profiles.")
        return self.physical_block_records[int(block_index)]


    def decode_payload_from_chunks(self, frame_data_chunks: list[str]) -> DecodedPayloadResult:
        return self.payload_codec.decode_from_chunks(frame_data_chunks, reference_plan=self.payload_plan)

    def decode_v5_from_blocks(self, block_results: list[dict[str, Any]]) -> DecodedPayloadResult:
        if not self.uses_syncblock_profile:
            raise RuntimeError("decode_v5_from_blocks is only available for syncblock-based profiles.")
        return self.payload_codec._decode_v5_from_blocks(block_results, reference_plan=self.payload_plan)

    def assemble_frames(self, parsed_frames: list[ParsedFrame]) -> AssemblyResult:
        return self.detector.assemble_frames(
            parsed_frames=parsed_frames,
            expected_frame_count=self.frame_layout.frame_count,
            frame_data_bits=self.frame_layout.frame_data_bits,
        )

    def score_attempt(
        self,
        parsed_frames: list[ParsedFrame],
        assembly: AssemblyResult,
        decoded_payload: DecodedPayloadResult,
    ) -> DetectionScore:
        return self.detector.score_attempt(
            parsed_frames=parsed_frames,
            assembly=assembly,
            decoded=decoded_payload,
            threshold=self.cfg.detect_score_threshold,
        )

    def get_message_prefix(self, total_bits: int) -> List[int]:
        return self.default_ac_core.get_message_prefix(total_bits)

    def message_idx(self, consumed_bits: int, B: int) -> int:
        return self.default_ac_core.message_idx(consumed_bits, B)

    # -------- bucket --------
    def bucket(
        self,
        t: int | None = None,
        token_id: int | None = None,
        *,
        frame_idx: int | None = None,
        local_step: int | None = None,
    ) -> int:
        return self.bucket_prf.bucket(t=t, token_id=token_id, frame_idx=frame_idx, local_step=local_step)

    def count_update(
        self,
        counts_prev: List[int],
        t: int | None = None,
        token_id: int | None = None,
        *,
        frame_idx: int | None = None,
        local_step: int | None = None,
    ) -> Tuple[int, List[int]]:
        return self.bucket_prf.count_update(
            counts_prev,
            t=t,
            token_id=token_id,
            frame_idx=frame_idx,
            local_step=local_step,
        )

    # -------- entropy / AC --------
    @staticmethod
    def _entropy_bits(p: List[float], eps: float = 1e-12) -> float:
        return BucketCountACCore.entropy_bits(p, eps=eps)

    @staticmethod
    def _mix_with_uniform(p: List[float], lam: float) -> List[float]:
        return BucketCountACCore.mix_with_uniform(p, lam)

    def _find_lambda_for_target_entropy(
        self,
        p_tilde: List[float],
        H_target_bits: float,
    ) -> Tuple[float, List[float], float]:
        return self.default_ac_core.find_lambda_for_target_entropy(p_tilde, H_target_bits)

    def algorithm3_entropy_controlled_bucket_probs(
        self,
        counts_prev: List[int],
        t: int,
        progress_bits: int = 0,
        total_bits: Optional[int] = None,
        ac_core: Optional[BucketCountACCore] = None,
    ) -> List[float]:
        core = self.default_ac_core if ac_core is None else ac_core
        return core.entropy_controlled_bucket_probs(
            counts_prev=counts_prev,
            t=t,
            progress_bits=progress_bits,
            total_bits=total_bits,
        )

    def algorithm3_entropy_controlled_bucket_probs_with_info(
        self,
        counts_prev: List[int],
        t: int,
        progress_bits: int = 0,
        total_bits: Optional[int] = None,
        ac_core: Optional[BucketCountACCore] = None,
    ) -> Tuple[List[float], Dict[str, Any]]:
        core = self.default_ac_core if ac_core is None else ac_core
        return core.entropy_controlled_bucket_probs_with_info(
            counts_prev=counts_prev,
            t=t,
            progress_bits=progress_bits,
            total_bits=total_bits,
        )

    @staticmethod
    def _common_prefix_len(a: int, b: int, B: int) -> int:
        return BucketCountACCore.common_prefix_len(a, b, B)

    def select_bucket_update_interval_and_consume_bits(
        self,
        interval: Tuple[int, int],
        probs: List[float],
        bitpos: int,
        ac_core: Optional[BucketCountACCore] = None,
    ) -> Tuple[int, Tuple[int, int], int]:
        core = self.default_ac_core if ac_core is None else ac_core
        try:
            return core.embed_step(interval=interval, probs=probs, consumed_bits=bitpos)
        except ValueError as exc:
            raise ACFatalError("INVALID_AC_STATE", str(exc)) from exc
        except RuntimeError as exc:
            # RuntimeError here is used for zero-mass target bucket.
            raise ACFatalError("ZERO_BUCKET_MASS", str(exc)) from exc

    def select_bucket_update_interval_and_consume_bits_with_info(
        self,
        interval: Tuple[int, int],
        probs: List[float],
        bitpos: int,
        ac_core: Optional[BucketCountACCore] = None,
    ) -> Tuple[int, Tuple[int, int], int, Dict[str, Any]]:
        core = self.default_ac_core if ac_core is None else ac_core
        try:
            return core.embed_step_with_info(interval=interval, probs=probs, consumed_bits=bitpos)
        except ValueError as exc:
            raise ACFatalError("INVALID_AC_STATE", str(exc)) from exc
        except RuntimeError as exc:
            # RuntimeError here is used for zero-mass target bucket.
            raise ACFatalError("ZERO_BUCKET_MASS", str(exc)) from exc

    def decode_step_from_observed_bucket(
        self,
        interval: Tuple[int, int],
        probs: List[float],
        b_obs: int,
        ac_core: Optional[BucketCountACCore] = None,
    ) -> Tuple[Tuple[int, int], str]:
        core = self.default_ac_core if ac_core is None else ac_core
        return core.decode_step(interval=interval, probs=probs, b_obs=b_obs)

    # -------- LM-assisted bucket sampling --------
    @staticmethod
    def _select_bucket_token(logits: torch.Tensor, token_ids: List[int]) -> int:
        """Choose the highest-logit candidate in the target bucket."""
        index = int(torch.argmax(logits[token_ids]).item())
        return int(token_ids[index])

    def compute_bucket_mass_from_candidate_pool(
        self,
        candidate_token_ids: Sequence[int],
        candidate_probs: Sequence[float],
        *,
        frame_idx: int,
        local_step: int,
    ) -> List[float]:
        eta = [0.0] * int(self.cfg.M)
        total = 0.0
        for tid, prob in zip(candidate_token_ids, candidate_probs):
            p = max(0.0, float(prob))
            if p <= 0.0:
                continue
            bucket_id = self.bucket(token_id=int(tid), frame_idx=int(frame_idx), local_step=int(local_step))
            if 0 <= int(bucket_id) < len(eta):
                eta[int(bucket_id)] += p
                total += p
        if total <= 0.0:
            return eta
        return [float(x / total) for x in eta]

    def lm_assisted_bucket_sampling(
        self,
        logits: torch.Tensor,
        t: int,
        b_t: int,
        frame_idx: int = 0,
        return_debug: bool = False,
    ) -> int | Tuple[int, Dict[str, Any]]:
        if logits.dim() == 2:
            logits_last = logits[0]
        else:
            logits_last = logits
        if self.cfg.bucket_sampling_strategy in {"top_p", "nucleus"}:
            return self._lm_assisted_bucket_sampling_top_p(
                logits_last=logits_last,
                t=t,
                b_t=b_t,
                frame_idx=frame_idx,
                return_debug=return_debug,
            )
        K = self.cfg.K0
        attempt_logs: List[Dict[str, Any]] = []

        while K <= self.cfg.Kmax:
            topk = torch.topk(logits_last, k=min(K, logits_last.shape[-1]), dim=-1)
            token_ids = topk.indices.tolist()
            scores = topk.values
            probs = torch.softmax(scores, dim=-1).tolist()

            filtered_ids: List[int] = []
            filtered_w: List[float] = []
            target_bucket_mass = 0.0

            for tid, p in zip(token_ids, probs):
                if self.bucket(token_id=tid, frame_idx=frame_idx, local_step=t) != b_t:
                    continue
                filtered_ids.append(int(tid))
                filtered_w.append(float(p))
                target_bucket_mass += float(p)

            attempt_logs.append({
                "t": int(t),
                "K": int(K),
                "target_bucket": int(b_t),
                "target_bucket_mass_in_topk": float(target_bucket_mass),
                "num_candidates_in_bucket": int(len(filtered_ids)),
            })

            if filtered_ids:
                selected = self._select_bucket_token(logits_last, filtered_ids)
                if not return_debug:
                    return selected
                emit_eta_debug = (
                    (
                        bool(getattr(self.cfg, "print_step_stats", False))
                        or bool(getattr(self.cfg, "ac_diagnostics_enable", False))
                    )
                    and str(getattr(self.cfg, "ac_effective_profile", getattr(self.cfg, "ac_profile", ""))).strip().lower()
                    == "raw_bits"
                )
                debug = {
                    "sampling_strategy": "top_k",
                    "K_used": int(len(token_ids)),
                    "attempt_count": int(len(attempt_logs)),
                    "target_bucket": int(b_t),
                    "target_bucket_mass_in_topk": float(target_bucket_mass),
                    "target_bucket_mass_in_pool": float(target_bucket_mass),
                    "num_candidates_in_bucket": int(len(filtered_ids)),
                    "target_bucket_candidate_count": int(len(filtered_ids)),
                    "candidate_pool_size": int(len(token_ids)),
                    "selected_token_prob": filtered_w[filtered_ids.index(selected)],
                }
                if emit_eta_debug:
                    debug["eta_actual_pool"] = self.compute_bucket_mass_from_candidate_pool(
                        token_ids,
                        probs,
                        frame_idx=int(frame_idx),
                        local_step=int(t),
                    )
                return selected, debug

            K = min(2 * K, self.cfg.Kmax + 1)

        if self.cfg.print_step_stats and attempt_logs:
            last = attempt_logs[-1]
            print(
                f"[AC step {t:03d}] FAILED b_t={b_t} "
                f"last_K={last['K']} target_mass={last['target_bucket_mass_in_topk']:.6f} "
                f"count={last['num_candidates_in_bucket']}"
            )

        raise ACFatalError(
            "TARGET_BUCKET_UNAVAILABLE",
            f"t={t} b_t={b_t} no token found in target bucket up to Kmax={self.cfg.Kmax}",
        )

    def _lm_assisted_bucket_sampling_top_p(
        self,
        logits_last: torch.Tensor,
        t: int,
        b_t: int,
        frame_idx: int,
        return_debug: bool,
    ) -> int | Tuple[int, Dict[str, Any]]:
        probs_full = torch.softmax(logits_last, dim=-1)
        sorted_probs, sorted_ids = torch.sort(probs_full, descending=True)
        vocab_size = int(sorted_ids.shape[-1])
        max_k_cap = min(int(self.cfg.bucket_top_p_max_k), vocab_size)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        nucleus_size = int((cumulative < self.cfg.bucket_top_p).sum().item()) + 1
        nucleus_size = max(1, min(nucleus_size, vocab_size))
        pool_limit = min(nucleus_size, max_k_cap)
        min_candidates = int(self.cfg.bucket_top_p_min_bucket_candidates)

        filtered_ids: List[int] = []
        filtered_w: List[float] = []
        target_bucket_mass = 0.0

        for rank in range(1, max_k_cap + 1):
            tid = int(sorted_ids[rank - 1].item())
            prob = float(sorted_probs[rank - 1].item())
            if self.bucket(token_id=tid, frame_idx=frame_idx, local_step=t) == b_t and (
                rank <= pool_limit or len(filtered_ids) < min_candidates
            ):
                filtered_ids.append(tid)
                filtered_w.append(prob)
                target_bucket_mass += prob
                pool_limit = max(pool_limit, rank)
            if rank >= pool_limit and len(filtered_ids) >= min_candidates:
                break

        if filtered_ids:
            selected = self._select_bucket_token(logits_last, filtered_ids)
            if not return_debug:
                return selected
            emit_eta_debug = (
                (
                    bool(getattr(self.cfg, "print_step_stats", False))
                    or bool(getattr(self.cfg, "ac_diagnostics_enable", False))
                )
                and str(getattr(self.cfg, "ac_effective_profile", getattr(self.cfg, "ac_profile", ""))).strip().lower()
                == "raw_bits"
            )
            debug = {
                "sampling_strategy": "top_p",
                "top_p": float(self.cfg.bucket_top_p),
                "nucleus_size": int(nucleus_size),
                "nucleus_truncated": bool(nucleus_size > max_k_cap),
                "K_used": int(pool_limit),
                "pool_limit": int(pool_limit),
                "candidate_pool_size": int(pool_limit),
                "top_p_max_k": int(max_k_cap),
                "bucket_candidate_target": int(min_candidates),
                "attempt_count": 1,
                "target_bucket": int(b_t),
                "target_bucket_mass_in_topk": float(target_bucket_mass),
                "target_bucket_mass_in_pool": float(target_bucket_mass),
                "num_candidates_in_bucket": int(len(filtered_ids)),
                "target_bucket_candidate_count": int(len(filtered_ids)),
                "selected_token_prob": filtered_w[filtered_ids.index(selected)],
            }
            if emit_eta_debug:
                candidate_ids = [int(x) for x in sorted_ids[:pool_limit].tolist()]
                candidate_weights = [float(x) for x in sorted_probs[:pool_limit].tolist()]
                candidate_total = sum(max(0.0, float(x)) for x in candidate_weights)
                if candidate_total > 0.0:
                    candidate_probs = [float(max(0.0, x) / candidate_total) for x in candidate_weights]
                else:
                    candidate_probs = [0.0 for _ in candidate_weights]
                debug["eta_actual_pool"] = self.compute_bucket_mass_from_candidate_pool(
                    candidate_ids,
                    candidate_probs,
                    frame_idx=int(frame_idx),
                    local_step=int(t),
                )
            return selected, debug

        if self.cfg.print_step_stats:
            print(
                f"[AC step {t:03d}] FAILED b_t={b_t} top_p={self.cfg.bucket_top_p:.4f} "
                f"nucleus_size={nucleus_size} max_k={max_k_cap} count=0"
            )

        raise ACFatalError(
            "TARGET_BUCKET_UNAVAILABLE",
            f"t={t} b_t={b_t} no token found in target bucket with top_p={self.cfg.bucket_top_p} "
            f"up to bucket_top_p_max_k={max_k_cap}",
        )

    # -------- frame recovery --------
    def parse_framed_bitstream(self, bitstring: str) -> Dict[str, Any]:
        return self.legacy_frame_codec.parse_bitstream(bitstring)


class Tracer(BaseWatermark):
    @dataclass
    class FrameDecodeState:
        frame_index: int
        parsed_frame: Optional[ParsedFrame]
        raw_frame_bits: str
        tokens_consumed: int
        next_cursor: int
        decode_error: Optional[Dict[str, Any]]



    @dataclass
    class DecodeAttempt:
        start_token: int
        parsed_frames: List[ParsedFrame]
        frame_states: List["Tracer.FrameDecodeState"]
        assembly: AssemblyResult
        decoded_payload: DecodedPayloadResult
        detection: DetectionScore
        failure_reason: Optional[str]
        tokens_consumed: int

    def __init__(
        self,
        algorithm_config: str | TracerConfig,
        transformers_config: TransformersConfig | None = None,
        *args,
        **kwargs,
    ):
        if isinstance(algorithm_config, str):
            self.config = TracerConfig(algorithm_config, transformers_config, *args, **kwargs)
        elif isinstance(algorithm_config, TracerConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or an TracerConfig instance")
        self.utils = TracerUtils(self.config)
        self._last_generated_full_text: Optional[str] = None
        self._last_generated_prompt: Optional[str] = None
        self._last_generated_continuation_ids: List[int] = []
        self._last_generated_watermark_token_count: int = 0
        self._last_generated_watermark_budget: int = 0
        self._last_generated_replica_windows: List[Dict[str, int]] = []
        self._last_generated_payload_trace: List[Dict[str, Any]] = []
        self._last_generated_block_trace: List[Dict[str, Any]] = []

    @staticmethod
    def _diagnostic_entropy_bits(probs: Sequence[float], eps: float = 1e-12) -> float:
        h = 0.0
        for p in probs:
            x = float(p)
            if x > eps:
                h -= x * math.log2(x)
        return float(h)

    @staticmethod
    def _diagnostic_kl_eta_pi(eta: Sequence[float], pi: Sequence[float], *, log_base: str = "e") -> Tuple[float, int]:
        eps = 1e-12
        kl = 0.0
        warning_count = 0
        scale = 1.0 / math.log(2.0) if log_base == "2" else 1.0
        for e, p in zip(eta, pi):
            e_float = float(e)
            if e_float <= 0.0:
                continue
            p_float = float(p)
            if p_float <= 0.0:
                p_float = eps
                warning_count += 1
            kl += e_float * math.log(e_float / p_float) * scale
        return float(kl), int(warning_count)

    def _diagnostic_base_distribution(self, counts_before: Sequence[int]) -> List[float]:
        M = int(self.config.M)
        alpha = float(self.config.alpha)
        denom = float(sum(int(x) for x in counts_before)) + float(M) * alpha
        if denom <= 0.0:
            return [1.0 / float(max(1, M))] * M
        return [float((int(x) + alpha) / denom) for x in counts_before]

    def _write_ac_diagnostic_step(self, row: Dict[str, Any], *, frame_index: int) -> None:
        cfg = self.config
        if not bool(getattr(cfg, "ac_diagnostics_enable", False)):
            return
        out_dir = getattr(cfg, "ac_diagnostics_output_dir", None)
        if out_dir is None or str(out_dir).strip() == "":
            return
        run_id = str(getattr(cfg, "ac_diagnostics_run_id", None) or "run")
        dataset = str(getattr(cfg, "ac_diagnostics_dataset", None) or "dataset")
        sample_id = getattr(cfg, "ac_diagnostics_sample_id", None)
        sample_part = "sample" if sample_id is None else f"sample{int(sample_id)}"
        filename = f"ac_diagnostics_{run_id}_{dataset}_{sample_part}_frame{int(frame_index)}.jsonl"
        path = os.path.join(str(out_dir), filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def _is_encoder_decoder_model(self) -> bool:
        model_config = getattr(self.config.generation_model, "config", None)
        return bool(getattr(model_config, "is_encoder_decoder", False))

    def _get_seq2seq_decoder_seed_ids(self) -> List[int]:
        cfg = self.config
        tok = cfg.generation_tokenizer
        model_config = getattr(cfg.generation_model, "config", None)

        decoder_start_token_id = getattr(model_config, "decoder_start_token_id", None)
        if decoder_start_token_id is None:
            decoder_start_token_id = getattr(tok, "bos_token_id", None)
        if decoder_start_token_id is None:
            decoder_start_token_id = getattr(tok, "eos_token_id", None)
        if decoder_start_token_id is None:
            raise ValueError("Tracer seq2seq generation requires decoder_start_token_id, bos_token_id, or eos_token_id.")

        seed_ids = [int(decoder_start_token_id)]
        forced_bos_token_id = cfg.gen_kwargs.get("forced_bos_token_id", None)
        if forced_bos_token_id is not None and int(forced_bos_token_id) != seed_ids[-1]:
            seed_ids.append(int(forced_bos_token_id))
        return seed_ids

    def _sample_plain_token(
        self,
        logits: torch.Tensor,
        generation_kwargs: Dict[str, Any],
    ) -> int:
        if logits.dim() == 2:
            logits_last = logits[0]
        else:
            logits_last = logits

        do_sample = bool(generation_kwargs.get("do_sample", True))
        temperature = float(generation_kwargs.get("temperature", 1.0))
        if not do_sample or temperature <= 0.0:
            return int(torch.argmax(logits_last).item())

        work_logits = logits_last / max(temperature, 1e-6)

        top_k = int(generation_kwargs.get("top_k", 0) or 0)
        if 0 < top_k < work_logits.shape[-1]:
            kth = torch.topk(work_logits, k=top_k, dim=-1).values[-1]
            neg_inf = torch.tensor(float("-inf"), device=work_logits.device, dtype=work_logits.dtype)
            work_logits = torch.where(work_logits < kth, neg_inf, work_logits)

        top_p = float(generation_kwargs.get("top_p", 1.0) or 1.0)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(work_logits, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_remove = cumulative_probs > top_p
            if sorted_remove.numel() > 0:
                sorted_remove[1:] = sorted_remove[:-1].clone()
                sorted_remove[0] = False
            sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
            filtered_logits = torch.full_like(work_logits, float("-inf"))
            filtered_logits.scatter_(0, sorted_indices, sorted_logits)
            work_logits = filtered_logits

        probs = torch.softmax(work_logits, dim=-1)
        if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
            return int(torch.argmax(logits_last).item())
        return int(torch.multinomial(probs, num_samples=1).item())

    @staticmethod
    def _sequence_length_after_generated_tokens(
        *,
        prompt_token_count: int,
        generated_token_count: int,
        is_encoder_decoder: bool,
        decoder_seed_len: int,
    ) -> int:
        if is_encoder_decoder:
            return int(decoder_seed_len + generated_token_count)
        return int(prompt_token_count + generated_token_count)

    def _can_stop_after_eos(
        self,
        generation_kwargs: Dict[str, Any],
        *,
        prompt_token_count: int,
        generated_token_count: int,
        is_encoder_decoder: bool,
        decoder_seed_len: int,
    ) -> bool:
        min_length = int(generation_kwargs.get("min_length", getattr(self.config, "min_length", 0)) or 0)
        sequence_length = self._sequence_length_after_generated_tokens(
            prompt_token_count=prompt_token_count,
            generated_token_count=generated_token_count,
            is_encoder_decoder=is_encoder_decoder,
            decoder_seed_len=decoder_seed_len,
        )
        return bool(sequence_length >= min_length)

    @staticmethod
    def _ensure_generation_kwargs_min_length(generation_kwargs: Dict[str, Any]) -> None:
        if generation_kwargs.get("min_length", None) is not None:
            generation_kwargs["min_length"] = int(generation_kwargs["min_length"])
            if int(generation_kwargs["min_length"]) < 0:
                raise ValueError("min_length must be >= 0.")
            return

        max_new_tokens = int(generation_kwargs.get("max_new_tokens", 200) or 200)
        generation_kwargs["min_length"] = int(min(100, max_new_tokens))

    def _strip_prompt_tokens(
        self,
        token_ids: List[int],
        prompt_text: Optional[str],
    ) -> Tuple[List[int], bool, int]:
        if not isinstance(prompt_text, str) or len(prompt_text) <= 0:
            return list(token_ids), False, 0

        tok = self.config.generation_tokenizer
        prompt_ids: List[int] = tok(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0].tolist()
        if len(prompt_ids) <= 0 or len(token_ids) < len(prompt_ids):
            return list(token_ids), False, 0
        if token_ids[: len(prompt_ids)] == prompt_ids:
            return list(token_ids[len(prompt_ids) :]), True, int(len(prompt_ids))

        search_limit = min(len(token_ids) - len(prompt_ids), 32)
        for start in range(search_limit + 1):
            if token_ids[start : start + len(prompt_ids)] == prompt_ids:
                return list(token_ids[start + len(prompt_ids) :]), True, int(len(prompt_ids))
        return list(token_ids), False, 0

    def _score_v5_detection(
        self,
        decoded_payload: DecodedPayloadResult,
        expected_bits: str,
    ) -> DetectionScore:
        recovered_bits = str(decoded_payload.recovered_net_bits or "")
        payload_exact_match = bool(
            bool(decoded_payload.outer_decode_success)
            and recovered_bits == str(expected_bits)
        )
        exact_symbol_ratio = float(
            int(decoded_payload.exact_symbol_count)
            / float(max(1, int(self.utils.payload_plan.symbol_count)))
        )
        exact_block_ratio = float(
            int(decoded_payload.exact_block_count)
            / float(max(1, int(self.utils.payload_plan.block_count)))
        )
        bit_match_rate = float(self._bit_match_rate(expected_bits, recovered_bits)) if recovered_bits else 0.0
        score = float((0.4 * exact_symbol_ratio) + (0.3 * exact_block_ratio) + (0.3 * bit_match_rate))
        return DetectionScore(
            score=float(score),
            frame_score=float(exact_block_ratio),
            chain_score=float(exact_symbol_ratio),
            ecc_score=float(1.0 if bool(decoded_payload.outer_decode_success) else 0.0),
            valid_frame_ratio=float(exact_symbol_ratio),
            is_watermarked=bool(payload_exact_match),
            threshold=1.0,
        )

    def _generate_watermarked_text_v5(
        self,
        prompt: str,
        generation_kwargs: Dict[str, Any],
    ) -> str:
        cfg = self.config
        tok = cfg.generation_tokenizer
        device = cfg.device
        model = cfg.generation_model
        is_encoder_decoder = self._is_encoder_decoder_model()

        enc = tok(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(device)
        prompt_token_count = int(input_ids.shape[1])

        max_new = int(generation_kwargs.get("max_new_tokens", 200))
        block_records = list(self.utils.physical_block_records)
        if not block_records:
            raise ACFatalError("SYNCBLOCK_PLAN_EMPTY", "V5 syncblock plan has no physical blocks.")

        generated_ids: List[int] = []
        decoder_seed_len = 0
        if is_encoder_decoder:
            decoder_seed_ids = torch.tensor(
                [self._get_seq2seq_decoder_seed_ids()],
                device=device,
                dtype=input_ids.dtype,
            )
            decoder_seed_len = int(decoder_seed_ids.shape[1])
            with torch.no_grad():
                encoder_outputs = model.get_encoder()(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
                out = model(
                    encoder_outputs=encoder_outputs,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_seed_ids,
                    use_cache=True,
                    return_dict=True,
                )
            current_logits = out.logits[:, -1, :]
            past_key_values = out.past_key_values
        else:
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            current_logits = out.logits[:, -1, :]
            past_key_values = out.past_key_values

        block_index = 0
        current_block = block_records[0]
        block_trace: List[Dict[str, Any]] = []
        current_trace: Dict[str, Any] | None = None
        stage = "plan_gap"
        anchor_step = 0
        counts = [0] * cfg.M
        interval = (0, 1 << cfg.precision_B)
        bitpos = 0
        local_step = 0
        current_core = self.utils.make_frame_ac_core(current_block.payload_bits)
        watermark_token_count = 0
        layout_state = build_layout_state(
            total_token_budget=int(max_new),
            physical_block_count=int(len(block_records)),
            estimated_block_tokens=int(cfg.v5_layout_estimated_block_tokens),
            key=cfg.key,
            jitter_tokens=int(cfg.v5_layout_jitter_tokens),
            min_gap_tokens=int(cfg.v5_layout_min_gap_tokens),
        )
        current_gap_plan = None
        gap_remaining = 0

        def _new_payload_debug_summary() -> Dict[str, Any]:
            return {
                "steps": 0,
                "bits_consumed_total": 0,
                "zero_progress_steps": 0,
                "count_update_skipped_steps": 0,
                "max_zero_progress_run": 0,
                "current_zero_progress_run": 0,
                "k_hist": {},
                "max_k": 0,
                "last_bitpos": 0,
                "last_remaining_bits": int(current_block.payload_bit_length),
                "last_interval_width": int(1 << cfg.precision_B),
                "min_interval_width_after": int(1 << cfg.precision_B),
                "sum_target_bucket_prob": 0.0,
                "min_target_bucket_prob": None,
                "sum_target_bucket_mass_topk": 0.0,
                "min_target_bucket_mass_topk": None,
                "sum_num_candidates_in_bucket": 0,
                "min_num_candidates_in_bucket": None,
                "max_K_used": 0,
                "sum_H_target_bits": 0.0,
                "sum_H_base_bits": 0.0,
                "sum_H_after_mix_bits": 0.0,
                "min_H_base_bits": None,
                "min_H_after_mix_bits": None,
                "max_lambda": 0.0,
                "sum_max_bucket_prob": 0.0,
                "max_max_bucket_prob": 0.0,
                "sum_max_count_share_before": 0.0,
                "max_max_count_share_before": 0.0,
                "final_counts": [0] * int(cfg.M),
            }

        def _record_payload_debug_step(trace: Dict[str, Any], step: Dict[str, Any]) -> None:
            summary = trace.setdefault("payload_debug_summary", _new_payload_debug_summary())
            steps = int(summary.get("steps", 0)) + 1
            k = int(step.get("k", 0))
            summary["steps"] = int(steps)
            summary["bits_consumed_total"] = int(summary.get("bits_consumed_total", 0)) + int(k)
            summary["last_bitpos"] = int(step.get("bitpos_after", 0))
            summary["last_remaining_bits"] = int(step.get("remaining_bits_after", 0))
            summary["last_interval_width"] = int(step.get("interval_width_after", 0))
            summary["min_interval_width_after"] = int(
                min(
                    int(summary.get("min_interval_width_after", step.get("interval_width_after", 0))),
                    int(step.get("interval_width_after", 0)),
                )
            )
            if k <= 0:
                zero_run = int(summary.get("current_zero_progress_run", 0)) + 1
                summary["zero_progress_steps"] = int(summary.get("zero_progress_steps", 0)) + 1
                summary["count_update_skipped_steps"] = int(summary.get("count_update_skipped_steps", 0)) + 1
                summary["current_zero_progress_run"] = int(zero_run)
                summary["max_zero_progress_run"] = int(max(int(summary.get("max_zero_progress_run", 0)), zero_run))
            else:
                summary["current_zero_progress_run"] = 0
            k_hist = dict(summary.get("k_hist", {}))
            k_key = str(k)
            k_hist[k_key] = int(k_hist.get(k_key, 0)) + 1
            summary["k_hist"] = k_hist
            summary["max_k"] = int(max(int(summary.get("max_k", 0)), k))

            target_prob = float(step.get("target_bucket_prob", 0.0))
            summary["sum_target_bucket_prob"] = float(summary.get("sum_target_bucket_prob", 0.0)) + target_prob
            min_target_prob = summary.get("min_target_bucket_prob")
            summary["min_target_bucket_prob"] = (
                target_prob if min_target_prob is None else float(min(float(min_target_prob), target_prob))
            )
            target_mass = float(step.get("target_bucket_mass_in_topk", 0.0))
            summary["sum_target_bucket_mass_topk"] = (
                float(summary.get("sum_target_bucket_mass_topk", 0.0)) + target_mass
            )
            min_target_mass = summary.get("min_target_bucket_mass_topk")
            summary["min_target_bucket_mass_topk"] = (
                target_mass if min_target_mass is None else float(min(float(min_target_mass), target_mass))
            )
            candidates = int(step.get("num_candidates_in_bucket", 0))
            summary["sum_num_candidates_in_bucket"] = int(summary.get("sum_num_candidates_in_bucket", 0)) + candidates
            min_candidates = summary.get("min_num_candidates_in_bucket")
            summary["min_num_candidates_in_bucket"] = (
                candidates if min_candidates is None else int(min(int(min_candidates), candidates))
            )
            summary["max_K_used"] = int(max(int(summary.get("max_K_used", 0)), int(step.get("K_used", 0))))
            h_target = float(step.get("H_target_bits", 0.0))
            h_base = float(step.get("H_base_bits", 0.0))
            h_after = float(step.get("H_after_mix_bits", 0.0))
            lam = float(step.get("lambda", 0.0))
            summary["sum_H_target_bits"] = float(summary.get("sum_H_target_bits", 0.0)) + h_target
            summary["sum_H_base_bits"] = float(summary.get("sum_H_base_bits", 0.0)) + h_base
            summary["sum_H_after_mix_bits"] = float(summary.get("sum_H_after_mix_bits", 0.0)) + h_after
            min_h_base = summary.get("min_H_base_bits")
            summary["min_H_base_bits"] = (
                h_base if min_h_base is None else float(min(float(min_h_base), h_base))
            )
            min_h_after = summary.get("min_H_after_mix_bits")
            summary["min_H_after_mix_bits"] = (
                h_after if min_h_after is None else float(min(float(min_h_after), h_after))
            )
            summary["max_lambda"] = float(max(float(summary.get("max_lambda", 0.0)), lam))
            bucket_probs = [float(x) for x in step.get("bucket_probs", [])]
            max_bucket_prob = float(max(bucket_probs)) if bucket_probs else 0.0
            summary["sum_max_bucket_prob"] = float(summary.get("sum_max_bucket_prob", 0.0)) + max_bucket_prob
            summary["max_max_bucket_prob"] = float(
                max(float(summary.get("max_max_bucket_prob", 0.0)), max_bucket_prob)
            )
            counts_before = [int(x) for x in step.get("counts_before", [])]
            counts_after = [int(x) for x in step.get("counts_after", [])]
            count_total_before = int(sum(counts_before))
            max_count_share_before = (
                float(max(counts_before) / float(count_total_before))
                if count_total_before > 0 and counts_before
                else 0.0
            )
            summary["sum_max_count_share_before"] = (
                float(summary.get("sum_max_count_share_before", 0.0)) + max_count_share_before
            )
            summary["max_max_count_share_before"] = float(
                max(float(summary.get("max_max_count_share_before", 0.0)), max_count_share_before)
            )
            if counts_after:
                summary["final_counts"] = [int(x) for x in counts_after]

            compact_step = {
                "local_step": int(step.get("local_step", 0)),
                "bitpos_before": int(step.get("bitpos_before", 0)),
                "bitpos_after": int(step.get("bitpos_after", 0)),
                "k": int(k),
                "target_bucket": int(step.get("target_bucket", 0)),
                "target_bucket_prob": target_prob,
                "max_bucket_prob": max_bucket_prob,
                "bucket_probs": bucket_probs,
                "counts_before": counts_before,
                "counts_after": counts_after,
                "target_count_before": (
                    int(counts_before[int(step.get("target_bucket", 0))])
                    if 0 <= int(step.get("target_bucket", 0)) < len(counts_before)
                    else 0
                ),
                "target_count_after": (
                    int(counts_after[int(step.get("target_bucket", 0))])
                    if 0 <= int(step.get("target_bucket", 0)) < len(counts_after)
                    else 0
                ),
                "max_count_share_before": max_count_share_before,
                "interval_width_before": int(step.get("interval_width_before", 0)),
                "interval_width_after": int(step.get("interval_width_after", 0)),
                "H_target_bits": h_target,
                "H_base_bits": h_base,
                "H_after_mix_bits": h_after,
                "lambda": lam,
                "count_update_applied": bool(step.get("count_update_applied", k > 0)),
                "K_used": int(step.get("K_used", 0)),
                "target_bucket_mass_in_topk": target_mass,
                "num_candidates_in_bucket": candidates,
            }
            all_steps = trace.setdefault("payload_debug_steps", [])
            all_steps.append(compact_step)
            first_steps = trace.setdefault("payload_debug_first_steps", [])
            if len(first_steps) < 16:
                first_steps.append(compact_step)
            tail_steps = trace.setdefault("payload_debug_tail_steps", [])
            tail_steps.append(compact_step)
            if len(tail_steps) > 32:
                del tail_steps[0 : len(tail_steps) - 32]

        def _finalize_payload_debug_summary(trace: Dict[str, Any]) -> None:
            summary = trace.get("payload_debug_summary")
            if not isinstance(summary, dict):
                return
            steps = int(summary.get("steps", 0))
            if steps <= 0:
                summary["avg_bits_per_token"] = 0.0
                summary["avg_target_bucket_prob"] = 0.0
                summary["avg_target_bucket_mass_topk"] = 0.0
                summary["avg_num_candidates_in_bucket"] = 0.0
                summary["avg_H_target_bits"] = 0.0
                summary["avg_H_after_mix_bits"] = 0.0
            else:
                summary["avg_bits_per_token"] = float(summary.get("bits_consumed_total", 0)) / float(steps)
                summary["avg_target_bucket_prob"] = float(summary.get("sum_target_bucket_prob", 0.0)) / float(steps)
                summary["avg_target_bucket_mass_topk"] = (
                    float(summary.get("sum_target_bucket_mass_topk", 0.0)) / float(steps)
                )
                summary["avg_num_candidates_in_bucket"] = (
                    float(summary.get("sum_num_candidates_in_bucket", 0)) / float(steps)
                )
                summary["avg_H_target_bits"] = float(summary.get("sum_H_target_bits", 0.0)) / float(steps)
                summary["avg_H_base_bits"] = float(summary.get("sum_H_base_bits", 0.0)) / float(steps)
                summary["avg_H_after_mix_bits"] = float(summary.get("sum_H_after_mix_bits", 0.0)) / float(steps)
                summary["avg_max_bucket_prob"] = float(summary.get("sum_max_bucket_prob", 0.0)) / float(steps)
                summary["avg_max_count_share_before"] = (
                    float(summary.get("sum_max_count_share_before", 0.0)) / float(steps)
                )
            for key in (
                "current_zero_progress_run",
                "sum_target_bucket_prob",
                "sum_target_bucket_mass_topk",
                "sum_num_candidates_in_bucket",
                "sum_H_target_bits",
                "sum_H_base_bits",
                "sum_H_after_mix_bits",
                "sum_max_bucket_prob",
                "sum_max_count_share_before",
            ):
                summary.pop(key, None)

        for _ in range(max_new):
            token_position = len(generated_ids)
            anchor_completed_now = False
            block_completed_now = False

            if block_index < len(block_records) and stage == "plan_gap":
                remaining_generation_tokens = int(max_new - token_position)
                minimum_block_budget = int(
                    max(
                        int(cfg.v5_layout_estimated_block_tokens),
                        int(current_block.anchor_length) + 1,
                    )
                )
                if remaining_generation_tokens < minimum_block_budget:
                    watermark_token_count = int(len(generated_ids))
                    block_index = int(len(block_records))
                    stage = "tail_plain"
                    next_id = self._sample_plain_token(current_logits, generation_kwargs)
                    generated_ids.append(int(next_id))
                    next_token = torch.tensor([[next_id]], device=device)
                    if not is_encoder_decoder:
                        input_ids = torch.cat([input_ids, next_token], dim=1)
                        attention_mask = torch.cat(
                            [
                                attention_mask,
                                torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=device),
                            ],
                            dim=1,
                        )
                    with torch.no_grad():
                        if is_encoder_decoder:
                            out = model(
                                encoder_outputs=encoder_outputs,
                                attention_mask=attention_mask,
                                decoder_input_ids=next_token,
                                past_key_values=past_key_values,
                                use_cache=True,
                                return_dict=True,
                            )
                        else:
                            out = model(
                                input_ids=next_token,
                                attention_mask=attention_mask,
                                past_key_values=past_key_values,
                                use_cache=True,
                            )
                    current_logits = out.logits[:, -1, :]
                    past_key_values = out.past_key_values
                    continue
                current_gap_plan = plan_next_gap(
                    layout_state,
                    block_index=int(block_index),
                    current_position=int(token_position),
                )
                gap_remaining = int(current_gap_plan.gap_tokens)
                stage = "plain_gap" if gap_remaining > 0 else "anchor"

            if block_index < len(block_records):
                if stage == "plain_gap":
                    next_id = self._sample_plain_token(current_logits, generation_kwargs)
                    gap_remaining = max(0, int(gap_remaining) - 1)
                    if gap_remaining <= 0:
                        stage = "anchor"
                elif stage == "anchor":
                    if current_trace is None:
                        planned_nominal_start = (
                            int(current_gap_plan.nominal_start)
                            if current_gap_plan is not None
                            else int(token_position)
                        )
                        planned_nominal_center = (
                            int(current_gap_plan.nominal_center)
                            if current_gap_plan is not None
                            else int(token_position + (cfg.v5_layout_estimated_block_tokens // 2))
                        )
                        planned_gap_before = (
                            int(current_gap_plan.gap_tokens)
                            if current_gap_plan is not None
                            else 0
                        )
                        current_trace = {
                            "block_index": int(current_block.block_index),
                            "logical_symbol_index": int(current_block.logical_symbol_index),
                            "replica_index": int(current_block.replica_index),
                            "planned_gap_before": int(planned_gap_before),
                            "planned_nominal_start": int(planned_nominal_start),
                            "planned_nominal_center": int(planned_nominal_center),
                            "actual_block_start": int(token_position),
                            "actual_block_end": None,
                            "anchor_start": int(token_position),
                            "anchor_end": None,
                            "payload_start": None,
                            "payload_end": None,
                            "anchor_tokens_used": 0,
                            "payload_tokens_used": 0,
                            "payload_bits_length": int(current_block.payload_bit_length),
                            "completed": False,
                            "generation_error": None,
                            "overshoot_tokens": 0,
                            "spill_tokens": 0,
                            "payload_debug_summary": _new_payload_debug_summary(),
                            "payload_debug_steps": [],
                            "payload_debug_first_steps": [],
                            "payload_debug_tail_steps": [],
                        }
                        block_trace.append(current_trace)
                    target_bucket = int(current_block.anchor_pattern[anchor_step])
                    next_id = self.utils.lm_assisted_bucket_sampling(
                        logits=current_logits,
                        t=int(anchor_step),
                        b_t=int(target_bucket),
                        frame_idx=int(current_block.block_index),
                    )
                    sampled_bucket = self.utils.bucket(
                        token_id=int(next_id),
                        frame_idx=int(current_block.block_index),
                        local_step=int(anchor_step),
                    )
                    if sampled_bucket != target_bucket:
                        raise ACFatalError(
                            "SYNCBLOCK_ANCHOR_BUCKET_MISMATCH",
                            f"block={current_block.block_index} anchor_step={anchor_step} bucket={sampled_bucket} != {target_bucket}",
                        )
                    anchor_step += 1
                    if anchor_step >= int(current_block.anchor_length):
                        anchor_completed_now = True
                elif stage == "payload":
                    counts_before = [int(x) for x in counts]
                    bitpos_before = int(bitpos)
                    probs, entropy_info = self.utils.algorithm3_entropy_controlled_bucket_probs_with_info(
                        counts_prev=counts,
                        t=local_step,
                        progress_bits=bitpos,
                        total_bits=int(current_block.payload_bit_length),
                        ac_core=current_core,
                    )
                    (
                        target_bucket,
                        interval,
                        bitpos,
                        ac_step_info,
                    ) = self.utils.select_bucket_update_interval_and_consume_bits_with_info(
                        interval=interval,
                        probs=probs,
                        bitpos=bitpos,
                        ac_core=current_core,
                    )
                    sampled = self.utils.lm_assisted_bucket_sampling(
                        logits=current_logits,
                        t=local_step,
                        b_t=int(target_bucket),
                        frame_idx=int(current_block.block_index),
                        return_debug=True,
                    )
                    next_id, topk_debug = sampled
                    sampled_bucket = self.utils.bucket(
                        token_id=int(next_id),
                        frame_idx=int(current_block.block_index),
                        local_step=int(local_step),
                    )
                    if sampled_bucket != target_bucket:
                        raise ACFatalError(
                            "SYNCBLOCK_PAYLOAD_BUCKET_MISMATCH",
                            f"block={current_block.block_index} payload_step={local_step} bucket={sampled_bucket} != {target_bucket}",
                        )
                    step_k = int(bitpos) - int(bitpos_before)
                    count_update_applied = bool(step_k > 0)
                    if count_update_applied:
                        _, counts = self.utils.count_update(
                            counts_prev=counts,
                            token_id=int(next_id),
                            frame_idx=int(current_block.block_index),
                            local_step=int(local_step),
                        )
                    if current_trace is not None:
                        target_bucket_prob = (
                            float(probs[int(target_bucket)])
                            if 0 <= int(target_bucket) < len(probs)
                            else 0.0
                        )
                        _record_payload_debug_step(
                            current_trace,
                            {
                                "local_step": int(local_step),
                                "target_bucket": int(target_bucket),
                                "target_bucket_prob": float(target_bucket_prob),
                                "bucket_probs": [float(x) for x in probs],
                                "counts_before": counts_before,
                                "counts_after": [int(x) for x in counts],
                                "remaining_bits_after": int(
                                    max(0, int(current_block.payload_bit_length) - int(bitpos))
                                ),
                                **dict(entropy_info),
                                **dict(ac_step_info),
                                **dict(topk_debug),
                                "bitpos_before": int(bitpos_before),
                                "bitpos_after": int(bitpos),
                                "k": int(step_k),
                                "count_update_applied": bool(count_update_applied),
                            },
                        )
                    local_step += 1
                    if bitpos >= int(current_block.payload_bit_length):
                        block_completed_now = True
                else:
                    next_id = self._sample_plain_token(current_logits, generation_kwargs)
            else:
                _ = finalize_tail_gap(layout_state, current_position=int(token_position))
                next_id = self._sample_plain_token(current_logits, generation_kwargs)

            generated_ids.append(int(next_id))
            post_token_position = int(len(generated_ids))
            if anchor_completed_now and current_trace is not None:
                current_trace["anchor_end"] = int(post_token_position)
                current_trace["anchor_tokens_used"] = int(
                    int(current_trace["anchor_end"]) - int(current_trace["anchor_start"])
                )
                current_trace["payload_start"] = int(post_token_position)
                stage = "payload"
                counts = [0] * cfg.M
                interval = (0, 1 << cfg.precision_B)
                bitpos = 0
                local_step = 0
                current_core = self.utils.make_frame_ac_core(current_block.payload_bits)
            if block_completed_now and current_trace is not None:
                current_trace["payload_end"] = int(post_token_position)
                current_trace["actual_block_end"] = int(post_token_position)
                payload_start = int(current_trace.get("payload_start", post_token_position))
                current_trace["payload_tokens_used"] = int(post_token_position - payload_start)
                current_trace["completed"] = True
                current_trace["generation_error"] = None
                _finalize_payload_debug_summary(current_trace)
                block_index += 1
                current_trace = None
                if block_index < len(block_records):
                    current_block = block_records[block_index]
                    stage = "plan_gap"
                    current_gap_plan = None
                    gap_remaining = 0
                    anchor_step = 0
                    counts = [0] * cfg.M
                    interval = (0, 1 << cfg.precision_B)
                    bitpos = 0
                    local_step = 0
                    current_core = self.utils.make_frame_ac_core(current_block.payload_bits)
                else:
                    watermark_token_count = int(len(generated_ids))

            next_token = torch.tensor([[next_id]], device=device)
            if not is_encoder_decoder:
                input_ids = torch.cat([input_ids, next_token], dim=1)
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=device),
                    ],
                    dim=1,
                )

            with torch.no_grad():
                if is_encoder_decoder:
                    out = model(
                        encoder_outputs=encoder_outputs,
                        attention_mask=attention_mask,
                        decoder_input_ids=next_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                        return_dict=True,
                    )
                else:
                    out = model(
                        input_ids=next_token,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
            current_logits = out.logits[:, -1, :]
            past_key_values = out.past_key_values

            if block_index >= len(block_records) and cfg.generation_tokenizer.eos_token_id is not None:
                if int(next_id) == int(cfg.generation_tokenizer.eos_token_id) and self._can_stop_after_eos(
                    generation_kwargs,
                    prompt_token_count=prompt_token_count,
                    generated_token_count=len(generated_ids),
                    is_encoder_decoder=is_encoder_decoder,
                    decoder_seed_len=decoder_seed_len,
                ):
                    break

        if block_index < len(block_records):
            if current_trace is not None:
                if current_trace.get("anchor_end") is None:
                    current_trace["anchor_end"] = int(len(generated_ids))
                    current_trace["anchor_tokens_used"] = int(
                        int(current_trace["anchor_end"]) - int(current_trace["anchor_start"])
                    )
                if current_trace.get("payload_start") is None:
                    current_trace["payload_start"] = int(current_trace["anchor_end"])
                current_trace["payload_end"] = int(len(generated_ids))
                current_trace["payload_tokens_used"] = int(
                    int(current_trace["payload_end"]) - int(current_trace["payload_start"])
                )
                current_trace["actual_block_end"] = int(len(generated_ids))
                current_trace["completed"] = False
                current_trace["generation_error"] = "generation_stopped_before_all_blocks_complete"
                _finalize_payload_debug_summary(current_trace)
            watermark_token_count = int(len(generated_ids))

        if is_encoder_decoder:
            full_token_ids = self._get_seq2seq_decoder_seed_ids() + generated_ids
            full_text = tok.decode(
                full_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            continuation_ids = generated_ids
        else:
            full_text = tok.decode(
                input_ids[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            continuation_ids = [int(x) for x in input_ids[0][enc["input_ids"].shape[-1] :].tolist()]
        full_text = self._ensure_prompt_prefixed_text(prompt, str(full_text))
        self._last_generated_full_text = str(full_text)
        self._last_generated_prompt = str(prompt)
        self._last_generated_continuation_ids = continuation_ids
        self._last_generated_watermark_budget = int(watermark_token_count)
        self._last_generated_replica_windows = []
        self._last_generated_payload_trace = []
        self._last_generated_block_trace = [dict(item) for item in block_trace]
        self._last_generated_watermark_token_count = int(watermark_token_count)
        return full_text

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        cfg = self.config
        generation_kwargs = dict(cfg.gen_kwargs)
        generation_kwargs.update(kwargs)
        self._ensure_generation_kwargs_min_length(generation_kwargs)
        self._last_generated_block_trace = []
        if self.utils.uses_syncblock_profile:
            return self._generate_watermarked_text_v5(prompt, generation_kwargs)
        tok = cfg.generation_tokenizer
        device = cfg.device
        model = cfg.generation_model
        is_encoder_decoder = self._is_encoder_decoder_model()

        enc = tok(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(device)
        prompt_token_count = int(input_ids.shape[1])

        max_new = int(generation_kwargs.get("max_new_tokens", 200))

        if cfg.embed_full_frame_only and self.utils.frame_count == 0:
            encoded = cfg.generation_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_kwargs,
            )
            return tok.decode(
                encoded[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

        generated_ids: List[int] = []
        decoder_seed_len = 0
        if is_encoder_decoder:
            decoder_seed_ids = torch.tensor(
                [self._get_seq2seq_decoder_seed_ids()],
                device=device,
                dtype=input_ids.dtype,
            )
            decoder_seed_len = int(decoder_seed_ids.shape[1])
            with torch.no_grad():
                encoder_outputs = model.get_encoder()(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
                out = model(
                    encoder_outputs=encoder_outputs,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_seed_ids,
                    use_cache=True,
                    return_dict=True,
                )
            current_logits = out.logits[:, -1, :]
            past_key_values = out.past_key_values
        else:
            # Prime KV cache with the full prompt once.
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            current_logits = out.logits[:, -1, :]
            past_key_values = out.past_key_values

        watermark_active = bool(self.utils.frame_count > 0)
        frame_index = 0
        counts = [0] * cfg.M
        interval = (0, 1 << cfg.precision_B)
        bitpos = 0
        local_step = 0
        watermark_budget = self.utils.compute_watermark_token_budget(max_new) if watermark_active else 0
        replica_windows = self.utils.replica_windows(watermark_budget) if watermark_active else []
        current_window = replica_windows[frame_index] if watermark_active and frame_index < len(replica_windows) else None
        current_frame = self.utils.get_frame_record(frame_index) if watermark_active else None
        current_core = self.utils.make_frame_ac_core(current_frame.frame_bits) if current_frame is not None else None
        watermark_token_count = 0
        payload_trace: List[Dict[str, Any]] = []
        current_payload_trace: Optional[Dict[str, Any]] = None

        for _ in range(max_new):
            just_finished_payload = False
            finished_trace: Optional[Dict[str, Any]] = None
            token_position = len(generated_ids)
            while watermark_active and current_window is not None:
                window_start = int(current_window.get("start", token_position))
                window_end = int(current_window.get("end", token_position))
                window_deadline = int(window_end)
                if token_position < window_start:
                    break
                if token_position < window_deadline:
                    break

                if current_payload_trace is None or int(current_payload_trace.get("unit_index", -1)) != int(frame_index):
                    payload_trace.append(
                        {
                            "unit_index": int(frame_index),
                            "window_start": int(window_start),
                            "window_end": int(window_end),
                            "anchor": int(current_window.get("anchor", window_start)),
                            "actual_start": None,
                            "actual_end": None,
                            "tokens_used": 0,
                            "frame_bits_length": int(len(current_frame.frame_bits)) if current_frame is not None else 0,
                            "bits_consumed": 0,
                            "completed": False,
                            "abandon_reason": "window_missed_before_start",
                            "payload_debug_steps": [],
                        }
                    )
                else:
                    if current_payload_trace.get("actual_end") is None:
                        current_payload_trace["actual_end"] = int(token_position)
                        current_payload_trace["tokens_used"] = int(
                            int(token_position) - int(current_payload_trace.get("actual_start", token_position))
                        )
                    current_payload_trace["bits_consumed"] = int(bitpos)
                    current_payload_trace["completed"] = False
                    current_payload_trace["abandon_reason"] = "segment_token_budget_exhausted"
                current_payload_trace = None
                frame_index += 1
                if frame_index >= self.utils.frame_count:
                    watermark_active = False
                    just_finished_payload = True
                    break
                counts = [0] * cfg.M
                interval = (0, 1 << cfg.precision_B)
                bitpos = 0
                local_step = 0
                current_window = replica_windows[frame_index] if frame_index < len(replica_windows) else None
                current_frame = self.utils.get_frame_record(frame_index)
                current_core = self.utils.make_frame_ac_core(current_frame.frame_bits)

            if watermark_active and current_window is not None and token_position < int(current_window["start"]):
                next_id = self._sample_plain_token(current_logits, generation_kwargs)
            elif watermark_active:
                assert current_frame is not None and current_core is not None
                if current_payload_trace is None or int(current_payload_trace.get("unit_index", -1)) != int(frame_index):
                    current_payload_trace = {
                        "unit_index": int(frame_index),
                        "window_start": int(current_window.get("start", token_position)) if current_window is not None else int(token_position),
                        "window_end": int(current_window.get("end", token_position)) if current_window is not None else int(token_position),
                        "anchor": int(current_window.get("anchor", current_window.get("start", token_position))) if current_window is not None else int(token_position),
                        "actual_start": int(token_position),
                        "actual_end": None,
                        "frame_bits_length": int(len(current_frame.frame_bits)),
                        "bits_consumed": 0,
                        "completed": False,
                        "abandon_reason": None,
                        "block_index": int(frame_index),
                        "payload_bits_length": int(len(current_frame.frame_bits)),
                        "payload_debug_steps": [],
                    }
                    payload_trace.append(current_payload_trace)
                frame_bits_len = len(current_frame.frame_bits)
                counts_before = [int(x) for x in counts]
                bitpos_before = int(bitpos)
                probs, entropy_info = self.utils.algorithm3_entropy_controlled_bucket_probs_with_info(
                    counts_prev=counts,
                    t=local_step,
                    progress_bits=bitpos,
                    total_bits=frame_bits_len,
                    ac_core=current_core,
                )
                b_t, interval, bitpos, ac_step_info = self.utils.select_bucket_update_interval_and_consume_bits_with_info(
                    interval=interval,
                    probs=probs,
                    bitpos=bitpos,
                    ac_core=current_core,
                )

                sampled = self.utils.lm_assisted_bucket_sampling(
                    logits=current_logits,
                    t=local_step,
                    b_t=b_t,
                    frame_idx=frame_index,
                    return_debug=True,
                )
                next_id, topk_debug = sampled
                sampled_bucket = self.utils.bucket(token_id=next_id, frame_idx=frame_index, local_step=local_step)
                if sampled_bucket != b_t:
                    raise ACFatalError(
                        "SAMPLED_BUCKET_MISMATCH",
                        f"frame={frame_index} step={local_step} sampled token bucket={sampled_bucket} != target bucket={b_t}",
                    )

                topk_debug_compact = dict(topk_debug)

                step_k = int(bitpos) - int(bitpos_before)
                count_update_applied = bool(step_k > 0)
                if count_update_applied:
                    _, counts = self.utils.count_update(
                        counts_prev=counts,
                        token_id=next_id,
                        frame_idx=frame_index,
                        local_step=local_step,
                    )
                counts_after = [int(x) for x in counts]
                target_bucket = int(b_t)
                bucket_probs = [float(x) for x in probs]
                target_bucket_prob = (
                    float(bucket_probs[target_bucket])
                    if 0 <= target_bucket < len(bucket_probs)
                    else 0.0
                )
                count_total_before = int(sum(counts_before))
                max_count_share_before = (
                    float(max(counts_before) / float(count_total_before))
                    if count_total_before > 0 and counts_before
                    else 0.0
                )
                if current_payload_trace is not None:
                    step_debug = {
                        "frame_index": int(frame_index),
                        "block_index": int(frame_index),
                        "local_step": int(local_step),
                        "bitpos_before": int(bitpos_before),
                        "bitpos_after": int(bitpos),
                        "k": int(step_k),
                        "count_update_applied": bool(count_update_applied),
                        "target_bucket": int(target_bucket),
                        "target_bucket_prob": float(target_bucket_prob),
                        "bucket_probs": bucket_probs,
                        "max_bucket_prob": float(max(bucket_probs)) if bucket_probs else 0.0,
                        "counts_before": counts_before,
                        "counts_after": counts_after,
                        "target_count_before": (
                            int(counts_before[target_bucket])
                            if 0 <= target_bucket < len(counts_before)
                            else 0
                        ),
                        "target_count_after": (
                            int(counts_after[target_bucket])
                            if 0 <= target_bucket < len(counts_after)
                            else 0
                        ),
                        "max_count_share_before": float(max_count_share_before),
                        **dict(entropy_info),
                        **dict(ac_step_info),
                        **dict(topk_debug_compact),
                    }
                    current_payload_trace.setdefault("payload_debug_steps", []).append(step_debug)
                    should_emit_raw_bits_diagnostics = (
                        str(getattr(cfg, "ac_effective_profile", getattr(cfg, "ac_profile", ""))).strip().lower()
                        == "raw_bits"
                    )
                    if should_emit_raw_bits_diagnostics and (
                        bool(getattr(cfg, "ac_diagnostics_enable", False)) or bool(cfg.print_step_stats)
                    ):
                        eta_actual_pool = [
                            float(x) for x in topk_debug_compact.get("eta_actual_pool", [])
                        ]
                        H_eta_bits = self._diagnostic_entropy_bits(eta_actual_pool)
                        KL_eta_pi_nats, kl_warning_count = self._diagnostic_kl_eta_pi(
                            eta_actual_pool,
                            bucket_probs,
                            log_base="e",
                        )
                        KL_eta_pi_bits, kl_warning_count_bits = self._diagnostic_kl_eta_pi(
                            eta_actual_pool,
                            bucket_probs,
                            log_base="2",
                        )
                    else:
                        eta_actual_pool = []
                        H_eta_bits = 0.0
                        KL_eta_pi_nats = 0.0
                        KL_eta_pi_bits = 0.0
                        kl_warning_count = 0
                        kl_warning_count_bits = 0

                    if should_emit_raw_bits_diagnostics and bool(getattr(cfg, "ac_diagnostics_enable", False)):
                        self._write_ac_diagnostic_step(
                            {
                                "run_id": getattr(cfg, "ac_diagnostics_run_id", None),
                                "dataset": getattr(cfg, "ac_diagnostics_dataset", None),
                                "sample_id": getattr(cfg, "ac_diagnostics_sample_id", None),
                                "payload_len": int(frame_bits_len),
                                "variant": "raw_bits",
                                "frame": int(frame_index),
                                "step": int(local_step),
                                "token_id": int(next_id),
                                "target_bucket": int(target_bucket),
                                "sampled_bucket": int(sampled_bucket),
                                "bitpos_before": int(bitpos_before),
                                "bitpos_after": int(bitpos),
                                "k": int(step_k),
                                "remaining_ratio_before": float(
                                    max(0, int(frame_bits_len) - int(bitpos_before))
                                    / float(max(1, int(frame_bits_len)))
                                ),
                                "counts_before": counts_before,
                                "counts_after": counts_after,
                                "d_base": self._diagnostic_base_distribution(counts_before),
                                "pi_float": bucket_probs,
                                "eta_actual_pool": eta_actual_pool,
                                "H_base_bits": float(entropy_info.get("H_base_bits", 0.0)),
                                "H_pi_bits": float(entropy_info.get("H_after_mix_bits", 0.0)),
                                "H_eta_bits": float(H_eta_bits),
                                "lambda": float(entropy_info.get("lambda", 0.0)),
                                "KL_eta_pi_nats": float(KL_eta_pi_nats),
                                "KL_eta_pi_bits": float(KL_eta_pi_bits),
                                "KL_eta_pi_warning_count": int(max(kl_warning_count, kl_warning_count_bits)),
                                "target_p_float": float(target_bucket_prob),
                                "max_p_float": float(step_debug["max_bucket_prob"]),
                                "sampling_strategy": topk_debug_compact.get("sampling_strategy"),
                                "candidate_pool_size": int(topk_debug_compact.get("candidate_pool_size", 0) or 0),
                                "K_used": int(topk_debug_compact.get("K_used", 0) or 0),
                                "pool_limit": topk_debug_compact.get("pool_limit"),
                                "target_bucket_candidate_count": int(
                                    topk_debug_compact.get("target_bucket_candidate_count", 0) or 0
                                ),
                            },
                            frame_index=int(frame_index),
                        )

                    if (
                        bool(cfg.print_step_stats)
                        and should_emit_raw_bits_diagnostics
                    ):
                        print(
                            "[AC raw_bits entropy] "
                            f"frame={int(frame_index)} step={int(local_step)} "
                            f"token={int(next_id)} "
                            f"bitpos={int(bitpos_before)}->{int(bitpos)} "
                            f"k={int(step_debug['k'])} "
                            f"bucket={int(target_bucket)} sampled_bucket={int(sampled_bucket)} "
                            f"remaining={float(max(0, frame_bits_len - bitpos_before) / float(max(1, frame_bits_len))):.6f} "
                            f"H_base={float(entropy_info.get('H_base_bits', 0.0)):.6f} "
                            f"H_pi={float(entropy_info.get('H_after_mix_bits', 0.0)):.6f} "
                            f"H_eta={float(H_eta_bits):.6f} "
                            f"lambda={float(entropy_info.get('lambda', 0.0)):.6f} "
                            f"KL_eta_pi={float(KL_eta_pi_nats):.6f}nats/{float(KL_eta_pi_bits):.6f}bits "
                            f"target_p={float(target_bucket_prob):.6f} "
                            f"max_p={float(step_debug['max_bucket_prob']):.6f} "
                            f"strategy={topk_debug_compact.get('sampling_strategy')} "
                            f"pool={int(topk_debug_compact.get('candidate_pool_size', 0) or 0)} "
                            f"K={int(topk_debug_compact.get('K_used', 0) or 0)} "
                            f"target_candidates={int(topk_debug_compact.get('target_bucket_candidate_count', 0) or 0)} "
                            f"eta={eta_actual_pool} "
                            f"counts_before={counts_before} "
                            f"counts_after={counts_after}"
                        )
                local_step += 1
                if bitpos >= frame_bits_len:
                    finished_trace = current_payload_trace
                    current_payload_trace = None
                    frame_index += 1
                    if frame_index >= self.utils.frame_count:
                        watermark_active = False
                        just_finished_payload = True
                    else:
                        counts = [0] * cfg.M
                        interval = (0, 1 << cfg.precision_B)
                        bitpos = 0
                        local_step = 0
                        current_window = replica_windows[frame_index] if frame_index < len(replica_windows) else None
                        current_frame = self.utils.get_frame_record(frame_index)
                        current_core = self.utils.make_frame_ac_core(current_frame.frame_bits)
            else:
                next_id = self._sample_plain_token(current_logits, generation_kwargs)

            generated_ids.append(int(next_id))
            if finished_trace is not None:
                finished_trace["actual_end"] = int(len(generated_ids))
                finished_trace["tokens_used"] = int(
                    int(finished_trace["actual_end"]) - int(finished_trace["actual_start"])
                )
                finished_trace["bits_consumed"] = int(finished_trace["frame_bits_length"])
                finished_trace["completed"] = True
                finished_trace["abandon_reason"] = None
            next_token = torch.tensor([[next_id]], device=device)
            if not is_encoder_decoder:
                input_ids = torch.cat([input_ids, next_token], dim=1)
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=device)],
                    dim=1,
                )
            if just_finished_payload:
                watermark_token_count = len(generated_ids)

            # Incremental forward pass: consume only the newly appended token.
            with torch.no_grad():
                if is_encoder_decoder:
                    out = model(
                        encoder_outputs=encoder_outputs,
                        attention_mask=attention_mask,
                        decoder_input_ids=next_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                        return_dict=True,
                    )
                else:
                    out = model(
                        input_ids=next_token,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
            current_logits = out.logits[:, -1, :]
            past_key_values = out.past_key_values

            if (not watermark_active) and cfg.generation_tokenizer.eos_token_id is not None:
                if int(next_id) == int(cfg.generation_tokenizer.eos_token_id) and self._can_stop_after_eos(
                    generation_kwargs,
                    prompt_token_count=prompt_token_count,
                    generated_token_count=len(generated_ids),
                    is_encoder_decoder=is_encoder_decoder,
                    decoder_seed_len=decoder_seed_len,
                ):
                    break

        if current_payload_trace is not None and current_payload_trace.get("actual_end") is None:
            current_payload_trace["actual_end"] = int(len(generated_ids))
            current_payload_trace["tokens_used"] = int(
                int(current_payload_trace["actual_end"]) - int(current_payload_trace.get("actual_start", len(generated_ids)))
            )
            current_payload_trace["bits_consumed"] = int(bitpos)
            current_payload_trace["completed"] = False
            if current_payload_trace.get("abandon_reason") is None:
                current_payload_trace["abandon_reason"] = "generation_stopped_before_segment_complete"

        # AC extraction is token-sequence-sensitive. Keep decode as reversible as
        # possible to reduce text->token round-trip drift.
        if is_encoder_decoder:
            full_token_ids = self._get_seq2seq_decoder_seed_ids() + generated_ids
            full_text = tok.decode(
                full_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            continuation_ids = generated_ids
        else:
            full_text = tok.decode(
                input_ids[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            continuation_ids = [int(x) for x in input_ids[0][enc["input_ids"].shape[-1]:].tolist()]
        full_text = self._ensure_prompt_prefixed_text(prompt, str(full_text))
        self._last_generated_full_text = str(full_text)
        self._last_generated_prompt = str(prompt)
        self._last_generated_continuation_ids = continuation_ids
        self._last_generated_watermark_budget = int(watermark_budget)
        self._last_generated_replica_windows = [dict(window) for window in replica_windows]
        self._last_generated_payload_trace = [dict(item) for item in payload_trace]
        self._last_generated_block_trace = [
            {
                "block_index": int(item.get("block_index", item.get("unit_index", index))),
                "logical_symbol_index": int(item.get("unit_index", index)),
                "replica_index": 0,
                "actual_block_start": item.get("actual_start"),
                "actual_block_end": item.get("actual_end"),
                "payload_start": item.get("actual_start"),
                "payload_end": item.get("actual_end"),
                "payload_tokens_used": int(item.get("tokens_used", 0) or 0),
                "payload_bits_length": int(item.get("payload_bits_length", item.get("frame_bits_length", 0)) or 0),
                "completed": bool(item.get("completed", False)),
                "generation_error": item.get("abandon_reason"),
                "payload_debug_steps": list(item.get("payload_debug_steps", [])),
            }
            for index, item in enumerate(payload_trace)
        ]
        if watermark_budget > 0:
            self._last_generated_watermark_token_count = int(min(len(continuation_ids), watermark_budget))
        elif watermark_token_count > 0:
            self._last_generated_watermark_token_count = int(watermark_token_count)
        else:
            self._last_generated_watermark_token_count = int(len(continuation_ids))
        return full_text

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        del args
        generation_kwargs = dict(self.config.gen_kwargs)
        generation_kwargs.update(kwargs)
        self._ensure_generation_kwargs_min_length(generation_kwargs)
        encoded_prompt = self.config.generation_tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        ).to(self.config.device)
        encoded_unwatermarked_text = self.config.generation_model.generate(
            **encoded_prompt,
            **generation_kwargs,
        )
        unwatermarked_text = self.config.generation_tokenizer.batch_decode(
            encoded_unwatermarked_text,
            skip_special_tokens=True,
        )[0]
        return self._ensure_prompt_prefixed_text(prompt, unwatermarked_text)

    def _expected_payload_bits_from_input(self, expected_payload: Any) -> Optional[str]:
        if expected_payload is None:
            return None

        if isinstance(expected_payload, str):
            s = expected_payload.strip()
            if s.startswith("0b"):
                s = s[2:]
            if s == "":
                return ""
            if any(ch not in "01" for ch in s):
                raise ValueError("expected_payload string must be a bitstring (optionally prefixed by 0b).")
            return s

        if isinstance(expected_payload, int):
            width = len(self.config.secret_bits)
            if width <= 0:
                return format(expected_payload, "b")
            if expected_payload < 0:
                raise ValueError("expected_payload integer must be non-negative.")
            if expected_payload >= (1 << width):
                raise ValueError(
                    f"expected_payload={expected_payload} exceeds configured payload bit width {width}."
                )
            return format(expected_payload, f"0{width}b")

        if isinstance(expected_payload, (list, tuple)):
            bits = []
            for b in expected_payload:
                bi = int(b)
                if bi not in (0, 1):
                    raise ValueError("expected_payload list/tuple must only contain 0/1.")
                bits.append("1" if bi else "0")
            return "".join(bits)

        raise TypeError("expected_payload must be int, bitstring, list/tuple of bits, or None.")

    def _attempt_is_strong_positive(self, attempt: Dict[str, Any]) -> bool:
        detection = attempt.get("detection")
        return bool(getattr(detection, "is_watermarked", False))

    def _attempt_rank(self, attempt: Dict[str, Any]) -> Tuple[int, int, int, float, int]:
        detection: DetectionScore = attempt["detection"]
        assembly: AssemblyResult = attempt["assembly"]
        decoded_payload: DecodedPayloadResult = attempt["decoded_payload"]
        start_token = int(attempt.get("start_token", 0))
        return (
            int(bool(detection.is_watermarked)),
            int(assembly.valid_frame_count),
            int(bool(decoded_payload.ecc_ok)),
            float(detection.score),
            -int(start_token),
        )

    def _frame_attempt_is_exact(self, attempt: Dict[str, Any]) -> bool:
        parsed = attempt.get("parsed_frame")
        return bool(getattr(parsed, "frame_ok", False))

    def _frame_attempt_rank(self, attempt: Dict[str, Any]) -> Tuple[int, float, int]:
        parsed = attempt.get("parsed_frame")
        frame_ok = int(bool(getattr(parsed, "frame_ok", False)))
        quality = float(getattr(parsed, "quality_score", 0.0) if parsed is not None else 0.0)
        return (
            frame_ok,
            quality,
            -int(attempt.get("start_token", 0)),
        )








    def _decode_frame_from_start(self, token_ids: List[int], start_token: int, frame_index: int) -> Dict[str, Any]:
        state = self._decode_single_frame(token_ids, start_cursor=int(start_token), frame_index=int(frame_index))
        parsed = state.parsed_frame
        return {
            "start_token": int(start_token),
            "frame_index": int(frame_index),
            "parsed_frame": parsed,
            "frame_state": state,
            "score": float(getattr(parsed, "quality_score", 0.0) if parsed is not None else 0.0),
        }



    def _decode_single_frame(
        self,
        local_token_ids: List[int],
        start_cursor: int,
        frame_index: int,
    ) -> "Tracer.FrameDecodeState":
        cfg = self.config
        counts = [0] * cfg.M
        interval = (0, 1 << cfg.precision_B)
        extracted_bits: List[str] = []
        extracted_count = 0
        frame_record = self.utils.get_frame_record(frame_index)
        frame_bits_len = len(frame_record.frame_bits)
        cursor = int(start_cursor)
        local_step = 0
        decode_error: Optional[Dict[str, Any]] = None
        ac_core = self.utils.make_frame_ac_core(frame_record.frame_bits)

        while cursor < len(local_token_ids) and extracted_count < frame_bits_len:
            tid = int(local_token_ids[cursor])
            probs = self.utils.algorithm3_entropy_controlled_bucket_probs(
                counts_prev=counts,
                t=local_step,
                progress_bits=extracted_count,
                total_bits=frame_bits_len,
                ac_core=ac_core,
            )
            s_t = self.utils.bucket(token_id=tid, frame_idx=frame_index, local_step=local_step)
            try:
                interval, bits_out = self.utils.decode_step_from_observed_bucket(
                    interval=interval,
                    probs=probs,
                    b_obs=s_t,
                    ac_core=ac_core,
                )
            except Exception as exc:
                decode_error = {
                    "status": "ac_decode_step_failed",
                    "frame_index": int(frame_index),
                    "local_step": int(local_step),
                    "token_id": int(tid),
                    "bucket_obs": int(s_t),
                    "reason": str(exc),
                }
                break
            if bits_out:
                extracted_bits.append(bits_out)
                extracted_count += len(bits_out)
                _, counts = self.utils.count_update(
                    counts_prev=counts,
                    token_id=tid,
                    frame_idx=frame_index,
                    local_step=local_step,
                )
            cursor += 1
            local_step += 1

        raw_bits = "".join(extracted_bits)
        parsed_frame: Optional[ParsedFrame] = None
        if extracted_count >= frame_bits_len:
            parsed_frame = self.utils.parse_fixed_frame_bits(raw_bits[:frame_bits_len])
        elif decode_error is None:
            decode_error = {
                "status": "frame_incomplete",
                "frame_index": int(frame_index),
                "reason": "not_enough_tokens_for_complete_frame",
            }

        return Tracer.FrameDecodeState(
            frame_index=int(frame_index),
            parsed_frame=parsed_frame,
            raw_frame_bits=raw_bits[:frame_bits_len],
            tokens_consumed=int(local_step),
            next_cursor=int(cursor),
            decode_error=decode_error,
        )



    def _decode_from_start_multiframe(self, local_token_ids: List[int], start_token: int) -> Dict[str, Any]:
        frame_states: List[Tracer.FrameDecodeState] = []
        parsed_frames: List[ParsedFrame] = []
        cursor = 0
        failure_reason: Optional[str] = None

        for frame_index in range(self.utils.frame_count):
            state = self._decode_single_frame(local_token_ids, start_cursor=cursor, frame_index=frame_index)
            frame_states.append(state)
            cursor = state.next_cursor
            if state.parsed_frame is not None:
                parsed_frames.append(state.parsed_frame)
            if state.decode_error is not None and state.parsed_frame is None:
                failure_reason = str(state.decode_error.get("reason"))
                break

        assembly = self.utils.assemble_frames(parsed_frames)
        decoded_payload = self.utils.decode_payload_from_chunks(assembly.recovered_chunks)
        detection = self.utils.score_attempt(parsed_frames, assembly, decoded_payload)

        return {
            "start_token": int(start_token),
            "parsed_frames": parsed_frames,
            "frame_states": frame_states,
            "assembly": assembly,
            "decoded_payload": decoded_payload,
            "detection": detection,
            "failure_reason": failure_reason,
            "tokens_consumed": int(cursor),
            "score": float(detection.score),
        }




    def _decode_syncblock_candidate(
        self,
        *,
        token_ids: List[int],
        record: PhysicalBlockRecordV5,
        candidate: AnchorCandidateV5,
    ) -> tuple[BlockDecodeResultV5, dict[str, Any]]:
        cfg = self.config
        state = decode_block_after_anchor(
            token_ids=token_ids,
            start_cursor=int(candidate.end_token),
            block_record=record,
            bucket_count=int(cfg.M),
            ac_core=self.utils.make_frame_ac_core(record.payload_bits),
            key=cfg.key,
            probs_fn=self.utils.algorithm3_entropy_controlled_bucket_probs,
            decode_step_fn=self.utils.decode_step_from_observed_bucket,
            count_update_fn=self.utils.count_update,
            bucket_fn=self.utils.bucket,
            check_type=str(cfg.block_local_check_type),
        )
        return state, {
            "start_token": int(state.start_token),
            "next_cursor": int(state.next_cursor),
            "tokens_consumed": int(state.tokens_consumed),
            "raw_payload_bits": str(state.raw_payload_bits),
            "symbol_bits": str(state.symbol_bits),
            "symbol_value": int(state.symbol_value) if state.symbol_value is not None else None,
            "observed_check_bits": str(state.observed_check_bits),
            "expected_check_bits": str(state.expected_check_bits),
            "local_check_ok": bool(state.local_check_ok),
            "status": str(state.status),
            "decode_error": state.decode_error,
        }





    def _detect_v5_syncblock(
        self,
        *,
        text: str,
        token_ids: List[int],
        prompt_stripped: bool,
        prompt_stripped_length: int,
        expected_payload_bits: Optional[str],
        compare_expected_bits: str,
        detection_mode: str,
        kwargs: Dict[str, Any],
        return_dict: bool,
    ) -> Dict[str, Any] | tuple[bool, float]:
        cfg = self.config

        anchor_scan_results: List[Dict[str, Any]] = []
        candidate_groups: list[list[AnchorCandidateV5]] = []
        nominal_windows = build_nominal_centers(
            total_token_budget=int(len(token_ids)),
            physical_block_count=int(len(self.utils.physical_block_records)),
            estimated_block_tokens=int(cfg.v5_layout_estimated_block_tokens),
            key=cfg.key,
            search_radius=int(cfg.v5_layout_search_radius),
            jitter_tokens=int(cfg.v5_layout_jitter_tokens),
            min_gap_tokens=int(cfg.v5_layout_min_gap_tokens),
        )
        nominal_windows_by_block = {int(item.block_index): item for item in nominal_windows}
        for record in self.utils.physical_block_records:
            nominal_window = nominal_windows_by_block.get(int(record.block_index))
            if nominal_window is None:
                search_window_start = 0
                search_window_end = int(len(token_ids))
                nominal_start = 0
                nominal_center = 0
            else:
                search_window_start = int(nominal_window.search_window_start)
                search_window_end = int(nominal_window.search_window_end)
                nominal_start = int(nominal_window.nominal_start)
                nominal_center = int(nominal_window.nominal_center)
            if str(cfg.ac_robust_ablation) == "no_search":
                candidates = scan_anchor_candidates(
                    token_ids=token_ids,
                    block_index=int(record.block_index),
                    logical_symbol_index=int(record.logical_symbol_index),
                    replica_index=int(record.replica_index),
                    anchor_pattern=list(record.anchor_pattern),
                    bucket_fn=self.utils.bucket,
                    min_match_ratio=float(cfg.anchor_min_match_ratio),
                    candidate_topk=1,
                    search_start=int(nominal_start),
                    search_end=int(nominal_start + int(record.anchor_length)),
                )
                search_window_start = int(nominal_start)
                search_window_end = int(nominal_start + int(record.anchor_length))
            else:
                candidates = scan_anchor_candidates(
                    token_ids=token_ids,
                    block_index=int(record.block_index),
                    logical_symbol_index=int(record.logical_symbol_index),
                    replica_index=int(record.replica_index),
                    anchor_pattern=list(record.anchor_pattern),
                    bucket_fn=self.utils.bucket,
                    min_match_ratio=float(cfg.anchor_min_match_ratio),
                    candidate_topk=int(cfg.anchor_candidate_topk),
                    search_start=int(search_window_start),
                    search_end=int(search_window_end),
                )
            fallback_used = False
            if (
                str(cfg.ac_robust_ablation) != "no_search"
                and
                not any(not bool(candidate.below_threshold) for candidate in candidates)
                and int(cfg.v5_layout_fallback_radius) > int(cfg.v5_layout_search_radius)
            ):
                fallback_start = max(0, int(nominal_center) - int(cfg.v5_layout_fallback_radius))
                fallback_end = min(
                    int(len(token_ids)),
                    int(nominal_center) + int(cfg.v5_layout_fallback_radius) + 1,
                )
                fallback_candidates = scan_anchor_candidates(
                    token_ids=token_ids,
                    block_index=int(record.block_index),
                    logical_symbol_index=int(record.logical_symbol_index),
                    replica_index=int(record.replica_index),
                    anchor_pattern=list(record.anchor_pattern),
                    bucket_fn=self.utils.bucket,
                    min_match_ratio=float(cfg.anchor_min_match_ratio),
                    candidate_topk=int(cfg.anchor_candidate_topk),
                    search_start=int(fallback_start),
                    search_end=int(fallback_end),
                )
                if fallback_candidates:
                    candidates = fallback_candidates
                    search_window_start = int(fallback_start)
                    search_window_end = int(fallback_end)
                    fallback_used = True
            candidate_groups.append(candidates)
            anchor_scan_results.append(
                {
                    "block_index": int(record.block_index),
                    "logical_symbol_index": int(record.logical_symbol_index),
                    "replica_index": int(record.replica_index),
                    "anchor_pattern": [int(bucket) for bucket in record.anchor_pattern],
                    "nominal_start": int(nominal_start),
                    "nominal_center": int(nominal_center),
                    "search_window_start": int(search_window_start),
                    "search_window_end": int(search_window_end),
                    "layout_fallback_used": bool(fallback_used),
                    "candidates": [
                        {
                            "start_token": int(candidate.start_token),
                            "end_token": int(candidate.end_token),
                            "match_count": int(candidate.match_count),
                            "match_ratio": float(candidate.match_ratio),
                            "longest_run": int(candidate.longest_run),
                            "score": float(candidate.score),
                            "below_threshold": bool(candidate.below_threshold),
                        }
                        for candidate in candidates
                    ],
                }
            )

        path = select_anchor_path(candidate_groups)
        selected_anchor_path: list[dict[str, Any] | None] = []
        block_results: list[dict[str, Any]] = []
        block_decode_results: list[dict[str, Any]] = []
        first_anchor_start: Optional[int] = None

        for record, selected_candidate in zip(self.utils.physical_block_records, path.selected_candidates):
            selected_anchor = None
            anchor_score = 0.0
            block_decode: dict[str, Any] | None = None
            local_check_ok = False
            final_status = "erasure"
            recovered_symbol_value: int | None = None

            if selected_candidate is not None:
                scan_meta = anchor_scan_results[int(record.block_index)]
                selected_anchor = {
                    "start_token": int(selected_candidate.start_token),
                    "end_token": int(selected_candidate.end_token),
                    "match_count": int(selected_candidate.match_count),
                    "match_ratio": float(selected_candidate.match_ratio),
                    "longest_run": int(selected_candidate.longest_run),
                    "score": float(selected_candidate.score),
                    "nominal_center": int(scan_meta.get("nominal_center", 0)),
                    "search_window_start": int(scan_meta.get("search_window_start", 0)),
                    "search_window_end": int(scan_meta.get("search_window_end", len(token_ids))),
                    "layout_fallback_used": bool(scan_meta.get("layout_fallback_used", False)),
                }
                anchor_score = float(selected_candidate.score)
                if first_anchor_start is None:
                    first_anchor_start = int(selected_candidate.start_token)

                block_decode_state = decode_block_after_anchor(
                    token_ids=token_ids,
                    start_cursor=int(selected_candidate.end_token),
                    block_record=record,
                    bucket_count=int(cfg.M),
                    ac_core=self.utils.make_frame_ac_core(record.payload_bits),
                    key=cfg.key,
                    probs_fn=self.utils.algorithm3_entropy_controlled_bucket_probs,
                    decode_step_fn=self.utils.decode_step_from_observed_bucket,
                    count_update_fn=self.utils.count_update,
                    bucket_fn=self.utils.bucket,
                    check_type=str(cfg.block_local_check_type),
                )
                block_decode = {
                    "start_token": int(block_decode_state.start_token),
                    "next_cursor": int(block_decode_state.next_cursor),
                    "tokens_consumed": int(block_decode_state.tokens_consumed),
                    "raw_payload_bits": str(block_decode_state.raw_payload_bits),
                    "symbol_bits": str(block_decode_state.symbol_bits),
                    "symbol_value": (
                        int(block_decode_state.symbol_value)
                        if block_decode_state.symbol_value is not None
                        else None
                    ),
                    "observed_check_bits": str(block_decode_state.observed_check_bits),
                    "expected_check_bits": str(block_decode_state.expected_check_bits),
                    "local_check_ok": bool(block_decode_state.local_check_ok),
                    "status": str(block_decode_state.status),
                    "decode_error": block_decode_state.decode_error,
                }
                local_check_ok = bool(block_decode_state.local_check_ok)
                if str(cfg.ac_robust_ablation) == "no_check":
                    completed = bool(len(str(block_decode_state.raw_payload_bits)) >= int(record.payload_bit_length))
                    no_decode_error = block_decode_state.decode_error is None
                    final_status = "exact" if bool(completed and no_decode_error) else "erasure"
                    recovered_symbol_value = (
                        int(str(block_decode_state.symbol_bits), 2)
                        if final_status == "exact"
                        else None
                    )
                else:
                    final_status = "exact" if bool(block_decode_state.exact) else "erasure"
                    recovered_symbol_value = block_decode_state.symbol_value if block_decode_state.exact else None

            detected_block = DetectedBlockResultV5(
                expected_block_index=int(record.block_index),
                logical_symbol_index=int(record.logical_symbol_index),
                replica_index=int(record.replica_index),
                candidate_anchors=list(anchor_scan_results[int(record.block_index)]["candidates"]),
                selected_anchor=selected_anchor,
                anchor_score=float(anchor_score),
                block_decode=block_decode,
                local_check_ok=bool(local_check_ok),
                final_status=str(final_status),
                recovered_symbol_value=recovered_symbol_value,
            )
            block_dict = {
                "expected_block_index": int(detected_block.expected_block_index),
                "logical_symbol_index": int(detected_block.logical_symbol_index),
                "replica_index": int(detected_block.replica_index),
                "candidate_anchors": list(detected_block.candidate_anchors),
                "nominal_center": int(anchor_scan_results[int(record.block_index)].get("nominal_center", 0)),
                "search_window_start": int(anchor_scan_results[int(record.block_index)].get("search_window_start", 0)),
                "search_window_end": int(anchor_scan_results[int(record.block_index)].get("search_window_end", len(token_ids))),
                "selected_anchor": detected_block.selected_anchor,
                "anchor_score": float(detected_block.anchor_score),
                "block_decode": detected_block.block_decode,
                "local_check_ok": bool(detected_block.local_check_ok),
                "final_status": str(detected_block.final_status),
                "recovered_symbol_value": (
                    int(detected_block.recovered_symbol_value)
                    if detected_block.recovered_symbol_value is not None
                    else None
                ),
            }
            block_results.append(block_dict)
            block_decode_results.append(block_dict)
            selected_anchor_path.append(selected_anchor)

        decoded_payload = self.utils.decode_v5_from_blocks(block_results)
        detection = self._score_v5_detection(decoded_payload, compare_expected_bits)
        recovered_bits = str(decoded_payload.recovered_net_bits or "")
        payload_exact_match = bool(decoded_payload.outer_decode_success and recovered_bits == str(compare_expected_bits))
        blind_payload_detected = bool(decoded_payload.outer_decode_success and recovered_bits != "")
        final_is_watermarked = (
            bool(blind_payload_detected)
            if detection_mode == "blind"
            else bool(payload_exact_match)
        )
        public_payload_match = payload_exact_match if recovered_bits else False
        public_bit_acc = float(self._bit_match_rate(compare_expected_bits, recovered_bits)) if recovered_bits else 0.0

        if payload_exact_match:
            extract_status = "ok"
            failure_reason = None
        elif bool(decoded_payload.outer_decode_success):
            extract_status = "decoded_only"
            failure_reason = "payload_mismatch"
        elif int(decoded_payload.exact_block_count) > 0:
            extract_status = "structure_only"
            failure_reason = str(decoded_payload.ecc_status)
        else:
            extract_status = "no_watermark_evidence"
            failure_reason = "no_exact_blocks"

        assembly = AssemblyResult(
            ordered_frames=[],
            recovered_chunks=[str(item.get("recovered_symbol_value", "")) for item in block_results],
            valid_frame_count=int(decoded_payload.exact_block_count),
            duplicate_count=int(decoded_payload.symbol_conflict_count),
            missing_count=max(0, int(self.utils.payload_plan.block_count - decoded_payload.exact_block_count)),
            chain_ok=bool(decoded_payload.outer_decode_success),
        )

        clean_or_attacked_mode = (
            "clean"
            if self._last_generated_full_text is not None and str(text) == str(self._last_generated_full_text)
            else "attacked_or_external"
        )
        generation_block_trace = [dict(item) for item in self._last_generated_block_trace]
        debug_summary = {
            "extract_status": extract_status,
            "failure_reason": failure_reason,
            "exact_block_count": int(decoded_payload.exact_block_count),
            "erasure_block_count": int(decoded_payload.erasure_block_count),
            "exact_symbol_count": int(decoded_payload.exact_symbol_count),
            "erasure_symbol_count": int(decoded_payload.erasure_symbol_count),
            "outer_decode_success": bool(decoded_payload.outer_decode_success),
            "path_score": float(path.path_score),
            "payload_exact_match": bool(payload_exact_match),
            "robust_ablation": str(cfg.ac_robust_ablation),
            "layout_mode": str(cfg.v5_layout_mode),
            "layout_search_radius": int(cfg.v5_layout_search_radius),
            "layout_fallback_radius": int(cfg.v5_layout_fallback_radius),
        }

        result = {
            "is_watermarked": bool(final_is_watermarked),
            "score": float(detection.score),
            "threshold": float(detection.threshold),
            "detection_mode": str(detection_mode),
            "blind_is_watermarked": bool(blind_payload_detected),
            "verification_is_watermarked": bool(payload_exact_match),
            "extracted_bits": recovered_bits,
            "verified_extracted_bits": recovered_bits if bool(decoded_payload.outer_decode_success) else "",
            "decoded_payload_bits": recovered_bits,
            "recovered_payload_bits": recovered_bits,
            "attempted_bits": recovered_bits,
            "payload_match": bool(public_payload_match),
            "bit_acc": float(public_bit_acc),
            "extract_status": extract_status,
            "failure_reason": failure_reason,
            "sync_start_token": int(first_anchor_start or 0),
            "sync_reason": "syncblock_anchor_path",
            "frame_valid_count": int(decoded_payload.exact_block_count),
            "frame_missing_count": int(decoded_payload.erasure_block_count),
            "frame_duplicate_count": int(decoded_payload.symbol_conflict_count),
            "frame_count": int(self.utils.payload_plan.block_count),
            "replica_count": int(self.utils.payload_plan.block_replicas),
            "ecc_ok": bool(decoded_payload.outer_decode_success),
            "ecc_status": str(decoded_payload.ecc_status),
            "ecc_residual": float(decoded_payload.ecc_residual),
            "frame_score": float(detection.frame_score),
            "chain_score": float(detection.chain_score),
            "ecc_score": float(detection.ecc_score),
            "valid_frame_ratio": float(detection.valid_frame_ratio),
            "exact_block_count": int(decoded_payload.exact_block_count),
            "erasure_block_count": int(decoded_payload.erasure_block_count),
            "exact_symbol_count": int(decoded_payload.exact_symbol_count),
            "erasure_symbol_count": int(decoded_payload.erasure_symbol_count),
            "outer_decode_success": bool(decoded_payload.outer_decode_success),
            "payload_exact_match": bool(payload_exact_match),
            "clean_or_attacked_mode": str(clean_or_attacked_mode),
            "prompt_stripped": bool(prompt_stripped),
            "prompt_stripped_length": int(prompt_stripped_length),
            "final_decision": bool(final_is_watermarked),
            "path_score": float(path.path_score),
            "layout_mode": str(cfg.v5_layout_mode),
            "anchor_scan_results": anchor_scan_results,
            "selected_anchor_path": selected_anchor_path,
            "block_decode_results": block_decode_results,
            "symbol_aggregation": list(decoded_payload.symbol_aggregation or []),
            "outer_code_decode": dict(decoded_payload.outer_code_decode or {}),
            "debug_summary": debug_summary,
        }
        if generation_block_trace:
            result["generation_block_trace"] = generation_block_trace

        verbose = bool(kwargs.get("verbose", False))
        if verbose:
            result.update(
                {
                    "presence": {
                        "is_watermarked": bool(final_is_watermarked),
                        "score": float(detection.score),
                        "threshold": float(detection.threshold),
                        "sync_start_token": int(first_anchor_start or 0),
                    },
                    "payload": {
                        "bits": recovered_bits if bool(decoded_payload.outer_decode_success) else "",
                        "decoded_payload_bits": recovered_bits,
                        "attempted_bits": recovered_bits,
                        "match_expected": bool(public_payload_match),
                        "bit_match_rate": float(public_bit_acc),
                        "ecc_ok": bool(decoded_payload.outer_decode_success),
                        "ecc_status": str(decoded_payload.ecc_status),
                        "ecc_residual": float(decoded_payload.ecc_residual),
                        "recovered_coded_bits": str(decoded_payload.recovered_coded_bits),
                        "recovered_interleaved_bits": str(decoded_payload.recovered_interleaved_bits),
                    },
                    "diagnostics": {
                        "extract_status": extract_status,
                        "failure_reason": failure_reason,
                        "prompt_stripped": bool(prompt_stripped),
                        "prompt_stripped_length": int(prompt_stripped_length),
                        "clean_or_attacked_mode": str(clean_or_attacked_mode),
                    },
                    "expected_payload_bits": str(compare_expected_bits),
                    "provided_expected_payload_bits": expected_payload_bits,
                    "payload_bit_accuracy": float(public_bit_acc),
                    "decoded_payload_result": {
                        "exact_block_count": int(decoded_payload.exact_block_count),
                        "erasure_block_count": int(decoded_payload.erasure_block_count),
                        "exact_symbol_count": int(decoded_payload.exact_symbol_count),
                        "erasure_symbol_count": int(decoded_payload.erasure_symbol_count),
                        "outer_decode_success": bool(decoded_payload.outer_decode_success),
                        "outer_code_decode": dict(decoded_payload.outer_code_decode or {}),
                    },
                    "assembly": {
                        "valid_frame_count": int(assembly.valid_frame_count),
                        "missing_count": int(assembly.missing_count),
                        "duplicate_count": int(assembly.duplicate_count),
                    },
                }
            )

        if return_dict:
            return result
        return (bool(result["is_watermarked"]), float(result["score"]))

    def detect_watermark(
        self,
        text: str,
        return_dict: bool = True,
        expected_payload: Any = None,
        *args,
        **kwargs,
    ) -> Dict[str, Any] | tuple[bool, float]:
        cfg = self.config
        tok = cfg.generation_tokenizer

        effective_profile = str(getattr(cfg, "ac_effective_profile", getattr(cfg, "ac_profile", "")))
        use_syncblock_v5 = effective_profile == "short16_v5_syncblock"
        default_use_cached_ids = bool(False if use_syncblock_v5 else True)
        if use_syncblock_v5:
            default_use_cached_ids = bool(cfg.use_cached_ids_for_clean_detect)
        use_cached_ids = bool(kwargs.get("use_cached_ids", default_use_cached_ids))
        token_ids: List[int] = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
        prompt_stripped = False
        prompt_stripped_length = 0

        if (
            use_cached_ids
            and self._last_generated_full_text is not None
            and str(text) == self._last_generated_full_text
            and len(self._last_generated_continuation_ids) > 0
        ):
            token_ids = list(self._last_generated_continuation_ids)
            prompt_stripped = True

        prompt_text = kwargs.get("prompt", None)
        if use_syncblock_v5 and (not isinstance(prompt_text, str) or len(prompt_text) == 0):
            prompt_text = self._last_generated_prompt
        if not prompt_stripped:
            if (
                isinstance(prompt_text, str)
                and len(prompt_text) > 0
                and str(text).startswith(prompt_text)
            ):
                # Match ANS semantics: split the exact source string first,
                # then tokenize only the generated continuation. Tokenizing
                # prompt and full text separately can disagree at their
                # boundary, especially for prompted CNN/DailyMail inputs.
                continuation_text = str(text)[len(prompt_text) :]
                token_ids = tok(
                    continuation_text,
                    return_tensors="pt",
                    add_special_tokens=False,
                )["input_ids"][0].tolist()
                prompt_ids = tok(
                    prompt_text,
                    return_tensors="pt",
                    add_special_tokens=False,
                )["input_ids"][0].tolist()
                prompt_stripped = True
                prompt_stripped_length = int(len(prompt_ids))
            else:
                token_ids, prompt_stripped, prompt_stripped_length = self._strip_prompt_tokens(
                    token_ids,
                    prompt_text if isinstance(prompt_text, str) else None,
                )

        if cfg.max_detect_tokens and len(token_ids) > cfg.max_detect_tokens:
            token_ids = token_ids[: cfg.max_detect_tokens]

        expected_payload_bits = self._expected_payload_bits_from_input(expected_payload)
        default_expected_payload = self.utils.bits_to_bitstring(cfg.secret_bits)
        compare_expected_bits = expected_payload_bits if expected_payload_bits is not None else default_expected_payload
        detection_mode = str(kwargs.pop("detection_mode", "verification")).strip().lower()
        if detection_mode not in {"verification", "blind"}:
            raise ValueError("Tracer detection_mode must be either 'verification' or 'blind'.")

        if detection_mode == "blind" and not use_syncblock_v5:
            raise NotImplementedError(
                "Tracer blind detection is currently implemented for the "
                "short16_v5_syncblock profile only."
            )
        if use_syncblock_v5:
            return self._detect_v5_syncblock(
                text=str(text),
                token_ids=token_ids,
                prompt_stripped=bool(prompt_stripped),
                prompt_stripped_length=int(prompt_stripped_length),
                expected_payload_bits=expected_payload_bits,
                compare_expected_bits=str(compare_expected_bits),
                detection_mode=detection_mode,
                kwargs=dict(kwargs),
                return_dict=bool(return_dict),
            )

        watermark_budget = 0
        start_zero_attempt = self._decode_from_start_multiframe(token_ids, 0)
        selected_attempt = start_zero_attempt
        selected_start = 0
        selected_reason = "start_zero_default"
        sync_attempts = [start_zero_attempt]

        if cfg.extract_sync_enable and str(cfg.extract_select_mode).strip().lower() != "start0_only":
            if not self._attempt_is_strong_positive(start_zero_attempt):
                sync = search_best_multiframe_start(
                    token_ids=token_ids,
                    decode_from_start=self._decode_from_start_multiframe,
                    max_start_tokens=cfg.extract_sync_max_start_tokens,
                    stride=cfg.extract_sync_stride,
                    prefer_start_zero=True,
                    start_from=max(1, int(cfg.extract_sync_stride)),
                    accept_attempt=self._attempt_is_strong_positive if cfg.extract_sync_stop_on_first_valid else None,
                    rank_attempt=self._attempt_rank,
                )
                sync_attempts = [start_zero_attempt] + list(sync["attempts"])
                fallback_attempt = sync["selected_attempt"]
                mode = str(cfg.extract_select_mode).strip().lower()
                if mode == "best_score":
                    if self._attempt_rank(fallback_attempt) > self._attempt_rank(start_zero_attempt):
                        selected_attempt = fallback_attempt
                        selected_start = int(sync["selected_start"])
                        selected_reason = str(sync["selected_reason"])
                else:
                    if self._attempt_is_strong_positive(fallback_attempt):
                        selected_attempt = fallback_attempt
                        selected_start = int(sync["selected_start"])
                        selected_reason = "fallback_strong_positive"
            else:
                selected_reason = "start_zero_strong_positive"
        elif not cfg.extract_sync_enable:
            selected_reason = "sync_disabled"

        detection: DetectionScore = selected_attempt["detection"]
        assembly: AssemblyResult = selected_attempt["assembly"]
        decoded_payload: DecodedPayloadResult = selected_attempt["decoded_payload"]
        parsed_frames: List[ParsedFrame] = selected_attempt["parsed_frames"]
        frame_states: List[Tracer.FrameDecodeState] = selected_attempt["frame_states"]
        failure_reason = selected_attempt.get("failure_reason")
        attempted_bits = decoded_payload.recovered_net_bits or ""
        payload_match_rate = self._bit_match_rate(default_expected_payload, attempted_bits)

        payload_match_expected = None
        payload_match_expected_rate = None
        if expected_payload_bits is not None:
            payload_match_expected = bool(attempted_bits == expected_payload_bits)
            payload_match_expected_rate = self._bit_match_rate(expected_payload_bits, attempted_bits)

        verified_bits = attempted_bits if detection.is_watermarked else ""
        public_payload_match = None
        public_bit_acc = None
        if attempted_bits != "":
            public_payload_match = bool(attempted_bits == compare_expected_bits)
            public_bit_acc = float(self._bit_match_rate(compare_expected_bits, attempted_bits))

        if detection.is_watermarked and attempted_bits != "":
            extract_status = "ok"
        elif detection.is_watermarked:
            extract_status = "presence_only"
        elif attempted_bits != "":
            extract_status = "attempted_only"
        elif assembly.valid_frame_count > 0:
            extract_status = "frame_only"
        else:
            extract_status = "no_watermark_evidence"
        if failure_reason is None and decoded_payload.recovered_net_bits is None:
            failure_reason = decoded_payload.ecc_status

        presence = {
            "is_watermarked": bool(detection.is_watermarked),
            "score": float(detection.score),
            "threshold": float(detection.threshold),
            "frame_score": float(detection.frame_score),
            "chain_score": float(detection.chain_score),
            "valid_frame_ratio": float(detection.valid_frame_ratio),
            "frame_valid_count": int(assembly.valid_frame_count),
            "frame_missing_count": int(assembly.missing_count),
            "frame_duplicate_count": int(assembly.duplicate_count),
            "frame_count": int(self.utils.frame_count),
            "replica_count": int(self.utils.replica_count),
            "sync_start_token": int(selected_start),
            "sync_reason": selected_reason,
        }
        payload = {
            "bits": verified_bits,
            "decoded_payload_bits": attempted_bits,
            "attempted_bits": attempted_bits,
            "n_bits": int(len(attempted_bits)),
            "match_expected": public_payload_match,
            "bit_match_rate": public_bit_acc,
            "ecc_ok": bool(decoded_payload.ecc_ok),
            "ecc_status": decoded_payload.ecc_status,
            "ecc_residual": float(decoded_payload.ecc_residual),
            "recovered_coded_bits": decoded_payload.recovered_coded_bits,
            "recovered_interleaved_bits": decoded_payload.recovered_interleaved_bits,
            "frame_data_coverage": float(decoded_payload.frame_data_coverage),
            "selected_replica_index": decoded_payload.selected_replica_index,
            "replica_results": decoded_payload.replica_results,
        }
        diagnostics = {
            "extract_status": extract_status,
            "failure_reason": failure_reason,
            "frame_status": "ok" if assembly.valid_frame_count > 0 else "no_valid_frame",
            "prompt_stripped": bool(prompt_stripped),
            "tokens_consumed": int(selected_attempt["tokens_consumed"]),
            "message_length_bits": int(len(attempted_bits)),
            "watermark_token_budget": int(watermark_budget),
        }

        result = {
            "is_watermarked": bool(detection.is_watermarked),
            "score": float(detection.score),
            "extracted_bits": attempted_bits,
            "verified_extracted_bits": verified_bits,
            "payload_match": public_payload_match,
            "bit_acc": public_bit_acc,
        }

        verbose = bool(kwargs.get("verbose", False))
        if verbose:
            result.update({
                "presence": presence,
                "payload": payload,
                "diagnostics": diagnostics,
                "extract_status": extract_status,
                "failure_reason": failure_reason,
                "sync_start_token": int(selected_start),
                "sync_reason": selected_reason,
                "frame_status": diagnostics["frame_status"],
                "message_length_bits": int(len(attempted_bits)),
                "payload_bits": verified_bits,
                "decoded_payload_bits": attempted_bits,
                "expected_payload_bits": default_expected_payload,
                "payload_match_provided_expected": public_payload_match,
                "bit_match_rate": public_bit_acc,
                "payload_bit_accuracy": public_bit_acc,
                "n_extracted_bits": len(attempted_bits),
                "prefix_bits": self.utils.get_frame_record(0).sync_bits if self.utils.frame_count > 0 else "",
                "T": int(selected_attempt["tokens_consumed"]),
                "prompt_stripped": bool(prompt_stripped),
                "frame_valid_count": int(assembly.valid_frame_count),
                "frame_missing_count": int(assembly.missing_count),
                "frame_duplicate_count": int(assembly.duplicate_count),
                "frame_count": int(self.utils.frame_count),
                "replica_count": int(self.utils.replica_count),
                "frame_total_bits": int(self.utils.frame_total_bits),
                "ecc_ok": bool(decoded_payload.ecc_ok),
                "ecc_residual": float(decoded_payload.ecc_residual),
                "ecc_status": decoded_payload.ecc_status,
                "frame_score": float(detection.frame_score),
                "chain_score": float(detection.chain_score),
                "ecc_score": float(detection.ecc_score),
                "valid_frame_ratio": float(detection.valid_frame_ratio),
                "ac_variant": getattr(cfg, "ac_effective_variant", getattr(cfg, "ac_variant", None)),
                "ac_profile": getattr(cfg, "ac_effective_profile", getattr(cfg, "ac_profile", None)),
                "decoded_payload_result": {
                    "recovered_coded_bits": decoded_payload.recovered_coded_bits,
                    "recovered_interleaved_bits": decoded_payload.recovered_interleaved_bits,
                    "ecc_status": decoded_payload.ecc_status,
                    "ecc_residual": decoded_payload.ecc_residual,
                    "frame_data_coverage": decoded_payload.frame_data_coverage,
                    "attempted_bits": attempted_bits,
                    "selected_replica_index": decoded_payload.selected_replica_index,
                    "replica_results": decoded_payload.replica_results,
                },
                "frame_found": assembly.valid_frame_count > 0,
                "parsed_frames": [
                    {
                        "frame_index": frame.frame_index,
                        "sync_ok": frame.sync_ok,
                        "idx_ok": frame.idx_ok,
                        "tag_ok": frame.tag_ok,
                        "frame_ok": frame.frame_ok,
                        "sync_match_rate": frame.sync_match_rate,
                        "tag_match_rate": frame.tag_match_rate,
                        "quality_score": frame.quality_score,
                    }
                    for frame in parsed_frames
                ],
                "frame_states": [
                    {
                        "frame_index": state.frame_index,
                        "raw_frame_bits": state.raw_frame_bits,
                        "tokens_consumed": state.tokens_consumed,
                        "next_cursor": state.next_cursor,
                        "decode_error": state.decode_error,
                    }
                    for state in frame_states
                ],
                "payload_match_rate": payload_match_rate,
                "expected_frame_bits": [record.frame_bits for record in self.utils.frame_records],
                "expected_payload_length_bits": len(cfg.secret_bits),
                "provided_expected_payload_bits": expected_payload_bits,
                "payload_match_provided_expected_rate": payload_match_expected_rate,
                "sync_attempts": sync_attempts,
                "window_results": selected_attempt.get("window_results"),
                "watermark_token_budget": int(watermark_budget),
            })

        if return_dict:
            return result
        return (bool(result["is_watermarked"]), float(result["score"]))
