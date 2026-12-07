import math
import io
import contextlib
from collections import OrderedDict
from math import sqrt
from functools import partial
from typing import List, Optional, Union, Dict, Any
import time

import numpy as np
import torch
from scipy import special
from transformers import LogitsProcessor, LogitsProcessorList

from ..base import BaseWatermark, BaseConfig
from utils.net_secret import (
    get_net_secret_bit_length,
    resolve_net_secret_bits,
)
from utils.transformers_config import TransformersConfig
from generalizedReedSolomon.generalizedreedsolo import Generalized_Reed_Solomon


def _profile_add_time(profile: Optional[dict[str, Any]], key: str, delta_sec: float) -> None:
    """Accumulate profiling time when decode profiling is enabled."""
    if profile is None:
        return
    profile[key] = float(profile.get(key, 0.0) + float(delta_sec))


def _profile_increment(profile: Optional[dict[str, Any]], key: str, amount: int = 1) -> None:
    """Accumulate profiling counters when decode profiling is enabled."""
    if profile is None:
        return
    profile[key] = int(profile.get(key, 0) + int(amount))


class SegmentWMConfig(BaseConfig):
    """Config for Segment Watermark (RS / RSBH) integrated into MarkLLM."""

    @staticmethod
    def _validate_rs_params(
        segment_bit: int,
        segments_num: int,
        gf_segments_num: int,
        vocab_size: int,
    ) -> None:
        if int(segment_bit) <= 0:
            raise ValueError("segment_bit must be positive.")
        if int(segments_num) <= 0:
            raise ValueError("segments_num must be positive.")
        if int(gf_segments_num) < int(segments_num):
            raise ValueError("gf_segments_num must be >= segments_num.")

        field_max_n = (2 ** int(segment_bit)) - 1
        if int(segments_num) > field_max_n:
            raise ValueError(
                f"Invalid RS params: segments_num={segments_num} exceeds 2^segment_bit-1={field_max_n}."
            )
        if int(gf_segments_num) > field_max_n:
            raise ValueError(
                f"Invalid RS params: gf_segments_num={gf_segments_num} exceeds 2^segment_bit-1={field_max_n}."
            )
        if (2 ** int(segment_bit)) > int(vocab_size):
            raise ValueError(
                f"segment_bit={segment_bit} requires at least {2 ** int(segment_bit)} symbols, "
                f"but vocab_size={vocab_size}."
            )

    @staticmethod
    def _choose_symbol_params_for_net_length(
        net_secret_bit_length: int,
        preferred_symbol_bits: int,
        max_symbol_bits: int,
        rs_ratio: float,
        min_parity_symbols: int,
    ) -> tuple[int, int, int]:
        if net_secret_bit_length <= 0:
            raise ValueError("net_secret_bit_length must be positive.")
        if max_symbol_bits <= 0:
            raise ValueError("max_symbol_bits must be positive.")
        if rs_ratio < 1.0:
            raise ValueError("rs_ratio must be >= 1.0.")
        if min_parity_symbols < 0:
            raise ValueError("min_parity_symbols must be >= 0.")

        candidates: list[tuple[int, int, int, int, int, int]] = []
        preferred_symbol_bits = max(1, min(int(preferred_symbol_bits), int(max_symbol_bits)))

        for symbol_bits in range(1, int(max_symbol_bits) + 1):
            segments_num = int(math.ceil(int(net_secret_bit_length) / float(symbol_bits)))
            payload_bitwidth = int(segments_num * symbol_bits)
            pad_bits = int(payload_bitwidth - int(net_secret_bit_length))
            gf_segments_num = max(
                int(segments_num) + int(min_parity_symbols),
                int(math.ceil(float(segments_num) * float(rs_ratio))),
            )
            field_max_n = (2 ** int(symbol_bits)) - 1
            if int(gf_segments_num) > int(field_max_n):
                continue

            # Prefer: exact / lower-padding packings, smaller total coded bits,
            # smaller symbol alphabets, then closer-to-default symbol widths.
            candidates.append(
                (
                    int(pad_bits),
                    int(gf_segments_num * symbol_bits),
                    int(symbol_bits),
                    abs(int(symbol_bits) - int(preferred_symbol_bits)),
                    int(segments_num),
                    int(gf_segments_num),
                )
            )

        if not candidates:
            raise ValueError(
                "Cannot map requested net_secret_bit_length to valid SegmentWM RS parameters "
                "under current vocabulary / RS constraints."
            )

        candidates.sort()
        _, _, symbol_bits, _, segments_num, gf_segments_num = candidates[0]
        return int(symbol_bits), int(segments_num), int(gf_segments_num)

    @staticmethod
    def _choose_paper_symbol_params_for_net_length(
        net_secret_bit_length: int,
        max_symbol_bits: int,
        min_code_rate: float,
        min_recovery_rate: float,
    ) -> tuple[int, int, int]:
        """Minimize encoded segment count under the paper's RS search rules.

        The authors' released search covers 12--32 bits. Applying the same
        constraints to longer messages is a rule-based extrapolation.
        """
        if net_secret_bit_length <= 0:
            raise ValueError("net_secret_bit_length must be positive.")
        if max_symbol_bits < 2:
            raise ValueError("Paper RS selection requires at least two symbol bits.")
        if not math.isfinite(min_code_rate) or not 0.0 <= min_code_rate <= 1.0:
            raise ValueError("rs_min_code_rate must be finite and between 0 and 1.")
        if not math.isfinite(min_recovery_rate) or not 0.0 <= min_recovery_rate < 0.5:
            raise ValueError("rs_min_recovery_rate must be finite and in [0, 0.5).")

        chosen: Optional[tuple[int, int, int]] = None
        for symbol_bits in range(2, min(8, int(max_symbol_bits)) + 1):
            if int(net_secret_bit_length) % symbol_bits:
                continue
            segments_num = int(net_secret_bit_length) // symbol_bits
            # Respect the finite-field limit enforced by _validate_rs_params.
            field_max_n = (2 ** symbol_bits) - 1
            for gf_segments_num in range(segments_num + 2, field_max_n + 1, 2):
                if segments_num / gf_segments_num < min_code_rate:
                    continue
                recovery_rate = (gf_segments_num - segments_num) / (2 * gf_segments_num)
                if recovery_rate < min_recovery_rate:
                    continue
                if chosen is None or gf_segments_num < chosen[2]:
                    chosen = (symbol_bits, segments_num, gf_segments_num)
                # Larger n cannot improve this symbol width's objective.
                break

        if chosen is None:
            raise ValueError(
                "Cannot map requested net_secret_bit_length to valid paper-policy "
                "SegmentWM RS parameters under the configured rate and field constraints."
            )
        return chosen

    def initialize_parameters(self) -> None:
        model_cfg = getattr(self.generation_model, "config", None)
        self.watermark_vocab_size = int(getattr(model_cfg, "vocab_size", self.vocab_size))
        self.rs_parameter_policy = str(self.config_dict.get("rs_parameter_policy", "legacy")).strip().lower()
        if self.rs_parameter_policy not in {"legacy", "paper"}:
            raise ValueError("rs_parameter_policy must be either 'legacy' or 'paper'.")
        self.config_dict["rs_parameter_policy"] = self.rs_parameter_policy
        if self.rs_parameter_policy == "paper":
            self.rs_min_code_rate = float(self.config_dict.get("rs_min_code_rate", 0.6))
            self.rs_min_recovery_rate = float(self.config_dict.get("rs_min_recovery_rate", 0.15))
            vocab_symbol_bits = int(math.floor(math.log2(max(2, self.watermark_vocab_size))))
            self.rs_max_symbol_bits = min(
                8, vocab_symbol_bits, int(self.config_dict.get("rs_max_symbol_bits", 8)),
            )
            self.config_dict.update(
                rs_min_code_rate=self.rs_min_code_rate,
                rs_min_recovery_rate=self.rs_min_recovery_rate,
                rs_max_symbol_bits=self.rs_max_symbol_bits,
            )
        net_secret_bit_length = get_net_secret_bit_length(self.config_dict)
        if net_secret_bit_length is not None:
            # Net-secret remapping is currently defined for the RS path only.
            self.config_dict["mode"] = "rs"

            if self.rs_parameter_policy == "paper":
                symbol_bits, segments_num, gf_segments_num = self._choose_paper_symbol_params_for_net_length(
                    net_secret_bit_length=int(net_secret_bit_length),
                    max_symbol_bits=self.rs_max_symbol_bits,
                    min_code_rate=self.rs_min_code_rate,
                    min_recovery_rate=self.rs_min_recovery_rate,
                )
            else:
                # Preserve the historical net-secret adapter and its defaults.
                rs_ratio = float(self.config_dict.get("rs_redundancy_ratio", 1.5))
                preferred_symbol_bits = int(self.config_dict.get("segment_bit", 8))
                vocab_symbol_bits = max(
                    1,
                    int(math.floor(math.log2(max(2, int(self.watermark_vocab_size))))),
                )
                max_symbol_bits = min(int(preferred_symbol_bits), int(vocab_symbol_bits))
                min_parity_symbols = int(self.config_dict.get("min_rs_parity_symbols", 2))
                symbol_bits, segments_num, gf_segments_num = self._choose_symbol_params_for_net_length(
                    net_secret_bit_length=int(net_secret_bit_length),
                    preferred_symbol_bits=int(preferred_symbol_bits),
                    max_symbol_bits=int(max_symbol_bits),
                    rs_ratio=float(rs_ratio),
                    min_parity_symbols=int(min_parity_symbols),
                )

            self._validate_rs_params(
                segment_bit=symbol_bits,
                segments_num=segments_num,
                gf_segments_num=gf_segments_num,
                vocab_size=int(self.watermark_vocab_size),
            )

            net_bits = resolve_net_secret_bits(
                self.config_dict,
                bit_length=int(net_secret_bit_length),
            )

            payload_bitwidth = int(segments_num * symbol_bits)
            net_secret_padding_bits = int(payload_bitwidth - int(net_secret_bit_length))
            payload_bits = str(net_bits).zfill(payload_bitwidth)

            self.config_dict["segment_bit"] = int(symbol_bits)
            self.config_dict["segments_num"] = int(segments_num)
            self.config_dict["gf_segments_num"] = int(gf_segments_num)
            self.config_dict["payload_bits"] = payload_bits
            self.config_dict["net_secret_bit_length"] = int(net_secret_bit_length)
            self.config_dict["net_secret_padding_bits"] = int(net_secret_padding_bits)
            self.config_dict["net_secret_bits"] = str(net_bits)
            self.config_dict["secret_bits"] = str(net_bits)

        self.gamma = self.config_dict["gamma"]
        self.delta = self.config_dict["delta"]
        # Official SegmentWM uses `seed`, `salt_key`, and `ngram`; keep
        # backward compatibility with existing MarkLLM configs as aliases.
        self.seed = int(self.config_dict.get("seed", 0))
        salt_key = self.config_dict.get("salt_key", self.config_dict.get("hash_key", None))
        if salt_key is None:
            raise ValueError("SegmentWM requires `salt_key` (or legacy alias `hash_key`).")
        self.hash_key = int(salt_key)
        self.salt_key = int(self.hash_key)
        self.config_dict["salt_key"] = int(self.salt_key)
        self.config_dict["hash_key"] = int(self.hash_key)
        # Thresholds: users can specify either p_threshold or z_threshold.
        self._initialize_thresholds()
        self.prefix_length = int(self.config_dict.get("prefix_length", self.config_dict.get("ngram", 1)))
        if self.prefix_length < 1:
            raise ValueError("prefix_length must be >= 1.")
        self.ngram = int(self.prefix_length)
        self.config_dict["prefix_length"] = int(self.prefix_length)
        self.config_dict["ngram"] = int(self.ngram)
        self.f_scheme = self.config_dict.get("f_scheme", "time")
        self.scoring_method = self.config_dict.get("scoring_method", "none")
        self.max_detect_tokens = self.config_dict.get("max_detect_tokens", None)
        decode_backend = str(self.config_dict.get("decode_backend", "auto")).strip().lower()
        if decode_backend not in {"auto", "cpu_exact", "cuda_fast"}:
            raise ValueError("SegmentWM decode_backend must be one of auto, cpu_exact, cuda_fast.")
        decode_device_cfg = self.config_dict.get("decode_device", "auto")
        runtime_device = str(self.device)
        if decode_device_cfg in (None, "", "auto"):
            decode_device = runtime_device
        else:
            decode_device = str(decode_device_cfg)
        if decode_backend == "auto":
            if decode_device.startswith("cuda") and torch.cuda.is_available():
                decode_backend = "cuda_fast"
            else:
                decode_backend = "cpu_exact"
        if decode_backend == "cuda_fast" and not decode_device.startswith("cuda"):
            raise ValueError("SegmentWM cuda_fast backend requires a CUDA decode_device.")
        if decode_backend == "cuda_fast" and not torch.cuda.is_available():
            raise RuntimeError("SegmentWM cuda_fast backend requested but CUDA is unavailable.")
        self.decode_backend = decode_backend
        self.decode_device = decode_device
        self.config_dict["decode_backend"] = str(self.decode_backend)
        self.config_dict["decode_device"] = str(self.decode_device)
        self.decode_context_cache_max_entries = max(
            0,
            int(self.config_dict.get("decode_context_cache_max_entries", 512)),
        )
        self.config_dict["decode_context_cache_max_entries"] = int(self.decode_context_cache_max_entries)

        # RS notation: payload length k, codeword length n, symbol width m.
        self.payload_segment_count = self.config_dict["segments_num"]
        self.rs_codeword_len_cfg = self.config_dict["gf_segments_num"]
        self.symbol_bits = self.config_dict["segment_bit"]
        self.mode = str(self.config_dict.get("mode", "rs")).lower()
        if self.mode not in {"rs", "rsbh"}:
            raise ValueError("SegmentWM mode must be either 'rs' or 'rsbh'.")
        self.payload_bitwidth = int(self.payload_segment_count * self.symbol_bits)
        self._validate_rs_params(
            segment_bit=int(self.symbol_bits),
            segments_num=int(self.payload_segment_count),
            gf_segments_num=int(self.rs_codeword_len_cfg),
            vocab_size=int(self.watermark_vocab_size),
        )

        # Backward-compatible aliases.
        self.segments_num = self.payload_segment_count
        self.gf_segments_num = self.rs_codeword_len_cfg
        self.segment_bit = self.symbol_bits

        payload_bits_cfg = self.config_dict.get("payload_bits", None)
        if payload_bits_cfg is None:
            raise ValueError(
                "SegmentWM now requires `payload_bits` in config for multi-bit embedding."
            )
        if isinstance(payload_bits_cfg, list):
            bits = "".join(str(int(x)) for x in payload_bits_cfg)
        else:
            bits = str(payload_bits_cfg).strip()
        if bits.startswith("0b"):
            bits = bits[2:]
        if bits == "":
            bits = "0"
        if any(ch not in "01" for ch in bits):
            raise ValueError("payload_bits must be a bitstring (or list of 0/1).")
        raw_payload_bits_len = len(bits)
        if len(bits) > self.payload_bitwidth:
            raise ValueError(
                f"payload_bits length ({len(bits)}) exceeds supported width "
                f"{self.payload_bitwidth} (= segments_num * segment_bit)."
            )
        self.payload_bits = bits.zfill(self.payload_bitwidth)
        self.payload = int(self.payload_bits, 2)
        if net_secret_bit_length is not None:
            self.net_secret_bit_length = int(net_secret_bit_length)
            self.net_secret_padding_bits = int(self.payload_bitwidth - self.net_secret_bit_length)
        else:
            # If only payload_bits is provided, treat its original length as the
            # net length before left-padding.
            self.net_secret_bit_length = int(
                self.config_dict.get("net_secret_bit_length", raw_payload_bits_len)
            )
            self.net_secret_bit_length = max(
                1,
                min(self.net_secret_bit_length, int(self.payload_bitwidth)),
            )
            self.net_secret_padding_bits = int(self.payload_bitwidth - self.net_secret_bit_length)

        self.net_secret_bits = self.payload_bits[self.net_secret_padding_bits:]
        self.secret_bits = self.net_secret_bits
        self.config_dict["payload_bits"] = self.payload_bits
        self.config_dict["net_secret_bit_length"] = int(self.net_secret_bit_length)
        self.config_dict["net_secret_padding_bits"] = int(self.net_secret_padding_bits)
        self.config_dict["net_secret_bits"] = str(self.net_secret_bits)
        self.config_dict["secret_bits"] = str(self.secret_bits)
        self.mapping_path = self.config_dict.get("mapping_path", None)
        self.mapping = None
        if self.mode == "rsbh":
            if self.mapping_path is None:
                raise ValueError("mapping_path is required when mode='rsbh'.")
            with open(self.mapping_path, "rb") as f:
                import pickle
                self.mapping = pickle.load(f)

    @property
    def algorithm_name(self) -> str:
        return "SegmentWM"

    def _initialize_thresholds(self) -> None:
        """Initialize z/p thresholds with automatic conversion."""
        z_in_cfg = "z_threshold" in self.config_dict
        p_in_cfg = "p_threshold" in self.config_dict

        default_p = 1e-5

        if p_in_cfg:
            p = float(self.config_dict["p_threshold"])
            if not (0.0 < p < 1.0):
                raise ValueError("p_threshold must be in (0, 1).")
        else:
            p = None

        if z_in_cfg:
            z = float(self.config_dict["z_threshold"])
        else:
            z = None

        if p is None and z is None:
            p = default_p
            z = float(np.sqrt(2.0) * special.erfcinv(2.0 * p))
        elif p is not None and z is None:
            z = float(np.sqrt(2.0) * special.erfcinv(2.0 * p))
        elif p is None and z is not None:
            p = float(0.5 * special.erfc(z / np.sqrt(2.0)))
        else:
            z_from_p = float(np.sqrt(2.0) * special.erfcinv(2.0 * p))
            # Keep deterministic behavior when both are provided: trust p_threshold.
            if abs(z_from_p - z) > 1e-6:
                z = z_from_p

        self.p_threshold = float(p)
        self.z_threshold = float(z)


class SegmentWMPayloadCodec:
    """Reed-Solomon payload adapter matching the official segment-watermark code."""

    def __init__(self, config: SegmentWMConfig) -> None:
        self.config = config
        self.payload_bitwidth = int(self.config.payload_segment_count * self.config.symbol_bits)
        self.symbol_vocab_size = int(2 ** self.config.symbol_bits)
        self.rs = self._run_rs_silently(
            Generalized_Reed_Solomon,
            field_size=2,
            message_length=self.config.rs_codeword_len_cfg,
            payload_length=self.config.payload_segment_count,
            symbol_size=self.config.symbol_bits,
            p_factor=1,
        )
        self.default_codeword = self.encode_payload(self.config.payload)
        self.codeword_len = len(self.default_codeword)

    @staticmethod
    def _run_rs_silently(fn, *args, **kwargs):
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            return fn(*args, **kwargs)

    def payload_to_symbols(self, payload: int) -> List[int]:
        mask = (2 ** self.config.symbol_bits) - 1
        return [
            (int(payload) >> (self.config.symbol_bits * i)) & mask
            for i in range(self.config.payload_segment_count)
        ]

    def encode_payload(self, payload: int) -> List[int]:
        payload_symbols = self.payload_to_symbols(int(payload))
        encoded = self._run_rs_silently(self.rs.encode, payload_symbols)
        return [int(x) for x in encoded]

    def decode_codeword_symbols(self, codeword_symbols: List[int]) -> int:
        try:
            payload_symbols = self._run_rs_silently(
                self.rs.decode,
                [int(x) for x in codeword_symbols],
            )
        except Exception:
            payload_symbols = [int(x) for x in codeword_symbols[: self.config.payload_segment_count]]

        payload = 0
        for idx in range(self.config.payload_segment_count):
            payload += int(payload_symbols[idx]) << (idx * self.config.symbol_bits)
        return int(payload)

class _SegmentWMCoreBase:
    """Shared RNG / scoring skeleton for the official RS and RSBH branches."""

    def __init__(self, config: SegmentWMConfig, codec: SegmentWMPayloadCodec) -> None:
        self.config = config
        self.codec = codec
        self.rng = torch.Generator()
        self.rng.manual_seed(int(self.config.hash_key))
        self._rng_by_device: dict[str, torch.Generator] = {"cpu": self.rng}
        self._decode_backend = str(getattr(self.config, "decode_backend", "cpu_exact"))
        self._artifact_device = self._resolve_artifact_device()
        self._context_cache_max_entries = int(getattr(self.config, "decode_context_cache_max_entries", 0))
        self._context_artifact_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._context_cache_bytes_estimate = 0
        self._symbol_candidate_offsets = torch.arange(
            int(self.codec.symbol_vocab_size),
            dtype=torch.long,
            device=self._artifact_device,
        )

    def _resolve_artifact_device(self) -> torch.device:
        if self._decode_backend != "cuda_fast":
            return torch.device("cpu")
        raw_device = str(getattr(self.config, "decode_device", getattr(self.config, "device", "cuda")))
        if raw_device in {"", "auto"}:
            raw_device = str(getattr(self.config, "device", "cuda"))
        return torch.device(raw_device)

    def _uses_device_decode_backend(self) -> bool:
        return self._decode_backend == "cuda_fast" and self._artifact_device.type == "cuda"

    def _resolve_random_device(self) -> torch.device:
        if self._uses_device_decode_backend():
            return self._artifact_device
        return torch.device("cpu")

    def _get_rng_for_device(self, device: torch.device) -> torch.Generator:
        device_key = str(device)
        generator = self._rng_by_device.get(device_key)
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(self.config.hash_key))
            self._rng_by_device[device_key] = generator
        return generator

    @staticmethod
    def _synchronize_device_if_needed(device: torch.device, profile: Optional[dict[str, Any]] = None) -> None:
        if profile is not None and device.type == "cuda":
            torch.cuda.synchronize(device)

    @property
    def artifact_device(self) -> torch.device:
        return self._artifact_device

    @property
    def decode_backend(self) -> str:
        return self._decode_backend

    @property
    def uses_device_decode_backend(self) -> bool:
        return self._uses_device_decode_backend()

    @staticmethod
    def _to_context_list(input_ids: Union[List[int], torch.Tensor, torch.LongTensor]) -> List[int]:
        if isinstance(input_ids, torch.Tensor):
            return [int(x) for x in input_ids.detach().to("cpu").tolist()]
        return [int(x) for x in input_ids]

    def get_seed_rng(self, input_ids: Union[List[int], torch.Tensor, torch.LongTensor]) -> int:
        seed = int(self.config.seed)
        for token_id in self._to_context_list(input_ids)[-self.config.prefix_length:]:
            seed = (seed * int(self.config.hash_key) + int(token_id)) % (2**64 - 1)
        return int(seed)

    def _manual_seed_from_context(self, context_ids: List[int]) -> int:
        seed = self.get_seed_rng(context_ids)
        self.rng.manual_seed(seed)
        return seed

    def _assign_segment_impl(
        self,
        context_ids: List[int],
        codeword_len: int,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> int:
        raise NotImplementedError

    def _sample_context_greenlist_and_segment(
        self,
        context_ids: List[int],
        codeword_len: int,
        vocab_size: int,
        profile: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        context_ids = self._to_context_list(context_ids)
        if codeword_len <= 0:
            raise ValueError("codeword length must be positive.")

        random_device = self._resolve_random_device()
        seed = self.get_seed_rng(context_ids)
        generator = self._get_rng_for_device(random_device)

        t0 = time.perf_counter()
        generator.manual_seed(int(seed))
        _profile_add_time(profile, "score_token_manual_seed_sec", time.perf_counter() - t0)

        green_sz = int(self.config.gamma * vocab_size)

        self._synchronize_device_if_needed(random_device, profile=profile)
        t0 = time.perf_counter()
        vocab_perm = torch.randperm(vocab_size, generator=generator, device=random_device)
        greenlist = vocab_perm[:green_sz]
        self._synchronize_device_if_needed(random_device, profile=profile)
        _profile_add_time(profile, "score_token_randperm_sec", time.perf_counter() - t0)

        self._synchronize_device_if_needed(random_device, profile=profile)
        t0 = time.perf_counter()
        seg_idx = int(
            self._assign_segment_impl(
                context_ids,
                int(codeword_len),
                generator=generator,
                device=random_device,
            )
        )
        self._synchronize_device_if_needed(random_device, profile=profile)
        _profile_add_time(profile, "score_token_assign_segment_sec", time.perf_counter() - t0)

        return {
            "seed": int(seed),
            "greenlist": greenlist,
            "seg_idx": int(seg_idx),
            "random_device": random_device,
        }

    def _build_symbol_scores_from_greenlist(
        self,
        greenlist: torch.Tensor,
        token_id: int,
    ) -> torch.Tensor:
        """
        Return the same symbol-space support vector as the legacy
        `scores.roll(-token_id)[:symbol_vocab_size]` path, but without
        constructing a dense full-vocabulary tensor first.
        """
        symbol_vocab_size = int(self.codec.symbol_vocab_size)
        if symbol_vocab_size <= 0:
            return torch.zeros(0, dtype=torch.float32, device=greenlist.device)

        vocab_size = int(self.config.watermark_vocab_size)
        green_mask = torch.zeros(vocab_size, dtype=torch.bool, device=greenlist.device)
        green_mask[greenlist] = True
        candidate_ids = torch.remainder(self._symbol_candidate_offsets + int(token_id), vocab_size)
        return green_mask[candidate_ids].to(torch.float32)

    def _build_green_mask_from_greenlist(self, greenlist: torch.Tensor) -> torch.Tensor:
        vocab_size = int(self.config.watermark_vocab_size)
        green_mask = torch.zeros(vocab_size, dtype=torch.bool, device=greenlist.device)
        green_mask[greenlist] = True
        return green_mask

    def _estimate_context_artifact_bytes(self, artifact: dict[str, Any]) -> int:
        green_mask = artifact["green_mask"]
        return int(green_mask.numel() * green_mask.element_size())

    def _update_context_cache_profile(self, profile: Optional[dict[str, Any]]) -> None:
        if profile is None:
            return
        hits = int(profile.get("context_cache_hit_count", 0))
        misses = int(profile.get("context_cache_miss_count", 0))
        total = hits + misses
        profile["decode_backend"] = str(self._decode_backend)
        profile["decode_device"] = str(self._artifact_device)
        profile["context_cache_max_entries"] = int(self._context_cache_max_entries)
        profile["context_cache_unique_keys"] = int(len(self._context_artifact_cache))
        profile["context_cache_bytes_estimate"] = int(self._context_cache_bytes_estimate)
        profile["context_cache_hit_rate"] = float(hits / total) if total > 0 else 0.0

    def _store_context_artifact(
        self,
        cache_key: tuple[int, int],
        artifact: dict[str, Any],
        profile: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if self._context_cache_max_entries <= 0:
            self._update_context_cache_profile(profile)
            return artifact

        existing = self._context_artifact_cache.pop(cache_key, None)
        if existing is not None:
            self._context_cache_bytes_estimate -= self._estimate_context_artifact_bytes(existing)

        self._context_artifact_cache[cache_key] = artifact
        self._context_cache_bytes_estimate += self._estimate_context_artifact_bytes(artifact)

        while len(self._context_artifact_cache) > self._context_cache_max_entries:
            _, evicted = self._context_artifact_cache.popitem(last=False)
            self._context_cache_bytes_estimate -= self._estimate_context_artifact_bytes(evicted)
            _profile_increment(profile, "context_cache_eviction_count")

        self._update_context_cache_profile(profile)
        return artifact

    def _prepare_context_artifact(
        self,
        context_ids: List[int],
        codeword_len: int,
        profile: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        context_ids = self._to_context_list(context_ids)
        if codeword_len <= 0:
            raise ValueError("codeword length must be positive.")

        _profile_increment(profile, "context_artifact_calls")
        if profile is not None:
            profile.setdefault("score_token_strategy", "green_mask_candidate_gather")

        seed = self.get_seed_rng(context_ids)
        cache_key = (
            str(self._decode_backend),
            str(self._artifact_device),
            int(seed),
            int(codeword_len),
        )
        cached_artifact = self._context_artifact_cache.get(cache_key)
        if cached_artifact is not None:
            self._context_artifact_cache.move_to_end(cache_key)
            _profile_increment(profile, "context_cache_hit_count")
            self._update_context_cache_profile(profile)
            return cached_artifact

        _profile_increment(profile, "context_cache_miss_count")
        vocab_size = int(self.config.watermark_vocab_size)
        trace = self._sample_context_greenlist_and_segment(
            context_ids=context_ids,
            codeword_len=int(codeword_len),
            vocab_size=vocab_size,
            profile=profile,
        )

        t0 = time.perf_counter()
        greenlist = trace["greenlist"]
        if greenlist.device != self._artifact_device:
            greenlist = greenlist.to(self._artifact_device)
        green_mask = self._build_green_mask_from_greenlist(greenlist)
        self._synchronize_device_if_needed(green_mask.device, profile=profile)
        _profile_add_time(profile, "score_token_green_mask_sec", time.perf_counter() - t0)

        artifact = {
            "seed": int(trace["seed"]),
            "seg_idx": int(trace["seg_idx"]),
            "green_mask": green_mask,
        }
        return self._store_context_artifact(cache_key, artifact, profile=profile)

    def _score_token_from_artifact(
        self,
        token_id: int,
        artifact: dict[str, Any],
        profile: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, int]:
        vocab_size = int(self.config.watermark_vocab_size)
        t0 = time.perf_counter()
        candidate_ids = torch.remainder(self._symbol_candidate_offsets + int(token_id), vocab_size)
        symbol_scores = artifact["green_mask"][candidate_ids].to(torch.float32)
        _profile_add_time(profile, "score_token_symbol_score_sec", time.perf_counter() - t0)
        return symbol_scores, int(artifact["seg_idx"])

    def greenlist_scores(self, context_ids: List[int], token_id: int) -> torch.Tensor:
        context_ids = self._to_context_list(context_ids)
        vocab_size = int(self.config.watermark_vocab_size)
        trace = self._sample_context_greenlist_and_segment(
            context_ids=context_ids,
            codeword_len=1,
            vocab_size=vocab_size,
        )
        scores = torch.zeros(vocab_size, dtype=torch.float32, device=trace["greenlist"].device)
        greenlist = trace["greenlist"]
        scores[greenlist] = 1.0
        return scores.roll(-int(token_id))

    def assign_segment(
        self,
        context_ids: List[int],
        codeword_len: int,
        *,
        reseed: bool = True,
        consume_randperm: bool = True,
    ) -> int:
        context_ids = self._to_context_list(context_ids)
        if codeword_len <= 0:
            raise ValueError("codeword length must be positive.")
        if reseed:
            random_device = self._resolve_random_device()
            seed = self.get_seed_rng(context_ids)
            generator = self._get_rng_for_device(random_device)
            generator.manual_seed(int(seed))
        else:
            random_device = torch.device("cpu")
            generator = self.rng
        if consume_randperm:
            _ = torch.randperm(
                int(self.config.watermark_vocab_size),
                generator=generator,
                device=random_device,
            )
        return int(
            self._assign_segment_impl(
                context_ids,
                int(codeword_len),
                generator=generator,
                device=random_device,
            )
        )

    def build_generation_bias(
        self,
        context_ids: List[int],
        codeword_symbols: List[int],
        vocab_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        context_ids = self._to_context_list(context_ids)
        if len(codeword_symbols) == 0:
            raise ValueError("codeword_symbols is empty")

        trace = self._sample_context_greenlist_and_segment(
            context_ids=context_ids,
            codeword_len=len(codeword_symbols),
            vocab_size=vocab_size,
        )
        greenlist = trace["greenlist"]
        bias = torch.zeros(vocab_size, device=device, dtype=torch.float32)
        bias[greenlist.to(device)] = float(self.config.delta)
        seg_idx = int(trace["seg_idx"])
        return bias.roll(-int(codeword_symbols[seg_idx])), seg_idx

    def score_token_and_assign_segment(
        self,
        context_ids: List[int],
        token_id: int,
        codeword_len: int,
        profile: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, int]:
        context_ids = self._to_context_list(context_ids)
        if codeword_len <= 0:
            raise ValueError("codeword length must be positive.")

        _profile_increment(profile, "score_token_calls")
        if profile is not None:
            profile.setdefault("score_token_strategy", "green_mask_candidate_gather")
        artifact = self._prepare_context_artifact(
            context_ids=context_ids,
            codeword_len=int(codeword_len),
            profile=profile,
        )
        return self._score_token_from_artifact(
            token_id=token_id,
            artifact=artifact,
            profile=profile,
        )


class _SegmentWMRSCore(_SegmentWMCoreBase):
    def _assign_segment_impl(
        self,
        context_ids: List[int],
        codeword_len: int,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> int:
        del context_ids
        if generator is None:
            generator = self.rng
        if device is None:
            device = torch.device("cpu")
        return int(torch.randint(low=0, high=codeword_len, size=(1,), generator=generator, device=device).item())


class _SegmentWMRSBHCore(_SegmentWMCoreBase):
    def _assign_segment_impl(
        self,
        context_ids: List[int],
        codeword_len: int,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> int:
        del generator, device
        if len(context_ids) == 0:
            raise ValueError("RSBH requires a non-empty context.")
        mapped_segment = int(self.config.mapping[int(context_ids[0])])
        return int(mapped_segment % codeword_len)


class SegmentWMUtils:
    """
    Compatibility adapter that keeps MarkLLM's SegmentWM interface while
    structuring the implementation around the official RS / RSBH logic.
    """

    def __init__(self, config: SegmentWMConfig) -> None:
        self.config = config
        self.codec = SegmentWMPayloadCodec(config)
        self.payload_bitwidth = self.codec.payload_bitwidth
        self.symbol_vocab_size = self.codec.symbol_vocab_size
        self.default_codeword = list(self.codec.default_codeword)
        self.actual_codeword_len = int(self.codec.codeword_len)
        self.rs = self.codec.rs

        if self.config.mode == "rs":
            self.core = _SegmentWMRSCore(config, self.codec)
        elif self.config.mode == "rsbh":
            self.core = _SegmentWMRSBHCore(config, self.codec)
        else:
            raise ValueError(f"Unsupported mode: {self.config.mode}")
        self.rng = self.core.rng

    def get_seed_rng(self, input_ids: Union[List[int], torch.Tensor, torch.LongTensor]) -> int:
        return self.core.get_seed_rng(input_ids)

    def payload_to_symbols(self, payload: int) -> List[int]:
        return self.codec.payload_to_symbols(payload)

    def encode_payload(self, payload: int) -> List[int]:
        return self.codec.encode_payload(payload)

    def decode_codeword_symbols(self, codeword_symbols: List[int]) -> int:
        return self.codec.decode_codeword_symbols(codeword_symbols)

    def greenlist_scores(self, ngram_tokens: List[int], token_id: int) -> torch.Tensor:
        return self.core.greenlist_scores(ngram_tokens, token_id)

    def assign_segment(
        self,
        ngram_tokens: List[int],
        codeword_len: Optional[int] = None,
        *,
        reseed: bool = True,
        consume_randperm: bool = True,
    ) -> int:
        actual_n = self.actual_codeword_len if codeword_len is None else int(codeword_len)
        return self.core.assign_segment(
            ngram_tokens,
            actual_n,
            reseed=reseed,
            consume_randperm=consume_randperm,
        )

    @staticmethod
    def _should_skip_tuple(
        seen_ntuples: set,
        scoring_method: str,
        ngram_tokens: List[int],
        current_token_id: int,
    ) -> bool:
        if scoring_method == "none":
            return False
        if scoring_method == "v1":
            key = tuple(ngram_tokens)
        elif scoring_method == "v2":
            key = tuple(ngram_tokens + [int(current_token_id)])
        else:
            raise ValueError(f"Unsupported scoring_method: {scoring_method}")
        if key in seen_ntuples:
            return True
        seen_ntuples.add(key)
        return False

    def collect_segment_evidence(
        self,
        input_ids: torch.Tensor,
        codeword_len: Optional[int] = None,
        scoring_method: Optional[str] = None,
        profile: Optional[dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        collect_t0 = time.perf_counter()
        actual_n = self.actual_codeword_len if codeword_len is None else int(codeword_len)
        if actual_n <= 0:
            raise ValueError("codeword length must be positive.")
        scoring_method = self.config.scoring_method if scoring_method is None else scoring_method

        input_ids_cpu = input_ids.detach()
        if input_ids_cpu.device.type != "cpu":
            t0 = time.perf_counter()
            input_ids_cpu = input_ids_cpu.to("cpu")
            _profile_add_time(profile, "collect_input_to_cpu_sec", time.perf_counter() - t0)
        else:
            _profile_add_time(profile, "collect_input_to_cpu_sec", 0.0)
        total_len = len(input_ids_cpu)
        start_pos = self.config.prefix_length + 1
        nominal_scored_tokens = max(total_len - start_pos, 0)
        score_device = self.core.artifact_device if self.core._uses_device_decode_backend() else torch.device("cpu")

        seg_score_tensors = [
            torch.zeros(self.symbol_vocab_size, dtype=torch.float32, device=score_device)
            for _ in range(actual_n)
        ]
        assignments: List[int] = []
        per_segment_token_counts = [0 for _ in range(actual_n)]
        seen_ntuples = set()
        num_scored_tokens = 0

        for cur_pos in range(start_pos, total_len):
            _profile_increment(profile, "collect_loop_iterations")
            context_ids = input_ids_cpu[cur_pos - self.config.prefix_length: cur_pos].tolist()
            token_id = int(input_ids_cpu[cur_pos].item())
            if self._should_skip_tuple(seen_ntuples, scoring_method, context_ids, token_id):
                _profile_increment(profile, "collect_skipped_tokens")
                continue

            t0 = time.perf_counter()
            token_scores, seg_idx = self.core.score_token_and_assign_segment(
                context_ids=context_ids,
                token_id=token_id,
                codeword_len=actual_n,
                profile=profile,
            )
            _profile_add_time(profile, "collect_score_token_sec", time.perf_counter() - t0)
            seg_score_tensors[seg_idx] += token_scores
            per_segment_token_counts[seg_idx] += 1
            assignments.append(seg_idx)
            num_scored_tokens += 1

        _profile_increment(profile, "collect_processed_tokens", num_scored_tokens)
        _profile_add_time(profile, "collect_total_sec", time.perf_counter() - collect_t0)
        return {
            "segment_scores": [scores.detach().cpu().numpy() for scores in seg_score_tensors],
            "num_scored_tokens": int(num_scored_tokens),
            "nominal_scored_tokens": int(nominal_scored_tokens),
            "segment_assignments": assignments,
            "per_segment_token_counts": per_segment_token_counts,
        }

    @staticmethod
    def codeword_support_score(seg_scores: List[np.ndarray], codeword_symbols: List[int]) -> float:
        score = 0.0
        for seg_idx, symbol in enumerate(codeword_symbols):
            if seg_idx >= len(seg_scores):
                break
            symbol = int(symbol)
            if 0 <= symbol < len(seg_scores[seg_idx]):
                score += float(seg_scores[seg_idx][symbol])
        return float(score)

    @staticmethod
    def codeword_symbol_ranks(seg_scores: List[np.ndarray], codeword_symbols: List[int]) -> List[int]:
        ranks: List[int] = []
        for seg_idx, symbol in enumerate(codeword_symbols):
            if seg_idx >= len(seg_scores):
                break
            score_vec = np.asarray(seg_scores[seg_idx], dtype=np.float64)
            symbol = int(symbol)
            if symbol < 0 or symbol >= int(score_vec.size):
                ranks.append(int(score_vec.size) + 1)
                continue
            symbol_score = float(score_vec[symbol])
            rank = int(np.sum(score_vec > symbol_score)) + 1
            ranks.append(rank)
        return ranks

    def blind_detection_stats(
        self,
        seg_scores: List[np.ndarray],
        nominal_token_count: int,
    ) -> Dict[str, float]:
        max_support_score = float(sum(float(np.max(score_vec)) for score_vec in seg_scores))
        if nominal_token_count <= 0:
            return {
                "verification_score": max_support_score,
                "z_score": float("-inf"),
                "p_value": 1.0,
            }

        z_score = (max_support_score - 0.5 * nominal_token_count) / (0.5 * sqrt(nominal_token_count))
        p_value = max(0.5 * special.erfc(z_score / np.sqrt(2.0)), 1e-200)
        return {
            "verification_score": float(max_support_score),
            "z_score": float(z_score),
            "p_value": float(p_value),
        }

    def verification_stats(
        self,
        seg_scores: List[np.ndarray],
        per_segment_token_counts: List[int],
        codeword_symbols: List[int],
        nominal_token_count: Optional[int] = None,
    ) -> Dict[str, float]:
        total_tokens = int(sum(per_segment_token_counts))
        if nominal_token_count is not None:
            total_tokens = int(nominal_token_count)
        observed_score = self.codeword_support_score(seg_scores, codeword_symbols)

        if total_tokens <= 0:
            return {
                "verification_score": float(observed_score),
                "z_score": float("-inf"),
                "p_value": 1.0,
            }

        gamma = float(self.config.gamma)
        mean = gamma * total_tokens
        variance = max(gamma * (1.0 - gamma) * total_tokens, 1e-12)
        z_score = (observed_score - mean) / sqrt(variance)
        p_value = max(0.5 * special.erfc(z_score / np.sqrt(2.0)), 1e-200)
        return {
            "verification_score": float(observed_score),
            "z_score": float(z_score),
            "p_value": float(p_value),
        }

    def decode_text(
        self,
        text: str,
        tokenizer,
        expected_payload: Optional[int] = None,
        scoring_method: Optional[str] = None,
        max_detect_tokens: Optional[int] = None,
        profile_decode: bool = False,
    ) -> Dict[str, Any]:
        decode_t0 = time.perf_counter()
        decode_profile = {"profile_version": 1} if profile_decode else None

        t0 = time.perf_counter()
        input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        _profile_add_time(decode_profile, "decode_tokenize_sec", time.perf_counter() - t0)
        raw_input_token_count = int(input_ids.shape[-1])
        if max_detect_tokens is None:
            max_detect_tokens = self.config.max_detect_tokens
        if max_detect_tokens is not None:
            input_ids = input_ids[: int(max_detect_tokens)]

        t0 = time.perf_counter()
        evidence = self.collect_segment_evidence(
            input_ids=input_ids,
            scoring_method=scoring_method,
            profile=decode_profile,
        )
        _profile_add_time(decode_profile, "decode_collect_evidence_sec", time.perf_counter() - t0)
        seg_scores = evidence["segment_scores"]
        per_segment_token_counts = evidence["per_segment_token_counts"]
        assignments = evidence["segment_assignments"]
        ntoks = evidence["num_scored_tokens"]
        nominal_ntoks = evidence["nominal_scored_tokens"]

        t0 = time.perf_counter()
        argmax_codeword_symbols = [int(np.argmax(score_vec, axis=-1).item()) for score_vec in seg_scores]
        decoded_codeword_symbols = [int(x) for x in argmax_codeword_symbols]
        _profile_add_time(decode_profile, "decode_argmax_codeword_sec", time.perf_counter() - t0)

        t0 = time.perf_counter()
        decoded_payload = int(self.decode_codeword_symbols(decoded_codeword_symbols))
        _profile_add_time(decode_profile, "decode_rs_decode_sec", time.perf_counter() - t0)

        t0 = time.perf_counter()
        blind_stats = self.blind_detection_stats(seg_scores=seg_scores, nominal_token_count=nominal_ntoks)
        _profile_add_time(decode_profile, "decode_blind_stats_sec", time.perf_counter() - t0)

        t0 = time.perf_counter()
        decoded_stats = self.verification_stats(
            seg_scores=seg_scores,
            per_segment_token_counts=per_segment_token_counts,
            codeword_symbols=decoded_codeword_symbols,
            nominal_token_count=nominal_ntoks,
        )
        _profile_add_time(decode_profile, "decode_decoded_stats_sec", time.perf_counter() - t0)

        result = {
            "decoded_payload": int(decoded_payload),
            "segment_scores": seg_scores,
            "segment_assignments": assignments,
            "num_scored_tokens": int(ntoks),
            "input_token_count": int(input_ids.shape[-1]),
            "raw_input_token_count": int(raw_input_token_count),
            "decoded_codeword_symbols": decoded_codeword_symbols,
            "argmax_codeword_symbols": argmax_codeword_symbols,
            "decoded_symbol_ranks": self.codeword_symbol_ranks(seg_scores, decoded_codeword_symbols),
            "max_segments": decoded_codeword_symbols,
            "verification_score": float(blind_stats["verification_score"]),
            "z_score": float(blind_stats["z_score"]),
            "p_value": float(blind_stats["p_value"]),
            "decoded_verification_score": float(decoded_stats["verification_score"]),
            "decoded_z_score": float(decoded_stats["z_score"]),
            "decoded_p_value": float(decoded_stats["p_value"]),
            "decoded_payload_method": "argmax_rs_decode",
            "decoded_payload_candidate_count": 1,
        }

        if expected_payload is not None:
            expected_codeword_symbols = self.encode_payload(int(expected_payload))
            t0 = time.perf_counter()
            expected_stats = self.verification_stats(
                seg_scores=seg_scores,
                per_segment_token_counts=per_segment_token_counts,
                codeword_symbols=expected_codeword_symbols,
                nominal_token_count=nominal_ntoks,
            )
            _profile_add_time(decode_profile, "decode_expected_stats_sec", time.perf_counter() - t0)
            result.update(
                {
                    "expected_payload": int(expected_payload),
                    "expected_codeword_symbols": [int(x) for x in expected_codeword_symbols],
                    "expected_symbol_ranks": self.codeword_symbol_ranks(seg_scores, expected_codeword_symbols),
                    "expected_verification_score": float(expected_stats["verification_score"]),
                    "expected_z_score": float(expected_stats["z_score"]),
                    "expected_p_value": float(expected_stats["p_value"]),
                    "payload_match": bool(int(decoded_payload) == int(expected_payload)),
                }
            )
        if decode_profile is not None:
            decode_profile["decode_backend"] = str(self.core.decode_backend)
            decode_profile["decode_device"] = str(self.core.artifact_device)
            decode_profile["input_token_count"] = int(input_ids.shape[-1])
            decode_profile["raw_input_token_count"] = int(raw_input_token_count)
            decode_profile["num_scored_tokens"] = int(ntoks)
            decode_profile["nominal_scored_tokens"] = int(nominal_ntoks)
            decode_profile["segment_count"] = int(len(seg_scores))
            _profile_add_time(decode_profile, "decode_total_sec", time.perf_counter() - decode_t0)
            result["decode_profile"] = decode_profile
        return result


class SegmentWMLogitsProcessor(LogitsProcessor):
    """Unified logits processor for RS and RSBH."""

    def __init__(self, config: SegmentWMConfig, utils: SegmentWMUtils, payload: Optional[int] = None) -> None:
        self.config = config
        self.utils = utils
        self.payload = self.config.payload if payload is None else int(payload)
        self.codeword_symbols = self.utils.encode_payload(self.payload)
        self.codeword_len = len(self.codeword_symbols)
        self.eos_token_id = getattr(self.config.generation_tokenizer, "eos_token_id", None)
        self.newline_token_id = self._resolve_newline_token_id()
        self._has_generated_token = False

    def set_payload(self, payload: int) -> None:
        self.payload = int(payload)
        self.codeword_symbols = self.utils.encode_payload(self.payload)
        self.codeword_len = len(self.codeword_symbols)

    def reset_generation_state(self) -> None:
        self._has_generated_token = False

    def _resolve_newline_token_id(self) -> Optional[int]:
        cfg_value = self.config.config_dict.get("newline_token_id", None)
        if cfg_value is not None:
            return int(cfg_value)

        tokenizer = getattr(self.config, "generation_tokenizer", None)
        if tokenizer is None:
            return None

        try:
            newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        except Exception:
            return None

        if len(newline_ids) != 1:
            return None
        return int(newline_ids[0])

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores
        if self.codeword_len <= 0:
            raise ValueError("codeword_symbols is empty")

        scores = scores.clone()
        vocab_size = scores.shape[-1]
        apply_newline_penalty = bool(
            self._has_generated_token
            and self.newline_token_id is not None
            and 0 <= int(self.newline_token_id) < vocab_size
        )

        for batch_idx in range(input_ids.shape[0]):
            context_ids = input_ids[batch_idx, -self.config.prefix_length:].detach().to("cpu").tolist()
            bias, _ = self.utils.core.build_generation_bias(
                context_ids=context_ids,
                codeword_symbols=self.codeword_symbols,
                vocab_size=vocab_size,
                device=scores.device,
            )
            scores[batch_idx] += bias

            if apply_newline_penalty and int(input_ids[batch_idx, -1].item()) == int(self.newline_token_id):
                scores[batch_idx, int(self.newline_token_id)] -= 100.0
            if self.eos_token_id is not None and 0 <= int(self.eos_token_id) < vocab_size:
                scores[batch_idx, int(self.eos_token_id)] = -65000.0

        self._has_generated_token = True
        return scores


class SegmentWM(BaseWatermark):
    """
    MarkLLM integration of Qu-style segment watermarking with RS / RSBH.

    Compared with your previous version:
    - RS mode now follows the official implementation more closely: segment
      assignment is sampled from the seeded RNG, instead of seed % n.
    - RSBH mode still uses the offline token-to-segment mapping.
    - Detection keeps your verification-oriented API and adds optional
      scoring_method / max_detect_tokens control.
    """

    def __init__(
        self,
        algorithm_config: str | SegmentWMConfig,
        transformers_config: TransformersConfig | None = None,
        *args,
        **kwargs,
    ) -> None:
        if isinstance(algorithm_config, str):
            self.config = SegmentWMConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, SegmentWMConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a SegmentWMConfig instance")

        self.utils = SegmentWMUtils(self.config)
        self.logits_processor = SegmentWMLogitsProcessor(self.config, self.utils, payload=self.config.payload)

    def set_payload(self, payload: int) -> None:
        payload_int = int(payload)
        self.config.payload = payload_int
        bitwidth = int(self.utils.payload_bitwidth)
        if bitwidth > 0:
            mask = (1 << bitwidth) - 1
            payload_bits = format(payload_int & mask, f"0{bitwidth}b")
            self.config.payload_bits = payload_bits
            self.config.config_dict["payload_bits"] = payload_bits
            pad = int(getattr(self.config, "net_secret_padding_bits", 0))
            pad = max(0, min(pad, len(payload_bits)))
            net_bits = payload_bits[pad:]
            self.config.net_secret_bits = net_bits
            self.config.secret_bits = net_bits
            self.config.config_dict["net_secret_bits"] = net_bits
            self.config.config_dict["secret_bits"] = net_bits
        self.logits_processor.set_payload(payload_int)

    def _bit_accuracy(self, decoded_payload: int, expected_payload: int) -> float:
        """Return bit-level decoding accuracy under configured net secret width."""
        decoded_bits = self._payload_to_net_bits(int(decoded_payload))
        expected_bits = self._payload_to_net_bits(int(expected_payload))
        return float(self._bit_match_rate(expected_bits, decoded_bits))

    def _payload_to_bits(self, payload: int) -> str:
        bitwidth = int(self.utils.payload_bitwidth)
        if bitwidth <= 0:
            return ""
        mask = (1 << bitwidth) - 1
        return format(int(payload) & mask, f"0{bitwidth}b")

    def _strip_net_padding_bits(self, payload_bits: str) -> str:
        if payload_bits is None:
            return ""
        bits = str(payload_bits)
        pad = int(getattr(self.config, "net_secret_padding_bits", 0))
        pad = max(0, min(pad, len(bits)))
        return bits[pad:]

    def _payload_to_net_bits(self, payload: int) -> str:
        return self._strip_net_padding_bits(self._payload_to_bits(int(payload)))

    def _normalize_expected_payload(self, expected_payload: Optional[int]) -> int:
        """Use explicit expected payload when provided; otherwise config payload."""
        if expected_payload is None:
            return int(self.config.payload)
        return int(expected_payload)

    def get_embedding_debug_info(self) -> Dict[str, Any]:
        """Return read-only debug metadata for the current payload embedding."""
        symbol_bits = int(self.config.symbol_bits)
        payload_bits = str(self.config.payload_bits)
        net_secret_bits = str(getattr(self.config, "net_secret_bits", payload_bits))
        payload_chunks_msb_first = [
            payload_bits[idx: idx + symbol_bits]
            for idx in range(0, len(payload_bits), symbol_bits)
        ]
        payload_chunks_internal_order = list(reversed(payload_chunks_msb_first))
        payload_symbols = [int(x) for x in self.utils.payload_to_symbols(int(self.config.payload))]
        codeword_symbols = [int(x) for x in self.utils.encode_payload(int(self.config.payload))]

        payload_segments = []
        for seg_idx, (bits, symbol) in enumerate(zip(payload_chunks_internal_order, payload_symbols)):
            payload_segments.append(
                {
                    "segment_index": int(seg_idx),
                    "bits": str(bits),
                    "symbol": int(symbol),
                }
            )

        return {
            "mode": str(self.config.mode),
            "seed": int(self.config.seed),
            "salt_key": int(self.config.salt_key),
            "net_secret_bit_length": int(self.config.net_secret_bit_length),
            "net_secret_bits": net_secret_bits,
            "payload_bitwidth": int(self.utils.payload_bitwidth),
            "payload_bits": payload_bits,
            "net_secret_padding_bits": int(self.config.net_secret_padding_bits),
            "symbol_bits": int(symbol_bits),
            "payload_segments_num": int(self.config.payload_segment_count),
            "codeword_segments_num": int(self.utils.actual_codeword_len),
            "payload_chunks_msb_first": payload_chunks_msb_first,
            "payload_chunks_internal_order": payload_chunks_internal_order,
            "payload_segments": payload_segments,
            "payload_symbols": payload_symbols,
            "codeword_symbols": codeword_symbols,
        }

    def generate_watermarked_text(self, prompt: str, payload: Optional[int] = None, *args, **kwargs) -> str:
        if payload is not None:
            self.set_payload(payload)
        self.logits_processor.reset_generation_state()

        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]),
            **self.config.gen_kwargs,
        )
        encoded_prompt = self.config.generation_tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.config.device)
        encoded = generate_with_watermark(**encoded_prompt)
        generated_text = self.config.generation_tokenizer.batch_decode(
            encoded, skip_special_tokens=True
        )[0]
        return self._ensure_prompt_prefixed_text(prompt, generated_text)

    def generate_unwatermarked_text(self, prompt: str, *args, **kwargs) -> str:
        del args
        generation_kwargs = dict(self.config.gen_kwargs)
        generation_kwargs.update(kwargs)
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

    def detect_watermark(
        self,
        text: str,
        return_dict: bool = True,
        expected_payload: Optional[int] = None,
        scoring_method: Optional[str] = None,
        max_detect_tokens: Optional[int] = None,
        *args,
        **kwargs,
    ) -> Union[tuple, dict]:
        t0 = time.perf_counter()
        profile_decode = bool(kwargs.pop("profile_decode", False))
        detection_mode = str(kwargs.pop("detection_mode", "verification")).strip().lower()
        if detection_mode not in {"verification", "blind"}:
            raise ValueError("SegmentWM detection_mode must be either 'verification' or 'blind'.")
        blind_threshold = float(kwargs.pop("blind_threshold", self.config.z_threshold))
        expected_payload_eval = (
            None
            if detection_mode == "blind"
            else self._normalize_expected_payload(expected_payload)
        )
        result = self.utils.decode_text(
            text=text,
            tokenizer=self.config.generation_tokenizer,
            expected_payload=expected_payload_eval,
            scoring_method=scoring_method,
            max_detect_tokens=max_detect_tokens,
            profile_decode=profile_decode,
        )
        token_count = result.get("raw_input_token_count", None)
        if token_count is None:
            t_token_count = time.perf_counter()
            token_count = int(
                self.config.generation_tokenizer(
                    text, return_tensors="pt", add_special_tokens=False
                )["input_ids"].shape[-1]
            )
            token_count_sec = float(time.perf_counter() - t_token_count)
        else:
            token_count = int(token_count)
            token_count_sec = 0.0
        embedded_bits = int(len(getattr(self.config, "net_secret_bits", self.config.payload_bits)))
        embedding_rate = float(embedded_bits / token_count) if token_count > 0 else 0.0
        decoded_codeword = result["decoded_codeword_symbols"]
        decoded_payload_bits = self._payload_to_net_bits(int(result["decoded_payload"]))
        if expected_payload_eval is not None:
            expected_codeword = self.utils.encode_payload(expected_payload_eval)
            codeword_match = sum(1 for x, y in zip(decoded_codeword, expected_codeword) if int(x) == int(y))
            codeword_symbol_accuracy = float(codeword_match / len(expected_codeword)) if expected_codeword else 0.0
            expected_payload_bits = self._payload_to_net_bits(int(expected_payload_eval))
            payload_match = bool(decoded_payload_bits == expected_payload_bits)
            payload_bit_accuracy = self._bit_accuracy(result["decoded_payload"], expected_payload_eval)
            bit_match_rate = self._bit_match_rate(expected_payload_bits, decoded_payload_bits)
        else:
            expected_payload_bits = ""
            payload_match = None
            payload_bit_accuracy = None
            bit_match_rate = None
            codeword_symbol_accuracy = 0.0

        blind_score = float(result["z_score"])
        blind_p_value = float(result["p_value"])
        expected_score = (
            float(result["expected_z_score"])
            if "expected_z_score" in result
            else None
        )
        expected_p_value = (
            float(result["expected_p_value"])
            if "expected_p_value" in result
            else None
        )

        # Presence detection and payload decoding are different questions.
        # When the expected payload is known, decide watermark presence against
        # that fixed codeword rather than the decoded argmax path; otherwise
        # fall back to the blind decoded-path score.
        decision_score = expected_score if detection_mode == "verification" else blind_score
        decision_p_value = expected_p_value if detection_mode == "verification" else blind_p_value
        if decision_score is None:
            decision_score = blind_score
            decision_p_value = blind_p_value
        decision_threshold = blind_threshold if detection_mode == "blind" else float(self.config.z_threshold)
        is_watermarked = (
            bool(decision_score >= decision_threshold)
            if detection_mode == "blind"
            else bool(decision_score > decision_threshold)
        )
        detection_time_sec = float(time.perf_counter() - t0)

        out = {
            "is_watermarked": bool(is_watermarked),
            "score": float(decision_score),
            "threshold": float(decision_threshold),
            "detection_mode": detection_mode,
            "blind_score": float(blind_score),
            "blind_threshold": float(blind_threshold),
            "blind_is_watermarked": bool(blind_score >= blind_threshold),
            "verification_is_watermarked": (
                None
                if expected_score is None
                else bool(expected_score > self.config.z_threshold)
            ),
            "decision_z_score": float(decision_score),
            "decision_p_value": float(decision_p_value),
            "blind_z_score": float(blind_score),
            "blind_p_value": float(blind_p_value),
            "expected_bits": expected_payload_bits,
            "extracted_bits": decoded_payload_bits,
            "bit_match_rate": bit_match_rate,
            "detection_time_sec": detection_time_sec,
            "detection_time": detection_time_sec,
            "z_score": float(decision_score),
            "p_value": float(decision_p_value),
            "num_scored_tokens": int(result["num_scored_tokens"]),
            "token_count": token_count,
            "embedded_bits": embedded_bits,
            "embedding_rate": embedding_rate,
            "decoded_payload_bits": decoded_payload_bits,
            "decoded_payload_bits_full": self._payload_to_bits(int(result["decoded_payload"])),
            # Automatic decoding-quality metrics against expected net bits.
            "expected_payload_bits": expected_payload_bits,
            "payload_match": payload_match,
            "payload_bit_accuracy": payload_bit_accuracy,
            "codeword_symbol_accuracy": codeword_symbol_accuracy,
            # Keep blind decoded-path stats for debugging / analysis.
            "decoded_z_score": blind_score,
            "decoded_p_value": blind_p_value,
            "expected_z_score": float("nan") if expected_score is None else expected_score,
            "expected_p_value": float("nan") if expected_p_value is None else expected_p_value,
        }
        if profile_decode and "decode_profile" in result:
            decode_profile = dict(result["decode_profile"])
            decode_profile["outer_token_count_sec"] = token_count_sec
            decode_profile["outer_total_detect_sec"] = detection_time_sec
            out["decode_profile"] = decode_profile
        return out if return_dict else (out["is_watermarked"], out["score"])
