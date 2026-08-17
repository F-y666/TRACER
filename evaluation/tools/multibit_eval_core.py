from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from statistics import mean
from typing import Any, Iterable, Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation.dataset import (
    DATASET_SPECS,
    PROMPTED_GENERATION_DATASETS,
    build_dataset,
    resolve_dataset_defaults,
)
from evaluation.tools.success_rate_calculator import (
    DynamicThresholdSuccessRateCalculator,
    FundamentalSuccessRateCalculator,
)
from evaluation.tools.text_editor import (
    BackTranslationTextEditor,
    CopyPasteTextEditor,
    GPTParaphraser,
    LocalLLMParaphraser,
    PureCopyPasteTextEditor,
    PureSynonymSubstitution,
    PureWordAddition,
    PureWordDeletion,
    SynonymSubstitution,
    TruncatePromptTextEditor,
    TruncatePromptTokenTextEditor,
    WordAddition,
    WordDeletion,
)
from utils.net_secret import (
    DEFAULT_NET_SECRET_SEED,
    chunk_bitstring_to_ints,
    deterministic_bitstring,
    get_net_secret_seed,
)
from utils.transformers_config import TransformersConfig
from watermark.auto_watermark import AutoWatermark


TARGET_ALGORITHMS = (
    "ACArithmetic",
    "SegmentWM",
    "MPAC",
    "BalanceMark",
    "WaterMod",
)


DEFAULT_GPT_PARAPHRASE_MODEL = os.getenv("MARKLLM_PARAPHRASE_OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_GPT_PARAPHRASE_PROMPT = (
    "Please paraphrase the following text while preserving its meaning, tone, and overall length as much as possible. "
    "Return only the rewritten text.\n\nText:\n"
)
DEFAULT_GPT_PARAPHRASE_SYSTEM_PROMPT = "You are a helpful assistant that rewrites text faithfully."


@dataclass
class EvalRunOutput:
    summary: dict[str, Any]
    run_dir: str
    records_path: str
    summary_path: str
    config_path: str


@dataclass
class SampleSecretRuntime:
    bits: str
    generation_kwargs: dict[str, Any]
    detect_kwargs: dict[str, Any]


def resolve_device(run_device: str) -> str:
    if run_device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("run_device must be one of: auto, cpu, cuda, mps")

    mps_available = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    if run_device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"

    if run_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    if run_device == "mps" and not mps_available:
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
    return run_device


def load_model(model_path: str, device: str):
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    elif device == "mps":
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
            ).to(device)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
            ).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
        ).to(device)
    model.eval()
    return model


def build_transformers_config(
    model,
    tokenizer,
    device: str,
    max_new_tokens: int,
    prompted_generation: bool,
):
    kwargs = {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": True,
    }

    if tokenizer.pad_token_id is not None:
        kwargs["pad_token_id"] = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        kwargs["eos_token_id"] = tokenizer.eos_token_id

    if not prompted_generation:
        kwargs["min_length"] = min(100, int(max_new_tokens))
        kwargs["no_repeat_ngram_size"] = 4

    return TransformersConfig(**kwargs)


def build_algorithm_load_kwargs(
    algorithm_name: str,
    task_name: str | None = None,
    delta: float | None = None,
    ac_k0: int | None = None,
    ac_kmax: int | None = None,
    ac_variant: str | None = None,
    ac_profile: str | None = None,
    ac_config_overrides: dict[str, Any] | None = None,
    net_secret_bit_length: int | None = None,
    net_secret_seed: str | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if net_secret_bit_length is not None:
        kwargs["net_secret_bit_length"] = int(net_secret_bit_length)
    if net_secret_seed is not None:
        kwargs["net_secret_seed"] = str(net_secret_seed)
    if delta is not None:
        if algorithm_name in {"SegmentWM", "MPAC", "BalanceMark", "WaterMod"}:
            kwargs["delta"] = float(delta)
        elif algorithm_name == "ANS":
            kwargs["fingerprint_delta"] = float(delta)
    if algorithm_name == "ACArithmetic":
        if ac_k0 is not None:
            kwargs["K0"] = int(ac_k0)
        if ac_kmax is not None:
            kwargs["Kmax"] = int(ac_kmax)
        if ac_variant is not None and str(ac_variant).strip():
            kwargs["ac_variant"] = str(ac_variant).strip()
        if ac_profile is not None and str(ac_profile).strip():
            kwargs["ac_profile"] = str(ac_profile).strip()
        if ac_config_overrides:
            kwargs.update(dict(ac_config_overrides))
        if task_name == "detectability":
            kwargs["extract_select_mode"] = "start0_only"
        elif task_name == "robustness":
            kwargs["extract_select_mode"] = "start0_then_best"
    return kwargs


def sync_backend(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_builtin(v) for v in value]
    if isinstance(value, tuple):
        return [to_builtin(v) for v in value]
    if isinstance(value, set):
        return [to_builtin(v) for v in sorted(value)]
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def coerce_bitstring(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        bits = value.strip()
        if bits.startswith("0b"):
            bits = bits[2:]
        if bits and all(ch in {"0", "1"} for ch in bits):
            return bits
        return ""
    if isinstance(value, Sequence):
        out = []
        for item in value:
            try:
                out.append("1" if int(item) else "0")
            except Exception:
                return ""
        return "".join(out)
    return ""


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _text_token_count(tokenizer: Any, text: str) -> int:
    """Count model tokens without adding generation-only special tokens."""

    if not text:
        return 0
    encoded = tokenizer(text, add_special_tokens=False)
    input_ids = encoded.get("input_ids", [])
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    return len(input_ids)


def _normalize_editor_specs(editor_specs: str | Iterable[str] | None) -> list[str]:
    if editor_specs is None:
        return []
    if isinstance(editor_specs, str):
        text = editor_specs.strip()
        if text == "" or text.lower() in {"none", "null"}:
            return []
        return [seg.strip() for seg in text.split(",") if seg.strip()]
    normalized = []
    for item in editor_specs:
        item_text = str(item).strip()
        if item_text:
            normalized.append(item_text)
    return normalized


def _parse_ratio_token(raw: str, default: float) -> float:
    if ":" not in raw:
        return float(default)
    _, ratio_text = raw.split(":", 1)
    return float(ratio_text.strip())


def build_text_editors(
    dataset_name: str,
    tokenizer,
    prompt_truncate_mode: str = "auto",
    editor_specs: str | Iterable[str] | None = None,
    attack_seed: int | None = None,
    generation_model: Any | None = None,
    device: str = "cpu",
) -> list[Any]:
    if prompt_truncate_mode not in {"auto", "none", "word", "token"}:
        raise ValueError("prompt_truncate_mode must be one of: auto, none, word, token")

    editors = []
    if prompt_truncate_mode == "auto":
        effective_mode = "word" if dataset_name in PROMPTED_GENERATION_DATASETS else "none"
    else:
        # Explicit user request should be honored regardless of dataset tag.
        effective_mode = prompt_truncate_mode

    if effective_mode == "word":
        editors.append(TruncatePromptTextEditor())
    elif effective_mode == "token":
        editors.append(TruncatePromptTokenTextEditor(tokenizer=tokenizer))
    elif effective_mode == "none":
        pass
    else:
        raise ValueError(f"Unsupported prompt_truncate_mode: {prompt_truncate_mode}")

    for raw_spec in _normalize_editor_specs(editor_specs):
        spec = raw_spec.strip()
        lower = spec.lower()
        normalized = lower.replace("-", "_").replace(" ", "_")
        if normalized in {"none", "null"}:
            continue
        if normalized in {"word_d", "word_delete"}:
            editors.append(WordDeletion(ratio=0.3, seed=attack_seed))
            continue
        if normalized in {"word_a", "word_add"}:
            editors.append(WordAddition(ratio=0.3, seed=attack_seed))
            continue
        if normalized in {"word_s", "synonym_replace"}:
            editors.append(SynonymSubstitution(ratio=0.5, seed=attack_seed))
            continue
        if normalized == "copy_paste":
            editors.append(CopyPasteTextEditor(ratio=0.3, seed=attack_seed))
            continue
        if normalized in {"word_d_pure", "word_delete_pure"}:
            editors.append(PureWordDeletion(ratio=0.3, seed=attack_seed))
            continue
        if normalized in {"word_a_pure", "word_add_pure"}:
            editors.append(PureWordAddition(ratio=0.3, seed=attack_seed))
            continue
        if normalized in {"word_s_pure", "synonym_replace_pure"}:
            editors.append(PureSynonymSubstitution(ratio=0.5, seed=attack_seed))
            continue
        if normalized == "copy_paste_pure":
            editors.append(PureCopyPasteTextEditor(ratio=0.3, seed=attack_seed))
            continue
        if normalized in {"translation", "back_translation"}:
            editors.append(BackTranslationTextEditor())
            continue
        if normalized == "paraphrasing":
            editors.append(
                GPTParaphraser(
                    openai_model=DEFAULT_GPT_PARAPHRASE_MODEL,
                    prompt=DEFAULT_GPT_PARAPHRASE_PROMPT,
                    system_content=DEFAULT_GPT_PARAPHRASE_SYSTEM_PROMPT,
                )
            )
            continue
        if normalized in {"local_paraphrasing", "local_paraphrase"}:
            if generation_model is None:
                raise ValueError("local_paraphrasing requires the loaded generation model")
            editors.append(
                LocalLLMParaphraser(
                    tokenizer=tokenizer,
                    model=generation_model,
                    device=device,
                )
            )
            continue
        if normalized.startswith(
            "word_delete_pure"
        ) or normalized.startswith("word_deletion_pure"):
            editors.append(
                PureWordDeletion(
                    ratio=_parse_ratio_token(spec, default=0.3),
                    seed=attack_seed,
                )
            )
            continue
        if normalized.startswith("word_add_pure"):
            editors.append(
                PureWordAddition(
                    ratio=_parse_ratio_token(spec, default=0.3),
                    seed=attack_seed,
                )
            )
            continue
        if normalized.startswith(
            "synonym_replace_pure"
        ) or normalized.startswith("synonym_substitution_pure"):
            editors.append(
                PureSynonymSubstitution(
                    ratio=_parse_ratio_token(spec, default=0.5),
                    seed=attack_seed,
                )
            )
            continue
        if normalized.startswith("copy_paste_pure"):
            editors.append(
                PureCopyPasteTextEditor(
                    ratio=_parse_ratio_token(spec, default=0.3),
                    seed=attack_seed,
                )
            )
            continue
        if normalized.startswith("word_deletion") or normalized.startswith("word_delete"):
            editors.append(WordDeletion(ratio=_parse_ratio_token(spec, default=0.3), seed=attack_seed))
            continue
        if normalized.startswith("word_add"):
            editors.append(WordAddition(ratio=_parse_ratio_token(spec, default=0.3), seed=attack_seed))
            continue
        if normalized.startswith("synonym_substitution") or normalized.startswith("synonym_replace"):
            editors.append(SynonymSubstitution(ratio=_parse_ratio_token(spec, default=0.5), seed=attack_seed))
            continue
        if normalized.startswith("copy_paste"):
            editors.append(CopyPasteTextEditor(ratio=_parse_ratio_token(spec, default=0.3), seed=attack_seed))
            continue
        if normalized in {"truncate_prompt_word", "truncate_prompt"}:
            editors.append(TruncatePromptTextEditor())
            continue
        if normalized == "truncate_prompt_token":
            editors.append(TruncatePromptTokenTextEditor(tokenizer=tokenizer))
            continue
        raise ValueError(
            f"Unsupported text editor spec: {spec}. "
            "Supported examples: word_delete_pure:0.3, word_add_pure:0.3, "
            "synonym_replace_pure:0.5, copy_paste_pure:0.3, "
            "word_delete:0.3, word_add:0.3, synonym_replace:0.5, "
            "copy_paste:0.3, back_translation, paraphrasing, local_paraphrasing, "
            "truncate_prompt_word, truncate_prompt_token."
        )
    return editors


def apply_text_editors(text: str, prompt: str, editors: list[Any]) -> str:
    edited = text
    for editor in editors:
        edited = editor.edit(edited, prompt)
    return edited


def apply_completion_text_editors(
    text: str,
    prompt: str,
    editors: list[Any],
) -> str:
    """Apply attacks to the generated continuation while preserving prompt."""
    if prompt and text.startswith(prompt):
        continuation = text[len(prompt):]
        return prompt + apply_text_editors(continuation, prompt, editors)
    return apply_text_editors(text, prompt, editors)


def get_embedded_bits_from_watermark(watermark) -> str:
    cfg = watermark.config

    if hasattr(cfg, "secret_bits"):
        bits = getattr(cfg, "secret_bits")
        try:
            return "".join("1" if int(x) else "0" for x in bits)
        except Exception:
            pass

    if hasattr(cfg, "payload_bits"):
        bits = coerce_bitstring(getattr(cfg, "payload_bits"))
        if bits:
            return bits

    if hasattr(cfg, "message_bits"):
        bits = coerce_bitstring(getattr(cfg, "message_bits"))
        if bits:
            return bits

    if hasattr(cfg, "message"):
        message = getattr(cfg, "message")
        bits = coerce_bitstring(message)
        if bits:
            return bits
        if isinstance(message, Sequence) and hasattr(cfg, "message_code_len"):
            width = int(getattr(cfg, "message_code_len"))
            out = []
            for item in message:
                out.append(format(int(item), f"0{width}b"))
            return "".join(out)

    return ""


def _compact_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): to_builtin(value)
        for key, value in mapping.items()
        if value is not None
    }


def _pretty_json_dumps(value: Any) -> str:
    return json.dumps(to_builtin(value), ensure_ascii=False, indent=2, sort_keys=True)


def _extract_algorithm_effective_config(watermark, algorithm_name: str) -> dict[str, Any]:
    cfg = getattr(watermark, "config", None)
    if cfg is None:
        return {}

    if algorithm_name == "LASER":
        return _compact_mapping(
            {
                "field_prime": getattr(cfg, "field_prime", None),
                "block_bytes": getattr(cfg, "block_bytes", None),
                "threshold": getattr(cfg, "threshold", None),
                "shares_per_block": getattr(cfg, "shares_per_block", None),
                "support_threshold": getattr(cfg, "support_threshold", None),
                "sharing_mode": getattr(cfg, "sharing_mode", None),
                "tag_bytes": getattr(cfg, "tag_bytes", None),
                "detached_tag_bytes": getattr(cfg, "detached_tag_bytes", None),
                "outer_parity_symbols": getattr(cfg, "outer_parity_symbols", None),
                "packed_privacy_symbols": getattr(
                    cfg, "packed_privacy_symbols", None
                ),
                "packed_share_count": getattr(cfg, "packed_share_count", None),
                "packed_redundancy_shares": getattr(
                    cfg, "packed_redundancy_shares", None
                ),
                "packed_support_threshold": getattr(
                    cfg, "packed_support_threshold", None
                ),
                "max_interpolation_trials": getattr(cfg, "max_interpolation_trials", None),
                "generation_prompt_mode": getattr(
                    cfg, "generation_prompt_mode", None
                ),
                "capacity_expansion_enabled": getattr(
                    cfg, "capacity_expansion_enabled", None
                ),
                "capacity_expansion_target_carriers": getattr(
                    cfg, "capacity_expansion_target_carriers", None
                ),
                "capacity_expansion_max_attempts": getattr(
                    cfg, "capacity_expansion_max_attempts", None
                ),
                "capacity_expansion_progress_attempts": getattr(
                    cfg, "capacity_expansion_progress_attempts", None
                ),
                "capacity_expansion_candidates_per_sentence": getattr(
                    cfg, "capacity_expansion_candidates_per_sentence", None
                ),
                "capacity_expansion_sentence_smatch_threshold": getattr(
                    cfg, "capacity_expansion_sentence_smatch_threshold", None
                ),
                "capacity_expansion_blocked_families": sorted(
                    getattr(cfg, "capacity_expansion_blocked_families", set())
                ),
                "capacity_expansion_length_tolerance": getattr(
                    cfg, "capacity_expansion_length_tolerance", None
                ),
                "capacity_expansion_sentence_tolerance": getattr(
                    cfg, "capacity_expansion_sentence_tolerance", None
                ),
                "graph_backend": getattr(cfg, "graph_backend", None),
                "amr_semantic_threshold": getattr(
                    cfg, "amr_semantic_threshold", None
                ),
                "amr_carrier_threshold": getattr(
                    cfg, "amr_carrier_threshold", None
                ),
                "amr_detection_document_smatch": getattr(
                    cfg, "amr_detection_document_smatch", None
                ),
            }
        )

    if algorithm_name == "ANS":
        return _compact_mapping(
            {
                "payload_length": getattr(cfg, "payload_length", None),
                "block_bits": getattr(cfg, "block_bits", None),
                "check_bits": getattr(cfg, "check_bits", None),
                "outer_code_scheme": getattr(
                    cfg, "outer_code_scheme", None
                ),
                "symbol_count": getattr(cfg, "symbol_count", None),
                "frequencies": getattr(cfg, "frequencies", None),
                "labels_per_token": getattr(cfg, "labels_per_token", None),
                "decoder_mode": getattr(cfg, "decoder_mode", None),
                "footer_tag_bits": getattr(cfg, "footer_tag_bits", None),
                "terminal_hard_body": getattr(
                    cfg, "terminal_hard_body", None
                ),
                "sparse_schedule_enabled": getattr(
                    cfg, "sparse_schedule_enabled", None
                ),
                "target_completion_tokens": getattr(
                    cfg, "target_completion_tokens", None
                ),
                "sparse_constrained_greedy": getattr(
                    cfg, "sparse_constrained_greedy", None
                ),
                "sparse_schedule_nonce": getattr(
                    cfg, "sparse_schedule_nonce", None
                ),
                "robust_framing_enabled": getattr(
                    cfg, "robust_framing_enabled", None
                ),
                "robust_framing_version": getattr(
                    cfg, "robust_framing_version", None
                ),
                "robust_outer_profile": getattr(
                    cfg, "robust_outer_profile", None
                ),
                "robust_codeword_symbols": getattr(
                    cfg, "robust_codeword_symbols", None
                ),
                "highrate_outer_codeword_symbols": getattr(
                    cfg, "highrate_outer_codeword_symbols", None
                ),
                "highrate_carrier_symbol_count": getattr(
                    cfg, "highrate_carrier_symbol_count", None
                ),
                "robust_frame_tag_bits": getattr(
                    cfg, "robust_frame_tag_bits", None
                ),
                "robust_frame_max_edits": getattr(
                    cfg, "robust_frame_max_edits", None
                ),
                "robust_frame_search_radius": getattr(
                    cfg, "robust_frame_search_radius", None
                ),
                "robust_frame_nonce": getattr(
                    cfg, "robust_frame_nonce", None
                ),
                "robust_joint_decode_enabled": getattr(
                    cfg, "robust_joint_decode_enabled", None
                ),
                "robust_frame_candidate_limit": getattr(
                    cfg, "robust_frame_candidate_limit", None
                ),
                "robust_joint_min_extra_support": getattr(
                    cfg, "robust_joint_min_extra_support", None
                ),
                "robust_joint_max_hypotheses": getattr(
                    cfg, "robust_joint_max_hypotheses", None
                ),
                "free_top_k": getattr(cfg, "free_top_k", None),
                "prompt_unicode_normalization": getattr(
                    cfg, "prompt_unicode_normalization", None
                ),
                "quality_guard_enabled": getattr(
                    cfg, "quality_guard_enabled", None
                ),
                "quality_guard_language": getattr(
                    cfg, "quality_guard_language", None
                ),
                "quality_guard_max_top_k": getattr(
                    cfg, "quality_guard_max_top_k", None
                ),
                "quality_guard_free_fallback_top_k": getattr(
                    cfg,
                    "quality_guard_free_fallback_top_k",
                    None,
                ),
                "constrained_lookahead_enabled": getattr(
                    cfg, "constrained_lookahead_enabled", None
                ),
                "constrained_lookahead_candidates": getattr(
                    cfg, "constrained_lookahead_candidates", None
                ),
                "constrained_lookahead_weight": getattr(
                    cfg, "constrained_lookahead_weight", None
                ),
                "max_trellis_paths": getattr(
                    cfg, "max_trellis_paths", None
                ),
                "fingerprint_enabled": getattr(cfg, "fingerprint_enabled", None),
                "fingerprint_green_fraction": getattr(
                    cfg, "fingerprint_green_fraction", None
                ),
                "fingerprint_delta": getattr(cfg, "fingerprint_delta", None),
                "fingerprint_threshold": getattr(
                    cfg, "fingerprint_threshold", None
                ),
                "document_fingerprint_threshold": getattr(
                    cfg, "document_fingerprint_threshold", None
                ),
                "fingerprint_margin": getattr(cfg, "fingerprint_margin", None),
                "max_robust_edits": getattr(cfg, "max_robust_edits", None),
                "boundary_search_radius": getattr(
                    cfg, "boundary_search_radius", None
                ),
                "min_detected_fraction": getattr(
                    cfg, "min_detected_fraction", None
                ),
            }
        )

    if algorithm_name == "MPAC":
        return _compact_mapping(
            {
                "message_length": getattr(cfg, "message_length", None),
                "code_length": getattr(cfg, "code_length", None),
                "base": getattr(cfg, "base", None),
                "converted_message_length": getattr(cfg, "converted_message_length", None),
                "gamma": getattr(cfg, "gamma", None),
                "delta": getattr(cfg, "delta", None),
                "z_threshold": getattr(cfg, "z_threshold", None),
            }
        )

    if algorithm_name == "WaterMod":
        return _compact_mapping(
            {
                "b": getattr(cfg, "b", None),
                "k": getattr(cfg, "k", None),
                "b_tilde": getattr(cfg, "b_tilde", None),
                "message_base": getattr(cfg, "message_base", None),
                "prefix_length": getattr(cfg, "prefix_length", None),
                "f_scheme": getattr(cfg, "f_scheme", None),
                "delta": getattr(cfg, "delta", None),
                "z_threshold": getattr(cfg, "z_threshold", None),
            }
        )

    if algorithm_name == "BalanceMark":
        return _compact_mapping(
            {
                "message_code_len": getattr(cfg, "message_code_len", None),
                "encode_ratio": getattr(cfg, "encode_ratio", None),
                "encode_len": getattr(cfg, "encode_len", None),
                "effective_message_code_len": getattr(cfg, "effective_message_code_len", None),
                "effective_encode_ratio": getattr(cfg, "effective_encode_ratio", None),
                "effective_encode_len": getattr(cfg, "effective_encode_len", None),
                "message_capacity_tokens": getattr(cfg, "message_capacity_tokens", None),
                "decode_batch_size": getattr(cfg, "decode_batch_size", None),
                "random_permutation_num": getattr(cfg, "random_permutation_num", None),
            }
        )

    if algorithm_name == "SegmentWM":
        return _compact_mapping(
            {
                "segment_bit": getattr(cfg, "segment_bit", None),
                "segments_num": getattr(cfg, "segments_num", None),
                "gf_segments_num": getattr(cfg, "gf_segments_num", None),
                "payload_bitwidth": getattr(cfg, "payload_bitwidth", None),
                "net_secret_padding_bits": getattr(cfg, "net_secret_padding_bits", None),
                "decode_backend": getattr(cfg, "decode_backend", None),
                "decode_device": getattr(cfg, "decode_device", None),
            }
        )

    if algorithm_name == "ACArithmetic":
        frame_data_bits = getattr(cfg, "frame_data_bits", None)
        frame_data_bits_requested = getattr(cfg, "frame_data_bits_requested", None)
        ecc_effective_scheme = getattr(cfg, "ecc_effective_scheme", getattr(cfg, "ecc_scheme", None))
        return _compact_mapping(
            {
                "ac_variant": getattr(cfg, "ac_effective_variant", getattr(cfg, "ac_variant", None)),
                "ac_profile": getattr(cfg, "ac_effective_profile", getattr(cfg, "ac_profile", None)),
                "ac_robust_ablation": getattr(cfg, "ac_robust_ablation", None),
                "replica_count": getattr(cfg, "replica_count_effective", getattr(cfg, "replica_count", None)),
                "payload_bits_length": len(getattr(cfg, "secret_bits", [])) if hasattr(cfg, "secret_bits") else None,
                "M": getattr(cfg, "M", None),
                "K0": getattr(cfg, "K0", None),
                "Kmax": getattr(cfg, "Kmax", None),
                "bucket_sampling_strategy": getattr(cfg, "bucket_sampling_strategy", None),
                "ac_prob_mode": getattr(cfg, "ac_prob_mode", None),
                "ac_fixed_lambda": getattr(cfg, "ac_fixed_lambda", None),
                "bucket_top_p": getattr(cfg, "bucket_top_p", None),
                "bucket_top_p_min_bucket_candidates": getattr(cfg, "bucket_top_p_min_bucket_candidates", None),
                "bucket_top_p_max_k": getattr(cfg, "bucket_top_p_max_k", None),
                "min_length": getattr(cfg, "min_length", getattr(getattr(cfg, "gen_kwargs", {}), "get", lambda *_: None)("min_length")),
                "frame_data_bits": frame_data_bits,
                "frame_data_bits_requested": frame_data_bits_requested if frame_data_bits_requested != frame_data_bits else None,
                "frame_sync_bits": getattr(cfg, "frame_sync_bits", None),
                "frame_tag_bits": getattr(cfg, "frame_tag_bits", None),
                "ecc_scheme": ecc_effective_scheme,
                "ecc_requested_scheme": getattr(cfg, "ecc_requested_scheme", getattr(cfg, "ecc_scheme", None))
                if getattr(cfg, "ecc_requested_scheme", getattr(cfg, "ecc_scheme", None)) != ecc_effective_scheme
                else None,
                "ecc_repetition": getattr(cfg, "ecc_repetition", None),
                "ecc_symbol_bits": getattr(cfg, "ecc_symbol_bits_effective", None),
                "ecc_parity_symbols": getattr(cfg, "ecc_parity_symbols", None),
                "ecc_payload_symbols": getattr(cfg, "ecc_payload_symbols", None),
                "ecc_codeword_symbols": getattr(cfg, "ecc_codeword_symbols", None),
                "slot_count": getattr(cfg, "slot_count_effective", None),
                "slot_bit_length": getattr(cfg, "slot_bit_length_effective", None),
                "slot_tag_bits": getattr(cfg, "slot_tag_bits_effective", None),
                "segment_count": getattr(cfg, "segment_count_effective", None),
                "segment_bit_length": getattr(cfg, "segment_bit_length_effective", None),
                "segment_pilot_bits": getattr(cfg, "segment_pilot_bits_effective", None),
                "segment_check_bits": getattr(cfg, "segment_check_bits_effective", None),
                "segment_search_radius": getattr(cfg, "segment_search_radius", None),
                "segment_candidate_topk": getattr(cfg, "segment_candidate_topk", None),
                "segment_min_decode_symbols": getattr(cfg, "segment_min_decode_symbols", None),
                "segment_min_exact_segments": getattr(cfg, "segment_min_exact_segments", None),
                "segment_token_budget_slack": getattr(cfg, "segment_token_budget_slack", None),
                "segment_search_follow_cursor": getattr(cfg, "segment_search_follow_cursor", None),
                "segment_dp_exact_bonus": getattr(cfg, "segment_dp_exact_bonus", None),
                "block_count": getattr(cfg, "block_count_effective", None),
                "block_anchor_length": getattr(cfg, "block_anchor_length_effective", None),
                "block_payload_bit_length": getattr(cfg, "block_payload_bit_length_effective", None),
                "block_symbol_bits": getattr(cfg, "block_symbol_bits_effective", None),
                "block_local_crc_bits": getattr(cfg, "block_local_crc_bits_effective", None),
                "block_local_check_type": getattr(cfg, "block_local_check_type", None),
                "block_replicas": getattr(cfg, "block_replicas_effective", None),
                "anchor_min_match_ratio": getattr(cfg, "anchor_min_match_ratio", None),
                "anchor_candidate_topk": getattr(cfg, "anchor_candidate_topk", None),
                "block_decode_mode": getattr(cfg, "block_decode_mode", None),
                "use_cached_ids_for_clean_detect": getattr(cfg, "use_cached_ids_for_clean_detect", None),
                "interleave_enable": getattr(cfg, "interleave_enable", None),
                "extract_select_mode": getattr(cfg, "extract_select_mode", None),
            }
        )

    return {}


def _extract_algorithm_representation_summary(watermark, algorithm_name: str) -> dict[str, Any]:
    cfg = getattr(watermark, "config", None)
    if cfg is None:
        return {}

    net_secret_bit_length = getattr(cfg, "net_secret_bit_length", None)
    if net_secret_bit_length is None:
        net_secret_bit_length = getattr(getattr(cfg, "config_dict", {}), "get", lambda *_: None)("net_secret_bit_length")

    input_info = _compact_mapping(
        {
            "net_secret_bit_length": net_secret_bit_length,
        }
    )
    internal_representation: dict[str, Any] = {}
    human_readable: list[str] = []

    if algorithm_name == "MPAC":
        message_length = getattr(cfg, "message_length", None)
        base = getattr(cfg, "base", None)
        converted_message_length = getattr(cfg, "converted_message_length", None)
        internal_representation = _compact_mapping(
            {
                "message_length": message_length,
                "base": base,
                "converted_message_length": converted_message_length,
            }
        )
        if message_length is not None:
            human_readable.append(
                f"{int(message_length)} 个净比特先作为长度为 {int(message_length)} 的二进制消息处理"
            )
        if base is not None and converted_message_length is not None:
            human_readable.append(
                f"随后按 {int(base)} 进制重编码为 {int(converted_message_length)} 个内部符号"
            )

    elif algorithm_name == "WaterMod":
        b = getattr(cfg, "b", None)
        k = getattr(cfg, "k", None)
        b_tilde = getattr(cfg, "b_tilde", None)
        internal_representation = _compact_mapping(
            {
                "b": b,
                "k": k,
                "b_tilde": b_tilde,
            }
        )
        if b is not None:
            human_readable.append(f"{int(b)} 个净比特对应 b={int(b)}")
        if k is not None and b_tilde is not None:
            human_readable.append(
                f"随后映射为 {int(b_tilde)} 个 {int(k)} 进制内部符号"
            )

    elif algorithm_name == "BalanceMark":
        message_code_len = getattr(cfg, "message_code_len", None)
        raw_message = getattr(cfg, "message", None)
        message_block_count = len(raw_message) if isinstance(raw_message, Sequence) else None
        internal_representation = _compact_mapping(
            {
                "message_code_len": message_code_len,
                "message_block_count": message_block_count,
            }
        )
        if message_code_len is not None:
            human_readable.append(
                f"{int(net_secret_bit_length)} 个净比特按 {int(message_code_len)} bit 一组切分"
                if net_secret_bit_length is not None
                else f"净比特按 {int(message_code_len)} bit 一组切分"
            )
        if message_block_count is not None:
            human_readable.append(
                f"当前映射为 {int(message_block_count)} 个内部 message id"
            )

    elif algorithm_name == "SegmentWM":
        segment_bit = getattr(cfg, "segment_bit", None)
        segments_num = getattr(cfg, "segments_num", None)
        gf_segments_num = getattr(cfg, "gf_segments_num", None)
        payload_bitwidth = getattr(cfg, "payload_bitwidth", None)
        net_secret_padding_bits = getattr(cfg, "net_secret_padding_bits", None)
        internal_representation = _compact_mapping(
            {
                "segment_bit": segment_bit,
                "segments_num": segments_num,
                "gf_segments_num": gf_segments_num,
                "payload_bitwidth": payload_bitwidth,
                "net_secret_padding_bits": net_secret_padding_bits,
            }
        )
        if segment_bit is not None and segments_num is not None:
            bit_prefix = (
                f"{int(net_secret_bit_length)} 个净比特"
                if net_secret_bit_length is not None
                else "净比特"
            )
            human_readable.append(
                f"{bit_prefix}按每段 {int(segment_bit)} bit 切分为 {int(segments_num)} 个内部符号"
            )
        if gf_segments_num is not None:
            human_readable.append(f"随后扩展为 RS 码长 {int(gf_segments_num)}")
        if net_secret_padding_bits not in (None, 0):
            human_readable.append(
                f"为对齐符号宽度，额外补了 {int(net_secret_padding_bits)} 个 padding bit"
            )

    elif algorithm_name == "ACArithmetic":
        ac_variant = getattr(cfg, "ac_effective_variant", getattr(cfg, "ac_variant", None))
        ac_profile = getattr(cfg, "ac_effective_profile", getattr(cfg, "ac_profile", None))
        replica_count = getattr(cfg, "replica_count_effective", getattr(cfg, "replica_count", None))
        payload_bits_length = len(getattr(cfg, "secret_bits", [])) if hasattr(cfg, "secret_bits") else None
        frame_data_bits = getattr(cfg, "frame_data_bits", None)
        frame_data_bits_requested = getattr(cfg, "frame_data_bits_requested", None)
        frame_sync_bits = getattr(cfg, "frame_sync_bits", None)
        frame_tag_bits = getattr(cfg, "frame_tag_bits", None)
        ecc_scheme = getattr(cfg, "ecc_effective_scheme", getattr(cfg, "ecc_scheme", None))
        ecc_requested_scheme = getattr(cfg, "ecc_requested_scheme", getattr(cfg, "ecc_scheme", None))
        ecc_repetition = getattr(cfg, "ecc_repetition", None)
        ecc_symbol_bits = getattr(cfg, "ecc_symbol_bits_effective", None)
        ecc_parity_symbols = getattr(cfg, "ecc_parity_symbols", None)
        ecc_payload_symbols = getattr(cfg, "ecc_payload_symbols", None)
        ecc_codeword_symbols = getattr(cfg, "ecc_codeword_symbols", None)
        slot_count = getattr(cfg, "slot_count_effective", None)
        slot_bit_length = getattr(cfg, "slot_bit_length_effective", None)
        slot_tag_bits = getattr(cfg, "slot_tag_bits_effective", getattr(cfg, "slot_tag_bits", None))
        segment_count = getattr(cfg, "segment_count_effective", None)
        segment_bit_length = getattr(cfg, "segment_bit_length_effective", None)
        segment_pilot_bits = getattr(cfg, "segment_pilot_bits_effective", getattr(cfg, "segment_pilot_bits", None))
        segment_check_bits = getattr(cfg, "segment_check_bits_effective", getattr(cfg, "segment_check_bits", None))
        segment_replicas = getattr(cfg, "segment_replicas_effective", getattr(cfg, "segment_replicas", None))
        block_count = getattr(cfg, "block_count_effective", None)
        block_anchor_length = getattr(cfg, "block_anchor_length_effective", None)
        block_payload_bit_length = getattr(cfg, "block_payload_bit_length_effective", None)
        block_local_crc_bits = getattr(cfg, "block_local_crc_bits_effective", getattr(cfg, "block_local_crc_bits", None))
        block_replicas = getattr(cfg, "block_replicas_effective", getattr(cfg, "block_replicas", None))
        internal_representation = _compact_mapping(
            {
                "ac_variant": ac_variant,
                "ac_profile": ac_profile,
                "replica_count": replica_count,
                "payload_bits_length": payload_bits_length,
                "M": getattr(cfg, "M", None),
                "frame_data_bits": frame_data_bits,
                "frame_data_bits_requested": frame_data_bits_requested if frame_data_bits_requested != frame_data_bits else None,
                "frame_sync_bits": frame_sync_bits,
                "frame_tag_bits": frame_tag_bits,
                "ecc_scheme": ecc_scheme,
                "ecc_repetition": ecc_repetition,
                "ecc_symbol_bits": ecc_symbol_bits,
                "ecc_parity_symbols": ecc_parity_symbols,
                "ecc_payload_symbols": ecc_payload_symbols,
                "ecc_codeword_symbols": ecc_codeword_symbols,
                "slot_count": slot_count,
                "slot_bit_length": slot_bit_length,
                "slot_tag_bits": slot_tag_bits,
                "segment_count": segment_count,
                "segment_bit_length": segment_bit_length,
                "segment_pilot_bits": segment_pilot_bits,
                "segment_check_bits": segment_check_bits,
                "segment_replicas": segment_replicas,
                "block_count": block_count,
                "block_anchor_length": block_anchor_length,
                "block_payload_bit_length": block_payload_bit_length,
                "block_local_crc_bits": block_local_crc_bits,
                "block_replicas": block_replicas,
                "extract_select_mode": getattr(cfg, "extract_select_mode", None),
            }
        )
        if payload_bits_length is not None:
            human_readable.append(
                f"{int(payload_bits_length)} 个净比特先进入 ECC 与交织层"
            )
        if ac_variant is not None:
            if ac_profile is not None and str(ac_profile) not in {"", "auto"}:
                human_readable.append(f"当前 AC 变体为 {str(ac_variant)}.{str(ac_profile)}")
            else:
                human_readable.append(f"当前 AC 变体为 {str(ac_variant)}")
        if str(ac_profile) == "short16_v4_robustpair":
            if segment_count is not None and segment_bit_length is not None:
                human_readable.append(
                    f"随后拆成 {int(segment_count)} 个 AC replica segment，每段协议长度 {int(segment_bit_length)} bit"
                )
            if segment_pilot_bits is not None and segment_check_bits is not None:
                human_readable.append(
                    f"每段携带 {int(segment_pilot_bits)} bit pilot、{int(segment_check_bits)} bit local check"
                )
            if segment_replicas is not None:
                human_readable.append(
                    f"每个逻辑 symbol 采用 {int(segment_replicas)} 个物理 segment 副本，检测端会先做 replica 融合"
                )
        elif str(ac_profile) == "short16_v4_segmented":
            if segment_count is not None and segment_bit_length is not None:
                human_readable.append(
                    f"随后拆成 {int(segment_count)} 个独立 AC segment，每段协议长度 {int(segment_bit_length)} bit"
                )
            if segment_pilot_bits is not None and segment_check_bits is not None:
                human_readable.append(
                    f"每段携带 {int(segment_pilot_bits)} bit pilot、{int(segment_check_bits)} bit local check"
                )
        elif str(ac_profile) == "short16_v5_syncblock":
            if block_count is not None and block_anchor_length is not None and block_payload_bit_length is not None:
                human_readable.append(
                    f"随后拆成 {int(block_count)} 个 sync block，每块先发 {int(block_anchor_length)} token anchor，再发长度 {int(block_payload_bit_length)} bit 的短 AC payload"
                )
            if block_local_crc_bits is not None:
                human_readable.append(
                    f"每个 payload block 自带 {int(block_local_crc_bits)} bit local CRC/check"
                )
            if block_replicas is not None:
                human_readable.append(
                    f"每个逻辑 GF16 symbol 当前使用 {int(block_replicas)} 个远距 replica block"
                )
        elif str(ac_profile) == "short16_v3_del10":
            if frame_data_bits is not None:
                if frame_data_bits_requested is not None and int(frame_data_bits_requested) != int(frame_data_bits):
                    human_readable.append(
                        f"由于当前消息较短，frame data 区从请求的 {int(frame_data_bits_requested)} bit 自动收缩到 {int(frame_data_bits)} bit"
                    )
                else:
                    human_readable.append(
                        f"随后按每个 slot {int(frame_data_bits)} bit 的协议长度切分"
                    )
            if slot_tag_bits is not None:
                human_readable.append(
                    f"每个 slot 内部携带 {int(slot_tag_bits)} bit keyed tag"
                )
            if slot_count is not None:
                human_readable.append(
                    f"当前 payload 被展开为 {int(slot_count)} 个短 slot"
                )
        else:
            if frame_data_bits is not None:
                if frame_data_bits_requested is not None and int(frame_data_bits_requested) != int(frame_data_bits):
                    human_readable.append(
                        f"由于当前消息较短，frame data 区从请求的 {int(frame_data_bits_requested)} bit 自动收缩到 {int(frame_data_bits)} bit"
                    )
                else:
                    human_readable.append(
                        f"随后按每帧 {int(frame_data_bits)} bit 的 data 区切分为固定长度 AC frame"
                    )
            if frame_sync_bits is not None and frame_tag_bits is not None:
                human_readable.append(
                    f"每帧额外携带 {int(frame_sync_bits)} bit sync 和 {int(frame_tag_bits)} bit tag"
                )
            if replica_count is not None and int(replica_count) > 1:
                human_readable.append(
                    f"当前 payload 以 {int(replica_count)} 个完整副本顺序嵌入"
                )
        if ecc_scheme is not None:
            if ecc_scheme == "repeat" and ecc_repetition is not None:
                human_readable.append(
                    f"当前 ECC 为 repetition code，重复次数为 {int(ecc_repetition)}"
                )
            elif ecc_scheme == "rs" and ecc_symbol_bits is not None and ecc_payload_symbols is not None and ecc_codeword_symbols is not None:
                human_readable.append(
                    f"当前 ECC 为 RS，符号宽度 {int(ecc_symbol_bits)} bit，payload/codeword symbol 数为 {int(ecc_payload_symbols)}/{int(ecc_codeword_symbols)}"
                )
            else:
                human_readable.append(
                    f"当前 ECC 方案为 {str(ecc_scheme)}"
                )
        if ecc_requested_scheme is not None and ecc_requested_scheme != ecc_scheme:
            human_readable.append(
                f"配置请求的 ECC 方案是 {str(ecc_requested_scheme)}，当前自动选择到 {str(ecc_scheme)}"
            )
        if getattr(cfg, "extract_select_mode", None) is not None:
            human_readable.append(
                f"检测起点选择策略为 {str(getattr(cfg, 'extract_select_mode'))}"
            )

    return {
        "input": input_info,
        "internal_representation": internal_representation,
        "human_readable": human_readable,
    }


def extract_expected_bits(detect_result: dict[str, Any], fallback_bits: str) -> str:
    for key in (
        "expected_bits",
        "expected_payload_bits",
        "provided_expected_payload_bits",
    ):
        bits = coerce_bitstring(detect_result.get(key))
        if bits:
            return bits
    return fallback_bits


def extract_extracted_bits(detect_result: dict[str, Any]) -> str:
    for key in (
        "attempted_bits",
        "decoded_payload_bits",
        "extracted_bits",
        "payload_bits",
        "verified_extracted_bits",
        "extracted_message",
        "recovered_message_bits",
    ):
        bits = coerce_bitstring(detect_result.get(key))
        if bits:
            return bits
    return ""


def compute_bit_accuracy(
    detect_result: dict[str, Any],
    expected_bits: str,
    extracted_bits: str,
) -> float:
    for key in ("bit_match_rate", "payload_bit_accuracy", "bit_acc"):
        if key in detect_result and detect_result.get(key) is not None:
            return float(_safe_float(detect_result.get(key), default=0.0))

    if expected_bits == "":
        return 0.0
    matched = 0
    for idx, bit in enumerate(expected_bits):
        if idx < len(extracted_bits) and extracted_bits[idx] == bit:
            matched += 1
    return float(matched / len(expected_bits))


def compute_message_match(
    detect_result: dict[str, Any],
    expected_bits: str,
    extracted_bits: str,
) -> bool:
    for key in ("payload_match", "message_match", "payload_match_provided_expected"):
        if key in detect_result and detect_result.get(key) is not None:
            try:
                return bool(detect_result.get(key))
            except Exception:
                pass
    if expected_bits == "":
        return False
    return bool(extracted_bits == expected_bits)


def _extract_detect_debug_fields(
    prefix: str,
    detect_result: dict[str, Any],
    *,
    include_detailed: bool = True,
) -> dict[str, Any]:
    """Flatten detector output for persistence.

    Scalar outcome fields are always retained. Large per-window, per-anchor,
    and per-block traces are optional because they can make AC sample records
    hundreds of megabytes. Compact mode still keeps aggregate block-failure
    counts needed for routine robustness analysis.
    """
    out: dict[str, Any] = {}
    for key in (
        "extract_status",
        "failure_reason",
        "detection_mode",
        "score",
        "threshold",
        "blind_score",
        "blind_threshold",
        "z_score",
        "p_value",
        "decision_z_score",
        "document_fingerprint_score",
        "mean_block_fingerprint_score",
        "document_threshold",
        "decision_p_value",
        "blind_z_score",
        "blind_p_value",
        "verification_z_score",
        "decoded_z_score",
        "decoded_p_value",
        "expected_z_score",
        "expected_p_value",
        "blind_is_watermarked",
        "verification_is_watermarked",
        "blind_hit_count",
        "blind_margin_sum",
        "blind_margin_mean",
        "blind_margin_min",
        "blind_top1_count_mean",
        "blind_top1_count_min",
        "attempted_bits",
        "raw_recovered_bits",
        "verified_extracted_bits",
        "segment_exact_count",
        "segment_soft_count",
        "segment_selected_exact_count",
        "segment_selected_soft_count",
        "segment_accepted_count",
        "segment_empty_candidate_count",
        "symbol_observed_count",
        "symbol_conflict_count",
        "logical_exact_count",
        "logical_soft_agree_count",
        "path_score",
        "exact_block_count",
        "erasure_block_count",
        "exact_symbol_count",
        "erasure_symbol_count",
        "outer_decode_success",
        "outer_decode_status",
        "accepted_blocks",
        "total_blocks",
        "observed_codeword_blocks",
        "accepted_frames",
        "ambiguous_frames",
        "total_frames",
        "frame_symbols",
        "tested_frame_windows",
        "joint_decode_used",
        "joint_hypotheses",
        "joint_support",
        "candidate_frames",
        "detected_block_fraction",
        "detection_status",
        "candidate_count",
        "tested_candidates",
        "decoder_truncated",
        "footer_valid",
        "footer_tag_matches",
        "footer_tag_bits",
        "footer_tokens",
        "terminal_state",
        "detected_payload_length",
        "payload_required_for_detection",
        "num_tokens",
        "prompt_stripped",
        "payload_exact_match",
        "clean_or_attacked_mode",
        "prompt_stripped_length",
        "final_decision",
    ):
        if key in detect_result:
            out[f"{prefix}_{key}"] = detect_result.get(key)

    if include_detailed and "segment_empty_candidate_indices" in detect_result:
        out[f"{prefix}_segment_empty_candidate_indices_json"] = _json_dumps(
            detect_result.get("segment_empty_candidate_indices")
        )
    if include_detailed and "debug_summary" in detect_result:
        out[f"{prefix}_debug_summary_json"] = _json_dumps(detect_result.get("debug_summary"))
    if include_detailed and "window_results" in detect_result:
        out[f"{prefix}_window_results_json"] = _json_dumps(detect_result.get("window_results"))
    if include_detailed and "generation_segment_trace" in detect_result:
        out[f"{prefix}_generation_segment_trace_json"] = _json_dumps(
            detect_result.get("generation_segment_trace")
        )
    if include_detailed and "generation_debug_summary" in detect_result:
        out[f"{prefix}_generation_debug_summary_json"] = _json_dumps(
            detect_result.get("generation_debug_summary")
        )
    if include_detailed and "anchor_scan_results" in detect_result:
        out[f"{prefix}_anchor_scan_results_json"] = _json_dumps(detect_result.get("anchor_scan_results"))
    if include_detailed and "selected_anchor_path" in detect_result:
        out[f"{prefix}_selected_anchor_path_json"] = _json_dumps(detect_result.get("selected_anchor_path"))
    if "block_decode_results" in detect_result:
        if include_detailed:
            out[f"{prefix}_block_decode_results_json"] = _json_dumps(
                detect_result.get("block_decode_results")
            )
        out.update(
            _extract_block_decode_record_fields(
                prefix,
                detect_result.get("block_decode_results"),
                include_details=include_detailed,
            )
        )
    if include_detailed and "block_results" in detect_result:
        out[f"{prefix}_block_results_json"] = _json_dumps(
            detect_result.get("block_results")
        )
    if include_detailed and "symbol_aggregation" in detect_result:
        out[f"{prefix}_symbol_aggregation_json"] = _json_dumps(detect_result.get("symbol_aggregation"))
    if include_detailed and "outer_code_decode" in detect_result:
        out[f"{prefix}_outer_code_decode_json"] = _json_dumps(detect_result.get("outer_code_decode"))
    if include_detailed and "generation_block_trace" in detect_result:
        out[f"{prefix}_generation_block_trace_json"] = _json_dumps(detect_result.get("generation_block_trace"))
    return out


def _extract_block_decode_record_fields(
    prefix: str,
    block_decode_results: Any,
    *,
    include_details: bool = True,
) -> dict[str, Any]:
    if not isinstance(block_decode_results, list):
        return {}

    bad_block_indices: list[int] = []
    anchor_missing_indices: list[int] = []
    crc_fail_indices: list[int] = []
    weak_anchor_indices: list[int] = []
    fallback_indices: list[int] = []
    perfect_anchor_crc_fail_indices: list[int] = []
    bad_blocks: list[dict[str, Any]] = []

    for idx, result in enumerate(block_decode_results):
        if not isinstance(result, dict):
            continue
        local_check_ok = bool(result.get("local_check_ok") is True)
        if local_check_ok:
            continue

        block_index = result.get("expected_block_index", idx)
        try:
            block_index_int = int(block_index)
        except Exception:
            block_index_int = int(idx)
        bad_block_indices.append(block_index_int)

        selected_anchor = result.get("selected_anchor")
        block_decode = result.get("block_decode")
        anchor_score = _safe_float(result.get("anchor_score", 0.0), default=0.0)
        selected_score = 0.0
        layout_fallback_used = False
        selected_anchor_end = None
        selected_anchor_start = None
        if isinstance(selected_anchor, dict):
            selected_score = _safe_float(selected_anchor.get("score", anchor_score), default=anchor_score)
            layout_fallback_used = bool(selected_anchor.get("layout_fallback_used", False))
            selected_anchor_end = selected_anchor.get("end_token")
            selected_anchor_start = selected_anchor.get("start_token")
            if selected_score < 1.0:
                weak_anchor_indices.append(block_index_int)
            if layout_fallback_used:
                fallback_indices.append(block_index_int)
        else:
            anchor_missing_indices.append(block_index_int)

        has_block_decode = isinstance(block_decode, dict)
        tokens_consumed = None
        raw_payload_len = None
        expected_check_bits = None
        observed_check_bits = None
        if has_block_decode:
            crc_fail_indices.append(block_index_int)
            tokens_consumed = block_decode.get("tokens_consumed")
            raw_payload = block_decode.get("raw_payload_bits")
            raw_payload_len = len(raw_payload) if isinstance(raw_payload, str) else None
            expected_check_bits = block_decode.get("expected_check_bits")
            observed_check_bits = block_decode.get("observed_check_bits")
            if isinstance(selected_anchor, dict) and selected_score >= 1.0:
                perfect_anchor_crc_fail_indices.append(block_index_int)

        if include_details:
            bad_blocks.append(
                {
                    "block_index": block_index_int,
                    "logical_symbol_index": result.get("logical_symbol_index"),
                    "replica_index": result.get("replica_index"),
                    "nominal_center": result.get("nominal_center"),
                    "anchor_score": float(anchor_score),
                    "selected_anchor_score": float(selected_score),
                    "anchor_missing": bool(selected_anchor is None),
                    "layout_fallback_used": bool(layout_fallback_used),
                    "selected_anchor_start": selected_anchor_start,
                    "selected_anchor_end": selected_anchor_end,
                    "crc_or_check_failed": bool(has_block_decode),
                    "tokens_consumed": tokens_consumed,
                    "raw_payload_len": raw_payload_len,
                    "expected_check_bits": expected_check_bits,
                    "observed_check_bits": observed_check_bits,
                }
            )

    if not bad_block_indices:
        result = {
            f"{prefix}_decode_bad_block_count": 0,
            f"{prefix}_decode_bad_block_indices_json": "[]",
            f"{prefix}_decode_anchor_missing_count": 0,
            f"{prefix}_decode_crc_fail_count": 0,
            f"{prefix}_decode_weak_anchor_count": 0,
            f"{prefix}_decode_fallback_count": 0,
            f"{prefix}_decode_perfect_anchor_crc_fail_count": 0,
            f"{prefix}_decode_bad_blocks_json": "[]",
        }
        if include_details:
            return result
        return {key: value for key, value in result.items() if not key.endswith("_json")}

    result = {
        f"{prefix}_decode_bad_block_count": int(len(bad_block_indices)),
        f"{prefix}_decode_bad_block_indices_json": _json_dumps(bad_block_indices),
        f"{prefix}_decode_anchor_missing_count": int(len(anchor_missing_indices)),
        f"{prefix}_decode_anchor_missing_indices_json": _json_dumps(anchor_missing_indices),
        f"{prefix}_decode_crc_fail_count": int(len(crc_fail_indices)),
        f"{prefix}_decode_crc_fail_indices_json": _json_dumps(crc_fail_indices),
        f"{prefix}_decode_weak_anchor_count": int(len(weak_anchor_indices)),
        f"{prefix}_decode_weak_anchor_indices_json": _json_dumps(weak_anchor_indices),
        f"{prefix}_decode_fallback_count": int(len(fallback_indices)),
        f"{prefix}_decode_fallback_indices_json": _json_dumps(fallback_indices),
        f"{prefix}_decode_perfect_anchor_crc_fail_count": int(len(perfect_anchor_crc_fail_indices)),
        f"{prefix}_decode_perfect_anchor_crc_fail_indices_json": _json_dumps(perfect_anchor_crc_fail_indices),
        f"{prefix}_decode_bad_blocks_json": _json_dumps(bad_blocks),
    }
    if include_details:
        return result
    return {key: value for key, value in result.items() if not key.endswith("_json")}


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(mean(values))


def _json_dumps(value: Any) -> str:
    return json.dumps(to_builtin(value), ensure_ascii=False, sort_keys=True)


def _entropy_bits_from_probs(probs: Sequence[Any]) -> float:
    h = 0.0
    for raw in probs:
        p = _safe_float(raw, default=0.0)
        if p > 0.0:
            h -= p * math.log2(p)
    return float(h)


def _share_from_counts(counts: Sequence[Any]) -> float:
    normalized = []
    for item in counts:
        try:
            normalized.append(int(item))
        except Exception:
            return 0.0
    total = sum(normalized)
    if total <= 0 or not normalized:
        return 0.0
    return float(max(normalized) / float(total))


def _summarize_ac_feedback_trace(block_trace: Any) -> dict[str, Any]:
    if not isinstance(block_trace, list):
        return {}

    block_summaries: list[dict[str, Any]] = []
    total_steps = 0
    total_bits = 0
    first_h_base: list[float] = []
    last_h_base: list[float] = []
    first_h_after: list[float] = []
    last_h_after: list[float] = []
    first_max_prob: list[float] = []
    last_max_prob: list[float] = []
    final_count_shares: list[float] = []
    max_bucket_probs: list[float] = []
    total_zero_progress_steps = 0
    total_count_update_skipped_steps = 0
    max_zero_progress_run = 0
    incomplete_blocks: list[dict[str, Any]] = []
    peaky_blocks: list[dict[str, Any]] = []
    low_entropy_blocks: list[dict[str, Any]] = []
    worst_steps_block: dict[str, Any] | None = None
    worst_peak_prob_block: dict[str, Any] | None = None
    worst_min_entropy_block: dict[str, Any] | None = None

    for block in block_trace:
        if not isinstance(block, dict):
            continue
        steps = block.get("payload_debug_steps")
        if not isinstance(steps, list) or not steps:
            steps = block.get("payload_debug_tail_steps")
        if not isinstance(steps, list) or not steps:
            continue

        step_count = len(steps)
        bits = 0
        block_max_probs: list[float] = []
        block_h_after: list[float] = []
        zero_progress_steps = 0
        count_update_skipped_steps = 0
        current_zero_run = 0
        block_max_zero_run = 0
        for step in steps:
            if not isinstance(step, dict):
                continue
            k = int(_safe_float(step.get("k", 0), default=0.0))
            bits += k
            if k <= 0:
                zero_progress_steps += 1
                current_zero_run += 1
                block_max_zero_run = max(block_max_zero_run, current_zero_run)
            else:
                current_zero_run = 0
            if step.get("count_update_applied") is False:
                count_update_skipped_steps += 1
            max_prob = _safe_float(step.get("max_bucket_prob", None), default=-1.0)
            if max_prob < 0.0:
                max_prob = max(
                    [_safe_float(x, default=0.0) for x in step.get("bucket_probs", [])],
                    default=0.0,
                )
            block_max_probs.append(float(max_prob))
            max_bucket_probs.append(float(max_prob))
            h_after_step = _safe_float(step.get("H_after_mix_bits", None), default=float("nan"))
            if not math.isnan(h_after_step):
                block_h_after.append(float(h_after_step))

        first_step = steps[0] if isinstance(steps[0], dict) else {}
        last_step = steps[-1] if isinstance(steps[-1], dict) else {}
        first_base = _safe_float(first_step.get("H_base_bits", None), default=0.0)
        last_base = _safe_float(last_step.get("H_base_bits", None), default=0.0)
        first_after = _safe_float(first_step.get("H_after_mix_bits", None), default=0.0)
        last_after = _safe_float(last_step.get("H_after_mix_bits", None), default=0.0)
        first_prob = _safe_float(first_step.get("max_bucket_prob", None), default=-1.0)
        last_prob = _safe_float(last_step.get("max_bucket_prob", None), default=-1.0)
        if first_prob < 0.0:
            first_prob = max(
                [_safe_float(x, default=0.0) for x in first_step.get("bucket_probs", [])],
                default=0.0,
            )
        if last_prob < 0.0:
            last_prob = max(
                [_safe_float(x, default=0.0) for x in last_step.get("bucket_probs", [])],
                default=0.0,
            )
        final_counts = (
            last_step.get("counts_after")
            if isinstance(last_step.get("counts_after"), list)
            else block.get("payload_debug_summary", {}).get("final_counts", [])
            if isinstance(block.get("payload_debug_summary"), dict)
            else []
        )
        final_counts_int: list[int] = []
        if isinstance(final_counts, list):
            try:
                final_counts_int = [int(x) for x in final_counts]
            except Exception:
                final_counts_int = []
        final_share = _share_from_counts(final_counts_int)
        final_count_total = sum(final_counts_int)
        final_entropy = (
            _entropy_bits_from_probs([x / float(final_count_total) for x in final_counts_int])
            if final_count_total > 0
            else 0.0
        )
        block_summary_from_trace = block.get("payload_debug_summary")
        if isinstance(block_summary_from_trace, dict):
            zero_progress_steps = int(
                _safe_float(
                    block_summary_from_trace.get("zero_progress_steps", zero_progress_steps),
                    default=float(zero_progress_steps),
                )
            )
            count_update_skipped_steps = int(
                _safe_float(
                    block_summary_from_trace.get("count_update_skipped_steps", count_update_skipped_steps),
                    default=float(count_update_skipped_steps),
                )
            )
            block_max_zero_run = int(
                _safe_float(
                    block_summary_from_trace.get("max_zero_progress_run", block_max_zero_run),
                    default=float(block_max_zero_run),
                )
            )
        min_h_after = float(min(block_h_after)) if block_h_after else float(min(first_after, last_after))
        block_peak_prob = float(max(block_max_probs)) if block_max_probs else 0.0
        block_completed = block.get("completed")
        if block_completed is None:
            block_completed = block.get("frame_completed")
        if block_completed is None:
            payload_len = block.get("payload_bit_length", block.get("frame_bits_length"))
            if payload_len is not None:
                block_completed = bool(_safe_float(last_step.get("bitpos_after", 0), default=0.0) >= _safe_float(payload_len, default=0.0))

        total_steps += int(step_count)
        total_bits += int(bits)
        total_zero_progress_steps += int(zero_progress_steps)
        total_count_update_skipped_steps += int(count_update_skipped_steps)
        max_zero_progress_run = int(max(max_zero_progress_run, block_max_zero_run))
        first_h_base.append(float(first_base))
        last_h_base.append(float(last_base))
        first_h_after.append(float(first_after))
        last_h_after.append(float(last_after))
        first_max_prob.append(float(first_prob))
        last_max_prob.append(float(last_prob))
        final_count_shares.append(float(final_share))

        block_summary = {
            "block_index": block.get("block_index"),
            "steps": int(step_count),
            "bits_consumed": int(bits),
            "last_bitpos": int(_safe_float(last_step.get("bitpos_after", 0), default=0.0)),
            "completed": bool(block_completed),
            "zero_progress_steps": int(zero_progress_steps),
            "count_update_skipped_steps": int(count_update_skipped_steps),
            "max_zero_progress_run": int(block_max_zero_run),
            "avg_bits_per_token": float(bits / float(step_count)) if step_count > 0 else 0.0,
            "H_base_first": float(first_base),
            "H_base_last": float(last_base),
            "H_base_delta": float(last_base - first_base),
            "H_after_mix_first": float(first_after),
            "H_after_mix_last": float(last_after),
            "H_after_mix_min": float(min_h_after),
            "H_after_mix_delta": float(last_after - first_after),
            "max_bucket_prob_first": float(first_prob),
            "max_bucket_prob_last": float(last_prob),
            "max_bucket_prob_delta": float(last_prob - first_prob),
            "max_bucket_prob_peak": float(block_peak_prob),
            "final_counts": final_counts_int,
            "final_count_max_share": float(final_share),
            "final_count_entropy_bits": float(final_entropy),
        }
        block_summaries.append(block_summary)
        if not bool(block_completed):
            incomplete_blocks.append(block_summary)
        if block_peak_prob >= 0.75:
            peaky_blocks.append(block_summary)
        if min_h_after <= 1.1:
            low_entropy_blocks.append(block_summary)
        if worst_steps_block is None or int(block_summary["steps"]) > int(worst_steps_block.get("steps", 0)):
            worst_steps_block = block_summary
        if worst_peak_prob_block is None or block_peak_prob > float(worst_peak_prob_block.get("max_bucket_prob_peak", 0.0)):
            worst_peak_prob_block = block_summary
        if worst_min_entropy_block is None or min_h_after < float(worst_min_entropy_block.get("H_after_mix_min", float("inf"))):
            worst_min_entropy_block = block_summary

    if not block_summaries:
        return {}

    return {
        "block_count": int(len(block_summaries)),
        "total_payload_steps": int(total_steps),
        "total_bits_consumed": int(total_bits),
        "total_zero_progress_steps": int(total_zero_progress_steps),
        "total_count_update_skipped_steps": int(total_count_update_skipped_steps),
        "max_zero_progress_run": int(max_zero_progress_run),
        "avg_bits_per_token": float(total_bits / float(total_steps)) if total_steps > 0 else 0.0,
        "avg_H_base_delta": _mean(last - first for first, last in zip(first_h_base, last_h_base)),
        "avg_H_after_mix_delta": _mean(last - first for first, last in zip(first_h_after, last_h_after)),
        "avg_max_bucket_prob_delta": _mean(last - first for first, last in zip(first_max_prob, last_max_prob)),
        "max_bucket_prob_peak": float(max(max_bucket_probs)) if max_bucket_probs else 0.0,
        "max_final_count_share": float(max(final_count_shares)) if final_count_shares else 0.0,
        "incomplete_block_count": int(len(incomplete_blocks)),
        "incomplete_blocks": incomplete_blocks,
        "peaky_block_count": int(len(peaky_blocks)),
        "peaky_blocks": peaky_blocks,
        "low_entropy_block_count": int(len(low_entropy_blocks)),
        "low_entropy_blocks": low_entropy_blocks,
        "worst_steps_block": worst_steps_block or {},
        "worst_peak_prob_block": worst_peak_prob_block or {},
        "worst_min_entropy_block": worst_min_entropy_block or {},
        "blocks": block_summaries,
    }


def _extract_ac_feedback_record_fields(prefix: str, block_trace: Any) -> dict[str, Any]:
    summary = _summarize_ac_feedback_trace(block_trace)
    if not summary:
        return {}
    return {
        f"{prefix}_generation_block_trace_json": _json_dumps(block_trace),
        f"{prefix}_ac_feedback_summary_json": _json_dumps(summary),
        f"{prefix}_ac_feedback_total_payload_steps": int(summary.get("total_payload_steps", 0)),
        f"{prefix}_ac_feedback_total_bits_consumed": int(summary.get("total_bits_consumed", 0)),
        f"{prefix}_ac_feedback_total_zero_progress_steps": int(summary.get("total_zero_progress_steps", 0)),
        f"{prefix}_ac_feedback_total_count_update_skipped_steps": int(
            summary.get("total_count_update_skipped_steps", 0)
        ),
        f"{prefix}_ac_feedback_max_zero_progress_run": int(summary.get("max_zero_progress_run", 0)),
        f"{prefix}_ac_feedback_avg_bits_per_token": float(summary.get("avg_bits_per_token", 0.0)),
        f"{prefix}_ac_feedback_avg_H_base_delta": float(summary.get("avg_H_base_delta", 0.0)),
        f"{prefix}_ac_feedback_avg_H_after_mix_delta": float(summary.get("avg_H_after_mix_delta", 0.0)),
        f"{prefix}_ac_feedback_avg_max_bucket_prob_delta": float(summary.get("avg_max_bucket_prob_delta", 0.0)),
        f"{prefix}_ac_feedback_max_bucket_prob_peak": float(summary.get("max_bucket_prob_peak", 0.0)),
        f"{prefix}_ac_feedback_max_final_count_share": float(summary.get("max_final_count_share", 0.0)),
        f"{prefix}_ac_feedback_incomplete_block_count": int(summary.get("incomplete_block_count", 0)),
        f"{prefix}_ac_feedback_peaky_block_count": int(summary.get("peaky_block_count", 0)),
        f"{prefix}_ac_feedback_low_entropy_block_count": int(summary.get("low_entropy_block_count", 0)),
        f"{prefix}_ac_feedback_incomplete_blocks_json": _json_dumps(summary.get("incomplete_blocks", [])),
        f"{prefix}_ac_feedback_peaky_blocks_json": _json_dumps(summary.get("peaky_blocks", [])),
        f"{prefix}_ac_feedback_low_entropy_blocks_json": _json_dumps(summary.get("low_entropy_blocks", [])),
        f"{prefix}_ac_feedback_worst_steps_block_json": _json_dumps(summary.get("worst_steps_block", {})),
        f"{prefix}_ac_feedback_worst_peak_prob_block_json": _json_dumps(summary.get("worst_peak_prob_block", {})),
        f"{prefix}_ac_feedback_worst_min_entropy_block_json": _json_dumps(summary.get("worst_min_entropy_block", {})),
    }


def _write_csv(path: str, rows: list[dict[str, Any]]):
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            dialect="excel",
            quoting=csv.QUOTE_MINIMAL,
            quotechar='"',
            doublequote=True,
            escapechar="\\",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _append_jsonl_row(path: str, row: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(_json_dumps(row))
        handle.write("\n")


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _create_run_dir(output_root: str, task_name: str, algorithm_name: str, dataset_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(
        output_root,
        task_name,
        f"{timestamp}_{algorithm_name}_{dataset_name}",
    )
    _ensure_dir(run_dir)
    return run_dir


def _prepare_detectability_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    calculator = FundamentalSuccessRateCalculator(
        labels=["TPR", "TNR", "FPR", "FNR", "P", "R", "F1", "ACC"]
    )
    detection_metrics = calculator.calculate(
        [bool(row["wm_is_watermarked"]) for row in records],
        [bool(row["uwm_is_watermarked"]) for row in records],
    )

    summary: dict[str, Any] = {
        "samples": len(records),
        "wm_payload_match_rate": _mean(float(row["wm_payload_match"]) for row in records),
        "wm_payload_bit_accuracy": _mean(float(row["wm_payload_bit_accuracy"]) for row in records),
        "wm_end_to_end_success_rate": _mean(float(row["wm_end_to_end_success"]) for row in records),
        "wm_decode_time_sec_avg": _mean(float(row["wm_decode_time_sec"]) for row in records),
        "uwm_decode_time_sec_avg": _mean(float(row["uwm_decode_time_sec"]) for row in records),
    }
    for key, value in detection_metrics.items():
        summary[key] = float(value)
    ac_feedback_rows = [
        row for row in records
        if "wm_ac_feedback_total_payload_steps" in row
    ]
    if ac_feedback_rows:
        summary["wm_ac_feedback_total_payload_steps_avg"] = _mean(
            float(row.get("wm_ac_feedback_total_payload_steps", 0))
            for row in ac_feedback_rows
        )
        summary["wm_ac_feedback_avg_bits_per_token"] = _mean(
            float(row.get("wm_ac_feedback_avg_bits_per_token", 0.0))
            for row in ac_feedback_rows
        )
        summary["wm_ac_feedback_avg_H_base_delta"] = _mean(
            float(row.get("wm_ac_feedback_avg_H_base_delta", 0.0))
            for row in ac_feedback_rows
        )
        summary["wm_ac_feedback_avg_H_after_mix_delta"] = _mean(
            float(row.get("wm_ac_feedback_avg_H_after_mix_delta", 0.0))
            for row in ac_feedback_rows
        )
        summary["wm_ac_feedback_avg_max_bucket_prob_delta"] = _mean(
            float(row.get("wm_ac_feedback_avg_max_bucket_prob_delta", 0.0))
            for row in ac_feedback_rows
        )
        summary["wm_ac_feedback_max_bucket_prob_peak"] = max(
            float(row.get("wm_ac_feedback_max_bucket_prob_peak", 0.0))
            for row in ac_feedback_rows
        )
        summary["wm_ac_feedback_max_final_count_share"] = max(
            float(row.get("wm_ac_feedback_max_final_count_share", 0.0))
            for row in ac_feedback_rows
        )
    return summary


def _prepare_legacy_summary(
    records: list[dict[str, Any]],
    labels: list[str],
    rule: str,
    target_fpr: float | None,
) -> dict[str, Any]:
    wm_scores = [float(row["wm_score"]) for row in records]
    uwm_scores = [float(row["uwm_score"]) for row in records]
    calculator = DynamicThresholdSuccessRateCalculator(
        labels=labels,
        rule=rule,
        target_fpr=target_fpr,
    )
    detection_metrics = calculator.calculate(wm_scores, uwm_scores)

    summary: dict[str, Any] = {
        "samples": len(records),
        "wm_detection_rate": _mean(float(row["wm_is_watermarked"]) for row in records),
        "uwm_false_positive_rate": _mean(float(row["uwm_is_watermarked"]) for row in records),
        "match_rate": _mean(float(row["wm_match"]) for row in records),
        "bit_accuracy": _mean(float(row["wm_bit_accuracy"]) for row in records),
        "uwm_match_rate": _mean(float(row["uwm_match"]) for row in records),
        "uwm_bit_accuracy": _mean(float(row["uwm_bit_accuracy"]) for row in records),
        "wm_generation_time_sec_avg": _mean(float(row["wm_generation_time_sec"]) for row in records),
        "uwm_generation_time_sec_avg": _mean(float(row["uwm_generation_time_sec"]) for row in records),
        "wm_detection_time_sec_avg": _mean(float(row["wm_detection_time_sec"]) for row in records),
        "uwm_detection_time_sec_avg": _mean(float(row["uwm_detection_time_sec"]) for row in records),
    }
    for key, value in detection_metrics.items():
        summary[f"det_{key}"] = float(value)
    return summary


def _prepare_summary(
    task_name: str,
    records: list[dict[str, Any]],
    labels: list[str],
    rule: str,
    target_fpr: float | None,
) -> dict[str, Any]:
    if task_name in {"detectability", "robustness"}:
        return _prepare_detectability_summary(records)
    return _prepare_legacy_summary(records, labels, rule, target_fpr)


def _derive_sample_secret_bits(
    *,
    bit_length: int,
    base_seed: str,
    sample_index: int,
) -> str:
    return deterministic_bitstring(
        bit_length=int(bit_length),
        seed=f"{base_seed}|sample:{int(sample_index)}",
    )


def _bitstring_to_int(bits: str) -> int:
    normalized = str(bits).strip()
    if normalized == "":
        return 0
    return int(normalized, 2)


def _activate_watermod_message_bits(watermark, bits: str) -> None:
    cfg = watermark.config
    normalized_bits = cfg._parse_message_bits(bits)
    current_width = len(str(getattr(cfg, "message_bits", "")))
    if current_width > 0 and len(normalized_bits) != current_width:
        raise ValueError(
            f"WaterMod sample secret width ({len(normalized_bits)}) does not match configured width ({current_width})."
        )

    cfg.message_bits = normalized_bits
    cfg.message_value = int(normalized_bits, 2)
    cfg.message = cfg._int_to_base_k(cfg.message_value, cfg.k, cfg.b_tilde)
    cfg.message_digits = list(cfg.message)
    cfg.message_value = cfg._base_k_to_int(cfg.message_digits, cfg.k)
    cfg.message_base_k_str = "".join(
        cfg._digit_to_char(digit) for digit in cfg.message_digits
    )
    cfg.config_dict["message_bits"] = normalized_bits


def _activate_ac_arithmetic_secret_bits(watermark, bits: str) -> None:
    normalized_bits = coerce_bitstring(bits)
    cfg = watermark.config
    current_width = len(getattr(cfg, "secret_bits", []))
    if current_width > 0 and len(normalized_bits) != current_width:
        raise ValueError(
            f"ACArithmetic sample secret width ({len(normalized_bits)}) does not match configured width ({current_width})."
        )

    cfg.secret_bits = [1 if ch == "1" else 0 for ch in normalized_bits]
    cfg.config_dict["payload_bits"] = normalized_bits
    watermark.utils = watermark.utils.__class__(cfg)


def _prepare_sample_secret_runtime(
    *,
    algorithm_name: str,
    watermark,
    secret_bits: str,
    sample_index: int = 0,
    generation_seed: str = "markllm-generation",
) -> SampleSecretRuntime:
    normalized_bits = coerce_bitstring(secret_bits)
    if normalized_bits == "":
        raise ValueError("Sample secret bitstring must not be empty.")

    if algorithm_name == "LASER":
        configured_width = int(
            getattr(getattr(watermark, "config", None), "payload_bit_length", 0)
        )
        if configured_width:
            if len(normalized_bits) != configured_width:
                raise ValueError(
                    "LASER sample secret width does not match "
                    f"payload_bit_length={configured_width}"
                )
            payload_bytes = max(1, (configured_width + 7) // 8)
        else:
            if len(normalized_bits) % 8 != 0:
                raise ValueError(
                    "LASER evaluation payloads must be byte aligned unless the "
                    "profile declares payload_bit_length"
                )
            payload_bytes = len(normalized_bits) // 8
        payload = int(normalized_bits, 2).to_bytes(payload_bytes, "big")
        nonce = hashlib.sha256(
            (
                f"{generation_seed}|laser-nonce|sample:{int(sample_index)}"
            ).encode("utf-8")
        ).digest()[:16]
        return SampleSecretRuntime(
            bits=normalized_bits,
            generation_kwargs={"payload": payload, "nonce": nonce},
            detect_kwargs={},
        )

    if algorithm_name == "SegmentWM":
        payload = _bitstring_to_int(normalized_bits)
        watermark.set_payload(payload)
        return SampleSecretRuntime(
            bits=normalized_bits,
            generation_kwargs={},
            detect_kwargs={"expected_payload": payload},
        )

    if algorithm_name == "MPAC":
        return SampleSecretRuntime(
            bits=normalized_bits,
            generation_kwargs={"message": normalized_bits},
            detect_kwargs={"message": normalized_bits},
        )

    if algorithm_name == "BalanceMark":
        message_code_len = int(getattr(watermark.config, "message_code_len"))
        message_ids = chunk_bitstring_to_ints(
            normalized_bits,
            chunk_size=message_code_len,
        )
        return SampleSecretRuntime(
            bits=normalized_bits,
            generation_kwargs={"message": message_ids},
            detect_kwargs={"message": message_ids},
        )

    if algorithm_name == "WaterMod":
        _activate_watermod_message_bits(watermark, normalized_bits)
        return SampleSecretRuntime(
            bits=normalized_bits,
            generation_kwargs={},
            detect_kwargs={},
        )

    if algorithm_name == "ACArithmetic":
        _activate_ac_arithmetic_secret_bits(watermark, normalized_bits)
        return SampleSecretRuntime(
            bits=normalized_bits,
            generation_kwargs={},
            detect_kwargs={"expected_payload": normalized_bits},
        )

    if algorithm_name == "ANS":
        watermark.set_payload(normalized_bits)
        return SampleSecretRuntime(
            bits=normalized_bits,
            generation_kwargs={},
            # Terminal-state detection and extraction are blind: the payload is
            # retained only by the evaluator as ground truth for metrics.
            detect_kwargs={"use_cached_ids": False},
        )

    raise ValueError(f"Unsupported sample-secret adapter for algorithm: {algorithm_name}")


def run_multibit_experiment(
    *,
    task_name: str,
    algorithm_name: str,
    dataset: str,
    model_path: str | None = None,
    data_path: str | None = None,
    max_samples: int = 20,
    max_new_tokens: int = 200,
    run_device: str = "auto",
    labels: list[str] | None = None,
    rule: str = "best",
    target_fpr: float | None = 0.01,
    delta: float | None = None,
    ac_k0: int | None = None,
    ac_kmax: int | None = None,
    ac_variant: str | None = None,
    ac_profile: str | None = None,
    ac_config_overrides: dict[str, Any] | None = None,
    net_secret_bit_length: int | None = None,
    net_secret_seed: str | None = None,
    detection_mode: str = "verification",
    blind_threshold: float | None = None,
    attack_name: str | None = None,
    attack_ratio: float | None = None,
    attack_seed: int | None = None,
    prompt_truncate_mode: str = "auto",
    wm_text_editors: str | Iterable[str] | None = None,
    uwm_text_editors: str | Iterable[str] | None = None,
    output_root: str = "evaluation/results",
    show_progress: bool = True,
) -> EvalRunOutput:
    if algorithm_name not in TARGET_ALGORITHMS:
        raise ValueError(
            f"Unsupported algorithm: {algorithm_name}. "
            f"Expected one of: {', '.join(TARGET_ALGORITHMS)}"
        )

    labels = list(labels) if labels is not None else ["TPR", "TNR", "FPR", "FNR", "P", "R", "F1", "ACC"]
    detection_mode = str(detection_mode).strip().lower()
    if detection_mode not in {"verification", "blind"}:
        raise ValueError("detection_mode must be either 'verification' or 'blind'.")
    is_detectability_task = task_name == "detectability"
    is_robustness_task = task_name == "robustness"
    is_standard_eval_task = is_detectability_task or is_robustness_task
    device = resolve_device(run_device)
    dataset_name, dataset_spec, resolved_model_path, resolved_data_path = resolve_dataset_defaults(
        dataset=dataset,
        model_path=model_path,
        data_path=data_path,
    )

    if not os.path.exists(resolved_model_path):
        raise FileNotFoundError(f"Model path does not exist: {resolved_model_path}")
    if not os.path.exists(resolved_data_path):
        raise FileNotFoundError(f"Data path does not exist: {resolved_data_path}")

    dataset_obj = build_dataset(
        dataset_name=dataset_name,
        data_source=resolved_data_path,
        max_samples=int(max_samples),
    )
    if dataset_obj.prompt_nums <= 0:
        raise ValueError(f"No valid prompts loaded from dataset: {resolved_data_path}")

    tokenizer = AutoTokenizer.from_pretrained(resolved_model_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # ANS strips the prompt inside its detector and attacks only the generated
    # continuation. Applying a prompt-truncation editor to that continuation
    # would delete it a second time (notably on CNN/DailyMail).
    effective_prompt_truncate_mode = (
        "none" if algorithm_name == "ANS" else prompt_truncate_mode
    )
    ans_config_name = os.path.basename(
        os.getenv("MARKLLM_ANS_CONFIG", "")
    )
    evaluation_pipeline_version = (
        (
            "ans-highrate-paired-gf256-v1"
            if ans_config_name.startswith("ANS_highrate_")
            else (
                "ans-terminal-framed-rs-joint-v2"
                if (
                algorithm_name == "ANS"
                    and ans_config_name == "ANS_robust16.json"
                )
                else "ans-sparse-300-v1"
            )
        )
        if algorithm_name == "ANS"
        else (
            "laser-packed-amr-v3-paired-source-negative"
            if algorithm_name == "LASER"
            else "unified-v1"
        )
    )
    model = load_model(resolved_model_path, device=device)
    if bool(dataset_spec["prompted_generation"]) and hasattr(model, "generation_config") and hasattr(model.generation_config, "max_length"):
        model.generation_config.max_length = None

    wm_editors = build_text_editors(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        prompt_truncate_mode=effective_prompt_truncate_mode,
        editor_specs=wm_text_editors,
        attack_seed=attack_seed,
        generation_model=model,
        device=device,
    )
    uwm_editors = build_text_editors(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        prompt_truncate_mode=effective_prompt_truncate_mode,
        editor_specs=uwm_text_editors,
        attack_seed=attack_seed,
        generation_model=model,
        device=device,
    )

    transformers_config = build_transformers_config(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=int(max_new_tokens),
        prompted_generation=bool(dataset_spec["prompted_generation"]),
    )
    if algorithm_name == "LASER":
        # A max-only budget lets instruct models stop after a short answer,
        # making a nominal 300-token capacity cell contain fewer than 100
        # continuation tokens.  Use a window rather than an ineffective
        # total-sequence min_length (the chat prompt is already longer).
        transformers_config.gen_kwargs.pop("min_length", None)
        transformers_config.gen_kwargs["min_new_tokens"] = max(
            1, int(round(0.85 * int(max_new_tokens)))
        )
    algorithm_config_path = (
        os.getenv("MARKLLM_ANS_CONFIG", "config/ANS.json")
        if algorithm_name == "ANS"
        else (
            os.getenv("MARKLLM_LASER_CONFIG", "config/LASER_paper.json")
            if algorithm_name == "LASER"
            else f"config/{algorithm_name}.json"
        )
    )
    watermark = AutoWatermark.load(
        algorithm_name,
        algorithm_config=algorithm_config_path,
        transformers_config=transformers_config,
        **build_algorithm_load_kwargs(
            algorithm_name=algorithm_name,
            task_name=task_name,
            delta=delta,
            ac_k0=ac_k0,
            ac_kmax=ac_kmax,
            ac_variant=ac_variant,
            ac_profile=ac_profile,
            ac_config_overrides=ac_config_overrides,
            net_secret_bit_length=net_secret_bit_length,
            net_secret_seed=net_secret_seed,
        ),
    )
    ac_detailed_records = bool(
        algorithm_name == "ACArithmetic"
        and getattr(watermark.config, "ac_diagnostics_enable", False)
    )
    sample_record_mode = (
        "detailed"
        if algorithm_name != "ACArithmetic" or ac_detailed_records
        else "compact"
    )
    algorithm_effective_config = _extract_algorithm_effective_config(
        watermark=watermark,
        algorithm_name=algorithm_name,
    )
    algorithm_representation_summary = _extract_algorithm_representation_summary(
        watermark=watermark,
        algorithm_name=algorithm_name,
    )

    sample_secret_base_seed = (
        get_net_secret_seed(getattr(watermark.config, "config_dict", {}))
        if net_secret_bit_length is not None
        else DEFAULT_NET_SECRET_SEED
    )
    embedded_bits_full = get_embedded_bits_from_watermark(watermark)
    records: list[dict[str, Any]] = []
    run_dir = _create_run_dir(
        output_root=output_root,
        task_name=task_name,
        algorithm_name=algorithm_name,
        dataset_name=dataset_name,
    )
    records_path = os.path.join(run_dir, "sample_records.csv")
    records_jsonl_path = os.path.join(run_dir, "sample_records.jsonl")
    summary_path = os.path.join(run_dir, "summary_metrics.csv")
    config_path = os.path.join(run_dir, "config.json")
    run_id = os.path.basename(run_dir.rstrip(os.sep))

    print(f"[Task] {task_name}")
    print(f"[Device] {device}")
    print(f"[Algorithm] {algorithm_name}")
    print(f"[Dataset] {dataset_name}")
    print(f"[Samples] {dataset_obj.prompt_nums}")
    print(f"[Model Path] {resolved_model_path}")
    print(f"[Data Path] {resolved_data_path}")
    print(f"[Run Dir] {run_dir}")
    print(f"[Sample JSONL checkpoint] {records_jsonl_path}")
    print(f"[Sample Record Mode] {sample_record_mode}")
    if net_secret_bit_length is not None:
        seed_info = net_secret_seed if net_secret_seed is not None else "markllm-net-secret (default)"
        print(f"[Net Secret] bit_length={int(net_secret_bit_length)} seed={seed_info}")
    print(f"[WM Editors] {', '.join(editor.__class__.__name__ for editor in wm_editors) if wm_editors else 'none'}")
    print(f"[UWM Editors] {', '.join(editor.__class__.__name__ for editor in uwm_editors) if uwm_editors else 'none'}")
    print("[Effective Config]")
    print(_pretty_json_dumps(algorithm_effective_config))
    print("[Representation Summary]")
    if algorithm_representation_summary.get("human_readable"):
        for line in algorithm_representation_summary["human_readable"]:
            print(f"- {line}")
    else:
        print("- No representation summary available.")

    use_sample_secret_runtime = bool(is_standard_eval_task and net_secret_bit_length is not None)
    generation_seed = os.getenv(
        "MARKLLM_GENERATION_SEED", "markllm-paper-generation-v1"
    )
    sample_indices = range(dataset_obj.prompt_nums)
    sample_iterator = (
        tqdm(sample_indices, total=dataset_obj.prompt_nums, desc=task_name.capitalize(), leave=True)
        if is_standard_eval_task and show_progress
        else sample_indices
    )
    progress_bar = sample_iterator if is_standard_eval_task and show_progress else None
    for idx in sample_iterator:
        sample_rng_seed = int.from_bytes(
            hashlib.sha256(
                f"{generation_seed}|sample:{int(idx)}".encode("utf-8")
            ).digest()[:8],
            "big",
        )
        torch.manual_seed(sample_rng_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sample_rng_seed)
        sample = dataset_obj.get_sample(idx)
        prompt = str(sample.get("prompt", ""))
        sample_secret_runtime: SampleSecretRuntime | None = None
        if use_sample_secret_runtime:
            sample_secret_runtime = _prepare_sample_secret_runtime(
                algorithm_name=algorithm_name,
                watermark=watermark,
                secret_bits=_derive_sample_secret_bits(
                    bit_length=int(net_secret_bit_length),
                    base_seed=str(sample_secret_base_seed),
                    sample_index=idx,
                ),
                sample_index=idx,
                generation_seed=generation_seed,
            )
            embedded_bits_full = sample_secret_runtime.bits
        else:
            embedded_bits_full = get_embedded_bits_from_watermark(watermark)

        if algorithm_name == "ACArithmetic" and bool(getattr(watermark.config, "ac_diagnostics_enable", False)):
            diagnostics_dir = getattr(watermark.config, "ac_diagnostics_output_dir", None)
            if diagnostics_dir is None or str(diagnostics_dir).strip() == "":
                diagnostics_dir = os.path.join(run_dir, "ac_diagnostics")
            setattr(watermark.config, "ac_diagnostics_output_dir", str(diagnostics_dir))
            setattr(watermark.config, "ac_diagnostics_run_id", str(run_id))
            setattr(watermark.config, "ac_diagnostics_dataset", str(dataset_name))
            setattr(watermark.config, "ac_diagnostics_sample_id", int(idx))

        t0 = time.perf_counter()
        capacity_failure = False
        generation_format_failure = False
        generation_error = ""
        if algorithm_name == "LASER":
            watermark.last_metadata = None
            watermark.last_capacity_diagnostics = None
            watermark.last_generation_diagnostics = None
            watermark.last_source_text = None
            watermark.runtime_sample_id = int(idx)
            if os.getenv("MARKLLM_LASER_PHASE_LOG", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }:
                print(f"[LASER sample {idx}] full pipeline started", flush=True)
        try:
            watermarked_text = watermark.generate_watermarked_text(
                prompt,
                **({} if sample_secret_runtime is None else sample_secret_runtime.generation_kwargs),
            )
        except Exception as exc:
            laser_retained_error = algorithm_name == "LASER" and (
                exc.__class__.__name__ in {"CapacityError", "GenerationFormatError"}
            )
            if not laser_retained_error:
                raise
            # Capacity is part of the LaSeR evaluation target.  Preserve the
            # failed sample instead of biasing results by silently dropping it.
            capacity_failure = exc.__class__.__name__ == "CapacityError"
            generation_format_failure = (
                exc.__class__.__name__ == "GenerationFormatError"
            )
            generation_error = str(exc)
            watermarked_text = ""
            watermark.last_metadata = None
        sync_backend(device)
        wm_generation_time = float(time.perf_counter() - t0)
        laser_source_text = (
            str(getattr(watermark, "last_source_text", "") or "")
            if algorithm_name == "LASER"
            else ""
        )
        wm_generation_block_trace = (
            to_builtin(getattr(watermark, "_last_generated_block_trace", []))
            if algorithm_name != "ACArithmetic" or ac_detailed_records
            else []
        )

        t0 = time.perf_counter()
        laser_unwatermarked_control = "independent_generation"
        if algorithm_name == "LASER" and laser_source_text:
            # LASER is a post-hoc editor.  The exact pre-edit source is both a
            # stricter registry-matched negative and a cheaper control than a
            # second independently sampled continuation.
            unwatermarked_text = f"{prompt}{laser_source_text}"
            laser_unwatermarked_control = "paired_pre_watermark_source"
        else:
            unwatermarked_text = watermark.generate_unwatermarked_text(prompt)
        sync_backend(device)
        uwm_generation_time = float(time.perf_counter() - t0)

        if algorithm_name == "ANS":
            wm_edited_text = apply_completion_text_editors(
                watermarked_text, prompt, wm_editors
            )
            uwm_edited_text = apply_completion_text_editors(
                unwatermarked_text, prompt, uwm_editors
            )
        else:
            wm_edited_text = apply_text_editors(
                watermarked_text, prompt, wm_editors
            )
            uwm_edited_text = apply_text_editors(
                unwatermarked_text, prompt, uwm_editors
            )

        detect_kwargs = {"return_dict": True}
        if not is_standard_eval_task or algorithm_name == "ANS":
            detect_kwargs["prompt"] = prompt
        if sample_secret_runtime is not None:
            detect_kwargs.update(sample_secret_runtime.detect_kwargs)
        if algorithm_name in {"MPAC", "SegmentWM", "BalanceMark", "WaterMod", "ACArithmetic"}:
            detect_kwargs["detection_mode"] = detection_mode
            if detection_mode == "blind":
                detect_kwargs.pop("expected_payload", None)
                detect_kwargs.pop("message", None)
                if blind_threshold is not None:
                    detect_kwargs["blind_threshold"] = float(blind_threshold)

        t0 = time.perf_counter()
        wm_detect = watermark.detect_watermark(wm_edited_text, **detect_kwargs)
        sync_backend(device)
        wm_detection_time = float(time.perf_counter() - t0)

        t0 = time.perf_counter()
        uwm_detect = watermark.detect_watermark(uwm_edited_text, **detect_kwargs)
        sync_backend(device)
        uwm_detection_time = float(time.perf_counter() - t0)

        wm_detect = to_builtin(wm_detect)
        uwm_detect = to_builtin(uwm_detect)
        wm_expected_bits = extract_expected_bits(wm_detect, embedded_bits_full)
        uwm_expected_bits = extract_expected_bits(uwm_detect, embedded_bits_full)
        wm_extracted_bits = extract_extracted_bits(wm_detect)
        uwm_extracted_bits = extract_extracted_bits(uwm_detect)

        wm_match = compute_message_match(
            detect_result=wm_detect,
            expected_bits=wm_expected_bits,
            extracted_bits=wm_extracted_bits,
        )
        uwm_match = compute_message_match(
            detect_result=uwm_detect,
            expected_bits=uwm_expected_bits,
            extracted_bits=uwm_extracted_bits,
        )
        wm_bit_accuracy = compute_bit_accuracy(
            detect_result=wm_detect,
            expected_bits=wm_expected_bits,
            extracted_bits=wm_extracted_bits,
        )
        uwm_bit_accuracy = compute_bit_accuracy(
            detect_result=uwm_detect,
            expected_bits=uwm_expected_bits,
            extracted_bits=uwm_extracted_bits,
        )

        wm_is_watermarked = int(bool(wm_detect.get("is_watermarked", False)))
        uwm_is_watermarked = int(bool(uwm_detect.get("is_watermarked", False)))
        wm_decode_time_sec = _safe_float(
            wm_detect.get("detection_time_sec", wm_detection_time),
            default=wm_detection_time,
        )
        uwm_decode_time_sec = _safe_float(
            uwm_detect.get("detection_time_sec", uwm_detection_time),
            default=uwm_detection_time,
        )

        if is_detectability_task:
            row = {
                "sample_id": idx,
                "dataset": dataset_name,
                "algorithm": algorithm_name,
                "detection_mode": detection_mode,
                "prompt": prompt,
                "watermarked_text": watermarked_text,
                "watermarked_text_edited": wm_edited_text,
                "unwatermarked_text": unwatermarked_text,
                "unwatermarked_text_edited": uwm_edited_text,
                "embedded_bits": embedded_bits_full,
                "wm_expected_bits": wm_expected_bits,
                "wm_extracted_bits": wm_extracted_bits,
                "uwm_expected_bits": uwm_expected_bits,
                "uwm_extracted_bits": uwm_extracted_bits,
                "wm_payload_match": int(wm_match),
                "wm_payload_bit_accuracy": float(wm_bit_accuracy),
                "wm_end_to_end_success": int(bool(wm_is_watermarked and wm_match)),
                "wm_is_watermarked": wm_is_watermarked,
                "uwm_is_watermarked": uwm_is_watermarked,
                "wm_decode_time_sec": wm_decode_time_sec,
                "uwm_decode_time_sec": uwm_decode_time_sec,
            }
        elif is_robustness_task:
            row = {
                "sample_id": idx,
                "dataset": dataset_name,
                "algorithm": algorithm_name,
                "detection_mode": detection_mode,
                "prompt": prompt,
                "watermarked_text": watermarked_text,
                "watermarked_text_edited": wm_edited_text,
                "unwatermarked_text": unwatermarked_text,
                "unwatermarked_text_edited": uwm_edited_text,
                "embedded_bits": embedded_bits_full,
                "wm_expected_bits": wm_expected_bits,
                "wm_extracted_bits": wm_extracted_bits,
                "uwm_expected_bits": uwm_expected_bits,
                "uwm_extracted_bits": uwm_extracted_bits,
                "wm_payload_match": int(wm_match),
                "wm_payload_bit_accuracy": float(wm_bit_accuracy),
                "wm_end_to_end_success": int(bool(wm_is_watermarked and wm_match)),
                "wm_is_watermarked": wm_is_watermarked,
                "uwm_is_watermarked": uwm_is_watermarked,
                "wm_decode_time_sec": wm_decode_time_sec,
                "uwm_decode_time_sec": uwm_decode_time_sec,
            }
        else:
            row = {
                "sample_id": idx,
                "dataset": dataset_name,
                "algorithm": algorithm_name,
                "detection_mode": detection_mode,
                "prompt": prompt,
                "reference_text": str(sample.get("reference_text", "")),
                "sample_data_json": _json_dumps(sample),
                "watermarked_text": watermarked_text,
                "watermarked_text_edited": wm_edited_text,
                "unwatermarked_text": unwatermarked_text,
                "unwatermarked_text_edited": uwm_edited_text,
                "embedded_bits": embedded_bits_full,
                "wm_expected_bits": wm_expected_bits,
                "wm_extracted_bits": wm_extracted_bits,
                "uwm_expected_bits": uwm_expected_bits,
                "uwm_extracted_bits": uwm_extracted_bits,
                "wm_match": int(wm_match),
                "uwm_match": int(uwm_match),
                "wm_bit_accuracy": float(wm_bit_accuracy),
                "uwm_bit_accuracy": float(uwm_bit_accuracy),
                "wm_is_watermarked": wm_is_watermarked,
                "uwm_is_watermarked": uwm_is_watermarked,
                "wm_score": _safe_float(wm_detect.get("score", 0.0), default=0.0),
                "uwm_score": _safe_float(uwm_detect.get("score", 0.0), default=0.0),
                "wm_generation_time_sec": wm_generation_time,
                "uwm_generation_time_sec": uwm_generation_time,
                "wm_detection_time_sec": wm_decode_time_sec,
                "uwm_detection_time_sec": uwm_decode_time_sec,
                "wm_detect_result_json": _json_dumps(wm_detect),
                "uwm_detect_result_json": _json_dumps(uwm_detect),
            }
        include_detailed_detect_fields = (
            algorithm_name != "ACArithmetic" or ac_detailed_records
        )
        row.update(
            _extract_detect_debug_fields(
                "wm",
                wm_detect,
                include_detailed=include_detailed_detect_fields,
            )
        )
        row["wm_capacity_failure"] = int(capacity_failure)
        row["wm_generation_format_failure"] = int(generation_format_failure)
        row["wm_generation_error"] = generation_error
        row["generation_seed"] = generation_seed
        row["sample_rng_seed"] = sample_rng_seed
        if algorithm_name == "LASER":
            laser_metadata = getattr(watermark, "last_metadata", None) or {}
            packed_metadata = laser_metadata.get("packed_sharing", {})
            carrier_graph_metadata = laser_metadata.get("carrier_graph", {})
            capacity_diagnostics = (
                getattr(watermark, "last_capacity_diagnostics", None) or {}
            )
            generation_diagnostics = (
                getattr(watermark, "last_generation_diagnostics", None) or {}
            )
            source_words = len(laser_source_text.split())
            wm_continuation = watermarked_text
            if prompt and wm_continuation.startswith(prompt):
                wm_continuation = wm_continuation[len(prompt) :]
            watermarked_words = len(wm_continuation.split())
            source_tokens = _text_token_count(tokenizer, laser_source_text)
            watermarked_tokens = _text_token_count(tokenizer, wm_continuation)
            detected_document_smatch = wm_detect.get("amr_alignment", {}).get(
                "document_smatch"
            )
            registry_relative_path = ""
            registry_sha256 = ""
            if laser_metadata:
                registry_relative_path = os.path.join(
                    "laser_registry", f"sample_{idx:06d}.json"
                )
                registry_path = os.path.join(run_dir, registry_relative_path)
                os.makedirs(os.path.dirname(registry_path), exist_ok=True)
                registry_rendered = json.dumps(
                    to_builtin(laser_metadata),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ) + "\n"
                with open(registry_path, "w", encoding="utf-8") as handle:
                    handle.write(registry_rendered)
                registry_sha256 = hashlib.sha256(
                    registry_rendered.encode("utf-8")
                ).hexdigest()
            row.update(
                {
                    "laser_source_text": laser_source_text,
                    "laser_source_words": source_words,
                    "laser_watermarked_words": watermarked_words,
                    "laser_source_tokens": source_tokens,
                    "laser_watermarked_tokens": watermarked_tokens,
                    "laser_token_length_delta": (
                        abs(watermarked_tokens - source_tokens) / source_tokens
                        if source_tokens
                        else 0.0
                    ),
                    "laser_length_delta": (
                        abs(watermarked_words - source_words) / source_words
                        if source_words
                        else 0.0
                    ),
                    "laser_source_watermarked_smatch": _safe_float(
                        carrier_graph_metadata.get(
                            "pre_expansion_source_watermarked_smatch",
                            carrier_graph_metadata.get("source_watermarked_smatch", 0.0),
                        ),
                        default=0.0,
                    ),
                    "laser_detected_document_smatch": _safe_float(
                        detected_document_smatch,
                        default=0.0,
                    ) if detected_document_smatch is not None else None,
                    "laser_capacity_diagnostics_json": _json_dumps(
                        capacity_diagnostics
                    ),
                    "laser_generation_diagnostics_json": _json_dumps(
                        generation_diagnostics
                    ),
                    "laser_unwatermarked_control": laser_unwatermarked_control,
                    "laser_capacity_expansion_used": int(
                        bool(laser_metadata.get("capacity_expansion"))
                    ),
                    "laser_capacity_expansion_attempts": len(
                        capacity_diagnostics.get("attempts", [])
                    ),
                    "laser_registry_path": registry_relative_path,
                    "laser_registry_sha256": registry_sha256,
                    "laser_sharing_mode": laser_metadata.get("sharing_mode", ""),
                    "laser_consumed_carriers": int(
                        laser_metadata.get("consumed_carriers", 0)
                    ),
                    "laser_frame_symbols": int(
                        packed_metadata.get(
                            "frame_symbols",
                            laser_metadata.get("payload", {}).get("block_count", 0),
                        )
                    ),
                    "laser_reconstruction_threshold": int(
                        packed_metadata.get("reconstruction_threshold", 0)
                    ),
                    "laser_share_count": int(
                        packed_metadata.get("share_count", 0)
                    ),
                }
            )
        row.update(
            _extract_detect_debug_fields(
                "uwm",
                uwm_detect,
                include_detailed=include_detailed_detect_fields,
            )
        )
        if algorithm_name == "ACArithmetic" and ac_detailed_records:
            row.update(_extract_ac_feedback_record_fields("wm", wm_generation_block_trace))
        elif algorithm_name == "ANS":
            row["wm_generation_block_trace_json"] = _json_dumps(
                wm_generation_block_trace
            )
        records.append(row)
        _append_jsonl_row(records_jsonl_path, row)
        if algorithm_name == "LASER" and os.getenv(
            "MARKLLM_LASER_PHASE_LOG", ""
        ).strip().lower() in {"1", "true", "yes"}:
            print(
                f"[LASER sample {idx}] checkpoint written "
                f"(capacity_failure={int(capacity_failure)}, "
                f"generation_format_failure={int(generation_format_failure)})",
                flush=True,
            )

        if show_progress:
            if is_standard_eval_task:
                progress_text = (
                    f"wm_detected={row['wm_is_watermarked']} "
                    f"wm_payload_match={row['wm_payload_match']} "
                    f"wm_payload_bit_accuracy={row['wm_payload_bit_accuracy']:.4f} "
                    f"uwm_detected={row['uwm_is_watermarked']} "
                    f"wm_decode_time={row['wm_decode_time_sec']:.4f}s "
                    f"uwm_decode_time={row['uwm_decode_time_sec']:.4f}s"
                )
                if progress_bar is not None:
                    progress_bar.set_postfix_str(progress_text)
                else:
                    print(
                        f"[Sample {idx + 1}/{dataset_obj.prompt_nums}] "
                        f"{progress_text}"
                    )
            else:
                print(
                    f"[Sample {idx + 1}/{dataset_obj.prompt_nums}] "
                    f"wm_score={row['wm_score']:.4f} "
                    f"wm_match={row['wm_match']} "
                    f"wm_bit_acc={row['wm_bit_accuracy']:.4f} "
                    f"uwm_score={row['uwm_score']:.4f}"
                )

    summary = _prepare_summary(
        task_name=task_name,
        records=records,
        labels=labels,
        rule=rule,
        target_fpr=target_fpr,
    )
    summary["task"] = task_name
    summary["algorithm"] = algorithm_name
    summary["dataset"] = dataset_name
    summary["model_path"] = resolved_model_path
    summary["data_path"] = resolved_data_path
    summary["wm_editors"] = ",".join(editor.__class__.__name__ for editor in wm_editors)
    summary["uwm_editors"] = ",".join(editor.__class__.__name__ for editor in uwm_editors)
    summary["prompt_truncate_mode"] = prompt_truncate_mode
    summary["effective_prompt_truncate_mode"] = (
        effective_prompt_truncate_mode
    )
    summary["evaluation_pipeline_version"] = evaluation_pipeline_version
    summary["max_samples"] = int(max_samples)
    summary["max_new_tokens"] = int(max_new_tokens)
    summary["net_secret_bit_length"] = net_secret_bit_length
    summary["net_secret_seed"] = net_secret_seed
    summary["generation_seed"] = generation_seed
    summary["detection_mode"] = detection_mode
    summary["blind_threshold"] = blind_threshold
    summary["sample_record_mode"] = sample_record_mode
    if records and any("wm_capacity_failure" in row for row in records):
        summary["wm_capacity_failure_rate"] = _mean(
            float(row.get("wm_capacity_failure", 0)) for row in records
        )
        summary["wm_embeddable_sample_rate"] = 1.0 - float(
            summary["wm_capacity_failure_rate"]
        )
    if algorithm_name == "LASER" and records:
        embeddable = [
            row
            for row in records
            if not int(row.get("wm_capacity_failure", 0))
            and not int(row.get("wm_generation_format_failure", 0))
        ]
        summary["wm_generation_format_failure_rate"] = _mean(
            float(row.get("wm_generation_format_failure", 0)) for row in records
        )
        summary["laser_unwatermarked_control"] = str(
            records[0].get("laser_unwatermarked_control", "")
        )
        summary["laser_source_watermarked_smatch_avg"] = _mean(
            float(row.get("laser_source_watermarked_smatch", 0.0))
            for row in embeddable
        )
        detected_document_smatch_values = [
            float(row["laser_detected_document_smatch"])
            for row in embeddable
            if row.get("laser_detected_document_smatch") is not None
        ]
        summary["laser_detected_document_smatch_avg"] = (
            _mean(detected_document_smatch_values)
            if detected_document_smatch_values
            else None
        )
        summary["laser_length_delta_avg"] = _mean(
            float(row.get("laser_length_delta", 0.0)) for row in embeddable
        )
        summary["laser_source_tokens_avg"] = _mean(
            float(row.get("laser_source_tokens", 0.0)) for row in embeddable
        )
        summary["laser_watermarked_tokens_avg"] = _mean(
            float(row.get("laser_watermarked_tokens", 0.0)) for row in embeddable
        )
        summary["laser_token_length_delta_avg"] = _mean(
            float(row.get("laser_token_length_delta", 0.0)) for row in embeddable
        )
        summary["laser_consumed_carriers_avg"] = _mean(
            float(row.get("laser_consumed_carriers", 0.0)) for row in embeddable
        )
        summary["laser_capacity_expansion_rate"] = _mean(
            float(row.get("laser_capacity_expansion_used", 0.0)) for row in records
        )
        summary["laser_capacity_expansion_attempts_avg"] = _mean(
            float(row.get("laser_capacity_expansion_attempts", 0.0))
            for row in records
        )
    if is_robustness_task:
        summary["attack"] = attack_name
        summary["attack_ratio"] = attack_ratio
        summary["attack_seed"] = attack_seed
    if not is_standard_eval_task:
        summary["rule"] = rule
        summary["target_fpr"] = target_fpr
        summary["labels"] = ",".join(labels)

    _write_csv(records_path, records)
    _write_csv(summary_path, [summary])
    if (
        algorithm_name == "ACArithmetic"
        and not ac_detailed_records
        and os.path.exists(records_jsonl_path)
    ):
        os.remove(records_jsonl_path)
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "task": task_name,
                "algorithm": algorithm_name,
                "dataset": dataset_name,
                "model_path": resolved_model_path,
                "data_path": resolved_data_path,
                "max_samples": int(max_samples),
                "max_new_tokens": int(max_new_tokens),
                "run_device": run_device,
                "resolved_device": device,
                "delta": delta,
                "ac_k0": ac_k0,
                "ac_kmax": ac_kmax,
                "net_secret_bit_length": net_secret_bit_length,
                "net_secret_seed": net_secret_seed,
                "generation_seed": generation_seed,
                "detection_mode": detection_mode,
                "blind_threshold": blind_threshold,
                "sample_record_mode": sample_record_mode,
                "prompt_truncate_mode": prompt_truncate_mode,
                "effective_prompt_truncate_mode": (
                    effective_prompt_truncate_mode
                ),
                "evaluation_pipeline_version": (
                    evaluation_pipeline_version
                ),
                "wm_text_editors": list(_normalize_editor_specs(wm_text_editors)),
                "uwm_text_editors": list(_normalize_editor_specs(uwm_text_editors)),
                "algorithm_effective_config": algorithm_effective_config,
                "algorithm_representation_summary": algorithm_representation_summary,
                **(
                    {
                        "attack": attack_name,
                        "attack_ratio": attack_ratio,
                        "attack_seed": attack_seed,
                    }
                    if is_robustness_task
                    else {}
                ),
                **(
                    {}
                    if is_standard_eval_task
                    else {
                        "labels": labels,
                        "rule": rule,
                        "target_fpr": target_fpr,
                    }
                ),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print("[Summary]")
    for key in sorted(summary.keys()):
        print(f"  {key}: {summary[key]}")
    print(f"[Result Dir] {run_dir}")
    print(f"[Sample CSV] {records_path}")
    print(f"[Summary CSV] {summary_path}")

    return EvalRunOutput(
        summary=summary,
        run_dir=run_dir,
        records_path=records_path,
        summary_path=summary_path,
        config_path=config_path,
    )


def map_attack_name_to_editor_specs(
    attack_name: str,
    attack_ratio: float | None = None,
) -> list[str]:
    name = str(attack_name).strip()
    normalized = name.lower().replace("-", "_").replace(" ", "_")

    def _require_ratio() -> float:
        if attack_ratio is None:
            raise ValueError(f"attack_ratio is required for attack '{attack_name}'.")
        return float(attack_ratio)

    if normalized in {"none", "", "null"}:
        return []
    if normalized in {"word_d", "word_delete", "word_deletion"}:
        return [f"word_delete:{_require_ratio()}"]
    if normalized in {"word_a", "word_add"}:
        return [f"word_add:{_require_ratio()}"]
    if normalized in {"word_s", "synonym_replace", "synonym_substitution"}:
        return [f"synonym_replace:{_require_ratio()}"]
    if normalized == "copy_paste":
        return [f"copy_paste:{_require_ratio()}"]
    if normalized in {
        "word_d_pure",
        "word_delete_pure",
        "word_deletion_pure",
    }:
        return [f"word_delete_pure:{_require_ratio()}"]
    if normalized in {"word_a_pure", "word_add_pure"}:
        return [f"word_add_pure:{_require_ratio()}"]
    if normalized in {
        "word_s_pure",
        "synonym_replace_pure",
        "synonym_substitution_pure",
    }:
        return [f"synonym_replace_pure:{_require_ratio()}"]
    if normalized == "copy_paste_pure":
        return [f"copy_paste_pure:{_require_ratio()}"]
    if normalized in {"translation", "back_translation"}:
        return ["back_translation"]
    if normalized == "paraphrasing":
        return ["paraphrasing"]
    if normalized in {"local_paraphrasing", "local_paraphrase"}:
        return ["local_paraphrasing"]
    return [seg.strip() for seg in name.split(",") if seg.strip()]
