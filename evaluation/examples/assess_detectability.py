# Reproducibility artifact source file.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# =================================================================
# assess_detectability.py
# Description: Assess the detectability of multi-bit watermarking
# =================================================================

from __future__ import annotations

import argparse
import os
import sys

# Ensure project root is importable when running:
#   python evaluation/examples/assess_detectability.py
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.dataset import DATASET_SPECS


def _str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}.")


def _collect_ac_config_overrides(args: argparse.Namespace) -> dict[str, object]:
    mapping = {
        "ac_v5_auto_length_params": "v5_auto_length_params",
        "ac_block_symbol_bits": "block_symbol_bits",
        "ac_v5_outer_code_k": "v5_outer_code_k",
        "ac_v5_outer_code_n": "v5_outer_code_n",
        "ac_block_replicas": "block_replicas",
        "ac_anchor_length": "anchor_length",
        "ac_block_local_crc_bits": "block_local_crc_bits",
        "ac_block_local_check_type": "block_local_check_type",
        "ac_anchor_min_match_ratio": "anchor_min_match_ratio",
        "ac_anchor_candidate_topk": "anchor_candidate_topk",
        "ac_v5_layout_estimated_block_tokens": "v5_layout_estimated_block_tokens",
        "ac_v5_layout_jitter_tokens": "v5_layout_jitter_tokens",
        "ac_v5_layout_min_gap_tokens": "v5_layout_min_gap_tokens",
        "ac_v5_layout_search_radius": "v5_layout_search_radius",
        "ac_v5_layout_fallback_radius": "v5_layout_fallback_radius",
        "ac_bucket_sampling_strategy": "bucket_sampling_strategy",
        "ac_prob_mode": "ac_prob_mode",
        "ac_fixed_lambda": "ac_fixed_lambda",
        "ac_bucket_top_p": "bucket_top_p",
        "ac_bucket_top_p_min_bucket_candidates": "bucket_top_p_min_bucket_candidates",
        "ac_bucket_top_p_max_k": "bucket_top_p_max_k",
        "ac_diagnostics_enable": "ac_diagnostics_enable",
        "ac_diagnostics_output_dir": "ac_diagnostics_output_dir",
        "ac_print_step_stats": "print_step_stats",
    }
    overrides: dict[str, object] = {}
    for arg_name, config_name in mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            overrides[config_name] = value
    return overrides


def _maybe_set_cuda_visible_devices(cuda_visible_devices: str | None) -> None:
    if cuda_visible_devices is None:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)


def _load_eval_core():
    from evaluation.tools.multibit_eval_core import TARGET_ALGORITHMS, run_multibit_experiment

    return TARGET_ALGORITHMS, run_multibit_experiment


def assess_detectability(
    algorithm_name: str,
    *,
    dataset: str = "auto",
    model_path: str | None = None,
    data_path: str | None = None,
    max_samples: int = 20,
    max_new_tokens: int = 200,
    run_device: str = "auto",
    prompt_truncate_mode: str = "auto",
    wm_text_editors: str | None = None,
    uwm_text_editors: str | None = None,
    delta: float | None = None,
    ac_k0: int | None = None,
    ac_kmax: int | None = None,
    ac_variant: str | None = None,
    ac_profile: str | None = None,
    ac_config_overrides: dict[str, object] | None = None,
    net_secret_bit_length: int | None = None,
    net_secret_seed: str | None = None,
    detection_mode: str = "verification",
    blind_threshold: float | None = None,
    cuda_visible_devices: str | None = None,
    output_root: str = "evaluation/results",
    show_progress: bool = True,
):
    _maybe_set_cuda_visible_devices(cuda_visible_devices)
    _, run_multibit_experiment = _load_eval_core()
    return run_multibit_experiment(
        task_name="detectability",
        algorithm_name=algorithm_name,
        dataset=dataset,
        model_path=model_path,
        data_path=data_path,
        max_samples=max_samples,
        max_new_tokens=max_new_tokens,
        run_device=run_device,
        delta=delta,
        ac_k0=ac_k0,
        ac_kmax=ac_kmax,
        ac_variant=ac_variant,
        ac_profile=ac_profile,
        ac_config_overrides=ac_config_overrides,
        net_secret_bit_length=net_secret_bit_length,
        net_secret_seed=net_secret_seed,
        detection_mode=detection_mode,
        blind_threshold=blind_threshold,
        prompt_truncate_mode=prompt_truncate_mode,
        wm_text_editors=wm_text_editors,
        uwm_text_editors=uwm_text_editors,
        output_root=output_root,
        show_progress=show_progress,
    )


if __name__ == "__main__":
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--cuda_visible_devices", type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args()
    _maybe_set_cuda_visible_devices(pre_args.cuda_visible_devices)

    TARGET_ALGORITHMS, _ = _load_eval_core()

    parser = argparse.ArgumentParser(parents=[pre_parser])
    parser.add_argument("--algorithm", type=str, choices=list(TARGET_ALGORITHMS), default="SegmentWM")
    parser.add_argument("--dataset", type=str, choices=["auto", *DATASET_SPECS.keys()], default="auto")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--max_new_tokens", type=int, default=250)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument(
        "--prompt_truncate_mode",
        type=str,
        choices=["auto", "none", "word", "token"],
        default="auto",
    )
    parser.add_argument(
        "--delta", type=float, default=None
    )
    parser.add_argument("--ac_k0", type=int, default=None)
    parser.add_argument("--ac_kmax", type=int, default=None)
    parser.add_argument(
        "--ac_variant",
        type=str,
        choices=["raw_bits", "profiled_robust"],
        default=None,
        help="Override ACArithmetic ac_variant, e.g. raw_bits for direct net-bit embedding.",
    )
    parser.add_argument("--ac_profile", type=str, default=None)
    parser.add_argument(
        "--ac_v5_auto_length_params",
        type=_str2bool,
        default=None,
        help="Override ACArithmetic v5_auto_length_params.",
    )
    parser.add_argument("--ac_block_symbol_bits", type=int, default=None)
    parser.add_argument("--ac_v5_outer_code_k", type=int, default=None)
    parser.add_argument("--ac_v5_outer_code_n", type=int, default=None)
    parser.add_argument("--ac_block_replicas", type=int, default=None)
    parser.add_argument("--ac_anchor_length", type=int, default=None)
    parser.add_argument("--ac_block_local_crc_bits", type=int, default=None)
    parser.add_argument("--ac_block_local_check_type", type=str, choices=["hmac", "crc8"], default=None)
    parser.add_argument("--ac_anchor_min_match_ratio", type=float, default=None)
    parser.add_argument("--ac_anchor_candidate_topk", type=int, default=None)
    parser.add_argument("--ac_v5_layout_estimated_block_tokens", type=int, default=None)
    parser.add_argument("--ac_v5_layout_jitter_tokens", type=int, default=None)
    parser.add_argument("--ac_v5_layout_min_gap_tokens", type=int, default=None)
    parser.add_argument("--ac_v5_layout_search_radius", type=int, default=None)
    parser.add_argument("--ac_v5_layout_fallback_radius", type=int, default=None)
    parser.add_argument("--ac_bucket_sampling_strategy", type=str, choices=["top_k", "top_p", "nucleus"], default=None)
    parser.add_argument(
        "--ac_prob_mode",
        type=str,
        choices=["adaptive", "count_only", "uniform", "fixed"],
        default=None,
        help="Override ACArithmetic bucket-distribution mode for core coding ablations.",
    )
    parser.add_argument("--ac_fixed_lambda", type=float, default=None)
    parser.add_argument("--ac_bucket_top_p", type=float, default=None)
    parser.add_argument("--ac_bucket_top_p_min_bucket_candidates", type=int, default=None)
    parser.add_argument("--ac_bucket_top_p_max_k", type=int, default=None)
    parser.add_argument("--ac_diagnostics_enable", type=_str2bool, default=None)
    parser.add_argument("--ac_diagnostics_output_dir", type=str, default=None)
    parser.add_argument("--ac_print_step_stats", type=_str2bool, default=None)
    parser.add_argument("--net_secret_bit_length", type=int, default=None)
    parser.add_argument("--net_secret_seed", type=str, default=None)
    parser.add_argument("--blind_threshold", type=float, default=None)
    parser.add_argument(
        "--detection_mode",
        type=str,
        choices=["verification", "blind"],
        default="verification",
    )
    parser.add_argument("--output_root", type=str, default="evaluation/results")
    parser.add_argument("--no_progress", action="store_true")
    args = parser.parse_args()

    assess_detectability(
        algorithm_name=args.algorithm,
        dataset=args.dataset,
        model_path=args.model_path,
        data_path=args.data_path,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        run_device=args.device,
        prompt_truncate_mode=args.prompt_truncate_mode,
        delta=args.delta,
        ac_k0=args.ac_k0,
        ac_kmax=args.ac_kmax,
        ac_variant=args.ac_variant,
        ac_profile=args.ac_profile,
        ac_config_overrides=_collect_ac_config_overrides(args),
        net_secret_bit_length=args.net_secret_bit_length,
        net_secret_seed=args.net_secret_seed,
        detection_mode=args.detection_mode,
        blind_threshold=args.blind_threshold,
        cuda_visible_devices=args.cuda_visible_devices,
        output_root=args.output_root,
        show_progress=not args.no_progress,
    )
