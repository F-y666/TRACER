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

# ================================================================
# assess_robustness.py
# Description: Assess the robustness of multi-bit watermarking
# ================================================================

from __future__ import annotations

import argparse
import os
import sys

# Ensure project root is importable when running:
#   python evaluation/examples/assess_robustness.py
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
        "ac_M": "M",
        "ac_precision_B": "precision_B",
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
        "ac_v6_drift_history_size": "v6_drift_history_size",
        "ac_v6_recovery_threshold": "v6_recovery_threshold",
        "ac_v6_fallback_candidate_topk": "v6_fallback_candidate_topk",
        "ac_v6_drift_min_verified_count": "v6_drift_min_verified_count",
        "ac_robust_ablation": "ac_robust_ablation",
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
    from evaluation.tools.multibit_eval_core import (
        TARGET_ALGORITHMS,
        map_attack_name_to_editor_specs,
        run_multibit_experiment,
    )

    return TARGET_ALGORITHMS, map_attack_name_to_editor_specs, run_multibit_experiment


def assess_robustness(
    algorithm_name: str,
    attack_name: str,
    *,
    dataset: str = "auto",
    model_path: str | None = None,
    data_path: str | None = None,
    max_samples: int = 20,
    max_new_tokens: int = 200,
    run_device: str = "auto",
    attack_ratio: float | None = 0.3,
    attack_seed: int | None = 42,
    prompt_truncate_mode: str = "auto",
    delta: float | None = None,
    ac_k0: int | None = None,
    ac_kmax: int | None = None,
    ac_variant: str | None = None,
    ac_profile: str | None = None,
    ac_config_overrides: dict[str, object] | None = None,
    net_secret_bit_length: int | None = None,
    net_secret_seed: str | None = None,
    detection_mode: str = "verification",
    cuda_visible_devices: str | None = None,
    output_root: str = "evaluation/results",
    show_progress: bool = True,
):
    _maybe_set_cuda_visible_devices(cuda_visible_devices)
    _, map_attack_name_to_editor_specs, run_multibit_experiment = _load_eval_core()
    normalized_attack = attack_name.lower().replace("-", "_").replace(" ", "_")
    effective_attack_ratio = (
        None if normalized_attack in {
            "translation",
            "back_translation",
            "paraphrasing",
            "local_paraphrasing",
            "local_paraphrase",
        }
        else attack_ratio
    )

    attack_specs = map_attack_name_to_editor_specs(
        attack_name=attack_name,
        attack_ratio=effective_attack_ratio,
    )
    attack_editor_specs = ",".join(attack_specs)

    return run_multibit_experiment(
        task_name="robustness",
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
        attack_name=attack_name,
        attack_ratio=effective_attack_ratio,
        attack_seed=attack_seed,
        prompt_truncate_mode=prompt_truncate_mode,
        wm_text_editors=attack_editor_specs,
        uwm_text_editors=attack_editor_specs,
        output_root=output_root,
        show_progress=show_progress,
    )


if __name__ == "__main__":
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--cuda_visible_devices", type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args()
    _maybe_set_cuda_visible_devices(pre_args.cuda_visible_devices)

    TARGET_ALGORITHMS, _, _ = _load_eval_core()

    parser = argparse.ArgumentParser(parents=[pre_parser])
    parser.add_argument("--algorithm", type=str, choices=list(TARGET_ALGORITHMS), default="SegmentWM")
    parser.add_argument("--attack", type=str, default="word_delete_pure")
    parser.add_argument("--dataset", type=str, choices=["auto", *DATASET_SPECS.keys()], default="auto")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=250)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--attack_ratio", type=float, default=0.1)
    parser.add_argument("--attack_seed", type=int, default=42)
    parser.add_argument(
        "--prompt_truncate_mode",
        type=str,
        choices=["auto", "none", "word", "token"],
        default="auto",
    )
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--ac_k0", type=int, default=None)
    parser.add_argument("--ac_kmax", type=int, default=None)
    parser.add_argument("--ac_M", type=int, default=None)
    parser.add_argument("--ac_precision_B", type=int, default=None)
    parser.add_argument(
        "--ac_variant",
        type=str,
        choices=["raw_bits", "profiled_robust"],
        default=None,
    )
    parser.add_argument("--ac_profile", type=str, default=None)
    parser.add_argument(
        "--ac_robust_ablation",
        type=str,
        choices=["full", "global_ac", "no_search", "no_check", "no_replica", "no_outer"],
        default=None,
    )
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
    parser.add_argument("--ac_v6_drift_history_size", type=int, default=None)
    parser.add_argument("--ac_v6_recovery_threshold", type=int, default=None)
    parser.add_argument("--ac_v6_fallback_candidate_topk", type=int, default=None)
    parser.add_argument("--ac_v6_drift_min_verified_count", type=int, default=None)
    parser.add_argument("--ac_print_step_stats", type=_str2bool, default=None)
    parser.add_argument("--net_secret_bit_length", type=int, default=None)
    parser.add_argument("--net_secret_seed", type=str, default=None)
    parser.add_argument(
        "--detection_mode",
        type=str,
        choices=["verification", "blind"],
        default="verification",
    )
    parser.add_argument("--output_root", type=str, default="evaluation/results")
    parser.add_argument("--no_progress", action="store_true")
    args = parser.parse_args()

    assess_robustness(
        algorithm_name=args.algorithm,
        attack_name=args.attack,
        dataset=args.dataset,
        model_path=args.model_path,
        data_path=args.data_path,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        run_device=args.device,
        attack_ratio=args.attack_ratio,
        attack_seed=args.attack_seed,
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
        cuda_visible_devices=args.cuda_visible_devices,
        output_root=args.output_root,
        show_progress=not args.no_progress,
    )
