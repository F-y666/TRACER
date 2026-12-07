#!/usr/bin/env python
"""
Proof-of-concept BucketAC watermarking for DDPM image generation.

This demo keeps the existing MarkLLM text watermark stack untouched. It applies
BucketAC to a DDPM sampler by discretizing selected Gaussian noise samples during
reverse diffusion, selecting a target bucket with arithmetic coding, and sampling
within that bucket according to the original discretized Gaussian probabilities.

Example:
    bash scripts/experiments/tracer/run.sh image-demo \
        --model models/ddpm-ema-celebahq-256 \
        --output-dir evaluation/results/cross_modal_ddpm_demo \
        --num-images 4 \
        --watermark-samples 4096

The default model path is the local diffusers snapshot at
models/ddpm-ema-celebahq-256.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from watermark.tracer.core_ac import BucketCountACCore
from watermark.tracer.core_bucket import BucketPRF

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - optional CLI nicety
    tqdm = None


@dataclass
class BucketACNoiseState:
    counts: List[int]
    interval: Tuple[int, int]
    consumed_bits: int
    observed_bins: List[int]
    steps: List[dict]


class BucketACGaussianSampler:
    """BucketAC wrapper for discretized N(0, 1) noise samples."""

    def __init__(
        self,
        *,
        key: str,
        message_bits: str,
        M: int,
        alpha: float,
        precision_B: int,
        bins: int,
        clip: float,
        entropy_tol_bits: float,
        entropy_max_iter: int,
        seed: int,
    ) -> None:
        if bins <= M:
            raise ValueError("bins must be larger than M.")
        if any(ch not in "01" for ch in message_bits):
            raise ValueError("message_bits must contain only 0/1 characters.")

        self.M = int(M)
        self.bins = int(bins)
        self.clip = float(clip)
        self.rng = random.Random(int(seed))
        self.prf = BucketPRF(key=key.encode("utf-8"), M=self.M)
        self.bin_values, self.bin_probs = self._build_discrete_normal(self.bins, self.clip)
        self.bin_cdf = self._build_cdf(self.bin_probs)
        frame_bits = [int(ch) for ch in message_bits]
        self.core = BucketCountACCore(
            M=self.M,
            alpha=float(alpha),
            precision_B=int(precision_B),
            entropy_tol_bits=float(entropy_tol_bits),
            entropy_max_iter=int(entropy_max_iter),
            H_target_bits=math.log2(self.M),
            use_legacy_fixed_entropy_target=False,
            frame_bits=frame_bits,
            pad_bit=0,
        )
        self.state = BucketACNoiseState(
            counts=[0 for _ in range(self.M)],
            interval=(0, 1 << int(precision_B)),
            consumed_bits=0,
            observed_bins=[],
            steps=[],
        )

    @staticmethod
    def _build_cdf(probs: Sequence[float]) -> List[float]:
        cdf: List[float] = []
        acc = 0.0
        for p in probs:
            acc += float(p)
            cdf.append(acc)
        cdf[-1] = 1.0
        return cdf

    @staticmethod
    def _normal_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    @classmethod
    def _build_discrete_normal(cls, bins: int, clip: float) -> Tuple[List[float], List[float]]:
        edges = [-float("inf")]
        step = (2.0 * clip) / float(bins - 2)
        edges.extend([-clip + i * step for i in range(bins - 1)])
        edges.append(float("inf"))

        values: List[float] = []
        probs: List[float] = []
        for i in range(bins):
            lo, hi = edges[i], edges[i + 1]
            if math.isinf(lo):
                value = -clip
            elif math.isinf(hi):
                value = clip
            else:
                value = 0.5 * (lo + hi)
            prob = cls._normal_cdf(hi) - cls._normal_cdf(lo)
            values.append(float(value))
            probs.append(max(float(prob), 0.0))

        total = sum(probs)
        if total <= 0.0:
            raise RuntimeError("failed to build a positive discrete normal distribution.")
        probs = [p / total for p in probs]
        return values, probs

    def _sample_from_target_bucket(self, target_bucket: int, local_step: int) -> Tuple[int, float, float, int, int]:
        # Rejection sampling from the original discretized Gaussian conditioned
        # on the target bucket. This preserves the within-bucket distribution and
        # avoids scanning all bins for every watermark sample.
        for attempt in range(1, 4097):
            r = self.rng.random()
            bin_id = bisect.bisect_left(self.bin_cdf, r)
            if bin_id >= self.bins:
                bin_id = self.bins - 1
            if self.prf.bucket(frame_idx=0, local_step=local_step, token_id=bin_id) == target_bucket:
                return int(bin_id), float(self.bin_values[bin_id]), -1.0, -1, int(attempt)

        # Extremely unlikely fallback for pathological keys/parameters.
        candidates: List[int] = []
        weights: List[float] = []
        mass = 0.0
        for bin_id, prob in enumerate(self.bin_probs):
            if self.prf.bucket(frame_idx=0, local_step=local_step, token_id=bin_id) == target_bucket:
                candidates.append(int(bin_id))
                weights.append(float(prob))
                mass += float(prob)

        if not candidates:
            raise RuntimeError(
                f"target bucket {target_bucket} has no discretized Gaussian bins; increase --bins or reduce --M."
            )

        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        chosen = candidates[-1]
        for bin_id, weight in zip(candidates, weights):
            acc += weight
            if r <= acc:
                chosen = bin_id
                break
        return int(chosen), float(self.bin_values[chosen]), float(mass), int(len(candidates)), 4096

    def sample(self) -> float:
        local_step = len(self.state.observed_bins)
        probs, entropy_info = self.core.entropy_controlled_bucket_probs_with_info(
            counts_prev=self.state.counts,
            t=local_step,
            progress_bits=self.state.consumed_bits,
            total_bits=len(self.core.frame_bits),
        )
        target_bucket, interval, consumed_bits, ac_info = self.core.embed_step_with_info(
            interval=self.state.interval,
            probs=probs,
            consumed_bits=self.state.consumed_bits,
        )
        bin_id, value, target_mass, candidate_count, rejection_attempts = self._sample_from_target_bucket(
            target_bucket=target_bucket,
            local_step=local_step,
        )
        observed_bucket, counts = self.prf.count_update(
            counts_prev=self.state.counts,
            frame_idx=0,
            local_step=local_step,
            token_id=bin_id,
        )
        if observed_bucket != target_bucket:
            raise RuntimeError("sampled bin does not map to the selected BucketAC bucket.")

        self.state.counts = counts
        self.state.interval = interval
        self.state.consumed_bits = consumed_bits
        self.state.observed_bins.append(int(bin_id))
        self.state.steps.append(
            {
                "local_step": int(local_step),
                "target_bucket": int(target_bucket),
                "observed_bucket": int(observed_bucket),
                "bin_id": int(bin_id),
                "noise_value": float(value),
                "target_bucket_mass": float(target_mass),
                "candidate_count": int(candidate_count),
                "rejection_attempts": int(rejection_attempts),
                **entropy_info,
                **ac_info,
            }
        )
        return float(value)

    def decode_observed_bits(self) -> str:
        counts = [0 for _ in range(self.M)]
        interval = (0, 1 << self.core.precision_B)
        recovered = ""
        for local_step, bin_id in enumerate(self.state.observed_bins):
            probs = self.core.entropy_controlled_bucket_probs(
                counts_prev=counts,
                t=local_step,
                progress_bits=len(recovered),
                total_bits=len(self.core.frame_bits),
            )
            bucket = self.prf.bucket(frame_idx=0, local_step=local_step, token_id=int(bin_id))
            interval, emitted = self.core.decode_step(interval=interval, probs=probs, b_obs=bucket)
            recovered += emitted
            _, counts = self.prf.count_update(
                counts_prev=counts,
                frame_idx=0,
                local_step=local_step,
                token_id=int(bin_id),
            )
        return recovered


def _save_tensor_image(sample, path: Path) -> None:
    import torch
    from PIL import Image

    image = (sample / 2.0 + 0.5).clamp(0.0, 1.0)
    image = image.detach().cpu().permute(1, 2, 0).numpy()
    image = (image * 255.0).round().astype("uint8")
    Image.fromarray(image).save(path)


def _save_difference_heatmap(
    clean_path: Path,
    watermarked_path: Path,
    output_path: Path,
    heatmap_max_diff: float,
) -> None:
    from PIL import Image, ImageChops

    clean = Image.open(clean_path).convert("RGB")
    watermarked = Image.open(watermarked_path).convert("RGB")
    diff = ImageChops.difference(clean, watermarked).convert("L")

    heat = Image.new("RGB", diff.size)
    src = diff.load()
    dst = heat.load()
    width, height = diff.size
    for y in range(height):
        for x in range(width):
            v = min(1.0, float(src[x, y]) / max(1e-6, float(heatmap_max_diff)))
            # Paper-friendly white-to-red heatmap: no difference is white, and
            # stronger differences become increasingly saturated red.
            r = 255
            g = int(245 * (1.0 - v))
            b = int(245 * (1.0 - v))
            dst[x, y] = (r, max(0, g), max(0, b))
    heat.save(output_path)


def generate_ddpm_image(
    *,
    model,
    scheduler,
    shape: Sequence[int],
    device: str,
    generator_seed: int,
    bucketac_sampler: BucketACGaussianSampler | None,
    watermark_samples: int,
    watermark_timesteps: int,
    watermark_scale: float,
    progress_label: str,
) -> Tuple[object, int]:
    import torch

    generator = torch.Generator(device=device)
    generator.manual_seed(int(generator_seed))
    sample = torch.randn(tuple(shape), generator=generator, device=device)

    used_watermark_samples = 0
    total_timesteps = int(len(scheduler.timesteps))
    watermark_start_index = max(0, total_timesteps - int(watermark_timesteps))
    iterator = scheduler.timesteps
    progress = None
    if tqdm is not None:
        progress = tqdm(
            iterator,
            total=total_timesteps,
            desc=progress_label,
            dynamic_ncols=True,
            leave=True,
        )
        iterator = progress

    wm_progress = None
    if tqdm is not None and bucketac_sampler is not None and watermark_samples > 0:
        wm_progress = tqdm(
            total=int(watermark_samples),
            desc=f"{progress_label} wm",
            dynamic_ncols=True,
            leave=True,
        )

    for timestep in iterator:
        timestep_index = int((scheduler.timesteps == timestep).nonzero().flatten()[0].item())
        with torch.no_grad():
            model_output = model(sample, timestep).sample

        if bucketac_sampler is not None and used_watermark_samples < watermark_samples:
            if timestep_index >= watermark_start_index:
                flat = sample.view(-1)
                remaining = int(watermark_samples - used_watermark_samples)
                per_step_budget = max(1, math.ceil(remaining / max(1, total_timesteps - timestep_index)))
                n = min(int(flat.numel()), remaining, per_step_budget)
                if n > 0:
                    offset = (used_watermark_samples * 7919) % int(flat.numel())
                    values = []
                    remaining_in_step = int(n)
                    while remaining_in_step > 0:
                        chunk_size = min(512, remaining_in_step)
                        values.extend(bucketac_sampler.sample() for _ in range(chunk_size))
                        remaining_in_step -= chunk_size
                        if wm_progress is not None:
                            wm_progress.update(chunk_size)
                    replacement = torch.tensor(values, dtype=flat.dtype, device=flat.device)
                    end = min(int(flat.numel()), offset + n)
                    first = end - offset
                    flat[offset:end] = flat[offset:end] + float(watermark_scale) * replacement[:first]
                    if first < n:
                        flat[: n - first] = flat[: n - first] + float(watermark_scale) * replacement[first:]
                    used_watermark_samples += n
                    if progress is not None:
                        progress.set_postfix(
                            wm=f"{used_watermark_samples}/{int(watermark_samples)}",
                            refresh=False,
                        )

        step_result = scheduler.step(
            model_output=model_output,
            timestep=timestep,
            sample=sample,
            generator=generator,
        )
        sample = step_result.prev_sample

    if wm_progress is not None:
        wm_progress.close()

    return sample[0].detach().cpu(), int(used_watermark_samples)


def write_summary_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_payload_bits(explicit_payload: str, payload_bits: int, seed: int, key: str) -> str:
    explicit_payload = str(explicit_payload or "").strip()
    if explicit_payload:
        if any(ch not in "01" for ch in explicit_payload):
            raise ValueError("--payload must be a bitstring containing only 0/1.")
        return explicit_payload
    if payload_bits <= 0:
        raise ValueError("--payload-bits must be positive when --payload is empty.")

    rng = random.Random()
    digest = hashlib.sha256(f"{key}|{seed}|{payload_bits}".encode("utf-8")).digest()
    rng.seed(int.from_bytes(digest, "big", signed=False))
    return "".join("1" if rng.getrandbits(1) else "0" for _ in range(int(payload_bits)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BucketAC DDPM image watermark demo.")
    parser.add_argument(
        "--model",
        default=str(REPO_ROOT / "models" / "ddpm-ema-celebahq-256"),
        help="Local diffusers DDPM model path, or a Hugging Face model id.",
    )
    parser.add_argument("--output-dir", default="evaluation/results/cross_modal_ddpm_demo")
    parser.add_argument("--num-images", type=int, default=1)
    parser.add_argument("--num-inference-steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda", help="cuda, mps, or cpu.")
    parser.add_argument(
        "--cuda-visible-devices",
        default="",
        help="Optional CUDA_VISIBLE_DEVICES value, e.g. '0' or '1'. Set before importing torch.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--key", default="bucketac-ddpm-demo")
    parser.add_argument("--payload", default="", help="Explicit payload bitstring. Overrides --payload-bits.")
    parser.add_argument("--payload-bits", type=int, default=32, help="Generate this many deterministic random payload bits.")
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--precision-B", type=int, default=16)
    parser.add_argument("--bins", type=int, default=256)
    parser.add_argument("--clip", type=float, default=3.0)
    parser.add_argument("--watermark-samples", type=int, default=4096)
    parser.add_argument("--watermark-timesteps", type=int, default=50)
    parser.add_argument("--watermark-scale", type=float, default=0.01)
    parser.add_argument(
        "--heatmap-max-diff",
        type=float,
        default=8.0,
        help="Pixel-difference value mapped to white in difference heatmaps. Fixed across images for comparability.",
    )
    parser.add_argument("--entropy-tol-bits", type=float, default=1e-6)
    parser.add_argument("--entropy-max-iter", type=int, default=80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.cuda_visible_devices).strip():
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices).strip()

    try:
        import torch
        from diffusers import DDPMPipeline
    except ImportError as exc:
        raise SystemExit(
            "This demo requires torch and diffusers. Install them in your experiment "
            "environment, for example: pip install torch diffusers accelerate safetensors"
        ) from exc

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = DDPMPipeline.from_pretrained(args.model)
    pipe = pipe.to(args.device)
    pipe.scheduler.set_timesteps(int(args.num_inference_steps))

    image_size = int(getattr(pipe.unet.config, "sample_size", 256))
    in_channels = int(getattr(pipe.unet.config, "in_channels", 3))
    shape = (1, in_channels, image_size, image_size)

    rows: List[dict] = []
    for image_idx in range(int(args.num_images)):
        clean_seed = int(args.seed + image_idx)
        wm_seed = int(args.seed + image_idx)
        payload = make_payload_bits(
            explicit_payload=args.payload,
            payload_bits=int(args.payload_bits),
            seed=wm_seed,
            key=str(args.key),
        )

        clean = generate_ddpm_image(
            model=pipe.unet,
            scheduler=pipe.scheduler,
            shape=shape,
            device=args.device,
            generator_seed=clean_seed,
            bucketac_sampler=None,
            watermark_samples=0,
            watermark_timesteps=0,
            watermark_scale=0.0,
            progress_label=f"image {image_idx} clean",
        )
        if isinstance(clean, tuple):
            clean_sample = clean[0]
        else:
            clean_sample = clean

        sampler = BucketACGaussianSampler(
            key=args.key,
            message_bits=payload,
            M=args.M,
            alpha=args.alpha,
            precision_B=args.precision_B,
            bins=args.bins,
            clip=args.clip,
            entropy_tol_bits=args.entropy_tol_bits,
            entropy_max_iter=args.entropy_max_iter,
            seed=args.seed + 100000 + image_idx,
        )
        wm_sample, used_samples = generate_ddpm_image(
            model=pipe.unet,
            scheduler=pipe.scheduler,
            shape=shape,
            device=args.device,
            generator_seed=wm_seed,
            bucketac_sampler=sampler,
            watermark_samples=int(args.watermark_samples),
            watermark_timesteps=int(args.watermark_timesteps),
            watermark_scale=float(args.watermark_scale),
            progress_label=f"image {image_idx} BucketAC",
        )

        group_dir = output_dir / f"image_{image_idx:02d}"
        group_dir.mkdir(parents=True, exist_ok=True)
        clean_path = group_dir / "clean.png"
        wm_path = group_dir / "bucketac.png"
        heatmap_path = group_dir / "difference_heatmap.png"
        trace_path = group_dir / "bucketac_trace.json"
        _save_tensor_image(clean_sample, clean_path)
        _save_tensor_image(wm_sample, wm_path)
        _save_difference_heatmap(clean_path, wm_path, heatmap_path, heatmap_max_diff=float(args.heatmap_max_diff))

        recovered = sampler.decode_observed_bits()
        target = str(payload)
        recovered_prefix = recovered[: len(target)]
        bit_matches = sum(int(a == b) for a, b in zip(target, recovered_prefix))
        bit_accuracy = bit_matches / max(1, len(target))
        success = recovered_prefix == target
        payload_sha256 = hashlib.sha256(target.encode("ascii")).hexdigest()
        recovered_sha256 = hashlib.sha256(recovered_prefix.encode("ascii")).hexdigest()

        trace = {
            "model": args.model,
            "image_index": int(image_idx),
            "seed": int(wm_seed),
            "payload_bits_len": int(len(target)),
            "payload_sha256": payload_sha256,
            "recovered_prefix_len": int(len(recovered_prefix)),
            "recovered_prefix_sha256": recovered_sha256,
            "payload": target if len(target) <= 4096 else target[:4096],
            "payload_truncated": bool(len(target) > 4096),
            "recovered_prefix": recovered_prefix if len(recovered_prefix) <= 4096 else recovered_prefix[:4096],
            "recovered_prefix_truncated": bool(len(recovered_prefix) > 4096),
            "recovered_bits_total_len": int(len(recovered)),
            "success": bool(success),
            "bit_accuracy": float(bit_accuracy),
            "used_watermark_samples": int(used_samples),
            "final_counts": sampler.state.counts,
            "bucketac_steps": sampler.state.steps,
        }
        trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
        rows.append(
            {
                "image_index": int(image_idx),
                "clean_image": str(clean_path),
                "watermarked_image": str(wm_path),
                "difference_heatmap": str(heatmap_path),
                "trace": str(trace_path),
                "payload_bits_len": int(len(target)),
                "payload_sha256": payload_sha256,
                "recovered_prefix_len": int(len(recovered_prefix)),
                "recovered_prefix_sha256": recovered_sha256,
                "bit_accuracy": f"{bit_accuracy:.4f}",
                "success": str(bool(success)),
                "used_watermark_samples": int(used_samples),
            }
        )
        print(
            f"[{image_idx}] saved {wm_path}; payload_bits={len(target)} "
            f"success={success} bit_accuracy={bit_accuracy:.3f}"
        )

    write_summary_csv(output_dir / "summary.csv", rows)
    print(f"Done. Results written to {output_dir}")


if __name__ == "__main__":
    main()
