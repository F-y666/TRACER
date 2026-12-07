#!/usr/bin/env python
"""
Visualize BucketAC DDPM image-watermark evidence.

This does not reveal a human-designed logo watermark. BucketAC is a sampling-time
statistical watermark, so the most faithful visualization is the residual between
same-seed clean and watermarked samples, plus optional trace metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageEnhance


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def make_residual(clean: Image.Image, watermarked: Image.Image, amplify: float) -> Image.Image:
    diff = ImageChops.difference(clean, watermarked)
    return ImageEnhance.Brightness(diff).enhance(float(amplify))


def make_heatmap(clean: Image.Image, watermarked: Image.Image, heatmap_max_diff: float) -> Image.Image:
    diff = ImageChops.difference(clean, watermarked).convert("L")
    # Paper-friendly white-to-red heatmap without extra dependencies.
    heat = Image.new("RGB", diff.size)
    src = diff.load()
    dst = heat.load()
    width, height = diff.size
    for y in range(height):
        for x in range(width):
            v = min(1.0, float(src[x, y]) / max(1e-6, float(heatmap_max_diff)))
            r = 255
            g = int(245 * (1.0 - v))
            b = int(245 * (1.0 - v))
            dst[x, y] = (r, max(0, g), max(0, b))
    return heat


def make_triptych(
    clean: Image.Image,
    watermarked: Image.Image,
    residual: Image.Image,
    heatmap: Image.Image,
    trace: dict | None,
) -> Image.Image:
    tile_w, tile_h = clean.size
    pad = 16
    label_h = 28
    info_h = 58
    out_w = tile_w * 4 + pad * 5
    out_h = tile_h + label_h + info_h + pad * 3
    canvas = Image.new("RGB", (out_w, out_h), "white")
    draw = ImageDraw.Draw(canvas)

    items: Tuple[Tuple[str, Image.Image], ...] = (
        ("Clean", clean),
        ("BucketAC", watermarked),
        ("Residual x", residual),
        ("Heatmap", heatmap),
    )
    for i, (label, image) in enumerate(items):
        x = pad + i * (tile_w + pad)
        y = pad + label_h
        canvas.paste(image, (x, y))
        draw.text((x, pad), label, fill=(20, 20, 20))

    if trace:
        payload = str(trace.get("payload", ""))
        recovered = str(trace.get("recovered_prefix", ""))
        success = trace.get("success")
        bit_accuracy = trace.get("bit_accuracy")
        used = trace.get("used_watermark_samples")
        info = (
            f"payload={payload}  recovered={recovered}  "
            f"success={success}  bit_accuracy={bit_accuracy}  samples={used}"
        )
        draw.text((pad, tile_h + label_h + pad * 2), info, fill=(20, 20, 20))
    return canvas


def iter_groups(output_dir: Path) -> Iterable[Tuple[int, Path, Path, Path]]:
    for group_dir in sorted(output_dir.glob("image_*")):
        if not group_dir.is_dir():
            continue
        suffix = group_dir.name.replace("image_", "", 1)
        try:
            image_idx = int(suffix)
        except ValueError:
            continue
        clean = group_dir / "clean.png"
        watermarked = group_dir / "bucketac.png"
        trace = group_dir / "bucketac_trace.json"
        if clean.exists() and watermarked.exists():
            yield image_idx, clean, watermarked, trace


def visualize_one(
    *,
    clean_path: Path,
    watermarked_path: Path,
    trace_path: Path,
    output_dir: Path,
    image_idx: int,
    amplify: float,
    heatmap_max_diff: float,
) -> None:
    clean = load_rgb(clean_path)
    watermarked = load_rgb(watermarked_path)
    if clean.size != watermarked.size:
        raise ValueError(f"image sizes differ: clean={clean.size}, watermarked={watermarked.size}")

    residual = make_residual(clean, watermarked, amplify=float(amplify))
    heatmap = make_heatmap(clean, watermarked, heatmap_max_diff=float(heatmap_max_diff))
    trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None

    group_dir = output_dir / f"image_{image_idx:02d}"
    group_dir.mkdir(parents=True, exist_ok=True)
    clean_out = group_dir / "clean.png"
    wm_out = group_dir / "bucketac.png"
    heatmap_out = group_dir / "difference_heatmap.png"
    residual_out = group_dir / "difference_residual_amplified.png"
    triptych_out = group_dir / "watermark_visualization.png"

    if clean_path.resolve() != clean_out.resolve():
        clean.save(clean_out)
    if watermarked_path.resolve() != wm_out.resolve():
        watermarked.save(wm_out)
    heatmap.save(heatmap_out)
    residual.save(residual_out)
    make_triptych(clean, watermarked, residual, heatmap, trace).save(triptych_out)

    print(f"saved {clean_out}")
    print(f"saved {wm_out}")
    print(f"saved {heatmap_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize BucketAC image watermark evidence.")
    parser.add_argument("--clean", default="")
    parser.add_argument("--watermarked", default="")
    parser.add_argument("--trace", default="")
    parser.add_argument("--output-dir", default="results/cross_modal_bucketac_ddpm")
    parser.add_argument("--batch", action="store_true", help="Process every image_XX group under --output-dir.")
    parser.add_argument("--amplify", type=float, default=48.0)
    parser.add_argument(
        "--heatmap-max-diff",
        type=float,
        default=8.0,
        help="Pixel-difference value mapped to white. Fixed across images for comparability.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.batch:
        groups = list(iter_groups(output_dir))
        if not groups:
            raise SystemExit(f"No image groups found under {output_dir}")
        for image_idx, clean_path, watermarked_path, trace_path in groups:
            visualize_one(
                clean_path=clean_path,
                watermarked_path=watermarked_path,
                trace_path=trace_path,
                output_dir=output_dir,
                image_idx=image_idx,
                amplify=float(args.amplify),
                heatmap_max_diff=float(args.heatmap_max_diff),
            )
        return

    if not args.clean or not args.watermarked:
        raise SystemExit("Pass --batch or provide --clean and --watermarked.")
    visualize_one(
        clean_path=Path(args.clean),
        watermarked_path=Path(args.watermarked),
        trace_path=Path(args.trace) if args.trace else Path(""),
        output_dir=output_dir,
        image_idx=0,
        amplify=float(args.amplify),
        heatmap_max_diff=float(args.heatmap_max_diff),
    )


if __name__ == "__main__":
    main()
