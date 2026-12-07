# BucketAC DDPM Image Demo

This cross-modal demonstration applies bucket-level arithmetic coding to image generation.

The demo uses the local diffusers DDPM model at
`models/ddpm-ema-celebahq-256` and applies BucketAC during the reverse sampling
process. Selected scalar sampler states are driven by discretized Gaussian
samples:

1. Build a 256-bin approximation of `N(0, 1)`.
2. Use BucketAC to select a target bucket from the payload bits.
3. Sample a Gaussian bin inside that bucket with the original bin probability.
4. Inject the resulting small perturbation into late DDPM reverse steps.
5. Save the image, BucketAC trace, and recovered payload summary.

Install optional image-generation dependencies in the experiment environment:

```bash
python -m pip install diffusers Pillow
```

Run one CelebA-HQ-256 demo image from the local model directory:

```bash
bash scripts/experiments/tracer/run.sh image-demo \
  --model models/ddpm-ema-celebahq-256 \
  --output-dir evaluation/results/cross_modal_bucketac_ddpm \
  --num-images 1 \
  --watermark-samples 4096 \
  --watermark-timesteps 50
```

To match the ANStega-style payload scale in the reference figure, use roughly
463 kbits per image:

```bash
bash scripts/experiments/tracer/run.sh image-demo \
  --model models/ddpm-ema-celebahq-256 \
  --output-dir evaluation/results/cross_modal_bucketac_ddpm_463k \
  --num-images 4 \
  --cuda-visible-devices 0 \
  --payload-bits 463000 \
  --watermark-samples 260000 \
  --watermark-timesteps 50 \
  --watermark-scale 0.005 \
  --heatmap-max-diff 8
```

For `M=4`, BucketAC can consume up to about 2 bits per successful watermark
sample when bucket probabilities are near uniform. In practice, use a margin
above `payload_bits / 2`; for 463 kbits, `260000` samples is a reasonable first
try. Increase `--watermark-samples` if `summary.csv` reports `success=False`.

Because `models/ddpm-ema-celebahq-256` is the script default, the shorter command
also works:

```bash
bash scripts/experiments/tracer/run.sh image-demo
```

Outputs:

- `image_00/clean.png`: baseline DDPM sample with the same seed.
- `image_00/bucketac.png`: BucketAC-watermarked DDPM sample.
- `image_00/difference_heatmap.png`: heatmap of `|bucketac - clean|`.
- `image_00/bucketac_trace.json`: sampled bins, buckets, AC interval states, and recovered bits.
- `summary.csv`: payload recovery status for all generated images. Large payloads
  are recorded by length and SHA-256 hash rather than printed in full.

Regenerate difference heatmaps for every image group if needed:

```bash
bash scripts/experiments/tracer/run.sh image-visualization \
  --output-dir evaluation/results/cross_modal_bucketac_ddpm_463k \
  --batch
```

Each `image_XX/` directory will then contain the three display images:

- `clean.png`
- `bucketac.png`
- `difference_heatmap.png`

Heatmaps use a fixed mapping across images: black means zero or near-zero
difference, red means moderate difference, and white means a pixel difference at
or above `--heatmap-max-diff` after comparing the clean and BucketAC image.

This demo is intended to support a paper statement like:

> We apply BucketAC to the sampling stage of a DDPM by discretizing selected
> stochastic sampling outcomes and embedding the payload through bucket
> selection. The generated images remain visually coherent while the saved
> sampling trace allows successful payload recovery.
