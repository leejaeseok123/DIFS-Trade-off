# LPIPS Benchmarks

Learned Perceptual Image Patch Similarity (LPIPS) measures perceptual distance
between paired images. These scripts use `lpips.LPIPS(net="vgg")` to compare
lower-step generations against 100-step reference generations of the same
model, using matching prompts and deterministic seeds. **Lower scores are
better.**

## Available models

| Model | Script | Resolution | Batch size | Generation precision |
| --- | --- | --- | ---: | --- |
| Stable Diffusion 1.5 | [v1.5_LPIPS.py](v1.5_LPIPS.py) | 512×512 | 1 | float16 |
| Stable Diffusion 2.1 | [v2.1_LPIPS.py](v2.1_LPIPS.py) | 768×768 | 1 | float16 |
| SDXL | [SDXL_LPIPS.py](SDXL_LPIPS.py) | 1024×1024 | 1 | float32 |
| Stable Diffusion 3.5 Medium | [v3.5_LPIPS.py](v3.5_LPIPS.py) | 1024×1024 | 1 | bfloat16 |
| Stable Diffusion 3.5 Large | [v3.5-Large_LPIPS.py](v3.5-Large_LPIPS.py) | 1024×1024 | 1 | bfloat16 |
| Stable Diffusion 3.5 Large Turbo | [v3.5-Turbo_LPIPS.py](v3.5-Turbo_LPIPS.py) | 1024×1024 | 1 | bfloat16 |
| FLUX.1-dev | [FLUX.1_LPIPS.py](FLUX.1_LPIPS.py) | 1024×1024 | 1 | bfloat16 |

## Run a benchmark

Install the dependencies from the [repository requirements](../../requirements.txt)
in a CUDA-enabled PyTorch environment. Run the selected script from the repository
root.

```bash
python accuracy_est/LPIPS/v3.5-Large_LPIPS.py
```

## Experiment settings

- Evaluate up to 1,000 sorted, unique COCO 2014 validation captions.
- Use seed `42`.
- Generate references at `REFERENCE_STEP = 100`.
- Sweep evaluation steps `4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50`.
- SD 1.5 and SD 2.1 use DDIM. SD 3.5 Large Turbo uses guidance scale 0.0
  and FLUX.1-dev uses guidance scale 3.5.
- Configure `coco_annotation_path`, `ref_images_path`,
  `csv_output_file`, `TOTAL_IMAGES`, `FIXED_BATCH_SIZE`, and `step_sizes`.
  FLUX also requires its local model checkpoint path.

The scripts generate reference PNGs if the reference directory is missing or
has fewer than the configured number of images. A complete reference directory
is reused on subsequent runs. Reference and generated images are matched by
prompt order and seed, transformed to tensors, and normalized to `[-1, 1]`.

Use a fresh reference directory when the model, prompt order, resolution, seed,
or generation settings change. The reference images require disk space and
are retained for reuse.

## Output

```csv
Steps,LPIPS,NumImages,Resolution
```

The scripts append one row per step setting and initialize the CSV if needed.
`NumImages` records the configured or processed number of images, depending on
the script. Failed settings are recorded as `OOM` or `ERROR`.

[Image-quality metrics guide](../../docs/quality-metrics.md)
