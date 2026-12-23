# FID Benchmarks

Fréchet Inception Distance (FID) measures the distance between distributions of
Inception features extracted from real and generated images. These scripts use
`torch_fidelity.calculate_metrics` with FID enabled. **Lower scores are
better.**

## Available models

| Model | Script | Resolution | Batch size | Generation precision |
| --- | --- | --- | ---: | --- |
| Stable Diffusion 1.5 | [v1.5_FID.py](v1.5_FID.py) | 512×512 | 50 | float16 |
| Stable Diffusion 2.1 | [v2.1_FID.py](v2.1_FID.py) | 768×768 | 32 | float16 |
| SDXL | [SDXL_FID.py](SDXL_FID.py) | 1024×1024 | 8 | float32 |
| Stable Diffusion 3.5 Medium | [v3.5_FID.py](v3.5_FID.py) | 1024×1024 | 4 | bfloat16 |

## Run a benchmark

Install the dependencies from the [repository requirements](../../requirements.txt)
in a CUDA-enabled PyTorch environment. Prepare the COCO 2014 validation captions
and the real-image reference set before running the selected script.

```bash
python accuracy_est/FID/v1.5_FID.py
```

## Experiment settings

- Use 10,000 sorted, unique COCO 2014 validation captions and a reference
  set of 10,000 real COCO validation images.
- Use seed `42`.
- Sweep denoising steps `4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50`.
- SD 1.5 and SD 2.1 use DDIM.
- Configure `coco_annotation_path`, `real_images_path`, `generated_root`,
  `csv_output_file`, `TOTAL_IMAGES`, `FIXED_BATCH_SIZE`, and `step_sizes`.
- SD 1.5 creates a 512×512 real-image reference directory with Lanczos
  resizing when its reference directory is missing or incomplete. Its source
  image directory is also configured in the script.

Each setting saves generated PNGs in a `T<steps>` subdirectory of
`generated_root`, computes FID, and removes that subdirectory in the cleanup
step. Use a dedicated temporary generation directory and provide sufficient disk
space for a full step.

## Output

```csv
Steps,FID,BatchSize,Resolution
```

The scripts initialize the CSV if it does not exist and append one row per
step setting. Failed settings are recorded as `OOM` or `ERROR`.

FID depends on the real-image set, sample count, preprocessing, and feature
extractor. Keep them consistent when comparing experiments.

[Dataset preparation](../../docs/dataset.md) · [Image-quality metrics guide](../../docs/quality-metrics.md)
