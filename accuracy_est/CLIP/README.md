# CLIP Score Benchmarks

CLIP measures alignment between a generated image and its text prompt. These
scripts use `openai/clip-vit-base-patch32` and compute the average cosine
similarity of normalized image and text embeddings. **Higher scores are
better.**

## Available models

| Model | Script | Resolution | Batch size | Generation precision |
| --- | --- | --- | ---: | --- |
| Stable Diffusion 1.5 | [v1.5_CLIP.py](v1.5_CLIP.py) | 512×512 | 20 | float16 |
| Stable Diffusion 2.1 | [v2.1_CLIP.py](v2.1_CLIP.py) | 768×768 | 20 | float16 |
| SDXL | [SDXL_CLIP.py](SDXL_CLIP.py) | 1024×1024 | 16 | float32 |
| Stable Diffusion 3.5 Medium | [v3.5_CLIP.py](v3.5_CLIP.py) | 1024×1024 | 10 | bfloat16 |
| Stable Diffusion 3.5 Large | [v3.5-Large_CLIP.py](v3.5-Large_CLIP.py) | 1024×1024 | 1 | bfloat16 |
| Stable Diffusion 3.5 Large Turbo | [v3.5-Turbo_CLIP.py](v3.5-Turbo_CLIP.py) | 1024×1024 | 1 | bfloat16 |
| FLUX.1-dev | [FLUX.1_CLIP.py](FLUX.1_CLIP.py) | 1024×1024 | 1 | bfloat16 |

## Run a benchmark

Install the dependencies from the [repository requirements](../../requirements.txt)
in a CUDA-enabled PyTorch environment. Run the selected script from the repository
root.

```bash
python accuracy_est/CLIP/v3.5-Large_CLIP.py
```

## Experiment settings

- Evaluate up to 1,000 sorted, unique COCO 2014 validation captions.
- Use seed `42`.
- Sweep denoising steps `4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50`.
- SD 1.5 and SD 2.1 use DDIM. SD 3.5 Large Turbo uses guidance scale 0.0
  and FLUX.1-dev uses guidance scale 3.5.
- Edit `coco_annotation_path`, `csv_output_file`, `total_images`,
  `batch_size`, and `step_sizes` in the selected script. FLUX also requires
  the local model checkpoint path.

Check the COCO caption path before running SDXL, because its script falls back
to repeated example prompts when the annotation file is missing.

## Output

```csv
Steps,CLIP_Score
```

Each row reports the mean CLIP score at one denoising-step setting. Failed
settings are recorded as `OOM` or `ERROR`. The SDXL script appends to an
existing output CSV. The other scripts initialize a new output CSV.

Use the same scoring model, prompt subset, generation settings, and seed
policy for comparisons. The historical combined SD 3.5 Large benchmark used
scaled logits, so rerun the standalone CLIP script for cosine-similarity
comparisons.

[Image-quality metrics guide](../../docs/quality-metrics.md)
