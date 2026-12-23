# PickScore Benchmarks

PickScore evaluates human preference for a prompt–image pair. These benchmarks
use `yuvalkirstain/PickScore_v1` and the
`laion/CLIP-ViT-H-14-laion2B-s32B-b79K` processor. The implementation
averages the model's scaled cosine similarity across generated images.
**Higher scores are better.**

## Available models

| Model | Script | Resolution | Batch size | Generation precision |
| --- | --- | --- | ---: | --- |
| Stable Diffusion 1.5 | [SD1.5_PickScore.py](SD1.5_PickScore.py) | 512×512 | 1 | float16 |
| Stable Diffusion 2.1 | [SD2.1_PickScore.py](SD2.1_PickScore.py) | 512×512 | 1 | float16 |
| Stable Diffusion 3.5 Medium | [SD3.5-medium_PickScore.py](SD3.5-medium_PickScore.py) | 512×512 | 1 | float16 |
| Stable Diffusion 3.5 Large | [SD3.5-large_PickScore.py](SD3.5-large_PickScore.py) | 512×512 | 1 | float16 |
| Stable Diffusion 3.5 Large Turbo | [SD3.5-turbo_PickScore.py](SD3.5-turbo_PickScore.py) | 512×512 | 1 | float16 |
| FLUX.1-dev | [FLUX_PickScore.py](FLUX_PickScore.py) | 512×512 | 1 | bfloat16 |

## Run a benchmark

Install the dependencies from the [repository requirements](../../requirements.txt)
in a CUDA-enabled PyTorch environment. Run the selected script from the repository
root.

```bash
python accuracy_est/PickScore/SD1.5_PickScore.py
```

## Experiment settings

- Evaluate up to 1,000 sorted, unique COCO 2014 validation captions.
- Use seed `42`.
- Generate 512×512 images for all six models.
- Use batch size `1`.
- Sweep denoising steps `4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50`.
- Configure `coco_annotation_path`, `csv_output_file`, `total_images`,
  `batch_size`, and `step_sizes`. The FLUX script uses `FLUX_MODEL_ID`
  and local-only cached PickScore weights. Configure the model cache before
  running it.

## Output

```csv
Steps,PickScore
```

Each step setting produces one mean score. Failed settings are recorded as
`OOM` or `ERROR`. The script initializes a new CSV when it starts.

The generation configuration is inherited from the original combined
PickScore and ImageReward experiments. Keep the scorer checkpoint, prompts,
resolution, and inference settings consistent across runs.

[Image-quality metrics guide](../../docs/quality-metrics.md)
