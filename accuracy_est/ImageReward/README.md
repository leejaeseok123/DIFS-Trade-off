# ImageReward Benchmarks

ImageReward is a learned reward model for human preferences in text-to-image
generation. These scripts load `ImageReward-v1.0` and average the reward
returned by `reward_model.score(prompt, image)` across generated images.
**Higher scores are better.**

## Available models

| Model | Script | Resolution | Batch size | Generation precision |
| --- | --- | --- | ---: | --- |
| Stable Diffusion 1.5 | [SD1.5_ImageReward.py](SD1.5_ImageReward.py) | 512×512 | 1 | float16 |
| Stable Diffusion 2.1 | [SD2.1_ImageReward.py](SD2.1_ImageReward.py) | 512×512 | 1 | float16 |
| Stable Diffusion 3.5 Medium | [SD3.5-medium_ImageReward.py](SD3.5-medium_ImageReward.py) | 512×512 | 1 | float16 |
| Stable Diffusion 3.5 Large | [SD3.5-large_ImageReward.py](SD3.5-large_ImageReward.py) | 512×512 | 1 | float16 |
| Stable Diffusion 3.5 Large Turbo | [SD3.5-turbo_ImageReward.py](SD3.5-turbo_ImageReward.py) | 512×512 | 1 | float16 |
| FLUX.1-dev | [FLUX_ImageReward.py](FLUX_ImageReward.py) | 512×512 | 1 | bfloat16 |

## Run a benchmark

Install the dependencies from the [repository requirements](../../requirements.txt)
in a CUDA-enabled PyTorch environment. ImageReward is provided by the
`image-reward` Python package.

```bash
python -m pip install image-reward
python accuracy_est/ImageReward/SD1.5_ImageReward.py
```

## Experiment settings

- Evaluate up to 1,000 sorted, unique COCO 2014 validation captions.
- Use seed `42`.
- Generate 512×512 images for all six models.
- Use batch size `1`.
- Sweep denoising steps `4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50`.
- Configure `coco_annotation_path`, `csv_output_file`, `local_weights_dir`,
  `total_images`, `batch_size`, and `step_sizes`.
- The FLUX script also requires the local checkpoint path in `FLUX_MODEL_ID`.

The reward model scores each generated image individually. Its weights must be
available in the configured directory or accessible for the model loader.

## Output

```csv
Steps,ImageReward
```

Each step setting produces one mean reward. Failed settings are recorded as
`OOM` or `ERROR`. The script initializes a new CSV when it starts.

The generation configuration is inherited from the original combined
PickScore and ImageReward experiments. Keep the scorer checkpoint, prompts,
resolution, and inference settings consistent across runs.

[Image-quality metrics guide](../../docs/quality-metrics.md)
