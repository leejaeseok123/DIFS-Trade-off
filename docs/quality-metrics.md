# Image-quality metrics

DIFS evaluates five complementary image-quality metrics. No single
metric fully represents perceptual quality, so interpret them together with
latency and experiment settings.

## CLIP score

CLIP embeds each prompt and generated image into a shared representation. The
scripts compute cosine similarity and average it across the evaluated prompts.
Higher values indicate stronger text–image alignment under the selected CLIP
model.

Run an available model script, for example:

```bash
python accuracy_est/CLIP/v1.5_CLIP.py
```

### Additional CLIP benchmarks

| Model | Resolution | Script |
| --- | --- | --- |
| Stable Diffusion 3.5 Large | 1024x1024 | `accuracy_est/CLIP/v3.5-Large_CLIP.py` |
| Stable Diffusion 3.5 Large Turbo | 1024x1024 | `accuracy_est/CLIP/v3.5-Turbo_CLIP.py` |
| FLUX.1-dev | 1024x1024 | `accuracy_est/CLIP/FLUX.1_CLIP.py` |

These scripts use the same `openai/clip-vit-base-patch32` cosine-similarity
scoring as the existing CLIP benchmarks, with batch size 1, bfloat16 model
precision, seed 42, and up to 1,000 sorted unique COCO 2014 validation
captions. They sweep 4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, and 50
denoising steps, matching the standalone latency and LPIPS benchmarks.
SD 3.5 Large Turbo uses guidance scale 0.0 and FLUX.1-dev uses guidance
scale 3.5. The FLUX script loads the locally configured model checkpoint.
The combined historical SD 3.5 Large experiment logged scaled CLIP logits;
use these cosine-similarity scripts when comparing models on the same metric.

## FID

Fréchet Inception Distance compares feature distributions for real and
generated image sets. Lower values indicate that the generated distribution is
closer to the real-image distribution. FID is sensitive to sample count,
preprocessing, and the exact reference set, so comparisons require identical
protocols.

```bash
python accuracy_est/FID/v1.5_FID.py
```

## LPIPS

LPIPS measures perceptual distance between paired images. These experiments
use high-step generations as references and compare lower-step generations
created from matching prompts and deterministic seeds. Lower values indicate
greater similarity to the reference generation.

```bash
python accuracy_est/LPIPS/v1.5_LPIPS.py
```

### Available LPIPS benchmarks

| Model | Resolution | Script |
| --- | --- | --- |
| Stable Diffusion 1.5 | 512x512 | `accuracy_est/LPIPS/v1.5_LPIPS.py` |
| Stable Diffusion 2.1 | 768x768 | `accuracy_est/LPIPS/v2.1_LPIPS.py` |
| SDXL | 1024x1024 | `accuracy_est/LPIPS/SDXL_LPIPS.py` |
| Stable Diffusion 3.5 Medium | 1024x1024 | `accuracy_est/LPIPS/v3.5_LPIPS.py` |
| Stable Diffusion 3.5 Large | 1024x1024 | `accuracy_est/LPIPS/v3.5-Large_LPIPS.py` |
| Stable Diffusion 3.5 Large Turbo | 1024x1024 | `accuracy_est/LPIPS/v3.5-Turbo_LPIPS.py` |
| FLUX.1-dev | 1024x1024 | `accuracy_est/LPIPS/FLUX.1_LPIPS.py` |

Run benchmark scripts from the repository root. Update the COCO annotation,
output, and model paths before running an experiment. Reference image
generation may require substantial GPU time and disk space.

## PickScore

PickScore uses the learned image and text embeddings from
`yuvalkirstain/PickScore_v1` with the CLIP-H processor. The scripts compute
the scaled cosine similarity for each prompt–image pair and average the scores.
Higher scores are preferred.

```bash
python accuracy_est/PickScore/SD1.5_PickScore.py
```

## ImageReward

ImageReward v1.0 evaluates how well a generated image satisfies human
preferences conditioned on the prompt. The scripts score each image and
average the rewards across prompts. Higher scores are preferred.

```bash
python accuracy_est/ImageReward/SD1.5_ImageReward.py
```

Both folders provide independent benchmarks for SD 1.5, SD 2.1, SD 3.5 Medium,
SD 3.5 Large, SD 3.5 Large Turbo, and FLUX.1-dev. They preserve the generation
settings of the original combined benchmarks (512×512, up to 1,000 sorted
unique COCO 2014 validation captions, batch size 1, seed 42, and the original
denoising-step sweep). The CSV outputs contain `Steps` and either
`PickScore` or `ImageReward`, and use separate metric-specific filenames.

Set `coco_annotation_path` and `csv_output_file` for your environment.
ImageReward also uses `local_weights_dir`. The FLUX scripts use a local
FLUX.1-dev checkpoint and the PickScore FLUX script uses cached scoring
weights. Model revisions are inherited from the original scripts and are not
pinned. A CUDA GPU with enough memory for the diffusion and metric models is
required.

## Interpreting a step sweep

Increasing denoising steps usually increases latency, but quality metrics may
improve unevenly or plateau. Plot each metric against measured latency rather
than assuming that step count has the same cost across models and resolutions.

Record the model identifier, model revision, resolution, seed policy, prompt
subset, sample count, step list, and metric implementation with every result.
