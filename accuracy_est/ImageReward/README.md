# ImageReward benchmarks

Run a model-specific script from the repository root, for example:

```bash
python -m pip install image-reward
python accuracy_est/ImageReward/SD1.5_ImageReward.py
```

These scripts evaluate ImageReward v1.0 over the original 512×512 COCO prompt and denoising-step sweeps. Each CSV contains Steps and ImageReward; higher scores are preferred. Update the dataset, model weights and output paths for your CUDA environment.
