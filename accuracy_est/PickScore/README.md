# PickScore benchmarks

Run a model-specific script from the repository root, for example:

```bash
python accuracy_est/PickScore/SD1.5_PickScore.py
```

These scripts evaluate PickScore v1 over the original 512×512 COCO prompt and denoising-step sweeps. Each CSV contains Steps and PickScore; higher scores are preferred. Update the dataset, model weights and output paths for your CUDA environment. The FLUX script uses locally cached scoring weights.
