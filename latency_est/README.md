# Latency and Throughput Benchmarks

These scripts measure the wall-clock time of a single inference batch,
compute image throughput, and record peak allocated GPU memory across
denoising-step counts and batch sizes.

## Available models

| Model | Script | Resolution | Generation precision | Output CSV |
| --- | --- | --- | --- | --- |
| Stable Diffusion 1.5 | [SD_v1.5.py](SD_v1.5.py) | 512×512 | float16 | `SD_v1.5_scaling.csv` |
| Stable Diffusion 2.1 | [SD_v2.1.py](SD_v2.1.py) | 768×768 | float16 | `SD_v2.1_scaling.csv` |
| SDXL | [SDXL.py](SDXL.py) | 1024×1024 | float32 | `SDXL_scaling.csv` |
| Stable Diffusion 3.5 Medium | [SD_v3.5.py](SD_v3.5.py) | 1024×1024 | bfloat16 | `SD3.5_scaling.csv` |
| Stable Diffusion 3.5 Large | [SD_v3.5-Large.py](SD_v3.5-Large.py) | 1024×1024 | bfloat16 | `SD3.5-large_latency_scaling.csv` |
| Stable Diffusion 3.5 Large Turbo | [SD_v3.5-Turbo.py](SD_v3.5-Turbo.py) | 1024×1024 | bfloat16 | `SD3.5-turbo_latency_scaling.csv` |
| FLUX.1-dev | [FLUX.1.py](FLUX.1.py) | 1024×1024 | bfloat16 | `FLUX.1_latency_scaling.csv` |

## Run a benchmark

Install the [repository requirements](../requirements.txt) in a CUDA-enabled
PyTorch environment. Configure `coco_annotation_path` and `csv_output_file`
in the selected script. FLUX.1-dev also requires its local model checkpoint.
Run from the repository root.

```bash
python latency_est/SD_v3.5-Large.py
python latency_est/SD_v3.5-Turbo.py
python latency_est/FLUX.1.py
```

## Experiment settings

- Use seed `42` and up to 300 sorted unique COCO 2014 validation captions as
  the prompt pool.
- Sweep batch sizes `1, 2, 4, 8, 16, 32, 64, 80, 96, 128`.
- Sweep denoising steps `4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50`.
- SD 1.5 and SD 2.1 use DDIM. SD 3.5 Large uses guidance scale 7.0,
  SD 3.5 Large Turbo uses 0.0, and FLUX.1-dev uses 3.5.
- Edit `batch_sizes` and `step_sizes` to run a reduced experiment. Use
  `batch_sizes = [4]` for the original fixed-batch latency configuration.

The pipelines are loaded and warmed up before timing. Synchronization
surrounds the measured inference call to account for asynchronous CUDA work.

## Output

```csv
Batch,Steps,User_Latency_s,Throughput_img_s,Peak_Mem_GB
```

| Column | Meaning |
| --- | --- |
| `Batch` | Number of prompts in the measured inference batch |
| `Steps` | Denoising steps per image |
| `User_Latency_s` | End-to-end wall-clock time for one model inference batch |
| `Throughput_img_s` | Batch size divided by measured batch latency |
| `Peak_Mem_GB` | Peak PyTorch-allocated GPU memory in GiB |

Each script initializes its CSV on launch. An `OOM` row records a failed
setting and larger batches are skipped for that step count.

Use consistent hardware, generation precision, resolution, and timing
protocol when comparing results. The historical full-workload scaling
scripts also recorded system latency and GPU utilization. These standalone
benchmarks use the single-batch metric schema above.

Original fixed-batch reference scripts [Large](https://github.com/leejaeseok123/diffusers/blob/main/large_latency.py),
[Turbo](https://github.com/leejaeseok123/diffusers/blob/main/turbo_latency.py), and
[FLUX](https://github.com/leejaeseok123/diffusers/blob/main/FLUX_latency.py).

[Latency and throughput guide](../docs/latency-benchmarks.md)
