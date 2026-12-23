"""Evaluate SD1.5 with ImageReward across denoising steps (higher is better)."""

import sys
import torch
import json
import random
import csv
import os
import gc
import numpy as np

from diffusers import StableDiffusionPipeline, DDIMScheduler
import ImageReward as RM

sys.stdout.reconfigure(line_buffering=True)

# -----------------------
# 설정 (SD1.5)
# -----------------------
SEED = 42
device = "cuda"

total_images = 1000
batch_size   = 1
step_sizes   = [4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50]

H, W = 512, 512

coco_annotation_path = "/home/jslee/diffusion_exper/batch_exper/dataset/coco2014/annotation/captions_val2014.json"
csv_output_file      = "/home/jslee/diffusion_exper/batch_exper/fid/results/SD1.5_ImageReward.csv"

# -----------------------
# Seed 고정
# -----------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# -----------------------
# COCO prompt 로드
# -----------------------
def load_coco_prompts(path, n):
    print("[*] Loading COCO prompts...")
    with open(path, 'r') as f:
        data = json.load(f)
    captions = list(set([ann['caption'] for ann in data['annotations']]))
    captions = sorted(captions)
    return captions[:n]

prompt_pool = load_coco_prompts(coco_annotation_path, total_images)

# -----------------------
# SD1.5 모델 로드
# -----------------------
print("[*] Loading SD1.5 (runwayml/stable-diffusion-v1-5)...")
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,          # 필터 모델 로드 안 함
    requires_safety_checker=False # 필터링 경고 비활성화
).to(device)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

pipe.enable_attention_slicing()

try:
    import xformers
    pipe.enable_xformers_memory_efficient_attention()
    print("[*] xformers ON")
except ImportError:
    print("[!] xformers 없음")

pipe.set_progress_bar_config(disable=True)

# -----------------------
# ImageReward 모델 로드 (로컬 경로 지정)
# -----------------------
print("[*] Loading ImageReward from local path...")
local_weights_dir = "/home/jslee/diffusion_exper/weights/ImageReward"

# download_root에 파일이 있으면 다운로드를 건너뛰고 해당 파일들을 로드합니다.
reward_model = RM.load("ImageReward-v1.0", download_root=local_weights_dir).to(device)
print("[*] 평가 모델 로드 완료!\n")

# -----------------------
# ImageReward 계산 함수 (1장씩, 배치 API 없음)
# -----------------------
def calc_imagereward(images, prompts):
    scores = []
    for img, prompt in zip(images, prompts):
        with torch.no_grad():
            s = reward_model.score(prompt, img)
        scores.append(float(s))
    return scores

# -----------------------
# Warm-up
# -----------------------
print("[*] Warm-up 중...")
with torch.inference_mode():
    _ = pipe(prompt_pool[:2], num_inference_steps=5, height=H, width=W)
torch.cuda.synchronize()
print("[*] Warm-up 완료!\n")

# -----------------------
# CSV 초기화
# -----------------------
os.makedirs(os.path.dirname(csv_output_file), exist_ok=True)
with open(csv_output_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Steps", "ImageReward"])

print(f"{'Steps':<8} | {'ImageReward':<12}")
print("-" * 23)

# -----------------------
# 실험 루프 (step만 반복)
# -----------------------
for T in step_sizes:
    print(f"\n[TEST] Steps={T}, Batch={batch_size}(고정)")

    try:
        torch.cuda.empty_cache()
        gc.collect()

        ir_scores = []

        with torch.inference_mode():
            for i in range(0, total_images, batch_size):
                batch_prompts = prompt_pool[i:i+batch_size]
                if not batch_prompts:
                    break

                generator = torch.Generator(device="cuda").manual_seed(SEED + i)
                images = pipe(
                    batch_prompts,
                    num_inference_steps=T,
                    height=H, width=W,
                    generator=generator
                ).images

                ir_scores.extend(calc_imagereward(images, batch_prompts))

        ir_mean = float(np.mean(ir_scores))

        print(f"{T:<8} | {ir_mean:<12.4f}")
        with open(csv_output_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([T, ir_mean])

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"  → OOM! T={T} 스킵")
            torch.cuda.empty_cache()
            gc.collect()
            with open(csv_output_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([T, "OOM"])
        else:
            print(f"  → 에러: {e}")
            with open(csv_output_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([T, "ERROR"])

    finally:
        torch.cuda.empty_cache()

print(f"\n[✔] 완료 → {os.path.abspath(csv_output_file)}")
