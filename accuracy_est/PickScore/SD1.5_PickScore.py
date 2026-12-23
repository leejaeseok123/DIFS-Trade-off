"""Evaluate SD1.5 with PickScore across denoising steps (higher is better)."""

import sys
import torch
import json
import random
import csv
import os
import gc
import numpy as np

from diffusers import StableDiffusionPipeline, DDIMScheduler
from transformers import AutoProcessor, AutoModel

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
csv_output_file      = "/home/jslee/diffusion_exper/batch_exper/fid/results/SD1.5_PickScore.csv"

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
# PickScore 모델 로드 (CLIP-H 기반)
# -----------------------
print("[*] Loading PickScore...")
pick_processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
pick_model     = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()

# -----------------------
# PickScore 계산 함수 (배치)
# -----------------------
def calc_pickscore(images, prompts):
    image_inputs = pick_processor(images=images, return_tensors="pt", padding=True).to(device)
    text_inputs  = pick_processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        image_embs = pick_model.get_image_features(**image_inputs)
        image_embs = image_embs / image_embs.norm(dim=-1, keepdim=True)
        text_embs  = pick_model.get_text_features(**text_inputs)
        text_embs  = text_embs / text_embs.norm(dim=-1, keepdim=True)
        scale = pick_model.logit_scale.exp()
        scores = scale * (text_embs * image_embs).sum(dim=-1)
    return scores.cpu().float().tolist()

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
    writer.writerow(["Steps", "PickScore"])

print(f"{'Steps':<8} | {'PickScore':<12}")
print("-" * 23)

# -----------------------
# 실험 루프 (step만 반복)
# -----------------------
for T in step_sizes:
    print(f"\n[TEST] Steps={T}, Batch={batch_size}(고정)")

    try:
        torch.cuda.empty_cache()
        gc.collect()

        pick_scores = []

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

                pick_scores.extend(calc_pickscore(images, batch_prompts))

        pick_mean = float(np.mean(pick_scores))

        print(f"{T:<8} | {pick_mean:<12.4f}")
        with open(csv_output_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([T, pick_mean])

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
