#!/usr/bin/env python3
"""
Benchmark FastSAM-s FPS on real-world video frames using PyTorch MPS (Apple GPU).

Usage:
    python benchmark_fastsam_coreml.py [video.mp4]

If no video is given, downloads a short robotics clip automatically via yt-dlp.
"""
import sys
import os
import time
import subprocess
import shutil
import numpy as np
import cv2
import PIL.Image
import torch
from ultralytics import FastSAM

IMAGE_SIZE = 640  # FastSAM default input size
WARMUP = 5
FRAMES_TO_BENCH = 50
WEIGHTS_PATH = "/tmp/fastsam_s.pt"

DEMO_VIDEO_URL = "https://www.youtube.com/watch?v=fn3KWM1kuAw"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        print("Downloading FastSAM-s weights...")
        model = FastSAM("FastSAM-s.pt")
        shutil.copy2(model.ckpt_path, WEIGHTS_PATH)
        print(f"Weights saved to {WEIGHTS_PATH}")
    else:
        print(f"Weights already at {WEIGHTS_PATH}")
    model = FastSAM(WEIGHTS_PATH)
    print(f"Model loaded. Running on: {DEVICE}")
    return model


def run_inference(model, img_pil):
    """Run FastSAM inference on a single PIL image. Returns results."""
    return model(img_pil, device=DEVICE, retina_masks=True,
                 imgsz=IMAGE_SIZE, conf=0.4, iou=0.9, verbose=False)


def get_video_frames(video_path, n_frames):
    """Extract up to n_frames evenly-spaced frames from a video as PIL images."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = set(np.linspace(0, total - 1, min(n_frames, total), dtype=int))
    frames = []
    i = 0
    while cap.isOpened() and len(frames) < n_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if i in indices:
            img = PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(img)
        i += 1
    cap.release()
    return frames


def download_demo_video():
    path = "/tmp/sam2_bench_video.mp4"
    if os.path.exists(path):
        return path
    print("Downloading demo video from YouTube (first 30s)...")
    subprocess.run([
        "yt-dlp", DEMO_VIDEO_URL,
        "--download-sections", "*0:00-0:30",
        "-f", "bestvideo[height<=720]+bestaudio",
        "--merge-output-format", "mp4",
        "-o", path, "--quiet"
    ], check=True)
    return path


def main():
    model = load_model()

    video_path = sys.argv[1] if len(sys.argv) > 1 else download_demo_video()
    print(f"Video: {video_path}")

    n_total = WARMUP + FRAMES_TO_BENCH
    frames = get_video_frames(video_path, n_total)
    print(f"Extracted {len(frames)} frames ({WARMUP} warmup + {len(frames)-WARMUP} benchmarked)")

    print(f"\nWarming up on {DEVICE}...")
    for f in frames[:WARMUP]:
        run_inference(model, f)

    print("Benchmarking...")
    t0 = time.perf_counter()
    for f in frames[WARMUP:]:
        run_inference(model, f)
    elapsed = time.perf_counter() - t0

    n = len(frames) - WARMUP
    fps = n / elapsed
    ms_per_frame = elapsed / n * 1000

    print(f"\n{'='*40}")
    print(f"  Model              : FastSAM-s (PyTorch {DEVICE.upper()})")
    print(f"  Input size         : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Frames benchmarked : {n}")
    print(f"  Total time         : {elapsed:.2f}s")
    print(f"  Throughput         : {fps:.1f} FPS")
    print(f"  Latency            : {ms_per_frame:.1f} ms/frame")
    print(f"{'='*40}")
    if fps >= 25:
        print("  >> Real-time capable (>=25 FPS)")
    elif fps >= 10:
        print("  >> Near real-time (>=10 FPS)")
    else:
        print("  >> Below real-time — may need frame skipping for live video")


if __name__ == "__main__":
    main()
