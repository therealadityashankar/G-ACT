#!/usr/bin/env python3
"""
Benchmark YOLOE-26s FPS on real-world video frames using PyTorch MPS (Apple GPU).

Usage:
    python benchmark_yoloe.py [video.mp4]

If no video is given, uses /tmp/sam2_bench_video.mp4 (the robotics clip).
YOLOE-26s is the smallest YOLOE model (~26M params, real-time segment-everything).
"""
import sys
import os
import time
import shutil
import numpy as np
import cv2
import PIL.Image
import torch
from ultralytics import YOLO

IMAGE_SIZE = 640
WARMUP = 5
FRAMES_TO_BENCH = 50
WEIGHTS_PATH = "/tmp/yoloe_26s_seg.pt"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


CLASSES = ["person", "robot arm", "table", "screen", "monitor", "chair", "object", "box", "cup"]

def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        print("Downloading YOLOE-26s-seg weights...")
        model = YOLO("yoloe-26s-seg.pt")
        shutil.copy2(model.ckpt_path, WEIGHTS_PATH)
        print(f"Weights saved to {WEIGHTS_PATH}")
    else:
        print(f"Weights already at {WEIGHTS_PATH}")
    model = YOLO(WEIGHTS_PATH)
    model.set_classes(CLASSES)
    model.export(format="coreml")
    coreml_model = YOLO("yoloe-26s-seg.mlpackage")
    print(f"Model loaded. Running on: {DEVICE}")
    return coreml_model


def run_inference(model, img_pil):
    """Run YOLOE inference on a single PIL image."""
    return model(img_pil, device=DEVICE, imgsz=IMAGE_SIZE,
                 conf=0.05, verbose=False)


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


def render_seg_frame(img_pil, results):
    """Draw segmentation masks overlaid on image."""
    frame = np.array(img_pil)
    H, W = frame.shape[:2]
    if results[0].masks is not None:
        masks = results[0].masks.data.cpu().numpy()  # (N, mH, mW)
        for mask in masks:
            m = cv2.resize(mask, (W, H)) > 0.5
            color = np.random.randint(80, 255, 3, dtype=np.uint8)
            frame[m] = (frame[m] * 0.45 + color * 0.55).astype(np.uint8)
    return frame


def main():
    model = load_model()

    video_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sam2_bench_video.mp4"
    if not os.path.exists(video_path):
        raise SystemExit(f"Video not found: {video_path}\nRun benchmark_fastsam_coreml.py first to download demo video.")
    print(f"Video: {video_path}")

    n_total = WARMUP + FRAMES_TO_BENCH
    frames = get_video_frames(video_path, n_total)
    print(f"Extracted {len(frames)} frames ({WARMUP} warmup + {len(frames)-WARMUP} benchmarked)")

    print(f"\nWarming up on {DEVICE}...")
    for f in frames[:WARMUP]:
        run_inference(model, f)

    print("Benchmarking + writing seg video...")
    out_path = "/tmp/yoloe_seg_output.mp4"
    W, H = frames[WARMUP].size
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"avc1"), 10, (W, H))
    t0 = time.perf_counter()
    for f in frames[WARMUP:]:
        res = run_inference(model, f)
        writer.write(cv2.cvtColor(render_seg_frame(f, res), cv2.COLOR_RGB2BGR))
    writer.release()
    elapsed = time.perf_counter() - t0
    print(f"Seg video saved: {out_path}")

    n = len(frames) - WARMUP
    fps = n / elapsed
    ms_per_frame = elapsed / n * 1000

    print(f"\n{'='*40}")
    print(f"  Model              : YOLOE-26s-seg (PyTorch {DEVICE.upper()})")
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
