#!/usr/bin/env python3
"""
Benchmark CoreML SAM2.1-tiny FPS on real-world video frames.
Measures full pipeline: image encode + prompt encode + mask decode.
Uses a fixed center-point prompt (simulating live video object tracking).

Usage:
    python benchmark_sam2_coreml.py [video.mp4]

If no video is given, downloads a short robotics clip automatically via yt-dlp.
"""
import sys
import os
import glob
import time
import subprocess
import tempfile
import numpy as np
import PIL.Image
import cv2
import coremltools as ct
from huggingface_hub import snapshot_download

MODEL_REPO = "apple/coreml-sam2.1-tiny"
IMAGE_SIZE = 1024  # encoder expects 1024x1024
WARMUP = 5
FRAMES_TO_BENCH = 50

DEMO_VIDEO_URL = "https://www.youtube.com/watch?v=fn3KWM1kuAw"


def load_models():
    import shutil
    print(f"Downloading/loading {MODEL_REPO} ...")
    path = snapshot_download(MODEL_REPO)

    # HF stores weights as symlinks; coremltools copies to /tmp and breaks them.
    # Resolve by copying with symlinks followed (copy_function=shutil.copy2).
    local_dir = "/tmp/coreml_sam2_resolved"
    if not os.path.exists(local_dir):
        print("Resolving symlinks into /tmp/coreml_sam2_resolved ...")
        shutil.copytree(path, local_dir, copy_function=shutil.copy2)

    opts = {"compute_units": ct.ComputeUnit.ALL}
    enc  = ct.models.MLModel(f"{local_dir}/SAM2_1TinyImageEncoderFLOAT16.mlpackage",  **opts)
    pe   = ct.models.MLModel(f"{local_dir}/SAM2_1TinyPromptEncoderFLOAT16.mlpackage", **opts)
    dec  = ct.models.MLModel(f"{local_dir}/SAM2_1TinyMaskDecoderFLOAT16.mlpackage",   **opts)
    print("Models loaded.")
    return enc, pe, dec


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
            frames.append(img.resize((IMAGE_SIZE, IMAGE_SIZE)))
        i += 1
    cap.release()
    return frames


def download_demo_video():
    path = "/tmp/sam2_bench_video.mp4"
    if os.path.exists(path):
        return path
    print(f"Downloading demo video from YouTube (first 30s)...")
    subprocess.run([
        "yt-dlp", DEMO_VIDEO_URL,
        "--download-sections", "*0:00-0:30",
        "-f", "bestvideo[height<=720]+bestaudio",
        "--merge-output-format", "mp4",
        "-o", path, "--quiet"
    ], check=True)
    return path


def run_pipeline(enc, pe, dec, img_pil, point_xy):
    """Run full SAM2 pipeline with a single point prompt. Returns mask array."""
    # 1. Image encoder
    enc_out = enc.predict({"image": img_pil})

    # 2. Prompt encoder — single foreground point, normalized to [0, IMAGE_SIZE]
    points = np.array([[[point_xy[0], point_xy[1]]]], dtype=np.float32)  # (1,1,2)
    labels = np.array([[1]], dtype=np.float32)                            # (1,1) foreground=1
    pe_out = pe.predict({"points": points, "labels": labels})

    # 3. Mask decoder
    dec_out = dec.predict({
        "image_embedding":  enc_out["image_embedding"],
        "sparse_embedding": pe_out["sparse_embeddings"],
        "dense_embedding":  pe_out["dense_embeddings"],
        "feats_s0":         enc_out["feats_s0"],
        "feats_s1":         enc_out["feats_s1"],
    })

    masks  = dec_out["low_res_masks"]   # (1, 3, 256, 256)
    scores = dec_out["scores"]          # (1, 3)
    best   = int(np.argmax(scores[0]))
    return masks[0, best] > 0.0         # (256, 256) bool


def main():
    enc, pe, dec = load_models()

    video_path = sys.argv[1] if len(sys.argv) > 1 else download_demo_video()
    print(f"Video: {video_path}")

    n_total = WARMUP + FRAMES_TO_BENCH
    frames = get_video_frames(video_path, n_total)
    print(f"Extracted {len(frames)} frames ({WARMUP} warmup + {len(frames)-WARMUP} benchmarked)")

    # Center-point prompt — simulates tracking a fixed object in frame
    point = (IMAGE_SIZE / 2, IMAGE_SIZE / 2)

    print("\nWarming up (letting Neural Engine JIT compile)...")
    for img in frames[:WARMUP]:
        run_pipeline(enc, pe, dec, img, point)

    print("Benchmarking...")
    t0 = time.perf_counter()
    for img in frames[WARMUP:]:
        run_pipeline(enc, pe, dec, img, point)
    elapsed = time.perf_counter() - t0

    n = len(frames) - WARMUP
    fps = n / elapsed
    ms_per_frame = elapsed / n * 1000

    print(f"\n{'='*40}")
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
