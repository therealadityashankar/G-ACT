#!/usr/bin/env python3
"""
Benchmark FastSAM-s + MobileCLIP-S1 pipeline FPS on real-world video frames.

FastSAM produces per-segment masks; MobileCLIP scores each crop against text prompts.
MobileCLIP-S0 is ~3x faster than CLIP ViT-B/32 with comparable accuracy.

Usage:
    python benchmark_clip_fastsam.py [video.mp4]

If no video is given, downloads a short robotics clip automatically via yt-dlp.

Requires: pip install open_clip_torch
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
import torch.nn.functional as F
import open_clip
from ultralytics import FastSAM

IMAGE_SIZE = 640        # FastSAM default input size
CLIP_SIZE = 224         # MobileCLIP input resolution
MAX_CROPS = 6           # Ignore tiny/huge masks beyond this many candidates
MIN_MASK_FRAC = 0.001   # Ignore masks smaller than 0.1% of frame area
MAX_MASK_FRAC = 0.90    # Ignore masks larger than 90% of frame area (background)
WARMUP = 5
FRAMES_TO_BENCH = 50
FASTSAM_WEIGHTS_PATH = "/tmp/fastsam_s.pt"
MOBILECLIP_MODEL = "MobileCLIP-S1"
MOBILECLIP_PRETRAINED = "datacompdr"
OUTPUT_DIR = "/tmp/clip_fastsam_output"

# Text prompts CLIP scores each mask crop against
CLIP_PROMPTS = ["a robot", "a person", "the floor", "the background"]

DEMO_VIDEO_URL = "https://www.youtube.com/watch?v=fn3KWM1kuAw"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_fastsam():
    if not os.path.exists(FASTSAM_WEIGHTS_PATH):
        print("Downloading FastSAM-s weights...")
        model = FastSAM("FastSAM-s.pt")
        shutil.copy2(model.ckpt_path, FASTSAM_WEIGHTS_PATH)
        print(f"Weights saved to {FASTSAM_WEIGHTS_PATH}")
    else:
        print(f"FastSAM weights already at {FASTSAM_WEIGHTS_PATH}")
    model = FastSAM(FASTSAM_WEIGHTS_PATH)
    print(f"FastSAM loaded. Running on: {DEVICE}")
    return model


def load_mobileclip():
    print(f"Loading {MOBILECLIP_MODEL} (pretrained={MOBILECLIP_PRETRAINED})...")
    model, _, _ = open_clip.create_model_and_transforms(
        MOBILECLIP_MODEL, pretrained=MOBILECLIP_PRETRAINED
    )
    model = model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer(MOBILECLIP_MODEL)

    # ImageNet-style mean/std for GPU-side normalisation
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 3, 1, 1)
    std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 3, 1, 1)

    # Pre-compute text embeddings once — reused every frame
    with torch.no_grad():
        tokens = tokenizer(CLIP_PROMPTS).to(DEVICE)
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    print("MobileCLIP loaded.")
    return model, (mean, std), text_features


def run_fastsam(fastsam_model, img_pil):
    """Run FastSAM and return (results, masks_array, boxes_array).
    masks_array : bool np.ndarray (N, H, W)
    boxes_array : float np.ndarray (N, 4) in xyxy image coords (at IMAGE_SIZE scale)
    """
    results = fastsam_model(
        img_pil, device=DEVICE, retina_masks=True,
        imgsz=IMAGE_SIZE, conf=0.4, iou=0.9, verbose=False
    )
    masks = np.empty((0,), dtype=bool)
    boxes = np.empty((0, 4), dtype=np.float32)
    if results and results[0].masks is not None:
        masks = results[0].masks.data.cpu().numpy().astype(bool)  # (N, H, W)
        boxes = results[0].boxes.xyxy.cpu().numpy()               # (N, 4)
    return results, masks, boxes


def save_frame_results(frame_idx: int, img_pil: PIL.Image.Image, masks, labels):
    """Save a colour-coded overlay PNG + an npz with raw masks and label indices."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    img_np = np.array(img_pil)
    H, W = img_np.shape[:2]
    overlay = img_np.copy()

    # Assign a distinct colour to each label class
    rng = np.random.default_rng(seed=42)
    label_colours = {i: tuple(int(c) for c in rng.integers(80, 230, 3))
                     for i in range(len(CLIP_PROMPTS))}

    resized_masks = []
    for mask, label in zip(masks, labels):
        if mask.shape != (H, W):
            mask = cv2.resize(mask.astype(np.uint8), (W, H),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        resized_masks.append(mask)
        colour = label_colours[int(label)]
        overlay[mask] = (overlay[mask] * 0.5 + np.array(colour) * 0.5).astype(np.uint8)

    # Draw label text at each mask centroid
    for mask, label in zip(resized_masks, labels):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        cx, cy = int(xs.mean()), int(ys.mean())
        text = CLIP_PROMPTS[int(label)]
        cv2.putText(overlay, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)

    out_png = os.path.join(OUTPUT_DIR, f"frame_{frame_idx:04d}.png")
    PIL.Image.fromarray(overlay).save(out_png)

    out_npz = os.path.join(OUTPUT_DIR, f"frame_{frame_idx:04d}.npz")
    np.savez_compressed(out_npz, masks=np.array(resized_masks), labels=np.array(labels))


def run_mobileclip(model, norm_params, text_features, img_pil, masks, timing=None):
    """Crop each masked region on GPU, encode with MobileCLIP, return (N,) label indices.

    Preprocessing is done entirely on-device (no PIL per crop, no CPU loop overhead).
    Small and near-full-frame masks are filtered out before encoding.

    If timing is a dict, sub-stage breakdowns are written into it:
      upload_ms, filter_ms, crop_ms, encode_ms, n_crops
    """
    if len(masks) == 0:
        return np.array([], dtype=int)

    mean, std = norm_params
    H0, W0 = img_pil.size[1], img_pil.size[0]
    total_pixels = H0 * W0

    t0 = time.perf_counter()

    # Upload full frame to GPU once as float32 (C, H, W) in [0, 1]
    img_t = torch.from_numpy(np.array(img_pil)).to(DEVICE).permute(2, 0, 1).float().div(255.0)
    if DEVICE == "mps":
        torch.mps.synchronize()
    t1 = time.perf_counter()

    boxes = []   # (x0, y0, x1, y1) in original image coords
    kept_idx = []
    for i, mask in enumerate(masks):
        if mask.shape != (H0, W0):
            mask = cv2.resize(mask.astype(np.uint8), (W0, H0),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        frac = mask.sum() / total_pixels
        if frac < MIN_MASK_FRAC or frac > MAX_MASK_FRAC:
            continue
        ys, xs = np.where(mask)
        x0, x1 = max(0, int(xs.min()) - 4), min(W0, int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 4), min(H0, int(ys.max()) + 4)
        boxes.append((x0, y0, x1, y1))
        kept_idx.append(i)

    # Sort by mask size descending, keep top MAX_CROPS
    if len(kept_idx) > MAX_CROPS:
        areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
        order = sorted(range(len(areas)), key=lambda i: -areas[i])[:MAX_CROPS]
        boxes = [boxes[i] for i in order]
        kept_idx = [kept_idx[i] for i in order]

    t2 = time.perf_counter()

    if not boxes:
        return np.zeros(len(masks), dtype=int)

    # Crop + resize all boxes to CLIP_SIZE on GPU in one batch
    crops = []
    for x0, y0, x1, y1 in boxes:
        crop = img_t[:, y0:y1, x0:x1].unsqueeze(0)  # (1, C, h, w)
        crop = F.interpolate(crop, size=(CLIP_SIZE, CLIP_SIZE), mode="bilinear", align_corners=False)
        crops.append(crop)
    image_batch = torch.cat(crops, dim=0)  # (N, C, CLIP_SIZE, CLIP_SIZE)
    image_batch = (image_batch - mean) / std
    if DEVICE == "mps":
        torch.mps.synchronize()
    t3 = time.perf_counter()

    with torch.no_grad():
        image_features = model.encode_image(image_batch)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logits = (image_features @ text_features.T) * model.logit_scale.exp()
        kept_labels = logits.argmax(dim=-1).cpu().numpy()
    if DEVICE == "mps":
        torch.mps.synchronize()
    t4 = time.perf_counter()

    if timing is not None:
        timing["upload_ms"]  = (t1 - t0) * 1000
        timing["filter_ms"]  = (t2 - t1) * 1000
        timing["crop_ms"]    = (t3 - t2) * 1000
        timing["encode_ms"]  = (t4 - t3) * 1000
        timing["n_crops"]    = len(boxes)

    # Fill output: unscored masks default to "background" (last prompt)
    labels = np.full(len(masks), len(CLIP_PROMPTS) - 1, dtype=int)
    for out_i, mask_i in enumerate(kept_idx):
        labels[mask_i] = kept_labels[out_i]

    return labels


def run_pipeline(fastsam_model, mc_model, norm_params, text_features, img_pil):
    """Full FastSAM + MobileCLIP inference on a single frame."""
    _, masks = run_fastsam(fastsam_model, img_pil)
    labels = run_mobileclip(mc_model, norm_params, text_features, img_pil, masks)
    return masks, labels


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
    fastsam_model = load_fastsam()
    mc_model, norm_params, text_features = load_mobileclip()

    video_path = sys.argv[1] if len(sys.argv) > 1 else download_demo_video()
    print(f"Video: {video_path}")

    n_total = WARMUP + FRAMES_TO_BENCH
    frames = get_video_frames(video_path, n_total)
    print(f"Extracted {len(frames)} frames ({WARMUP} warmup + {len(frames)-WARMUP} benchmarked)")
    print(f"CLIP prompts: {CLIP_PROMPTS}")

    print(f"\nWarming up on {DEVICE}...")
    for f in frames[:WARMUP]:
        run_pipeline(fastsam_model, mc_model, norm_params, text_features, f)

    print(f"Benchmarking (saving results to {OUTPUT_DIR})...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    seg_times, clip_times = [], []
    sub = {"upload_ms": [], "filter_ms": [], "crop_ms": [], "encode_ms": [], "n_crops": []}
    for i, f in enumerate(frames[WARMUP:]):
        t0 = time.perf_counter()
        _, masks = run_fastsam(fastsam_model, f)
        t1 = time.perf_counter()
        timing = {}
        labels = run_mobileclip(mc_model, norm_params, text_features, f, masks, timing=timing)
        t2 = time.perf_counter()
        seg_times.append(t1 - t0)
        clip_times.append(t2 - t1)
        for k in sub:
            if k in timing:
                sub[k].append(timing[k])
        save_frame_results(i, f, masks, labels)

    n = len(frames) - WARMUP
    all_ms = [(s + c) * 1000 for s, c in zip(seg_times, clip_times)]
    elapsed = sum(all_ms) / 1000
    fps = n / elapsed

    def stats(vals):
        a = np.array(vals)
        return a.mean(), np.percentile(a, 50), np.percentile(a, 95)

    ms_seg_avg, ms_seg_p50, ms_seg_p95       = stats([t*1000 for t in seg_times])
    ms_clip_avg, ms_clip_p50, ms_clip_p95     = stats([t*1000 for t in clip_times])
    ms_total_avg, ms_total_p50, ms_total_p95  = stats(all_ms)

    print(f"\n{'='*56}")
    print(f"  Pipeline           : FastSAM-s + MobileCLIP-S1 ({DEVICE.upper()})")
    print(f"  Input size         : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Frames benchmarked : {n}")
    print(f"  Total time         : {elapsed:.2f}s")
    print(f"  Throughput         : {fps:.1f} FPS")
    print(f"")
    print(f"  Latency (avg / p50 / p95):")
    print(f"    Total            : {ms_total_avg:.1f} / {ms_total_p50:.1f} / {ms_total_p95:.1f} ms")
    print(f"    FastSAM          : {ms_seg_avg:.1f} / {ms_seg_p50:.1f} / {ms_seg_p95:.1f} ms")
    print(f"    MobileCLIP       : {ms_clip_avg:.1f} / {ms_clip_p50:.1f} / {ms_clip_p95:.1f} ms")
    if sub["encode_ms"]:
        u_avg, u_p50, u_p95   = stats(sub["upload_ms"])
        fi_avg, fi_p50, fi_p95 = stats(sub["filter_ms"])
        cr_avg, cr_p50, cr_p95 = stats(sub["crop_ms"])
        en_avg, en_p50, en_p95 = stats(sub["encode_ms"])
        nc_avg = np.mean(sub["n_crops"])
        print(f"")
        print(f"  MobileCLIP breakdown (avg / p50 / p95):")
        print(f"    upload           : {u_avg:.1f} / {u_p50:.1f} / {u_p95:.1f} ms")
        print(f"    filter+boxes     : {fi_avg:.1f} / {fi_p50:.1f} / {fi_p95:.1f} ms")
        print(f"    crop+resize      : {cr_avg:.1f} / {cr_p50:.1f} / {cr_p95:.1f} ms")
        print(f"    encode_image     : {en_avg:.1f} / {en_p50:.1f} / {en_p95:.1f} ms")
        print(f"    avg crops/frame  : {nc_avg:.1f}")
    print(f"  Output saved to    : {OUTPUT_DIR}/")
    print(f"{'='*56}")
    if fps >= 25:
        print("  >> Real-time capable (>=25 FPS)")
    elif fps >= 10:
        print("  >> Near real-time (>=10 FPS)")
    else:
        print("  >> Below real-time — may need frame skipping for live video")


if __name__ == "__main__":
    main()
