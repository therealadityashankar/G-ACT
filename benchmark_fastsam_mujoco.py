#!/usr/bin/env python3
"""
Render a MuJoCo episode from the orthogonal side camera, run FastSAM with
text-prompted segment filtering to identify the cube, and save an annotated
video + per-frame results.

Usage:
    python benchmark_fastsam_mujoco.py [--frames N] [--out path/to/output.mp4]

Requirements:
    uv pip install dm_control ultralytics opencv-python pillow numpy
"""
import os
os.environ['MUJOCO_GL'] = 'glfw'
import sys
import argparse
import time
import numpy as np
import cv2
import PIL.Image
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'so101_sim'))

from dm_control import composer
from so101_sim.tasks.base.so100_task import SO100Task
from ultralytics import FastSAM

# ── Render settings ─────────────────────────────────────────────────────────────
CAM        = 'ortho_side_cam'
H, W       = 480, 640
N_FRAMES   = 60

# ── FastSAM settings ─────────────────────────────────────────────────────────────
FASTSAM_CONF        = 0.35
FASTSAM_IOU         = 0.7
IMAGE_SIZE          = 640
QUERY_CUBE          = "a red cube"
FASTSAM_WEIGHTS_PT  = "/tmp/fastsam_s.pt"
FASTSAM_WEIGHTS_ML  = "/tmp/fastsam_s.mlpackage"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class BenchSim(SO100Task):
    def initialize_episode(self, physics, random_state):
        super().initialize_episode(physics, random_state)
        cube_y = random_state.uniform(-0.25, -0.05)
        cube_x = random_state.choice([-1, 1]) * random_state.uniform(0.05, 0.18)
        try:
            physics.named.data.qpos['cube_joint'] = [cube_x, cube_y, 0.44, 1, 0, 0, 0]
            physics.named.data.qvel['cube_joint'] = [0, 0, 0, 0, 0, 0]
        except Exception as e:
            print(f"Warning: cube reset failed: {e}")


def load_fastsam():
    import shutil
    if not os.path.exists(FASTSAM_WEIGHTS_PT):
        print("Downloading FastSAM-s weights...")
        m = FastSAM("FastSAM-s.pt")
        shutil.copy2(m.ckpt_path, FASTSAM_WEIGHTS_PT)
    if not os.path.exists(FASTSAM_WEIGHTS_ML):
        print("Exporting FastSAM-s to CoreML (one-time, ~4s)...")
        m = FastSAM(FASTSAM_WEIGHTS_PT)
        m.export(format="coreml", imgsz=IMAGE_SIZE)
        import shutil as _sh
        exported = FASTSAM_WEIGHTS_PT.replace(".pt", ".mlpackage")
        if os.path.exists(exported):
            _sh.move(exported, FASTSAM_WEIGHTS_ML)
    print(f"Loading CoreML model: {FASTSAM_WEIGHTS_ML}")
    return FastSAM(FASTSAM_WEIGHTS_ML)


def render_frames(n_frames: int):
    env = composer.Environment(
        BenchSim(control_timestep=0.02, cameras=()),
        random_state=np.random.RandomState(0),
        time_limit=120.0,
    )
    env.reset()
    env.physics.forward()

    home = env.physics.named.data.qpos[:6].copy().astype(np.float32)
    cube_x = float(env.physics.named.data.qpos['cube_joint'][0])
    sweep_dir = 1.0 if cube_x > 0 else -1.0

    frames = []
    for _ in range(n_frames):
        current_yaw = float(env.physics.named.data.qpos['Rotation'][0])
        next_yaw = np.clip(current_yaw + sweep_dir * 0.06, -2.2, 2.2)
        action = home.copy()
        action[0] = next_yaw
        env.step(action)
        frames.append(env.physics.render(height=H, width=W, camera_id=CAM).copy())

    return frames


def is_red_mask(img_np, mask):
    """True if the mean hue of pixels under mask is red (sim cube is pure red)."""
    if mask.shape != img_np.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (img_np.shape[1], img_np.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    pixels = img_np[mask]  # (N, 3) RGB
    if len(pixels) < 10:
        return False
    r, g, b = pixels[:, 0].astype(float), pixels[:, 1].astype(float), pixels[:, 2].astype(float)
    # Red: high R, low G, low B
    return (r.mean() > 150) and (g.mean() < 80) and (b.mean() < 80)


def run_fastsam_once(model, img_pil, img_np):
    """Run FastSAM (no text prompt) + color filter to find cube masks."""
    results = model.predict(img_pil, retina_masks=True,
                            imgsz=IMAGE_SIZE, conf=FASTSAM_CONF, iou=FASTSAM_IOU,
                            verbose=False)
    if not results or results[0].masks is None:
        return results, []
    all_masks = results[0].masks.data.cpu().numpy().astype(bool)
    cube_masks = [m for m in all_masks if is_red_mask(img_np, m)]
    return results, cube_masks


def draw_masks(img_np, masks, colour, label: str):
    overlay = img_np.copy()
    for mask in masks:
        mH, mW = mask.shape
        if (mH, mW) != (img_np.shape[0], img_np.shape[1]):
            mask = cv2.resize(mask.astype(np.uint8), (img_np.shape[1], img_np.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        overlay[mask] = (overlay[mask] * 0.45 + np.array(colour) * 0.55).astype(np.uint8)
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cv2.rectangle(img_np, (x0, y0), (x1, y1), colour, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y0 - 6, th + 4)
        cv2.rectangle(img_np, (x0, ty - th - 4), (x0 + tw + 4, ty + 2), colour, -1)
        cv2.putText(img_np, label, (x0 + 2, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    img_np[:] = overlay
    return img_np


def draw_hud(img_np, frame_idx: int, n_cube: int, ms: float):
    fH, fW = img_np.shape[:2]
    bar_h = 36
    img_np[:bar_h] = (img_np[:bar_h] * 0.35).astype(np.uint8)

    cv2.putText(img_np, f"frame {frame_idx:03d}  |  {ms:.0f} ms/frame",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    cx = fW // 2
    cv2.rectangle(img_np, (cx, 6), (cx + 18, 28), (255, 60, 60), -1)
    cv2.putText(img_np, f"cube ({n_cube})", (cx + 22, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 100), 1, cv2.LINE_AA)

    cv2.putText(img_np, "detection: FastSAM-s (CoreML) + red color filter",
                (8, fH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=N_FRAMES)
    parser.add_argument("--out", default="/tmp/fastsam_mujoco.mp4")
    args = parser.parse_args()

    print("Loading FastSAM...")
    fastsam = load_fastsam()
    print("FastSAM loaded (CoreML).")

    print(f"Rendering {args.frames} frames from MuJoCo [{CAM}]...")
    t0 = time.perf_counter()
    frames = render_frames(args.frames)
    render_ms = (time.perf_counter() - t0) * 1000
    print(f"Rendered {len(frames)} frames in {render_ms:.0f}ms ({render_ms/len(frames):.1f}ms each)")
    print("Warming up FastSAM (CoreML ANE compilation)...")
    dummy_np = np.zeros((H, W, 3), dtype=np.uint8)
    dummy_pil = PIL.Image.fromarray(dummy_np)
    run_fastsam_once(fastsam, dummy_pil, dummy_np)
    run_fastsam_once(fastsam, dummy_pil, dummy_np)  # second pass to stabilise
    print(f"Running FastSAM (color-filter cube detection)...")

    out_dir = "/tmp/fastsam_mujoco_frames"
    os.makedirs(out_dir, exist_ok=True)

    inference_times = []
    annotated = []

    for i, frame_rgb in enumerate(frames):
        img_pil = PIL.Image.fromarray(frame_rgb)
        t1 = time.perf_counter()
        _, cube_masks = run_fastsam_once(fastsam, img_pil, frame_rgb)
        inference_times.append((time.perf_counter() - t1) * 1000)

        vis = frame_rgb.copy()
        draw_masks(vis, cube_masks, (255, 60, 60), "cube")
        draw_hud(vis, i, len(cube_masks), inference_times[-1])

        annotated.append(vis)
        cv2.imwrite(os.path.join(out_dir, f"frame_{i:04d}.png"),
                    cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"avc1"), 10, (W, H))
    for f in annotated:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()

    t_arr = np.array(inference_times)
    fps = 1000.0 / t_arr.mean()
    print(f"\n{'='*52}")
    print(f"  Camera             : {CAM}")
    print(f"  Render size        : {W}x{H}")
    print(f"  Frames processed   : {len(frames)}")
    print(f"  FastSAM latency (avg/p50/p95):")
    print(f"    {t_arr.mean():.1f} / {np.percentile(t_arr,50):.1f} / {np.percentile(t_arr,95):.1f} ms")
    print(f"  Throughput         : {fps:.1f} FPS")
    print(f"  Video saved to     : {args.out}")
    print(f"  Frames saved to    : {out_dir}/")
    print(f"{'='*52}")
    if fps >= 25:
        print("  >> Real-time capable (>=25 FPS)")
    elif fps >= 10:
        print("  >> Near real-time (>=10 FPS)")
    else:
        print("  >> Below real-time")


if __name__ == "__main__":
    main()
