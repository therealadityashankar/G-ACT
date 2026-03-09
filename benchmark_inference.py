#!/usr/bin/env python3
"""
Benchmark the full G-ACT inference pipeline end-to-end.

Measures wall-clock time for each stage:
  1. Image load + preprocess
  2. FastSAM (segment-everything, CoreML)
  3. MobileCLIP (classify top-K masks, CoreML)
  4. DepthAnything V2 (HF transformers)
  5. Feature assembly (depth stats per class)
  6. Transformer encode + decode (action chunk prediction)
  7. Total per-frame latency → FPS

Run:
    python benchmark_inference.py [--frames N] [--warmup N]
"""

import os, sys, time, argparse
import numpy as np
import torch
from pathlib import Path
from torchvision import transforms

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "lerobot", "src"))

from gact.configuration_gact import GACTConfig, BackboneType
from gact.modeling_gact import GACTPolicy
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_STATE

# ── Config ───────────────────────────────────────────────────────────────────
DATA_DIR   = "training_data"
CHUNK_SIZE = 20
JOINT_DIM  = 6
IMG_SIZE   = 480
CAM_KEY    = "observation.images.overhead_cam"

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

IMG_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ── Helpers ──────────────────────────────────────────────────────────────────

class Timer:
    """Accumulates timings across calls."""
    def __init__(self):
        self.times: list[float] = []
        self._start: float = 0.0

    def __enter__(self):
        self._sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self._sync()
        self.times.append(time.perf_counter() - self._start)

    def _sync(self):
        if DEVICE == "mps":
            torch.mps.synchronize()
        elif DEVICE == "cuda":
            torch.cuda.synchronize()

    def stats(self, label: str, skip: int = 0) -> str:
        t = self.times[skip:]
        if not t:
            return f"{label}: no data"
        arr = np.array(t) * 1000  # ms
        return (f"{label:40s}  mean={arr.mean():7.1f}ms  "
                f"std={arr.std():6.1f}ms  "
                f"min={arr.min():7.1f}ms  "
                f"max={arr.max():7.1f}ms  "
                f"n={len(arr)}")


def load_images(data_dir: str, n: int) -> list[np.ndarray]:
    """Load up to n raw RGB images from training_data/."""
    import cv2, glob
    files = sorted(glob.glob(f"{data_dir}/ep*_img.jpg"))[:n]
    if not files:
        raise SystemExit(f"No images found in {data_dir}. Run record_sim.py first.")
    imgs = []
    for f in files:
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        imgs.append(img)
    return imgs


def make_policy() -> GACTPolicy:
    input_features = {
        CAM_KEY:   PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMG_SIZE, IMG_SIZE)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE,  shape=(JOINT_DIM,)),
    }
    output_features = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(JOINT_DIM,)),
    }
    # Minimal dummy stats — values don't affect timing
    dummy_stats = {
        OBS_STATE: {
            "mean": torch.zeros(JOINT_DIM),
            "std":  torch.ones(JOINT_DIM),
        },
        ACTION: {
            "mean": torch.zeros(JOINT_DIM),
            "std":  torch.ones(JOINT_DIM),
        },
        CAM_KEY: {
            "mean": torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
            "std":  torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
        },
    }
    cfg = GACTConfig(
        input_features=input_features,
        output_features=output_features,
        backbone_type=BackboneType.FASTSAM_CLIP_DEPTH,
        object_classes=["cube"],
        target_class="cube",
        chunk_size=CHUNK_SIZE,
        n_action_steps=CHUNK_SIZE,
        use_vae=True,
        dim_model=256,
        n_heads=8,
        n_encoder_layers=4,
        n_decoder_layers=1,
        latent_dim=32,
        dropout=0.0,
    )
    policy = GACTPolicy(cfg, dataset_stats=dummy_stats)
    policy.eval()
    policy.to(DEVICE)
    return policy


# ── Stage-level timers wired into the backbone ───────────────────────────────

def patch_backbone_timers(policy: GACTPolicy) -> dict[str, Timer]:
    """Monkey-patch backbone forward methods to record per-stage timings."""
    timers = {
        "preprocess":       Timer(),
        "yolo_seg":         Timer(),
        "depth":            Timer(),
        "fastsam_clip":     Timer(),
        "transformer":      Timer(),
        "total":            Timer(),
    }

    gact_model = policy.model       # GACT nn.Module
    seg_depth   = getattr(gact_model, "backbone", None)

    if seg_depth is None:
        print("WARNING: no backbone found — per-stage breakdown unavailable.")
        return timers

    obj_bb   = getattr(seg_depth, "object_backbone", None)
    depth_bb = getattr(seg_depth, "depth_backbone",  None)
    seg_bb   = getattr(seg_depth, "seg_backbone",    None)

    # --- YOLO segmentation ---
    if seg_bb is not None:
        orig_seg = seg_bb.__class__.forward
        def timed_seg(self, images):
            with timers["yolo_seg"]:
                return orig_seg(self, images)
        seg_bb.__class__.forward = timed_seg

    # --- Depth Anything V2 ---
    if depth_bb is not None:
        orig_depth = depth_bb.__class__.forward
        def timed_depth(self, images):
            with timers["depth"]:
                return orig_depth(self, images)
        depth_bb.__class__.forward = timed_depth

    # --- FastSAM + MobileCLIP ---
    if obj_bb is not None:
        orig_obj = obj_bb.__class__.forward
        def timed_obj(self, images, depth_map=None):
            with timers["fastsam_clip"]:
                return orig_obj(self, images, depth_map)
        obj_bb.__class__.forward = timed_obj

    return timers


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames",  type=int, default=30,
                        help="Number of frames to benchmark (default: 30)")
    parser.add_argument("--warmup",  type=int, default=3,
                        help="Warmup frames excluded from stats (default: 3)")
    args = parser.parse_args()

    print(f"Device: {DEVICE}  |  Frames: {args.frames}  |  Warmup: {args.warmup}")
    print("Loading images...")
    imgs_np = load_images(DATA_DIR, args.frames)
    actual_n = len(imgs_np)
    print(f"Loaded {actual_n} images.")

    print("Building policy (loads backbone models on first forward)...")
    policy = make_policy()
    timers = patch_backbone_timers(policy)

    t_total       = timers["total"]
    t_preprocess  = timers["preprocess"]
    t_transformer = timers["transformer"]

    # Dummy state (zero joint angles)
    dummy_state = torch.zeros(1, JOINT_DIM, device=DEVICE)

    print(f"\nRunning {actual_n} inference steps (first {args.warmup} are warmup)...\n")

    for i, img_np in enumerate(imgs_np):
        with t_total:
            # Stage 1: preprocess
            with t_preprocess:
                img_t = IMG_TRANSFORM(img_np).unsqueeze(0).to(DEVICE)  # (1,3,H,W)

            # Stages 2-5: backbone (timed via monkey-patched sub-forward methods)
            # Stage 6: full policy call (backbone + transformer, transformer timed separately)
            batch = {
                CAM_KEY:   img_t,
                OBS_STATE: dummy_state,
            }
            t_before_backbone = time.perf_counter()
            actions = policy.predict_action_chunk(batch)  # (CHUNK_SIZE, JOINT_DIM)
            t_after = time.perf_counter()

            # Transformer = total policy call minus all backbone stages
            backbone_ms = (
                sum(timers["yolo_seg"].times[-1:])
                + sum(timers["depth"].times[-1:])
                + sum(timers["fastsam_clip"].times[-1:])
            )
            transformer_s = (t_after - t_before_backbone) - backbone_ms
            t_transformer.times.append(max(transformer_s, 0.0))

        elapsed_ms = t_total.times[-1] * 1000
        fps = 1.0 / t_total.times[-1]
        tag = " [warmup]" if i < args.warmup else ""
        print(f"  frame {i+1:3d}/{actual_n}  {elapsed_ms:7.1f}ms  ({fps:.1f} FPS){tag}")

    # ── Results ──────────────────────────────────────────────────────────────
    skip = args.warmup
    print(f"\n{'='*75}")
    print(f"RESULTS  (warmup={skip} frames excluded)")
    print(f"{'='*75}")
    print(timers["preprocess"].stats("Preprocess (resize+normalize)", skip))
    print(timers["yolo_seg"].stats("YOLO segmentation (robot stream)", skip))
    print(timers["depth"].stats("Depth Anything V2", skip))
    print(timers["fastsam_clip"].stats("FastSAM + MobileCLIP (object stream)", skip))
    print(timers["transformer"].stats("Transformer (encode+decode)", skip))
    print(f"{'-'*75}")
    print(t_total.stats("TOTAL per frame", skip))

    total_times = np.array(t_total.times[skip:]) * 1000
    mean_ms = total_times.mean()
    print(f"\nMean FPS: {1000/mean_ms:.1f}")
    print(f"{'='*75}")


if __name__ == "__main__":
    main()
