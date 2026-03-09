#!/usr/bin/env python3
"""
Train a G-ACT policy on the sim sweep dataset produced by record_sim.py.

Run:
    python train_sweep.py

Data layout (from record_sim.py):
    training_data/
        ep{N}_step{T:03d}_joints.npy   -- joint positions, shape (6,)
        ep{N}_step{T:03d}_overhead.png -- side-by-side (raw | seg), width=2*W

==============================================================================
HOW G-ACT TRAINING WORKS  (read this before touching the code)
==============================================================================

1. PERCEPTION  —  why G-ACT exists
   -----------------------------------
   Vanilla ACT uses a ResNet-18 to encode raw RGB pixels.  The problem: pixels
   look completely different in simulation vs the real world (lighting, textures,
   camera noise).  G-ACT replaces the ResNet with a *pluggable perception stack*:

     backbone_type="seg_depth"  (the default we use here):
       a) SO-101 YOLO segmentation model  →  binary mask per class
          (arm segments, cube, background)
       b) Depth Anything V2  →  per-pixel metric depth map
       c) For each segment mask, compute depth statistics:
              [mean_depth, std_depth, min_depth, max_depth, pixel_count]
          This gives a small fixed-size vector per segment class.
       d) These depth-stat vectors are fed as tokens into the transformer
          encoder *instead of* image patch embeddings.

   Because depth statistics and segment labels are nearly identical between
   sim and the real world (the cube is still a cube, the arm is still an arm),
   a policy trained in sim can transfer directly to hardware — sim2real for free.

2. ARCHITECTURE  —  Action Chunking Transformer
   -----------------------------------------------
   At each timestep, the policy produces a *chunk* of CHUNK_SIZE future joint
   angles in a single forward pass.  The robot executes them open-loop, then
   the policy is called again.  This removes the latency bottleneck of querying
   the network at every control step.

   The transformer has three parts:

   a) VAE encoder  (training only)
      Takes the *ground-truth future action chunk* as input and encodes it into
      a latent distribution q(z | actions).  We sample z ~ q during training.
      At inference we just use z = 0 (the prior mean).
      Purpose: forces the policy to model multi-modal behaviour.  Without this,
      if the same observation can lead to two valid behaviours, the policy
      averages them and produces a useless middle ground.

   b) Transformer encoder
      Receives context tokens:
        - Camera token(s): the perception backbone output  (seg+depth stats)
        - Robot state token: current 6-DOF joint vector
        - Latent token: the sampled z (or zeros at inference)
      The encoder lets these tokens attend to each other and builds a rich
      context representation.

   c) Transformer decoder
      Has CHUNK_SIZE learnable query tokens — one per future timestep.
      Each query attends to the encoder context and produces a hidden vector.
      A linear head maps each hidden vector to a 6-DOF joint angle prediction.
      Output: (B, CHUNK_SIZE, 6) — the predicted action chunk.

3. LOSS
   ------
   total_loss = L1(pred_chunk, gt_chunk)  +  kl_weight × KL(q(z) ‖ N(0,1))

   - L1 term: direct imitation — predicted joints should match recorded joints.
   - KL term: keeps the latent distribution close to a unit Gaussian so that
     using z=0 at inference time is valid.
   - kl_weight=10 is the ACT default; works well for most tasks.

4. NORMALIZATION
   ---------------
   G-ACT normalizes inputs/outputs using per-feature mean/std computed over the
   whole dataset before training starts.  This keeps gradient magnitudes stable
   and is especially important for joint angles (which have very different ranges
   per joint).  We compute these stats once and pass them in as dataset_stats.

5. EARLY STOPPING
   ----------------
   After each epoch we evaluate *inference-mode* L1 (z=0, no KL) on a held-out
   10% of episodes.  If mean per-joint error < STOP_THRESHOLD (≈ 0.5°) we
   consider the policy to have memorised the training set and stop early.
   This is safe for this simple task because the policy is deterministic at
   inference time (z is always 0).

==============================================================================
"""

import os
import sys
import glob
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm

# G-ACT
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "lerobot", "src"))

from gact.configuration_gact import GACTConfig, BackboneType
from gact.modeling_gact import GACTPolicy
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_STATE

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
DATA_DIR        = "training_data"
OUTPUT_DIR      = "outputs/gact_sweep"
CHUNK_SIZE      = 20        # predict 20 future joint angles at once
BATCH_SIZE      = 32        # lower than vanilla ACT: seg+depth backbone is heavier
LR              = 5e-4      # higher than ACT default (1e-5) — safe for simple task
KL_WEIGHT       = 10.0
MAX_EPOCHS      = 200
STOP_THRESHOLD  = 0.009     # ~0.5° per joint in normalised space
VAL_FRAC        = 0.10
LOG_EVERY       = 50
IMG_SIZE        = 480       # height fed to the backbone (width derived from aspect)
JOINT_DIM       = 6

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# Camera key — must match an input_features key
CAM_KEY = "observation.images.overhead_cam"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
IMG_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),                                      # → [0,1]
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


class SweepDataset(Dataset):
    """Sliding-window dataset over sim sweep episodes.

    Each sample: (image, state, action_chunk, action_is_pad)
      image        : (3, H, W) float32  — raw RGB from _img.npy
      state        : (6,) float32       — joint angles at time t
      action_chunk : (CHUNK_SIZE, 6)    — next CHUNK_SIZE joint angle vectors
      action_is_pad: (CHUNK_SIZE,) bool — True for steps beyond episode end
    """

    def __init__(self, data_dir, episode_ids, chunk_size):
        self.chunk_size = chunk_size
        self.samples = []

        for ep in tqdm(episode_ids, desc="Loading episodes", leave=False):
            jfiles = sorted(glob.glob(f"{data_dir}/ep{ep}_step*_joints.npy"))
            if len(jfiles) < 2:
                continue
            joints   = np.stack([np.load(f) for f in jfiles]).astype(np.float32)  # (T, 6)
            imgfiles = [f.replace("_joints.npy", "_img.jpg") for f in jfiles]
            T = len(joints)

            ks    = np.arange(chunk_size)
            for t in range(T):
                if not os.path.exists(imgfiles[t]):
                    continue
                idxs  = np.minimum(t + ks, T - 1)
                pad   = (t + ks) >= T
                self.samples.append((
                    imgfiles[t],
                    joints[t],
                    joints[idxs],           # (chunk_size, 6)
                    pad,
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, state, chunk, pad = self.samples[idx]
        import cv2
        img_np = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        img = IMG_TRANSFORM(img_np)
        return (
            img,
            torch.from_numpy(state),
            torch.from_numpy(chunk),
            torch.from_numpy(pad),
        )


def discover_episodes(data_dir):
    files = glob.glob(f"{data_dir}/ep*_step000_joints.npy")
    return sorted(set(int(f.split("/ep")[1].split("_")[0]) for f in files))


# ---------------------------------------------------------------------------
# Dataset statistics (for G-ACT normalisation)
# ---------------------------------------------------------------------------

def compute_dataset_stats(ds):
    """Compute mean/std for joints and actions over the full dataset.
    Reads joints directly (no image decoding) for speed."""
    all_states  = []
    all_actions = []
    for img_path, state, chunk, _ in ds.samples:
        all_states.append(state)
        all_actions.append(chunk)
    states  = np.stack(all_states)              # (N, 6)
    actions = np.concatenate(all_actions, 0)    # (N*C, 6)
    return {
        OBS_STATE: {
            "mean": torch.tensor(states.mean(0),  dtype=torch.float32),
            "std":  torch.tensor(states.std(0) + 1e-8, dtype=torch.float32),
        },
        ACTION: {
            "mean": torch.tensor(actions.mean(0), dtype=torch.float32),
            "std":  torch.tensor(actions.std(0) + 1e-8, dtype=torch.float32),
        },
        # Image stats: use ImageNet mean/std (already baked into IMG_TRANSFORM)
        CAM_KEY: {
            "mean": torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
            "std":  torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
        },
    }


# ---------------------------------------------------------------------------
# Build GACTPolicy
# ---------------------------------------------------------------------------

def make_policy(dataset_stats):
    """Instantiate GACTPolicy with seg_depth backbone and correct feature shapes."""
    input_features = {
        CAM_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMG_SIZE, IMG_SIZE)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(JOINT_DIM,)),
    }
    output_features = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(JOINT_DIM,)),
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
        kl_weight=KL_WEIGHT,
        dim_model=256,          # smaller than default 512 — fine for simple task
        n_heads=8,
        n_encoder_layers=4,
        n_decoder_layers=1,
        latent_dim=32,
        dropout=0.1,
        optimizer_lr=LR,
    )

    policy = GACTPolicy(cfg, dataset_stats=dataset_stats)
    return policy


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def batch_to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def make_gact_batch(img, state, action, pad):
    """Pack DataLoader outputs into the dict format GACTPolicy.forward expects."""
    return {
        CAM_KEY:           img,         # (B, 3, H, W)  — mapped to OBS_IMAGES internally
        OBS_STATE:         state,       # (B, 6)
        ACTION:            action,      # (B, CHUNK_SIZE, 6)
        "action_is_pad":   pad,         # (B, CHUNK_SIZE) bool
    }


def compute_val_loss(policy, loader, device):
    policy.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for img, state, action, pad in loader:
            # At inference the VAE encoder is bypassed (z=0), so only L1 matters.
            batch = batch_to_device(make_gact_batch(img, state, action, pad), device)
            loss, info = policy.forward(batch)
            # Use only the L1 term for the stopping criterion
            total += info["l1_loss"] * img.shape[0]
            n += img.shape[0]
    policy.train()
    return total / max(n, 1)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=None,
                        help="Cap number of episodes to use (default: all)")
    parser.add_argument("--time-limit", type=float, default=None,
                        help="Stop training after this many seconds (smoke test mode)")
    args = parser.parse_args()

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # --- Splits ---
    all_eps = discover_episodes(DATA_DIR)
    if not all_eps:
        raise SystemExit(f"No episodes found in {DATA_DIR}. Run record_sim.py first.")
    if args.episodes is not None:
        all_eps = all_eps[:args.episodes]
    print(f"Using {len(all_eps)} episodes.")

    n_val     = max(1, int(len(all_eps) * VAL_FRAC))
    val_eps   = all_eps[:n_val]
    train_eps = all_eps[n_val:]

    print("Loading training episodes...")
    train_ds = SweepDataset(DATA_DIR, train_eps, CHUNK_SIZE)
    print("Loading validation episodes...")
    val_ds   = SweepDataset(DATA_DIR, val_eps,   CHUNK_SIZE)
    print(f"Train samples: {len(train_ds)}  |  Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0)

    # --- Normalisation stats (computed once over training set) ---
    print("Computing dataset statistics for normalisation...")
    stats = compute_dataset_stats(train_ds)

    # --- Policy ---
    policy = make_policy(dataset_stats=stats)
    policy.train()
    policy.to(DEVICE)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"G-ACT parameters: {n_params:,}")
    print(f"Backbone: fastsam_clip_depth  |  Device: {DEVICE}")

    # --- Optimiser (use policy's own param groups — backbone gets lower LR) ---
    optim_params = policy.get_optim_params()
    optimizer = torch.optim.AdamW(optim_params, lr=LR, weight_decay=1e-4)

    # --- Training ---
    step     = 0
    best_val = float("inf")
    t0       = time.time()

    time_up = False
    for epoch in range(MAX_EPOCHS):
        for img, state, action, pad in train_loader:
            batch = batch_to_device(
                make_gact_batch(img, state, action, pad), DEVICE
            )

            loss, info = policy.forward(batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            elapsed = time.time() - t0
            if step % LOG_EVERY == 0:
                kl_str  = f"  kl={info['kld_loss']:.4f}" if "kld_loss" in info else ""
                print(f"  epoch {epoch:3d}  step {step:6d}  "
                      f"l1={info['l1_loss']:.4f}{kl_str}  "
                      f"total={loss.item():.4f}  ({elapsed:.0f}s)")
            step += 1
            if args.time_limit and elapsed >= args.time_limit:
                print(f"\nTime limit reached ({elapsed:.0f}s). Stopping.")
                time_up = True
                break

        if time_up:
            break

        # --- Validation + early stopping ---
        val_l1 = compute_val_loss(policy, val_loader, DEVICE)
        print(f"[Epoch {epoch}] val L1 = {val_l1:.5f}  (threshold={STOP_THRESHOLD})")

        if val_l1 < best_val:
            best_val = val_l1
            policy.save_pretrained(OUTPUT_DIR)
            print(f"  → New best checkpoint saved.")

        if val_l1 <= STOP_THRESHOLD:
            print(f"\nEarly stop: val L1 {val_l1:.5f} ≤ {STOP_THRESHOLD} "
                  f"(memorisation achieved at epoch {epoch})")
            break

    print(f"\nDone. Best val L1: {best_val:.5f}")
    print(f"Checkpoint: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
