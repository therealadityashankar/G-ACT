#!/usr/bin/env python3
"""
Usage:
    python record_sim.py [--episodes N] [--all-videos]

Flags:
    --episodes N    Number of episodes to collect (default: 5000)
    --all-videos    Write a video for every episode (default: every 100)

Resumable: already-completed episodes are detected and skipped automatically.
Images saved as JPEG (quality 80) — ~21KB vs ~1193KB for raw npy (57x smaller).
"""
import os
os.environ['MUJOCO_GL'] = 'glfw'
os.environ['PYOPENGL_PLATFORM'] = 'glfw'
import sys
import argparse
import glob
import numpy as np
import cv2
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.join(os.path.abspath(os.path.dirname(__file__)), 'so101_sim'))

from dm_control import composer
from so101_sim.tasks.base.so100_task import SO100Task

H, W = 480, 848
JPEG_QUALITY = 80


class DataCollectSim(SO100Task):
    def initialize_episode(self, physics, random_state):
        super().initialize_episode(physics, random_state)
        cube_y = random_state.uniform(-0.25, -0.05)
        cube_x = random_state.choice([-1, 1]) * random_state.uniform(0.05, 0.22)
        try:
            physics.named.data.qpos['cube_joint'] = [cube_x, cube_y, 0.44, 1, 0, 0, 0]
            physics.named.data.qvel['cube_joint'] = [0, 0, 0, 0, 0, 0]
        except Exception as e:
            print(f"Warning: Could not set cube position: {e}")


def save_jpg(path, img_rgb):
    cv2.imwrite(path, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def load_jpg(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def get_seg_view(physics, font):
    seg = physics.render(height=H, width=W, camera_id='overhead_cam', segmentation=True)
    geom_ids = seg[:, :, 0]
    model = physics.model
    skip_names = {'floor', 'table_surface', 'table_leg_0', 'table_leg_1',
                  'table_leg_2', 'table_leg_3'}
    skip_names.update(f'fixed_jaw_pad_{i}' for i in range(1, 5))
    skip_names.update(f'moving_jaw_pad_{i}' for i in range(1, 5))
    cube_id = model.name2id('cube', 'geom')
    out = np.zeros((H, W, 3), dtype=np.uint8)
    for gid in range(model.ngeom):
        name = model.geom(gid).name
        if name in skip_names or name == '':
            continue
        mask = geom_ids == gid
        out[mask] = [255, 0, 0] if gid == cube_id else [0, 180, 255]
    seg_pil = PIL.Image.fromarray(out)
    draw = PIL.ImageDraw.Draw(seg_pil)
    draw.text((10, 10), "robot arm", fill=(0, 180, 255), font=font)
    draw.text((10, 25), "cube",      fill=(255, 0, 0),   font=font)
    return np.array(seg_pil)


def get_termination_masks(physics):
    seg = physics.render(height=H, width=W, camera_id='overhead_cam', segmentation=True)
    geom_ids = seg[:, :, 0]
    model = physics.model
    cube_id = model.name2id('cube', 'geom')
    skip = {'floor', 'table_surface', 'table_leg_0', 'table_leg_1',
            'table_leg_2', 'table_leg_3', 'cube'}
    skip.update(f'fixed_jaw_pad_{i}' for i in range(1, 5))
    skip.update(f'moving_jaw_pad_{i}' for i in range(1, 5))
    cube_mask = geom_ids == cube_id
    arm_mask = np.zeros((H, W), dtype=bool)
    for gid in range(model.ngeom):
        name = model.geom(gid).name
        if name not in skip and name != '':
            arm_mask |= geom_ids == gid
    return arm_mask, cube_mask


def mask_centroid(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def write_video(frames_rgb, path):
    if not frames_rgb:
        return
    h, w = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), 10, (w, h))
    for f in frames_rgb:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()


def completed_episodes(output_dir):
    """Return set of episode IDs that already have at least one step saved."""
    files = glob.glob(f"{output_dir}/ep*_step000_joints.npy")
    return set(int(f.split("/ep")[1].split("_")[0]) for f in files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes",   type=int, default=5000)
    parser.add_argument("--all-videos", action="store_true",
                        help="Write a video for every episode (default: every 100)")
    args = parser.parse_args()

    VIDEO_INTERVAL = 1 if args.all_videos else 100

    output_dir = "training_data"
    videos_dir = "episode_videos"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(videos_dir, exist_ok=True)

    done = completed_episodes(output_dir)
    if done:
        tqdm.write(f"Resuming: {len(done)} episodes already complete, skipping.")

    env = composer.Environment(
        DataCollectSim(control_timestep=0.02, cameras=('overhead_cam',)),
        random_state=np.random.RandomState(42),
        time_limit=60.0,
    )

    max_steps = 200
    font = PIL.ImageFont.load_default()

    for ep in tqdm(range(args.episodes), desc="Episodes", unit="ep"):
        if ep in done:
            continue

        env.reset()
        cube_qpos = env.physics.named.data.qpos['cube_joint'].copy()
        env.physics.named.data.qpos['cube_joint'] = cube_qpos
        env.physics.named.data.qvel['cube_joint'] = [0, 0, 0, 0, 0, 0]
        env.physics.forward()

        home_qpos = env.physics.named.data.qpos[:6].copy().astype(np.float32)
        cube_x    = float(env.physics.named.data.qpos['cube_joint'][0])
        sweep_dir = 1.0 if cube_x > 0 else -1.0
        save_vis  = (ep % VIDEO_INTERVAL == 0)

        ep_rgb_frames = []
        ep_seg_frames = []

        for t in range(max_steps):
            current_yaw = float(env.physics.named.data.qpos['Rotation'][0])
            next_yaw    = np.clip(current_yaw + sweep_dir * 0.1, -2.2, 2.2)

            action    = home_qpos.copy()
            action[0] = next_yaw
            env.step(action)

            img_np = env.physics.render(height=H, width=W, camera_id='overhead_cam')

            if save_vis:
                seg_view = get_seg_view(env.physics, font)
                ep_seg_frames.append(seg_view)
                ep_rgb_frames.append(img_np.copy())

            # Save image as JPEG and joints as npy
            save_jpg(f"{output_dir}/ep{ep}_step{t:03d}_img.jpg", img_np)
            np.save(f"{output_dir}/ep{ep}_step{t:03d}_joints.npy",
                    env.physics.named.data.qpos[:6].copy())

            arm_mask, cube_mask = get_termination_masks(env.physics)
            cube_center = mask_centroid(cube_mask)
            if cube_center is not None:
                cx, cy = int(round(cube_center[0])), int(round(cube_center[1]))
                r = 5
                if arm_mask[max(0, cy-r):cy+r, max(0, cx-r):cx+r].any():
                    break

            if abs(next_yaw) >= 2.19:
                break

        if save_vis and ep_rgb_frames:
            combined = [np.concatenate([r, s], axis=1)
                        for r, s in zip(ep_rgb_frames, ep_seg_frames)]
            write_video(combined, f"{videos_dir}/ep{ep:04d}_overhead.mp4")


if __name__ == '__main__':
    main()
