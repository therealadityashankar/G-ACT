#!/usr/bin/env python3
"""Combine overhead_cam frames from training_data/ into a video."""
import glob, cv2

frames = sorted(glob.glob("training_data/*_overhead_cam.png"))
if not frames:
    raise SystemExit("No overhead_cam frames found in training_data/")

sample = cv2.imread(frames[0])
h, w = sample.shape[:2]

out = cv2.VideoWriter("overhead.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
for f in frames:
    out.write(cv2.imread(f))
out.release()
print(f"Wrote overhead.mp4 ({len(frames)} frames)")
