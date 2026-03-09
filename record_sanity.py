#!/usr/bin/env python3
import os
import sys
import numpy as np
import PIL.Image
from dm_control import composer
from dm_control import mjcf

# --- 1. SELF-CONTAINED ARENA ---
class SanityArena(composer.Arena):
    def __init__(self, camera_resolution=(480, 848)):
        self._camera_resolution = camera_resolution
        super().__init__()

    def _build(self, name: str | None = None) -> None:
        self._mjcf_root = mjcf.RootElement(model="sanity_check")
        
        # Set the framebuffer
        visual = self._mjcf_root.visual
        visual.__getattr__('global').offwidth = self._camera_resolution[1]
        visual.__getattr__('global').offheight = self._camera_resolution[0]
        
        # Light and primitives
        self._mjcf_root.worldbody.add('light', pos=[0, 0, 3], dir=[0, 0, -1])
        self._mjcf_root.worldbody.add('geom', name='floor', type='plane', 
                                      size=[2, 2, 0.1], rgba=[0.2, 0.9, 0.2, 1]) 
        
        box_body = self._mjcf_root.worldbody.add('body', name='box', pos=[0, 0, 0.2])
        box_body.add('geom', type='box', size=[0.1, 0.1, 0.1], rgba=[1, 0, 0, 1])
        
        # Add the Camera
        self._mjcf_root.worldbody.add('camera', name='overhead_cam', 
                                      pos=[0, -1, 1], xyaxes=[1, 0, 0, 0, 0.707, 0.707])

# --- 2. SELF-CONTAINED TASK ---
class SanityTask(composer.Task):
    def __init__(self):
        self._arena = SanityArena()
    
    @property
    def root_entity(self):
        return self._arena

    def get_reward(self, physics): return 0.0
    def get_discount(self, physics): return 1.0

# --- 3. EXECUTION ---
def main():
    print("Initializing Sanity Environment...")
    task = SanityTask()
    
    # Removed the unsupported keyword argument
    env = composer.Environment(task)
    
    output_dir = "sanity_results"
    os.makedirs(output_dir, exist_ok=True)

    print("Resetting environment...")
    env.reset()
    env.physics.forward()
    
    print("Attempting to render overhead_cam...")
    # Direct render call to verify GPU/OpenGL
    pixels = env.physics.render(height=480, width=848, camera_id='overhead_cam')
    
    print(f"Image Max Value: {pixels.max()}")
    if pixels.max() == 0:
        print("RESULT: Image is still black. This confirms a System/OpenGL driver issue.")
    else:
        print("RESULT: Success! Image captured.")
        img = PIL.Image.fromarray(pixels)
        img.save(os.path.join(output_dir, "sanity_render.png"))
        print(f"Saved to {output_dir}/sanity_render.png")

if __name__ == '__main__':
    main()