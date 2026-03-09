import mujoco
import numpy as np
import cv2
import os
import math

XML_PATH = 'so101_sim/so101_sim/assets/so100/scene_pbr.xml'

def euler_to_quat(roll, pitch, yaw):
    r = math.radians(roll)
    p = math.radians(pitch)
    y = math.radians(yaw)
    cy = math.cos(y * 0.5)
    sy = math.sin(y * 0.5)
    cp = math.cos(p * 0.5)
    sp = math.sin(p * 0.5)
    cr = math.cos(r * 0.5)
    sr = math.sin(r * 0.5)

    w = cy * cp * cr + sy * sp * sr
    x = sy * cp * cr - cy * sp * sr # Actually standard XYZ Euler is different. Wait, let's use the explicit formulas
    # The safest is xyz intrinsic
    # MuJoCo uses intrinsic xyz by default for euler.
    cx, sx = math.cos(r / 2), math.sin(r / 2)
    cy_a, sy_a = math.cos(p / 2), math.sin(p / 2)
    cz, sz = math.cos(y / 2), math.sin(y / 2)
    w = cx*cy_a*cz - sx*sy_a*sz
    x = sx*cy_a*cz + cx*sy_a*sz
    y = cx*sy_a*cz - sx*cy_a*sz
    z = cx*cy_a*sz + sx*sy_a*cz
    return np.array([w, x, y, z])

def quat_to_euler(w, x, y, z):
    # MuJoCo's quaternion to euler xyz intrinsic is tricky to handle correctly in edge cases,
    # but we only need a rough starting point for the sliders. 
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([math.degrees(roll), math.degrees(pitch), math.degrees(yaw)])

def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "base_camera")
    if cam_id < 0:
        print("Error: base_camera not found in scene_pbr.xml!")
        return

    # Initial values
    initial_pos = model.cam_pos[cam_id].copy()
    initial_quat = model.cam_quat[cam_id].copy()
    initial_euler = quat_to_euler(*initial_quat)

    # Convert to slider scales
    # Pos: range -1.0 to 1.0 meters, precision 0.001 -> slider 0 to 2000
    def pos_to_slider(p): return int((p + 1.0) * 1000)
    def slider_to_pos(s): return (s / 1000.0) - 1.0

    # Euler: range -180 to 180 degrees -> slider 0 to 360
    def euler_to_slider(e): return int(e + 180)
    def slider_to_euler(s): return s - 180

    cv2.namedWindow("Base Camera Tuner")
    
    cv2.createTrackbar("X (mm)", "Base Camera Tuner", pos_to_slider(initial_pos[0]), 2000, lambda x: None)
    cv2.createTrackbar("Y (mm)", "Base Camera Tuner", pos_to_slider(initial_pos[1]), 2000, lambda x: None)
    cv2.createTrackbar("Z (mm)", "Base Camera Tuner", pos_to_slider(initial_pos[2]), 2000, lambda x: None)
    
    cv2.createTrackbar("Roll (deg)", "Base Camera Tuner", euler_to_slider(initial_euler[0]), 360, lambda x: None)
    cv2.createTrackbar("Pitch (deg)", "Base Camera Tuner", euler_to_slider(initial_euler[1]), 360, lambda x: None)
    cv2.createTrackbar("Yaw (deg)", "Base Camera Tuner", euler_to_slider(initial_euler[2]), 360, lambda x: None)

    # Spawn the cube so we can see what we're looking at
    try:
        data.qpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_joint'):mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_joint')+7] = [0.15, 0.15, 0.44, 1, 0, 0, 0]
    except Exception:
        pass

    # Move rotation joint down slightly so it's visible, simulating task state
    data.qpos[0] = 0.5

    renderer = mujoco.Renderer(model, height=480, width=640)

    print("==================================================")
    print("LIVE BASE CAMERA TUNER")
    print("Use the trackbars in the OpenCV window to adjust pos/rot.")
    print("Press 's' to save the current values back to scene_pbr.xml")
    print("Press 'q' or ESC to quit.")
    print("==================================================")

    while True:
        s_x = cv2.getTrackbarPos("X (mm)", "Base Camera Tuner")
        s_y = cv2.getTrackbarPos("Y (mm)", "Base Camera Tuner")
        s_z = cv2.getTrackbarPos("Z (mm)", "Base Camera Tuner")
        s_roll = cv2.getTrackbarPos("Roll (deg)", "Base Camera Tuner")
        s_pitch = cv2.getTrackbarPos("Pitch (deg)", "Base Camera Tuner")
        s_yaw = cv2.getTrackbarPos("Yaw (deg)", "Base Camera Tuner")

        x, y, z = slider_to_pos(s_x), slider_to_pos(s_y), slider_to_pos(s_z)
        roll, pitch, yaw = slider_to_euler(s_roll), slider_to_euler(s_pitch), slider_to_euler(s_yaw)

        # Update model
        model.cam_pos[cam_id] = [x, y, z]
        model.cam_quat[cam_id] = euler_to_quat(roll, pitch, yaw)

        # Forward kinematics
        mujoco.mj_forward(model, data)

        try:
            renderer.update_scene(data, camera="base_camera")
            img = renderer.render()
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print("Render error:", e)
            img_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(img_bgr, "Render Error", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Draw crosshair
        cv2.line(img_bgr, (320, 230), (320, 250), (0, 255, 0), 1)
        cv2.line(img_bgr, (310, 240), (330, 240), (0, 255, 0), 1)

        cv2.imshow("Base Camera Tuner", img_bgr)
        key = cv2.waitKey(30) & 0xFF

        if key in (27, ord('q')):
            break
        elif key == ord('s'):
            print(f"\nSaving values -> Pos: {x:.4f} {y:.4f} {z:.4f} | Euler: {roll:.2f} {pitch:.2f} {yaw:.2f}")
            save_to_xml(x, y, z, model.cam_quat[cam_id])

    renderer.close()
    cv2.destroyAllWindows()

def save_to_xml(x, y, z, quat):
    import re
    w, qx, qy, qz = quat
    with open(XML_PATH, 'r') as f:
        xml = f.read()

    # Find the base_camera line. It might use xyaxes or euler or quat, or just pos.
    # Replace the whole <camera name="base_camera" ... /> tag
    
    pos_str = f"{x:.4f} {y:.4f} {z:.4f}"
    quat_str = f"{w:.6f} {qx:.6f} {qy:.6f} {qz:.6f}"
    
    def replacer(m):
        # We replace any existing pos, xyaxes, euler, or quat
        tag = m.group(1)
        # remove old orientation
        tag = re.sub(r'xyaxes="[^"]+"', '', tag)
        tag = re.sub(r'euler="[^"]+"', '', tag)
        tag = re.sub(r'quat="[^"]+"', '', tag)
        tag = re.sub(r'pos="[^"]+"', '', tag)
        
        # insert new pos and quat
        tag = tag.replace('/>', f' pos="{pos_str}" quat="{quat_str}"/>')
        # clean up multiple spaces
        tag = re.sub(r'\s+', ' ', tag)
        return tag

    new_xml = re.sub(r'(<camera name="base_camera"[^>]*/>)', replacer, xml)
    
    with open(XML_PATH, 'w') as f:
        f.write(new_xml)
    print("Saved to", XML_PATH)


if __name__ == '__main__':
    main()
