import os
os.environ["MUJOCO_GL"] = "osmesa"   # headless software rendering

import mujoco
import numpy as np
from PIL import Image
from pathlib import Path

BASE = "/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility/"   
OBJ_ID = "4500"

# Load model
model    = mujoco.MjModel.from_xml_path(BASE + f"mjcf/{OBJ_ID}/{OBJ_ID}.xml")
data     = mujoco.MjData(model)

# Run forward kinematics so all body positions are computed
mujoco.mj_forward(model, data)

# Create renderer: (model, height, width)
renderer = mujoco.Renderer(model, height=720, width=720)

cam           = mujoco.MjvCamera()
cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance  = 0.5        # meters from lookat point
cam.azimuth   = 45.0       # degrees, horizontal rotation
cam.elevation = -20.0      # degrees, negative = looking down
cam.lookat[:] = [0, 0, 0.15]  # point the camera looks at (object center)

renderer.update_scene(data, camera=cam)
rgb = renderer.render()    # returns np.ndarray of shape (H, W, 3), dtype uint8

Image.fromarray(rgb).save("render_000.png")