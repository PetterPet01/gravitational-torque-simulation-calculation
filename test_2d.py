import numpy as np
import cv2
import dataset_api
import os
import shutil

if os.path.exists('103223'): shutil.rmtree('103223')
dataset_api.run_pipeline('/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility', '103223', '.')

img = cv2.imread('103223/103223_rgb_az0_el60.png')
print("Image shape:", img.shape)
print("Unique colors:", np.unique(img.reshape(-1, 3), axis=0)[:5])
