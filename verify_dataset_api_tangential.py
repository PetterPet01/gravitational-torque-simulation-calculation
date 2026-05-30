import numpy as np
import math
import unittest

class TestTorsionalArtifacts(unittest.TestCase):
    """
    Proves that low-poly CAD mesh triangulation causes microscopic tangential 
    deflections, which artificially trigger the Torsional Slip rejection filter,
    resulting in vertical black stripes.
    """

    def test_tangential_mesh_deflection(self):
        # 1. Ideal Grasp (Ray goes perfectly straight through the center)
        com = np.array([0.0, 0.1, 0.0])      # Center of mass
        weight = np.array([0.0, -9.81, 0.0]) # Gravity
        
        # Ray straight along X axis
        ray_dir = np.array([-1.0, 0.0, 0.0])
        entry_pt = np.array([0.05, 0.0, 0.0])  
        
        # IDEAL EXIT: Exactly opposite
        ideal_exit_pt = np.array([-0.05, 0.0, 0.0])
        ideal_pivot = (entry_pt + ideal_exit_pt) / 2.0  # Midpoint is [0,0,0]
        
        ideal_lever = com - ideal_pivot # [0.0, 0.1, 0.0]
        ideal_torque = np.cross(ideal_lever, weight) # Torque is purely [0,0,0]
        ideal_torsion = abs(np.dot(ideal_torque, ray_dir))
        
        # 2. Deflected Grasp (Ray hits a zigzag triangle, deflecting it 1mm sideways)
        deflected_exit_pt = np.array([-0.05, 0.0, 0.002]) # Deflected 2mm in Z
        deflected_pivot = (entry_pt + deflected_exit_pt) / 2.0 # Midpoint is [0, 0, 0.001]
        
        deflected_lever = com - deflected_pivot # [0.0, 0.1, -0.001]
        deflected_torque = np.cross(deflected_lever, weight)
        
        t_torsional = abs(np.dot(deflected_torque, ray_dir))
        t_total = np.linalg.norm(deflected_torque)
        
        ratio = t_torsional / t_total if t_total > 0 else 0
        
        # [FIX-4] rejection threshold
        is_rejected = ratio > 0.5
        
        self.assertTrue(
            is_rejected,
            f"\n\n[HYPOTHESIS PROVEN: TANGENTIAL ARTIFACT]\n"
            f"A mere 2mm triangulation error on the exit wall shifted the pivot by 1mm.\n"
            f"This created an artificial torsion ratio of {ratio:.2f} (> 0.5).\n"
            f"The pipeline painted this pixel BLACK, creating the vertical stripes!"
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)