import numpy as np

def validate_grasp_torque_equivalence(num_tests=1000):
    """
    Mathematically validates that T_ori (Midpoint Cross Product) is exactly equal 
    to T_new (Averaged Singular Contact Point Moments) across randomized 3D scenarios.
    """
    print(f"Running validation on {num_tests} randomized grasping scenarios...\n")
    
    # Weight vector (Gravity acts on Y-axis)
    W = np.array([0.0, -9.81, 0.0])  

    for i in range(num_tests):
        # 1. Generate randomized object parameters
        COM = np.random.uniform(-0.5, 0.5, size=3)
        
        # 2. Generate random 3D grasp contact points A and B
        A = np.random.uniform(-1.0, 1.0, size=3)
        B = np.random.uniform(-1.0, 1.0, size=3)
        
        # ==========================================
        # METHOD 1: ORIGINAL ALGORITHM (T_ori)
        # ==========================================
        P_mid = (A + B) / 2.0
        lever_mid = COM - P_mid
        T_ori = np.cross(lever_mid, W)
        
        # ==========================================
        # METHOD 2: GENERALIZED SINGULAR MOMENT (T_new)
        # ==========================================
        lever_A = COM - A
        T_A = np.cross(lever_A, W)
        
        lever_B = COM - B
        T_B = np.cross(lever_B, W)
        
        T_new = (T_A + T_B) / 2.0
        
        # ==========================================
        # VALIDATION
        # ==========================================
        # Using np.allclose to handle microscopic floating-point rounding differences
        is_equivalent = np.allclose(T_ori, T_new, atol=1e-7)
        
        if not is_equivalent:
            print(f"❌ Validation FAILED on iteration {i}")
            print(f"T_ori: {T_ori}")
            print(f"T_new: {T_new}")
            return
            
    print("✅ MATHEMATICAL VALIDATION PASSED!")
    print(f"T_ori is exactly equal to T_new across {num_tests} random combinations.")
    print("--------------------------------------------------")
    print("Sample output from final iteration:")
    print(f"Point A:        {np.round(A, 3)}")
    print(f"Point B:        {np.round(B, 3)}")
    print(f"COM:            {np.round(COM, 3)}")
    print(f"-> Single T_A:  {np.round(T_A, 3)}")
    print(f"-> Single T_B:  {np.round(T_B, 3)}")
    print(f"-> T_ori:       {np.round(T_ori, 4)}")
    print(f"-> T_new:       {np.round(T_new, 4)}")

if __name__ == "__main__":
    validate_grasp_torque_equivalence()