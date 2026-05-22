"""
export_dataset.py
=================
CLI script to automatically pick N objects from the PhysX Mobility dataset
and export them into a structured dataset format.
"""

import argparse
import os
import sys
import random
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
import dataset_api as api

# ── config ───────────────────────────────────────────────────────────────────
DATASET_DIR = "/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility"

def main():
    parser = argparse.ArgumentParser(
        description="Pick N objects and export them into a structured dataset format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-n", "--num", type=int, required=True,
                        help="Number of objects to select and export")
    parser.add_argument("-o", "--output", type=str, default="./dataset_export",
                        help="Output directory for the dataset")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--dataset-dir", type=str, default=DATASET_DIR,
                        help="Path to PhysX_mobility dataset")
    parser.add_argument("--skip-areal-mass", action="store_true")
    parser.add_argument("--skip-torque-2d", action="store_true")
    parser.add_argument("--skip-rgb", action="store_true")
    parser.add_argument("--skip-3d-rgb", action="store_true")
    parser.add_argument("--skip-3d-torque", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="Number of parallel CPU workers (default: all cores)")
    
    args = parser.parse_args()

    print("Indexing dataset...")
    try:
        index = api.build_index(args.dataset_dir)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"Total objects in dataset: {len(index)}")

    if args.num > len(index):
        print(f"Warning: Requested {args.num} objects, but only {len(index)} exist.")
        args.num = len(index)

    random.seed(args.seed)
    selected_objects = random.sample(index, args.num)

    os.makedirs(args.output, exist_ok=True)

    export_options = {
        "areal_mass": not args.skip_areal_mass,
        "torque_2d": not args.skip_torque_2d,
        "rgb": not args.skip_rgb,
        "3d_rgb": not args.skip_3d_rgb,
        "3d_torque": not args.skip_3d_torque
    }

    metadata =[]
    
    print(f"Selected {args.num} objects. Starting export with {args.workers} workers...")

    # --- PERFORMANCE IMPROVEMENT: Object-Level Parallelism ---
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_rec = {
            executor.submit(
                api.run_pipeline, 
                args.dataset_dir, rec["id"], args.output, "dataset", export_options
            ): rec for rec in selected_objects
        }

        completed = 0
        for future in as_completed(future_to_rec):
            rec = future_to_rec[future]
            completed += 1
            try:
                success = future.result()
                if success:
                    metadata.append(rec)
                    print(f"[{completed}/{args.num}] Finished {rec['id']}")
            except Exception as e:
                print(f"[{completed}/{args.num}] Failed {rec['id']}: {e}")

    metadata_path = os.path.join(args.output, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"\nExport complete! Metadata saved to {metadata_path}")

if __name__ == "__main__":
    main()