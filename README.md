# Simulated Gravitational Torque Generation

This repository generates simulated gravitational torque data for PhysX
Mobility objects. The core workflow indexes objects, loads mesh parts and
material data, computes physically motivated mass and torque maps, and provides
an Open3D viewer for inspecting raw and torque-colored geometry.

## Core Files

- `dataset_api.py` contains dataset indexing, mesh loading, physics kernels,
  rendering, tensor export, and 3D torque export.
- `select_object.py` is the command-line object browser and pipeline launcher.
- `viewer3d.py` opens generated raw and torque meshes in Open3D.

## Dataset Layout

The pipeline expects a PhysX Mobility-style dataset directory:

```text
PhysX_mobility/
  finaljson/
    <object_id>.json
  partseg/
    <object_id>/
      objs/
        <part>.obj
      images/
        <texture>.png
```

## Quick Start

```bash
python3 select_object.py --id 100013
python3 select_object.py --id 100013 --view --view-mode both
python3 viewer3d.py --object 100013/raw_textured/100013_raw.obj --torque 100013/100013_torque.ply
```

## Direct API Usage

```python
import dataset_api as api

index = api.build_index("/path/to/PhysX_mobility")
record = api.get_by_id(index, "100013")
api.run_pipeline("/path/to/PhysX_mobility", record["id"], output_dir=".")
```

`run_pipeline` can export RGB views, areal-mass heatmaps, generalized
single-contact torque tensor maps, raw textured OBJ geometry, generalized 3D
torque PLY files, and raw torque vectors for downstream learning pipelines.

## Validation

```bash
python3 -m py_compile dataset_api.py select_object.py viewer3d.py
python3 validate_general_theory.py
python3 verify_dataset_api.py
```

The `verify_dataset_api*.py` scripts are optional validation scenarios for the
generalized single-contact model, including analytical moments, visible-hit
selection, tangential perturbations, rim/chamfer contacts, and advanced contact
geometry.

Generated images, meshes, tensors, and object output directories are ignored by
Git so the repository stays source-focused.
