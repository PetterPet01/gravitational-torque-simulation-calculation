# Validation Notes

Use these checks to confirm the reconstructed repository is healthy:

```bash
python3 -m py_compile dataset_api.py select_object.py viewer3d.py
python3 validate_general_theory.py
```

Optional verification scripts:

- `verify_dataset_api.py` covers baseline algorithmic rigor checks.
- `verify_dataset_api_14.py` and `verify_dataset_api_23.py` cover numbered
  regression scenarios.
- `verify_dataset_api_advanced.py` covers richer contact cases.
- `verify_dataset_api_rims.py` covers rim-like geometry.
- `verify_dataset_api_tangential.py` covers smooth tangential perturbations.

Full pipeline validation requires a local PhysX Mobility dataset. A practical
smoke test is:

```bash
python3 select_object.py --id 100013
```

Confirm that the object output directory contains RGB images, areal mass maps,
generalized single-contact torque tensor `.npy` files, torque visualization
images, raw OBJ geometry, torque PLY geometry, and generalized torque vector
`.npy` output.
