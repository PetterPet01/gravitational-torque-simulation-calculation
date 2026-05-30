# Release v1: Simulated Gravitational Torque Generation

This release integrates the reconstructed feature milestones for the torque
generation workflow:

- Dataset indexing, object lookup, and density parsing.
- Textured mesh part loading from PhysX Mobility object assets.
- Numba-accelerated physics kernels for ray, mass, and torque calculations.
- Multi-view RGB, areal-mass, torque tensor, torque visualization, raw OBJ, and
  generalized 3D torque exports.
- Object-selection CLI and Open3D inspection viewer.
- Validation utilities and documented smoke-test commands.

`main` is intentionally preserved. This release is based on
`reconstructed-main` and should be reviewed before changing repository defaults.
