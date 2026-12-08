# Data Format

The sample_data directory contains representative examples.

Each episode may include:

- rgb.png: RGB observation
- depth.npy: depth observation
- sketch_2d_100.npy: 100-point 2D sketch
- trajectory_3d_100.npy: 100-point 3D trajectory
- projection_2d.npy: 2D trajectory projection
- projection_valid_mask.npy: projection validity mask
- episode.json: episode metadata

The complete AirSim dataset is not included.

Dataset loading requirements are described in the dataset implementation.
