# SGPlan

Official project page for:

**From Sketches to Flight: Scene-Aware 3D UAV Trajectory Generation**

SGPlan is a scene-aware framework for sketch-guided 3D UAV trajectory generation. Given a first-person RGB image, an aligned depth map, and a user-drawn 2D sketch, SGPlan generates a 3D UAV trajectory consistent with both the sketch intent and the surrounding scene.

## Overview

SGPlan contains two main components:

- **Scene-Conditioned Sketch Encoder (SCSE):** associates sketch points with local visual context to infer scene-dependent route intent.
- **Sketch-Guided Depth Encoder (SGDE):** extracts route-relevant geometric information from depth observations using the scene-conditioned sketch representation.

The resulting multimodal representation conditions a diffusion model for 3D trajectory generation.

## Results

On our AirSim benchmark, SGPlan achieves:

| Method | Success Rate (%) | Path Error (m) |
|---|---:|---:|
| SketchPlan | 59.2 | 7.943 |
| EffiPlan | 78.1 | 4.767 |
| **SGPlan** | **84.1** | **3.529** |

We additionally evaluate SGPlan on an NVIDIA Jetson Orin for edge-device deployment.

## Sample Data

A small subset of the dataset will be provided in `sample_data/` to illustrate the data format.

Each sample contains:

- RGB observation
- aligned depth observation
- 2D human sketch
- corresponding 3D UAV trajectory

Both sketches and trajectories are represented by 100 ordered points.

## Full Release

This repository currently provides a lightweight preview of the SGPlan project.

The complete source code, pretrained models, and full AirSim dataset will be released upon publication.

## Citation

Citation information will be added after publication.
