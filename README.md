# SGPlan

Official implementation of:

**From Sketches to Flight: Scene-Aware 3D UAV Trajectory Generation**

SGPlan is a scene-aware framework for sketch-guided 3D UAV trajectory generation.

## Method

SGPlan consists of three main components:

- Scene-Conditioned Sketch Encoder (SCSE)
- Sketch-Guided Depth Encoder (SGDE)
- Conditional diffusion-based trajectory generator

The visual encoder uses a frozen pretrained DINOv2 ViT-S/14 backbone, producing 384-dimensional patch features.

## Repository Structure

- `models/`: Model architectures
- `diffusion/`: Diffusion model components
- `datasets/`: Dataset loading implementations
- `training/`: Training scripts
- `evaluation/`: Evaluation scripts
- `sample_data/`: Representative sample data
- `requirements.txt`: Python dependencies

## Environment

Install the dependencies listed in `requirements.txt`.

The code currently contains dataset-specific loading components. Users must configure their own dataset paths and provide the required dataset files and DINOv2 model weights.

The included legacy dataset loader uses a separate 692/78 split and should not be interpreted as the final paper dataset split.

## Data

Only representative sample data are included. The full AirSim dataset and pretrained model weights are not included.

## License

License information will be added separately.
