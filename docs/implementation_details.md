# Implementation Details

## Visual Encoder

SGPlan uses a frozen pretrained DINOv2-Small (ViT-S/14) backbone.

- Input resolution: 448 x 336
- Patch size: 14
- Feature dimension: 384
- Patch feature map: 384 x 24 x 32

All DINOv2 backbone parameters are frozen.

## Scene-Conditioned Sketch Encoder (SCSE)

The sketch sequence contains 100 ordered 2D points.

Each point is represented using seven geometric features:
- x and y coordinates
- local displacement dx and dy
- sin(theta) and cos(theta)
- normalized path progress

The point embedding dimension is 128. The inspected implementation uses two residual convolution blocks and a two-layer Transformer encoder with four attention heads.

## Sketch-Guided Depth Encoder (SGDE)

SGDE extracts route-relevant geometric information from depth observations using sketch guidance.

See models/intent_guided_depth_encoder.py for the implementation.

## Diffusion Model

- Trajectory length: 100
- Trajectory dimension: 3
- Condition dimension: 256
- Training diffusion timesteps: 100
- Beta schedule: squaredcos_cap_v2

See models/latent_intent_diffusion_model.py.
