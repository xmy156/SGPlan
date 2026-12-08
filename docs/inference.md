# Inference

The trajectory generation model uses a conditional diffusion process.

The trajectory contains 100 points with three coordinates per point.

The inference implementation is provided in evaluation/evaluate_latent_intent.py.

Users must provide:
- Dataset files
- DINOv2 pretrained model weights
- Dataset and cache paths
- A compatible trained checkpoint

Pretrained weights and full datasets are not included.
