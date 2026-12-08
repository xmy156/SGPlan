# Training Details

The inspected training script defaults to:

- Optimizer: AdamW
- Learning rate: 1e-4
- Weight decay: 1e-4
- Batch size: 8
- Gradient clipping: 1.0
- Projection loss weight: 0.1
- Unconditional probability: 0.1
- Diffusion timesteps: 100
- Random seed: 42

The script default is 50 epochs. This is not asserted to be the final paper configuration.

The best checkpoint is selected according to validation diffusion loss.
