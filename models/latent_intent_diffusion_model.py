from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler


# ============================================================
# 工程路径
# ============================================================

THIS_FILE = Path(__file__).resolve()
EXPERIMENT_ROOT = THIS_FILE.parents[1]
MULTIMODAL_ROOT = EXPERIMENT_ROOT.parent

if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))


def add_diffusion_root() -> Path:
    """
    找到包含 diffusion/unet.py 的工程目录，
    避免依赖当前终端的 PYTHONPATH。
    """
    candidates = [
        MULTIMODAL_ROOT,
        MULTIMODAL_ROOT.parent,
        Path("/home/neu/SketchPlan"),
    ]

    for candidate in candidates:
        unet_file = candidate / "diffusion" / "unet.py"

        if unet_file.is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(1, str(candidate))

            return candidate

    # 最后在 multimodal_v2 内部自动查找一次。
    for unet_file in MULTIMODAL_ROOT.rglob("unet.py"):
        if unet_file.parent.name != "diffusion":
            continue

        candidate = unet_file.parent.parent

        if str(candidate) not in sys.path:
            sys.path.insert(1, str(candidate))

        return candidate

    checked = "\n".join(
        str(path / "diffusion" / "unet.py")
        for path in candidates
    )

    raise ModuleNotFoundError(
        "找不到 diffusion/unet.py，已检查：\n"
        f"{checked}"
    )


DIFFUSION_ROOT = add_diffusion_root()


from diffusion.unet import ConditionalUnet1D  # noqa: E402
from models.scene_grounded_intent_encoder import (  # noqa: E402
    SceneGroundedIntentEncoder,
)
from models.intent_guided_depth_encoder import (  # noqa: E402
    IntentGuidedMultiScaleDepthEncoder,
)


# ============================================================
# 新条件融合器
# ============================================================

class LatentIntentConditionEncoder(nn.Module):
    """
    输入：
        intent_token [B,256]
        depth_token  [B,256]
        start_xyz    [B,3]

    输出：
        condition    [B,256]
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim

        self.intent_norm = nn.LayerNorm(
            hidden_dim
        )

        self.depth_norm = nn.LayerNorm(
            hidden_dim
        )

        self.start_projection = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.condition_token = nn.Parameter(
            torch.randn(
                1,
                1,
                hidden_dim,
            ) * 0.02
        )

        # 0：condition
        # 1：intent
        # 2：depth
        # 3：start
        self.type_embedding = nn.Embedding(
            num_embeddings=4,
            embedding_dim=hidden_dim,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.output_norm = nn.LayerNorm(
            hidden_dim
        )

    def forward(
        self,
        intent_token: torch.Tensor,
        depth_token: torch.Tensor,
        start_xyz: torch.Tensor,
    ) -> torch.Tensor:
        if intent_token.ndim != 2:
            raise ValueError(
                "intent_token 应为 [B,256]，"
                f"实际为 {tuple(intent_token.shape)}"
            )

        if depth_token.ndim != 2:
            raise ValueError(
                "depth_token 应为 [B,256]，"
                f"实际为 {tuple(depth_token.shape)}"
            )

        if start_xyz.ndim != 2:
            raise ValueError(
                "start_xyz 应为 [B,3]，"
                f"实际为 {tuple(start_xyz.shape)}"
            )

        if start_xyz.shape[-1] != 3:
            raise ValueError(
                "start_xyz 最后一维必须为3，"
                f"实际为 {start_xyz.shape[-1]}"
            )

        batch_size = intent_token.shape[0]

        if depth_token.shape[0] != batch_size:
            raise ValueError(
                "intent 和 depth 的 batch 不一致"
            )

        if start_xyz.shape[0] != batch_size:
            raise ValueError(
                "intent 和 start 的 batch 不一致"
            )

        intent = self.intent_norm(
            intent_token
        ).unsqueeze(1)

        depth = self.depth_norm(
            depth_token
        ).unsqueeze(1)

        start = self.start_projection(
            start_xyz
        ).unsqueeze(1)

        condition = self.condition_token.expand(
            batch_size,
            -1,
            -1,
        )

        tokens = torch.cat(
            [
                condition,
                intent,
                depth,
                start,
            ],
            dim=1,
        )
        # [B,4,256]

        type_ids = torch.tensor(
            [0, 1, 2, 3],
            dtype=torch.long,
            device=tokens.device,
        )

        type_ids = type_ids.unsqueeze(0).expand(
            batch_size,
            -1,
        )

        tokens = (
            tokens
            + self.type_embedding(type_ids)
        )

        fused_tokens = self.transformer(
            tokens
        )

        condition = fused_tokens[:, 0]

        return self.output_norm(condition)


# ============================================================
# 完整潜在意图扩散模型
# ============================================================

class LatentIntentDiffusionModel(nn.Module):
    """
    推理主路径：

        RGB + sketch
            -> z_intent

        depth + scene_point_tokens
            -> z_depth

        z_intent + z_depth + start_xyz
            -> condition

        condition + noisy xyz trajectory
            -> predicted xyz noise

    投影解码器只用于训练辅助监督。
    """

    def __init__(
        self,
        traj_len: int = 100,
        traj_dim: int = 3,
        condition_dim: int = 256,
        num_train_timesteps: int = 100,
        beta_schedule: str = "squaredcos_cap_v2",
        prob_uncond: float = 0.1,
        projection_loss_weight: float = 0.1,
        load_dino: bool = True,
        use_rgb_interaction: bool = True,
        use_route_depth: bool = True,
    ) -> None:
        super().__init__()

        if traj_dim != 3:
            raise ValueError(
                "新模型固定为 xyz-only，"
                "traj_dim 必须为3"
            )

        self.traj_len = traj_len
        self.traj_dim = traj_dim
        self.condition_dim = condition_dim

        self.prob_uncond = float(
            prob_uncond
        )

        self.projection_loss_weight = float(
            projection_loss_weight
        )

        self.intent_encoder = (
            SceneGroundedIntentEncoder(
                load_dino=load_dino,
                use_rgb_interaction=(
                    use_rgb_interaction
                ),
                point_dim=128,
                intent_dim=condition_dim,
                num_points=traj_len,
            )
        )

        self.depth_encoder = (
            IntentGuidedMultiScaleDepthEncoder(
                point_dim=128,
                depth_feature_dim=128,
                token_dim=condition_dim,
                use_route_branch=use_route_depth,
            )
        )

        self.condition_encoder = (
            LatentIntentConditionEncoder(
                hidden_dim=condition_dim,
                num_layers=2,
                num_heads=8,
                dropout=0.1,
            )
        )

        # 沿用原来的 ConditionalUnet1D，
        # 只把 input_dim 从5改为3。
        self.denoise_unet = ConditionalUnet1D(
            input_dim=traj_dim,
            global_cond_dim=condition_dim,
            diffusion_step_embed_dim=256,
            down_dims=[128, 256, 512],
            kernel_size=5,
            n_groups=8,
            dropout=0.1,
        )

        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=(
                num_train_timesteps
            ),
            beta_schedule=beta_schedule,
            prediction_type="epsilon",
            clip_sample=True,
        )

    @staticmethod
    def extract_start_xyz(
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if "start_pos" not in batch:
            raise KeyError(
                "batch 中缺少 start_pos"
            )

        start_pos = batch["start_pos"]

        if start_pos.ndim != 2:
            raise ValueError(
                "start_pos 应为 [B,D]，"
                f"实际为 {tuple(start_pos.shape)}"
            )

        if start_pos.shape[-1] < 3:
            raise ValueError(
                "start_pos 至少需要 xyz 三维"
            )

        # 兼容旧数据集的5维输入，只取前三维。
        return start_pos[:, 0:3]

    @staticmethod
    def extract_xyz_trajectory(
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if "relative_trajectory" not in batch:
            raise KeyError(
                "batch 中缺少 relative_trajectory"
            )

        trajectory = batch[
            "relative_trajectory"
        ]

        if trajectory.ndim != 3:
            raise ValueError(
                "relative_trajectory 应为 [B,T,D]，"
                f"实际为 {tuple(trajectory.shape)}"
            )

        if trajectory.shape[-1] < 3:
            raise ValueError(
                "relative_trajectory 至少需要 xyz"
            )

        # 兼容旧的100×5标签，只取 xyz。
        return trajectory[:, :, 0:3]

    def encode_condition(
        self,
        batch: Dict[str, torch.Tensor],
        decode_projection: bool = False,
        return_debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        required_keys = (
            "sketch_points_norm",
            "depth_map",
            "start_pos",
        )

        for key in required_keys:
            if key not in batch:
                raise KeyError(
                    f"batch 中缺少 {key}"
                )

        rgb_image = batch.get(
            "rgb_image"
        )

        # Smoke Test 可以直接提供 DINO patch map，
        # 正式训练则使用 rgb_image。
        rgb_patch_map = batch.get(
            "rgb_patch_map"
        )

        projection_progress = batch.get(
            "projection_progress"
        )

        intent_output = self.intent_encoder(
            sketch_points_norm=batch[
                "sketch_points_norm"
            ],
            projection_progress=(
                projection_progress
            ),
            rgb_image=rgb_image,
            rgb_patch_map=rgb_patch_map,
            decode_projection=(
                decode_projection
            ),
        )

        intent_token = intent_output[
            "intent_token"
        ]

        scene_point_tokens = intent_output[
            "scene_point_tokens"
        ]

        depth_output = self.depth_encoder(
            raw_depth=batch["depth_map"],
            scene_point_tokens=(
                scene_point_tokens
            ),
            sketch_points_norm=batch[
                "sketch_points_norm"
            ],
            intent_token=intent_token,
            return_debug=return_debug,
        )

        depth_token = depth_output[
            "depth_token"
        ]

        start_xyz = self.extract_start_xyz(
            batch
        )

        condition = self.condition_encoder(
            intent_token=intent_token,
            depth_token=depth_token,
            start_xyz=start_xyz,
        )

        output = {
            "condition": condition,
            "intent_token": intent_token,
            "scene_point_tokens": (
                scene_point_tokens
            ),
            "depth_token": depth_token,
            "start_xyz": start_xyz,
        }

        if decode_projection:
            output["pred_projection"] = (
                intent_output[
                    "pred_projection"
                ]
            )

        if return_debug:
            output["intent_attention"] = (
                intent_output[
                    "attention_weights"
                ]
            )

            output["depth_global"] = (
                depth_output["depth_global"]
            )

            output["depth_route"] = (
                depth_output["depth_route"]
            )

            output["fusion_gate"] = (
                depth_output["fusion_gate"]
            )

            if "sample_coordinates" in depth_output:
                output["sample_coordinates"] = (
                    depth_output[
                        "sample_coordinates"
                    ]
                )

        return output

    @staticmethod
    def projection_loss(
        pred_projection: torch.Tensor,
        target_projection: torch.Tensor,
        valid_mask: Optional[
            torch.Tensor
        ] = None,
    ) -> torch.Tensor:
        if pred_projection.shape != (
            target_projection.shape
        ):
            raise ValueError(
                "预测投影和真实投影 shape 不一致："
                f"{tuple(pred_projection.shape)} vs "
                f"{tuple(target_projection.shape)}"
            )

        point_loss = F.smooth_l1_loss(
            pred_projection,
            target_projection,
            reduction="none",
        ).mean(dim=-1)
        # [B,100]

        if valid_mask is None:
            return point_loss.mean()

        valid_mask = valid_mask.to(
            device=point_loss.device,
            dtype=point_loss.dtype,
        )

        if valid_mask.shape != point_loss.shape:
            raise ValueError(
                "projection_valid_mask 应为 [B,100]，"
                f"实际为 {tuple(valid_mask.shape)}"
            )

        denominator = valid_mask.sum().clamp_min(
            1.0
        )

        return (
            point_loss * valid_mask
        ).sum() / denominator

    def training_loss(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        clean_xyz = self.extract_xyz_trajectory(
            batch
        )

        if clean_xyz.shape[1] != self.traj_len:
            raise ValueError(
                f"轨迹长度应为 {self.traj_len}，"
                f"实际为 {clean_xyz.shape[1]}"
            )

        batch_size = clean_xyz.shape[0]
        device = clean_xyz.device

        use_projection_loss = (
            self.projection_loss_weight > 0.0
        )

        encoded = self.encode_condition(
            batch=batch,
            decode_projection=(
                use_projection_loss
            ),
            return_debug=False,
        )

        condition = encoded["condition"]

        # Classifier-Free Guidance 条件丢弃。
        if (
            self.training
            and self.prob_uncond > 0.0
        ):
            drop_mask = (
                torch.rand(
                    batch_size,
                    device=device,
                )
                < self.prob_uncond
            )

            condition = condition.clone()
            condition[drop_mask] = 0.0

        noise = torch.randn_like(
            clean_xyz
        )

        timesteps = torch.randint(
            low=0,
            high=(
                self.noise_scheduler
                .config
                .num_train_timesteps
            ),
            size=(batch_size,),
            device=device,
        ).long()

        noisy_xyz = self.noise_scheduler.add_noise(
            original_samples=clean_xyz,
            noise=noise,
            timesteps=timesteps,
        )

        pred_noise = self.denoise_unet(
            sample=noisy_xyz,
            timestep=timesteps,
            global_cond=condition,
        )

        if pred_noise.shape != noise.shape:
            raise RuntimeError(
                "去噪网络输出和真实噪声 shape 不一致："
                f"{tuple(pred_noise.shape)} vs "
                f"{tuple(noise.shape)}"
            )

        diffusion_loss = F.mse_loss(
            pred_noise,
            noise,
        )

        if use_projection_loss:
            if "projection_2d_norm" not in batch:
                raise KeyError(
                    "启用投影监督时，batch 必须包含 "
                    "projection_2d_norm"
                )

            projection_aux_loss = (
                self.projection_loss(
                    pred_projection=encoded[
                        "pred_projection"
                    ],
                    target_projection=batch[
                        "projection_2d_norm"
                    ],
                    valid_mask=batch.get(
                        "projection_valid_mask"
                    ),
                )
            )
        else:
            projection_aux_loss = torch.zeros(
                (),
                device=device,
                dtype=diffusion_loss.dtype,
            )

        total_loss = (
            diffusion_loss
            + self.projection_loss_weight
            * projection_aux_loss
        )

        loss_info = {
            "loss": total_loss.detach(),
            "diffusion_loss": (
                diffusion_loss.detach()
            ),
            "projection_loss": (
                projection_aux_loss.detach()
            ),
        }

        return (
            total_loss,
            pred_noise,
            loss_info,
        )

    @torch.no_grad()
    def sample(
        self,
        batch: Dict[str, torch.Tensor],
        num_inference_steps: int = 100,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        device = next(
            self.parameters()
        ).device

        batch_size = batch[
            "sketch_points_norm"
        ].shape[0]

        encoded = self.encode_condition(
            batch=batch,
            decode_projection=False,
            return_debug=False,
        )

        condition = encoded["condition"]

        relative_xyz = torch.randn(
            batch_size,
            self.traj_len,
            self.traj_dim,
            device=device,
        )

        try:
            self.noise_scheduler.set_timesteps(
                num_inference_steps,
                device=device,
            )
        except TypeError:
            self.noise_scheduler.set_timesteps(
                num_inference_steps
            )

        for timestep in (
            self.noise_scheduler.timesteps
        ):
            if guidance_scale == 1.0:
                noise_pred = self.denoise_unet(
                    sample=relative_xyz,
                    timestep=timestep,
                    global_cond=condition,
                )
            else:
                trajectory_input = torch.cat(
                    [
                        relative_xyz,
                        relative_xyz,
                    ],
                    dim=0,
                )

                condition_input = torch.cat(
                    [
                        torch.zeros_like(
                            condition
                        ),
                        condition,
                    ],
                    dim=0,
                )

                noise_pred_all = (
                    self.denoise_unet(
                        sample=trajectory_input,
                        timestep=timestep,
                        global_cond=(
                            condition_input
                        ),
                    )
                )

                (
                    noise_unconditional,
                    noise_conditional,
                ) = noise_pred_all.chunk(
                    2,
                    dim=0,
                )

                noise_pred = (
                    noise_unconditional
                    + guidance_scale
                    * (
                        noise_conditional
                        - noise_unconditional
                    )
                )

            relative_xyz = (
                self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=timestep,
                    sample=relative_xyz,
                ).prev_sample
            )

            relative_xyz = torch.clamp(
                relative_xyz,
                min=-1.0,
                max=1.0,
            )

            # 相对轨迹起点固定为原点。
            relative_xyz[:, 0, :] = 0.0

        relative_xyz[:, 0, :] = 0.0

        return relative_xyz


# ============================================================
# Smoke Test
# ============================================================

def count_gradients(
    module: nn.Module,
) -> Tuple[int, int]:
    trainable = 0
    with_gradient = 0

    for parameter in module.parameters():
        if parameter.requires_grad:
            trainable += 1

            if parameter.grad is not None:
                with_gradient += 1

    return trainable, with_gradient


def smoke_test() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "========== Latent Intent Diffusion Smoke Test =========="
    )
    print("device:", device)
    print("diffusion root:", DIFFUSION_ROOT)

    batch_size = 2
    traj_len = 100

    progress = torch.linspace(
        0.0,
        1.0,
        steps=traj_len,
        device=device,
    )

    sketch_1 = torch.stack(
        [
            -0.7 + 1.4 * progress,
            0.25 * torch.sin(
                progress * torch.pi
            ),
        ],
        dim=-1,
    )

    sketch_2 = torch.stack(
        [
            -0.5 + 1.0 * progress,
            -0.25 + 0.5 * progress,
        ],
        dim=-1,
    )

    sketch = torch.stack(
        [
            sketch_1,
            sketch_2,
        ],
        dim=0,
    )

    projection_gt = torch.stack(
        [
            sketch_1 * 0.8,
            sketch_2 * 0.8,
        ],
        dim=0,
    )

    raw_depth = (
        torch.rand(
            batch_size,
            1,
            480,
            640,
            device=device,
        ) * 180.0
        + 5.0
    )

    raw_depth[:, :, :100, :] = 16384.0

    relative_trajectory = torch.randn(
        batch_size,
        traj_len,
        5,
        device=device,
    ).clamp(-1.0, 1.0)

    relative_trajectory[:, 0, :] = 0.0

    start_pos = torch.randn(
        batch_size,
        5,
        device=device,
    )

    projection_progress = (
        progress
        .view(1, traj_len, 1)
        .expand(batch_size, -1, -1)
    )

    batch = {
        # 直接输入模拟 DINO patch map，
        # Smoke Test 不加载真实 DINO。
        "rgb_patch_map": torch.randn(
            batch_size,
            384,
            24,
            32,
            device=device,
        ),
        "sketch_points_norm": sketch,
        "projection_progress": (
            projection_progress
        ),
        "projection_2d_norm": (
            projection_gt
        ),
        "projection_valid_mask": (
            torch.ones(
                batch_size,
                traj_len,
                dtype=torch.bool,
                device=device,
            )
        ),
        "depth_map": raw_depth,
        "start_pos": start_pos,
        "relative_trajectory": (
            relative_trajectory
        ),
    }

    model = LatentIntentDiffusionModel(
        traj_len=100,
        traj_dim=3,
        projection_loss_weight=0.1,
        load_dino=False,
        use_rgb_interaction=True,
        use_route_depth=True,
    ).to(device)

    model.train()

    encoded = model.encode_condition(
        batch=batch,
        decode_projection=True,
        return_debug=True,
    )

    print("\n========== Condition Shapes ==========")

    fields = (
        "intent_token",
        "scene_point_tokens",
        "depth_token",
        "start_xyz",
        "condition",
        "pred_projection",
    )

    for field in fields:
        print(
            f"{field:24s}",
            tuple(encoded[field].shape),
        )

    total_loss, pred_noise, loss_info = (
        model.training_loss(batch)
    )

    print("\n========== Training Output ==========")
    print(
        "pred_noise:",
        tuple(pred_noise.shape),
    )
    print(
        "total loss:",
        float(loss_info["loss"]),
    )
    print(
        "diffusion loss:",
        float(
            loss_info["diffusion_loss"]
        ),
    )
    print(
        "projection loss:",
        float(
            loss_info["projection_loss"]
        ),
    )

    assert encoded[
        "intent_token"
    ].shape == (
        batch_size,
        256,
    )

    assert encoded[
        "depth_token"
    ].shape == (
        batch_size,
        256,
    )

    assert encoded[
        "start_xyz"
    ].shape == (
        batch_size,
        3,
    )

    assert encoded[
        "condition"
    ].shape == (
        batch_size,
        256,
    )

    assert pred_noise.shape == (
        batch_size,
        traj_len,
        3,
    )

    model.zero_grad(set_to_none=True)
    total_loss.backward()

    print("\n========== Gradient Check ==========")

    modules = {
        "intent_encoder": (
            model.intent_encoder
        ),
        "depth_encoder": (
            model.depth_encoder
        ),
        "condition_encoder": (
            model.condition_encoder
        ),
        "denoise_unet": (
            model.denoise_unet
        ),
    }

    for name, module in modules.items():
        trainable, with_gradient = (
            count_gradients(module)
        )

        print(
            f"{name:24s}",
            f"trainable={trainable}",
            f"with_grad={with_gradient}",
        )

        if with_gradient == 0:
            raise RuntimeError(
                f"{name} 没有获得梯度"
            )

    model.eval()

    sampled_xyz = model.sample(
        batch=batch,
        num_inference_steps=4,
        guidance_scale=1.0,
    )

    print("\n========== Sampling ==========")
    print(
        "sampled_xyz:",
        tuple(sampled_xyz.shape),
    )
    print(
        "start point:",
        sampled_xyz[0, 0].tolist(),
    )

    assert sampled_xyz.shape == (
        batch_size,
        traj_len,
        3,
    )

    assert torch.allclose(
        sampled_xyz[:, 0],
        torch.zeros_like(
            sampled_xyz[:, 0]
        ),
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        "parameter count:",
        parameter_count,
    )

    print(
        "Latent Intent Diffusion Smoke Test通过。"
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    else:
        print(
            "运行方式：python "
            "models/latent_intent_diffusion_model.py "
            "--smoke"
        )


if __name__ == "__main__":
    main()
