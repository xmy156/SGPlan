from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 基础模块
# ============================================================

class ResidualConv1DBlock(nn.Module):
    """
    对有序草图点序列进行局部几何建模。
    输入输出：[B, N, C]
    """

    def __init__(
        self,
        channels: int = 128,
        kernel_size: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.norm1 = nn.GroupNorm(8, channels)

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.norm2 = nn.GroupNorm(8, channels)

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # [B,N,C] -> [B,C,N]
        residual = x
        x = x.transpose(1, 2)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.conv2(x)
        x = self.norm2(x)

        # [B,C,N] -> [B,N,C]
        x = x.transpose(1, 2)

        return self.activation(x + residual)


class SketchSequenceEncoder(nn.Module):
    """
    将100个二维草图点编码为100个有序草图点token。

    输入：
        sketch_points_norm [B,100,2]

    输出：
        sketch_tokens [B,100,128]
    """

    def __init__(
        self,
        point_dim: int = 128,
        num_heads: int = 4,
        num_transformer_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # 每点7维：
        # x, y, dx, dy, sin(theta), cos(theta), progress
        self.point_mlp = nn.Sequential(
            nn.Linear(7, 64),
            nn.GELU(),
            nn.Linear(64, point_dim),
            nn.LayerNorm(point_dim),
        )

        self.conv_blocks = nn.ModuleList([
            ResidualConv1DBlock(
                channels=point_dim,
                kernel_size=5,
                dropout=dropout,
            ),
            ResidualConv1DBlock(
                channels=point_dim,
                kernel_size=5,
                dropout=dropout,
            ),
        ])

        transformer_layer = nn.TransformerEncoderLayer(
            d_model=point_dim,
            nhead=num_heads,
            dim_feedforward=point_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            transformer_layer,
            num_layers=num_transformer_layers,
            norm=nn.LayerNorm(point_dim),
        )

    @staticmethod
    def build_point_features(
        sketch_points_norm: torch.Tensor,
    ) -> torch.Tensor:
        """
        构造每个草图点的几何特征。
        """

        if sketch_points_norm.ndim != 3:
            raise ValueError(
                "sketch_points_norm应为[B,N,2]，"
                f"实际为{tuple(sketch_points_norm.shape)}"
            )

        if sketch_points_norm.shape[-1] != 2:
            raise ValueError(
                "草图点最后一维应为2，"
                f"实际为{sketch_points_norm.shape[-1]}"
            )

        batch_size, num_points, _ = sketch_points_norm.shape

        # 中心差分；首尾使用单边差分。
        delta = torch.zeros_like(sketch_points_norm)

        delta[:, 0] = (
            sketch_points_norm[:, 1]
            - sketch_points_norm[:, 0]
        )

        delta[:, -1] = (
            sketch_points_norm[:, -1]
            - sketch_points_norm[:, -2]
        )

        if num_points > 2:
            delta[:, 1:-1] = 0.5 * (
                sketch_points_norm[:, 2:]
                - sketch_points_norm[:, :-2]
            )

        direction_norm = torch.linalg.vector_norm(
            delta,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)

        unit_direction = delta / direction_norm

        cos_theta = unit_direction[..., 0:1]
        sin_theta = unit_direction[..., 1:2]

        progress = torch.linspace(
            0.0,
            1.0,
            steps=num_points,
            device=sketch_points_norm.device,
            dtype=sketch_points_norm.dtype,
        ).view(1, num_points, 1)

        progress = progress.expand(
            batch_size,
            -1,
            -1,
        )

        point_features = torch.cat(
            [
                sketch_points_norm,
                delta,
                sin_theta,
                cos_theta,
                progress,
            ],
            dim=-1,
        )

        return point_features

    def forward(
        self,
        sketch_points_norm: torch.Tensor,
    ) -> torch.Tensor:
        point_features = self.build_point_features(
            sketch_points_norm
        )

        tokens = self.point_mlp(point_features)

        for block in self.conv_blocks:
            tokens = block(tokens)

        tokens = self.transformer(tokens)

        return tokens


# ============================================================
# 冻结DINOv2视觉骨干
# ============================================================

class FrozenDinoV2PatchEncoder(nn.Module):
    """
    从本地Hugging Face目录加载DINOv2-Small。

    输入：
        rgb_image [B,3,336,448]

    输出：
        patch_feature [B,384,24,32]
    """

    def __init__(
        self,
        load_model: bool = True,
        model_path: str = "/home/neu/models/dinov2-small",
    ) -> None:
        super().__init__()

        self.model_path = model_path
        self.patch_size = 14
        self.output_dim = 384
        self.dino = None

        if load_model:
            self.load_backbone()

    def load_backbone(self) -> None:
        if self.dino is not None:
            return

        from transformers import Dinov2Model

        model_dir = Path(self.model_path)

        if not model_dir.exists():
            raise FileNotFoundError(
                f"找不到本地DINOv2模型目录：{model_dir}"
            )

        required_file = model_dir / "config.json"

        if not required_file.exists():
            raise FileNotFoundError(
                f"本地模型缺少config.json：{required_file}"
            )

        print(
            "正在从本地加载DINOv2-Small：",
            model_dir,
        )

        self.dino = Dinov2Model.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )

        self.patch_size = int(
            self.dino.config.patch_size
        )

        self.output_dim = int(
            self.dino.config.hidden_size
        )

        if self.patch_size != 14:
            raise RuntimeError(
                "当前结构按照patch size=14设计，"
                f"但本地模型为{self.patch_size}"
            )

        if self.output_dim != 384:
            raise RuntimeError(
                "当前场景交互模块要求DINOv2-Small输出384维，"
                f"但本地模型输出{self.output_dim}维"
            )

        for parameter in self.dino.parameters():
            parameter.requires_grad = False

        self.dino.eval()

        print(
            "DINOv2-Small加载完成："
            f"patch_size={self.patch_size}, "
            f"hidden_size={self.output_dim}"
        )

    def train(
        self,
        mode: bool = True,
    ) -> "FrozenDinoV2PatchEncoder":
        super().train(mode)

        # 整体模型训练时，冻结的DINO仍保持eval模式。
        if self.dino is not None:
            self.dino.eval()

        return self

    def forward(
        self,
        rgb_image: torch.Tensor,
    ) -> torch.Tensor:
        if self.dino is None:
            self.load_backbone()

        if rgb_image.ndim != 4:
            raise ValueError(
                "rgb_image应为[B,3,H,W]，"
                f"实际为{tuple(rgb_image.shape)}"
            )

        if rgb_image.shape[1] != 3:
            raise ValueError(
                "RGB输入通道数应为3，"
                f"实际为{rgb_image.shape[1]}"
            )

        batch_size = rgb_image.shape[0]
        height = rgb_image.shape[-2]
        width = rgb_image.shape[-1]

        if height % self.patch_size != 0:
            raise ValueError(
                f"RGB高度{height}不能被"
                f"{self.patch_size}整除"
            )

        if width % self.patch_size != 0:
            raise ValueError(
                f"RGB宽度{width}不能被"
                f"{self.patch_size}整除"
            )

        feature_height = height // self.patch_size
        feature_width = width // self.patch_size
        expected_patch_count = (
            feature_height * feature_width
        )

        with torch.no_grad():
            outputs = self.dino(
                pixel_values=rgb_image,
                return_dict=True,
            )

        hidden_state = outputs.last_hidden_state

        if hidden_state.ndim != 3:
            raise RuntimeError(
                "DINO输出last_hidden_state应为[B,L,C]，"
                f"实际为{tuple(hidden_state.shape)}"
            )

        # 第0个token是CLS token，后面才是图像patch tokens。
        patch_tokens = hidden_state[:, 1:, :]

        if patch_tokens.shape[1] != expected_patch_count:
            raise RuntimeError(
                "DINO patch数量异常："
                f"实际{patch_tokens.shape[1]}，"
                f"期望{expected_patch_count}"
            )

        if patch_tokens.shape[2] != self.output_dim:
            raise RuntimeError(
                "DINO特征维度异常："
                f"实际{patch_tokens.shape[2]}，"
                f"期望{self.output_dim}"
            )

        patch_feature = (
            patch_tokens
            .reshape(
                batch_size,
                feature_height,
                feature_width,
                self.output_dim,
            )
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        return patch_feature


# ============================================================
# 草图与RGB局部交互
# ============================================================

class LocalSketchSceneInteraction(nn.Module):
    """
    每个草图点从RGB patch特征图中读取3×3局部区域，
    再进行局部交叉注意力。
    """

    def __init__(
        self,
        rgb_dim: int = 384,
        point_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.rgb_projection = nn.Sequential(
            nn.Conv2d(
                rgb_dim,
                point_dim,
                kernel_size=1,
            ),
            nn.GroupNorm(8, point_dim),
            nn.GELU(),
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=point_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(point_dim)
        self.norm2 = nn.LayerNorm(point_dim)

        self.ffn = nn.Sequential(
            nn.Linear(point_dim, point_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(point_dim * 4, point_dim),
            nn.Dropout(dropout),
        )

    @staticmethod
    def sample_local_features(
        feature_map: torch.Tensor,
        sketch_points_norm: torch.Tensor,
    ) -> torch.Tensor:
        """
        输入：
            feature_map [B,C,Hf,Wf]
            sketch_points_norm [B,N,2]

        输出：
            local_features [B,N,9,C]
        """

        batch_size, channels, height, width = (
            feature_map.shape
        )

        if sketch_points_norm.shape[0] != batch_size:
            raise ValueError(
                "RGB batch和草图batch不一致"
            )

        step_x = 2.0 / max(width - 1, 1)
        step_y = 2.0 / max(height - 1, 1)

        offsets = torch.tensor(
            [
                [-step_x, -step_y],
                [0.0, -step_y],
                [step_x, -step_y],
                [-step_x, 0.0],
                [0.0, 0.0],
                [step_x, 0.0],
                [-step_x, step_y],
                [0.0, step_y],
                [step_x, step_y],
            ],
            device=feature_map.device,
            dtype=feature_map.dtype,
        )

        sample_grid = (
            sketch_points_norm.unsqueeze(2)
            + offsets.view(1, 1, 9, 2)
        )

        sample_grid = sample_grid.clamp(
            min=-1.0,
            max=1.0,
        )

        num_points = sketch_points_norm.shape[1]

        # grid_sample要求[B,Hout,Wout,2]
        grid = sample_grid.reshape(
            batch_size,
            num_points * 9,
            1,
            2,
        )

        sampled = F.grid_sample(
            feature_map,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

        # [B,C,N*9,1] -> [B,N,9,C]
        sampled = (
            sampled
            .squeeze(-1)
            .transpose(1, 2)
            .reshape(
                batch_size,
                num_points,
                9,
                channels,
            )
        )

        return sampled

    def forward(
        self,
        sketch_tokens: torch.Tensor,
        sketch_points_norm: torch.Tensor,
        rgb_patch_map: torch.Tensor,
    ) -> torch.Tensor:
        rgb_patch_map = self.rgb_projection(
            rgb_patch_map
        )

        local_rgb = self.sample_local_features(
            rgb_patch_map,
            sketch_points_norm,
        )

        batch_size, num_points, _, channels = (
            local_rgb.shape
        )

        query = sketch_tokens.reshape(
            batch_size * num_points,
            1,
            channels,
        )

        key_value = local_rgb.reshape(
            batch_size * num_points,
            9,
            channels,
        )

        attended, _ = self.cross_attention(
            query=query,
            key=key_value,
            value=key_value,
            need_weights=False,
        )

        tokens = self.norm1(
            query + attended
        )

        tokens = self.norm2(
            tokens + self.ffn(tokens)
        )

        scene_tokens = tokens.reshape(
            batch_size,
            num_points,
            channels,
        )

        return scene_tokens


# ============================================================
# 100个点聚合为256维意图token
# ============================================================

class IntentPooling(nn.Module):
    def __init__(
        self,
        point_dim: int = 128,
        intent_dim: int = 256,
    ) -> None:
        super().__init__()

        self.attention_score = nn.Sequential(
            nn.Linear(point_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.intent_mlp = nn.Sequential(
            nn.Linear(point_dim * 3, intent_dim),
            nn.GELU(),
            nn.LayerNorm(intent_dim),
            nn.Linear(intent_dim, intent_dim),
            nn.LayerNorm(intent_dim),
        )

    def forward(
        self,
        scene_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention_logits = self.attention_score(
            scene_tokens
        )

        attention_weights = torch.softmax(
            attention_logits,
            dim=1,
        )

        attended_feature = torch.sum(
            attention_weights * scene_tokens,
            dim=1,
        )

        start_feature = scene_tokens[:, 0]
        end_feature = scene_tokens[:, -1]

        global_feature = torch.cat(
            [
                attended_feature,
                start_feature,
                end_feature,
            ],
            dim=-1,
        )

        intent_token = self.intent_mlp(
            global_feature
        )

        return (
            intent_token,
            attention_weights.squeeze(-1),
        )


# ============================================================
# 投影辅助解码器
# ============================================================

class ProjectionQueryDecoder(nn.Module):
    """
    从z_intent和100个轨迹进度查询预测P_pred。

    不直接输入原始草图坐标，
    不假设sketch[i]与projection[i]对应。
    """

    def __init__(
        self,
        intent_dim: int = 256,
        decoder_dim: int = 128,
        num_points: int = 100,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.num_points = num_points

        self.intent_to_memory = nn.Sequential(
            nn.Linear(intent_dim, decoder_dim),
            nn.GELU(),
            nn.LayerNorm(decoder_dim),
        )

        self.progress_encoder = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, decoder_dim),
        )

        self.learned_queries = nn.Parameter(
            torch.zeros(
                1,
                num_points,
                decoder_dim,
            )
        )

        nn.init.trunc_normal_(
            self.learned_queries,
            std=0.02,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=decoder_dim,
            nhead=num_heads,
            dim_feedforward=decoder_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(decoder_dim),
        )

        self.coordinate_head = nn.Sequential(
            nn.Linear(decoder_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(
        self,
        intent_token: torch.Tensor,
        projection_progress: Optional[
            torch.Tensor
        ] = None,
    ) -> torch.Tensor:
        batch_size = intent_token.shape[0]

        if projection_progress is None:
            projection_progress = torch.linspace(
                0.0,
                1.0,
                steps=self.num_points,
                device=intent_token.device,
                dtype=intent_token.dtype,
            ).view(1, self.num_points, 1)

            projection_progress = (
                projection_progress.expand(
                    batch_size,
                    -1,
                    -1,
                )
            )

        if projection_progress.shape != (
            batch_size,
            self.num_points,
            1,
        ):
            raise ValueError(
                "projection_progress应为"
                f"[B,{self.num_points},1]，"
                f"实际为{tuple(projection_progress.shape)}"
            )

        memory = self.intent_to_memory(
            intent_token
        ).unsqueeze(1)

        query = self.progress_encoder(
            projection_progress
        )

        query = (
            query
            + self.learned_queries.expand(
                batch_size,
                -1,
                -1,
            )
        )

        decoded = self.decoder(
            tgt=query,
            memory=memory,
        )

        # GT坐标已归一化到[-1,1]。
        pred_projection = torch.tanh(
            self.coordinate_head(decoded)
        )

        return pred_projection


# ============================================================
# 完整场景感知意图编码器
# ============================================================

class SceneGroundedIntentEncoder(nn.Module):
    """
    完整输出：

        intent_token:
            [B,256]

        scene_point_tokens:
            [B,100,128]

        pred_projection:
            [B,100,2]
    """

    def __init__(
        self,
        load_dino: bool = True,
        use_rgb_interaction: bool = True,
        point_dim: int = 128,
        intent_dim: int = 256,
        num_points: int = 100,
    ) -> None:
        super().__init__()

        self.use_rgb_interaction = (
            use_rgb_interaction
        )

        self.sketch_encoder = SketchSequenceEncoder(
            point_dim=point_dim,
        )

        self.rgb_encoder = FrozenDinoV2PatchEncoder(
            load_model=load_dino,
        )

        self.scene_interaction = (
            LocalSketchSceneInteraction(
                rgb_dim=384,
                point_dim=point_dim,
            )
        )

        self.no_scene_norm = nn.LayerNorm(
            point_dim
        )

        self.intent_pooling = IntentPooling(
            point_dim=point_dim,
            intent_dim=intent_dim,
        )

        self.projection_decoder = (
            ProjectionQueryDecoder(
                intent_dim=intent_dim,
                decoder_dim=point_dim,
                num_points=num_points,
            )
        )

    def forward(
        self,
        sketch_points_norm: torch.Tensor,
        projection_progress: Optional[
            torch.Tensor
        ] = None,
        rgb_image: Optional[
            torch.Tensor
        ] = None,
        rgb_patch_map: Optional[
            torch.Tensor
        ] = None,
        decode_projection: bool = True,
    ) -> Dict[str, torch.Tensor]:
        sketch_tokens = self.sketch_encoder(
            sketch_points_norm
        )

        if self.use_rgb_interaction:
            if rgb_patch_map is None:
                if rgb_image is None:
                    raise ValueError(
                        "开启RGB交互时，必须提供"
                        "rgb_image或rgb_patch_map"
                    )

                rgb_patch_map = self.rgb_encoder(
                    rgb_image
                )

            scene_tokens = self.scene_interaction(
                sketch_tokens=sketch_tokens,
                sketch_points_norm=(
                    sketch_points_norm
                ),
                rgb_patch_map=rgb_patch_map,
            )
        else:
            # No RGB Interaction消融模式。
            scene_tokens = self.no_scene_norm(
                sketch_tokens
            )

        intent_token, attention_weights = (
            self.intent_pooling(scene_tokens)
        )

        output = {
            "intent_token": intent_token,
            "scene_point_tokens": scene_tokens,
            "attention_weights": (
                attention_weights
            ),
        }

        if decode_projection:
            output["pred_projection"] = (
                self.projection_decoder(
                    intent_token=intent_token,
                    projection_progress=(
                        projection_progress
                    ),
                )
            )

        return output


# ============================================================
# Smoke Test
# ============================================================

def smoke_test() -> None:
    """
    默认不加载DINO，使用随机patch特征测试完整结构。
    这属于结构与反向传播测试。
    """

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("========== Scene Grounded Intent Encoder Smoke Test ==========")
    print("device:", device)

    batch_size = 2
    num_points = 100

    progress = torch.linspace(
        0.0,
        1.0,
        steps=num_points,
        dtype=torch.float32,
    )

    # 构造两条平滑草图。
    x1 = -0.6 + 1.2 * progress
    y1 = 0.25 * torch.sin(
        progress * torch.pi
    )

    x2 = 0.5 - 1.0 * progress
    y2 = -0.2 + 0.5 * progress

    sketch_points = torch.stack(
        [
            torch.stack([x1, y1], dim=-1),
            torch.stack([x2, y2], dim=-1),
        ],
        dim=0,
    ).to(device)

    projection_progress = (
        progress
        .view(1, num_points, 1)
        .expand(batch_size, -1, -1)
        .to(device)
    )

    # 336×448经过ViT-S/14后是24×32。
    fake_rgb_patch_map = torch.randn(
        batch_size,
        384,
        24,
        32,
        device=device,
    )

    model = SceneGroundedIntentEncoder(
        load_dino=False,
        use_rgb_interaction=True,
    ).to(device)

    output = model(
        sketch_points_norm=sketch_points,
        projection_progress=(
            projection_progress
        ),
        rgb_patch_map=fake_rgb_patch_map,
    )

    print(
        "intent_token:",
        tuple(output["intent_token"].shape),
    )

    print(
        "scene_point_tokens:",
        tuple(
            output[
                "scene_point_tokens"
            ].shape
        ),
    )

    print(
        "attention_weights:",
        tuple(
            output[
                "attention_weights"
            ].shape
        ),
    )

    print(
        "pred_projection:",
        tuple(
            output[
                "pred_projection"
            ].shape
        ),
    )

    assert output[
        "intent_token"
    ].shape == (batch_size, 256)

    assert output[
        "scene_point_tokens"
    ].shape == (
        batch_size,
        num_points,
        128,
    )

    assert output[
        "attention_weights"
    ].shape == (
        batch_size,
        num_points,
    )

    assert output[
        "pred_projection"
    ].shape == (
        batch_size,
        num_points,
        2,
    )

    if not torch.isfinite(
        output["intent_token"]
    ).all():
        raise RuntimeError(
            "intent_token存在NaN或Inf"
        )

    if not torch.isfinite(
        output["pred_projection"]
    ).all():
        raise RuntimeError(
            "pred_projection存在NaN或Inf"
        )

    fake_projection_gt = torch.zeros(
        batch_size,
        num_points,
        2,
        device=device,
    )

    projection_loss = F.smooth_l1_loss(
        output["pred_projection"],
        fake_projection_gt,
    )

    auxiliary_loss = (
        output["intent_token"].square().mean()
        * 1e-4
    )

    total_loss = (
        projection_loss
        + auxiliary_loss
    )

    total_loss.backward()

    trainable_grad_count = sum(
        1
        for parameter in model.parameters()
        if (
            parameter.requires_grad
            and parameter.grad is not None
        )
    )

    print(
        "projection_loss:",
        float(projection_loss.item()),
    )

    print(
        "trainable parameters with grad:",
        trainable_grad_count,
    )

    if trainable_grad_count == 0:
        raise RuntimeError(
            "没有任何可训练参数获得梯度"
        )

    print("Smoke Test通过。")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="运行不依赖DINO下载的结构测试",
    )

    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    else:
        print(
            "请使用：python "
            "models/scene_grounded_intent_encoder.py "
            "--smoke"
        )


if __name__ == "__main__":
    main()
