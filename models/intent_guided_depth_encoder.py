from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 深度输入预处理
# ============================================================

class DepthInputPreprocessor(nn.Module):
    """
    将原始深度图转成三个输入通道：

        1. log_depth
        2. proximity
        3. no_hit_mask

    输入：
        raw_depth [B,H,W] 或 [B,1,H,W]

    输出：
        depth_input [B,3,240,320]
    """

    def __init__(
        self,
        output_size: Tuple[int, int] = (240, 320),
        far_clip: float = 200.0,
        no_hit_threshold: float = 16000.0,
        minimum_valid_depth: float = 1e-3,
    ) -> None:
        super().__init__()

        self.output_size = output_size
        self.far_clip = float(far_clip)
        self.no_hit_threshold = float(
            no_hit_threshold
        )
        self.minimum_valid_depth = float(
            minimum_valid_depth
        )

        self.log_denominator = math.log1p(
            self.far_clip
        )

    def forward(
        self,
        raw_depth: torch.Tensor,
    ) -> torch.Tensor:
        if raw_depth.ndim == 3:
            raw_depth = raw_depth.unsqueeze(1)

        if raw_depth.ndim != 4:
            raise ValueError(
                "raw_depth 应为 [B,H,W] 或 [B,1,H,W]，"
                f"实际为 {tuple(raw_depth.shape)}"
            )

        if raw_depth.shape[1] != 1:
            raise ValueError(
                "raw_depth 通道数应为1，"
                f"实际为 {raw_depth.shape[1]}"
            )

        raw_depth = raw_depth.to(
            dtype=torch.float32
        )

        finite_mask = torch.isfinite(raw_depth)

        valid_mask = (
            finite_mask
            & (raw_depth > self.minimum_valid_depth)
            & (raw_depth < self.no_hit_threshold)
        )

        safe_depth = torch.nan_to_num(
            raw_depth,
            nan=self.far_clip,
            posinf=self.far_clip,
            neginf=self.far_clip,
        )

        safe_depth = safe_depth.clamp(
            min=0.0,
            max=self.far_clip,
        )

        valid_float = valid_mask.to(
            dtype=safe_depth.dtype
        )

        # 使用有效像素加权下采样，避免 no-hit 的极大值
        # 污染相邻的有效深度。
        depth_sum = F.interpolate(
            safe_depth * valid_float,
            size=self.output_size,
            mode="area",
        )

        valid_ratio = F.interpolate(
            valid_float,
            size=self.output_size,
            mode="area",
        )

        resized_depth = (
            depth_sum
            / valid_ratio.clamp_min(1e-6)
        )

        # 一个下采样区域中，有效像素不足一半时，
        # 认为该位置属于 no-hit。
        no_hit_mask = (
            valid_ratio < 0.5
        ).to(dtype=resized_depth.dtype)

        resized_depth = torch.where(
            no_hit_mask > 0.5,
            torch.full_like(
                resized_depth,
                self.far_clip,
            ),
            resized_depth,
        )

        resized_depth = resized_depth.clamp(
            min=0.0,
            max=self.far_clip,
        )

        log_depth = (
            torch.log1p(resized_depth)
            / self.log_denominator
        ).clamp(0.0, 1.0)

        log_depth = torch.where(
            no_hit_mask > 0.5,
            torch.ones_like(log_depth),
            log_depth,
        )

        proximity = (
            1.0 - log_depth
        ) * (
            1.0 - no_hit_mask
        )

        depth_input = torch.cat(
            [
                log_depth,
                proximity,
                no_hit_mask,
            ],
            dim=1,
        )

        if not torch.isfinite(depth_input).all():
            raise RuntimeError(
                "深度预处理结果中存在 NaN 或 Inf"
            )

        return depth_input


# ============================================================
# 残差深度块
# ============================================================

class ResidualDepthBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        self.norm1 = nn.GroupNorm(
            8,
            out_channels,
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.norm2 = nn.GroupNorm(
            8,
            out_channels,
        )

        self.activation = nn.GELU()

        if (
            stride != 1
            or in_channels != out_channels
        ):
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.GroupNorm(
                    8,
                    out_channels,
                ),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.shortcut(x)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)

        x = self.conv2(x)
        x = self.norm2(x)

        x = x + residual
        x = self.activation(x)

        return x


# ============================================================
# 多尺度深度骨干与FPN
# ============================================================

class MultiScaleDepthBackbone(nn.Module):
    """
    输入：
        [B,3,240,320]

    输出：
        P2 [B,128,60,80]
        P3 [B,128,30,40]
        P4 [B,128,15,20]
    """

    def __init__(
        self,
        fpn_dim: int = 128,
    ) -> None:
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                32,
                kernel_size=5,
                stride=2,
                padding=2,
                bias=False,
            ),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )

        self.stage1 = nn.Sequential(
            ResidualDepthBlock(
                32,
                64,
                stride=2,
            ),
            ResidualDepthBlock(
                64,
                64,
                stride=1,
            ),
        )

        self.stage2 = nn.Sequential(
            ResidualDepthBlock(
                64,
                96,
                stride=2,
            ),
            ResidualDepthBlock(
                96,
                96,
                stride=1,
            ),
        )

        self.stage3 = nn.Sequential(
            ResidualDepthBlock(
                96,
                128,
                stride=2,
            ),
            ResidualDepthBlock(
                128,
                128,
                stride=1,
            ),
        )

        self.lateral2 = nn.Conv2d(
            64,
            fpn_dim,
            kernel_size=1,
        )

        self.lateral3 = nn.Conv2d(
            96,
            fpn_dim,
            kernel_size=1,
        )

        self.lateral4 = nn.Conv2d(
            128,
            fpn_dim,
            kernel_size=1,
        )

        self.smooth2 = nn.Sequential(
            nn.Conv2d(
                fpn_dim,
                fpn_dim,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, fpn_dim),
            nn.GELU(),
        )

        self.smooth3 = nn.Sequential(
            nn.Conv2d(
                fpn_dim,
                fpn_dim,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, fpn_dim),
            nn.GELU(),
        )

        self.smooth4 = nn.Sequential(
            nn.Conv2d(
                fpn_dim,
                fpn_dim,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, fpn_dim),
            nn.GELU(),
        )

    def forward(
        self,
        depth_input: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        x = self.stem(depth_input)

        c2 = self.stage1(x)
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)

        p4 = self.smooth4(
            self.lateral4(c4)
        )

        p3 = self.lateral3(c3) + F.interpolate(
            p4,
            size=c3.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        p3 = self.smooth3(p3)

        p2 = self.lateral2(c2) + F.interpolate(
            p3,
            size=c2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        p2 = self.smooth2(p2)

        return p2, p3, p4


# ============================================================
# 多尺度全局深度分支
# ============================================================

class GlobalDepthBranch(nn.Module):
    def __init__(
        self,
        feature_dim: int = 128,
        output_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        input_dim = (
            3
            * 2
            * feature_dim
        )

        self.projection = nn.Sequential(
            nn.Linear(
                input_dim,
                512,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                512,
                output_dim,
            ),
            nn.LayerNorm(output_dim),
        )

    def forward(
        self,
        feature_maps: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        pooled_features: List[
            torch.Tensor
        ] = []

        for feature_map in feature_maps:
            average_feature = feature_map.mean(
                dim=(-2, -1)
            )

            maximum_feature = feature_map.amax(
                dim=(-2, -1)
            )

            pooled_features.extend(
                [
                    average_feature,
                    maximum_feature,
                ]
            )

        global_feature = torch.cat(
            pooled_features,
            dim=-1,
        )

        return self.projection(
            global_feature
        )


# ============================================================
# 意图引导多尺度深度采样
# ============================================================

class IntentGuidedMultiScaleQuery(nn.Module):
    """
    每个场景感知草图点在三个尺度各采样4个位置。

    输入：
        scene_point_tokens [B,N,128]
        sketch_points_norm [B,N,2]
        P2/P3/P4

    输出：
        route_depth_tokens [B,N,128]
    """

    def __init__(
        self,
        point_dim: int = 128,
        depth_dim: int = 128,
        num_heads: int = 4,
        samples_per_scale: int = 4,
        offset_radii: Tuple[
            float,
            float,
            float,
        ] = (
            0.05,
            0.10,
            0.20,
        ),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if samples_per_scale != 4:
            raise ValueError(
                "当前固定每个尺度采样4个位置"
            )

        self.samples_per_scale = (
            samples_per_scale
        )

        self.offset_radii = (
            offset_radii
        )

        # 左、右、上、下四个基础位置。
        base_offsets = torch.tensor(
            [
                [-1.0, 0.0],
                [1.0, 0.0],
                [0.0, -1.0],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        self.register_buffer(
            "base_offsets",
            base_offsets,
            persistent=False,
        )

        self.offset_predictors = nn.ModuleList()

        for _ in range(3):
            predictor = nn.Sequential(
                nn.Linear(
                    point_dim,
                    64,
                ),
                nn.GELU(),
                nn.Linear(
                    64,
                    samples_per_scale * 2,
                ),
            )

            # 初始时只使用稳定的基础邻域采样，
            # 训练后再逐渐学习偏移。
            final_layer = predictor[-1]

            nn.init.zeros_(
                final_layer.weight
            )
            nn.init.zeros_(
                final_layer.bias
            )

            self.offset_predictors.append(
                predictor
            )

        self.scale_embeddings = nn.Parameter(
            torch.zeros(
                3,
                depth_dim,
            )
        )

        nn.init.trunc_normal_(
            self.scale_embeddings,
            std=0.02,
        )

        self.query_projection = nn.Sequential(
            nn.Linear(
                point_dim,
                depth_dim,
            ),
            nn.LayerNorm(depth_dim),
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=depth_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(
            depth_dim
        )

        self.norm2 = nn.LayerNorm(
            depth_dim
        )

        self.ffn = nn.Sequential(
            nn.Linear(
                depth_dim,
                depth_dim * 4,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                depth_dim * 4,
                depth_dim,
            ),
            nn.Dropout(dropout),
        )

    @staticmethod
    def sample_feature_map(
        feature_map: torch.Tensor,
        sample_coordinates: torch.Tensor,
    ) -> torch.Tensor:
        """
        feature_map:
            [B,C,H,W]

        sample_coordinates:
            [B,N,K,2]，范围[-1,1]

        返回：
            [B,N,K,C]
        """

        batch_size = feature_map.shape[0]
        channels = feature_map.shape[1]

        _, num_points, num_samples, _ = (
            sample_coordinates.shape
        )

        grid = sample_coordinates.reshape(
            batch_size,
            num_points * num_samples,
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

        sampled = (
            sampled
            .squeeze(-1)
            .transpose(1, 2)
            .reshape(
                batch_size,
                num_points,
                num_samples,
                channels,
            )
        )

        return sampled

    def forward(
        self,
        scene_point_tokens: torch.Tensor,
        sketch_points_norm: torch.Tensor,
        feature_maps: Sequence[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        if len(feature_maps) != 3:
            raise ValueError(
                "feature_maps 必须包含 P2、P3、P4"
            )

        if scene_point_tokens.ndim != 3:
            raise ValueError(
                "scene_point_tokens 应为 [B,N,C]"
            )

        if sketch_points_norm.shape[:2] != (
            scene_point_tokens.shape[:2]
        ):
            raise ValueError(
                "草图坐标与场景点 token 数量不一致"
            )

        batch_size, num_points, _ = (
            scene_point_tokens.shape
        )

        sampled_scales: List[
            torch.Tensor
        ] = []

        coordinate_scales: List[
            torch.Tensor
        ] = []

        base_offsets = self.base_offsets.view(
            1,
            1,
            self.samples_per_scale,
            2,
        )

        for scale_index, (
            feature_map,
            predictor,
            radius,
        ) in enumerate(
            zip(
                feature_maps,
                self.offset_predictors,
                self.offset_radii,
            )
        ):
            learned_offset = predictor(
                scene_point_tokens
            )

            learned_offset = learned_offset.reshape(
                batch_size,
                num_points,
                self.samples_per_scale,
                2,
            )

            # 学习偏移最大为基础半径的50%，
            # 防止初始阶段采样位置漂移过远。
            learned_offset = (
                torch.tanh(learned_offset)
                * radius
                * 0.5
            )

            sample_coordinates = (
                sketch_points_norm.unsqueeze(2)
                + base_offsets * radius
                + learned_offset
            )

            sample_coordinates = (
                sample_coordinates.clamp(
                    min=-1.0,
                    max=1.0,
                )
            )

            sampled_feature = (
                self.sample_feature_map(
                    feature_map,
                    sample_coordinates,
                )
            )

            sampled_feature = (
                sampled_feature
                + self.scale_embeddings[
                    scale_index
                ].view(1, 1, 1, -1)
            )

            sampled_scales.append(
                sampled_feature
            )

            coordinate_scales.append(
                sample_coordinates
            )

        # [B,N,12,128]
        multi_scale_samples = torch.cat(
            sampled_scales,
            dim=2,
        )

        # [B,N,12,2]
        all_sample_coordinates = torch.cat(
            coordinate_scales,
            dim=2,
        )

        query = self.query_projection(
            scene_point_tokens
        )

        depth_dim = query.shape[-1]

        query_flat = query.reshape(
            batch_size * num_points,
            1,
            depth_dim,
        )

        sample_flat = multi_scale_samples.reshape(
            batch_size * num_points,
            -1,
            depth_dim,
        )

        attended, _ = self.cross_attention(
            query=query_flat,
            key=sample_flat,
            value=sample_flat,
            need_weights=False,
        )

        route_tokens = self.norm1(
            query_flat + attended
        )

        route_tokens = self.norm2(
            route_tokens
            + self.ffn(route_tokens)
        )

        route_tokens = route_tokens.reshape(
            batch_size,
            num_points,
            depth_dim,
        )

        return (
            route_tokens,
            all_sample_coordinates,
        )


# ============================================================
# 路线深度序列建模与池化
# ============================================================

class RouteDepthSequenceBranch(nn.Module):
    def __init__(
        self,
        feature_dim: int = 128,
        output_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.progress_encoder = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(
                64,
                feature_dim,
            ),
        )

        transformer_layer = (
            nn.TransformerEncoderLayer(
                d_model=feature_dim,
                nhead=num_heads,
                dim_feedforward=(
                    feature_dim * 4
                ),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
        )

        self.sequence_encoder = (
            nn.TransformerEncoder(
                transformer_layer,
                num_layers=1,
                norm=nn.LayerNorm(
                    feature_dim
                ),
                enable_nested_tensor=False,
            )
        )

        self.attention_score = nn.Sequential(
            nn.Linear(
                feature_dim,
                64,
            ),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.output_projection = nn.Sequential(
            nn.Linear(
                feature_dim * 3,
                output_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                output_dim,
                output_dim,
            ),
            nn.LayerNorm(output_dim),
        )

    def forward(
        self,
        route_depth_tokens: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        batch_size, num_points, _ = (
            route_depth_tokens.shape
        )

        progress = torch.linspace(
            0.0,
            1.0,
            steps=num_points,
            device=route_depth_tokens.device,
            dtype=route_depth_tokens.dtype,
        ).view(1, num_points, 1)

        progress = progress.expand(
            batch_size,
            -1,
            -1,
        )

        tokens = (
            route_depth_tokens
            + self.progress_encoder(progress)
        )

        tokens = self.sequence_encoder(
            tokens
        )

        attention_logits = self.attention_score(
            tokens
        )

        attention_weights = torch.softmax(
            attention_logits,
            dim=1,
        )

        pooled_feature = torch.sum(
            attention_weights * tokens,
            dim=1,
        )

        start_feature = tokens[:, 0]
        end_feature = tokens[:, -1]

        combined_feature = torch.cat(
            [
                pooled_feature,
                start_feature,
                end_feature,
            ],
            dim=-1,
        )

        route_depth_token = (
            self.output_projection(
                combined_feature
            )
        )

        return (
            route_depth_token,
            tokens,
            attention_weights.squeeze(-1),
        )


# ============================================================
# 完整IGMDE编码器
# ============================================================

class IntentGuidedMultiScaleDepthEncoder(
    nn.Module
):
    """
    完整输入：

        raw_depth:
            [B,480,640] 或 [B,1,480,640]

        scene_point_tokens:
            [B,100,128]

        sketch_points_norm:
            [B,100,2]

        intent_token:
            [B,256]

    完整输出：

        depth_token:
            [B,256]
    """

    def __init__(
        self,
        point_dim: int = 128,
        depth_feature_dim: int = 128,
        token_dim: int = 256,
        use_route_branch: bool = True,
    ) -> None:
        super().__init__()

        self.use_route_branch = (
            use_route_branch
        )

        self.preprocessor = (
            DepthInputPreprocessor()
        )

        self.backbone = (
            MultiScaleDepthBackbone(
                fpn_dim=depth_feature_dim
            )
        )

        self.global_branch = GlobalDepthBranch(
            feature_dim=depth_feature_dim,
            output_dim=token_dim,
        )

        self.intent_query = (
            IntentGuidedMultiScaleQuery(
                point_dim=point_dim,
                depth_dim=depth_feature_dim,
            )
        )

        self.route_branch = (
            RouteDepthSequenceBranch(
                feature_dim=depth_feature_dim,
                output_dim=token_dim,
            )
        )

        # 逐通道门控，而不是只预测一个标量。
        self.gate_mlp = nn.Sequential(
            nn.Linear(
                token_dim * 3,
                token_dim,
            ),
            nn.GELU(),
            nn.Linear(
                token_dim,
                token_dim,
            ),
            nn.Sigmoid(),
        )

        self.output_norm = nn.LayerNorm(
            token_dim
        )

    def forward(
        self,
        raw_depth: torch.Tensor,
        scene_point_tokens: torch.Tensor,
        sketch_points_norm: torch.Tensor,
        intent_token: torch.Tensor,
        return_debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        depth_input = self.preprocessor(
            raw_depth
        )

        p2, p3, p4 = self.backbone(
            depth_input
        )

        feature_maps = (
            p2,
            p3,
            p4,
        )

        depth_global = self.global_branch(
            feature_maps
        )

        if self.use_route_branch:
            (
                route_point_tokens,
                sample_coordinates,
            ) = self.intent_query(
                scene_point_tokens=(
                    scene_point_tokens
                ),
                sketch_points_norm=(
                    sketch_points_norm
                ),
                feature_maps=feature_maps,
            )

            (
                depth_route,
                route_sequence_tokens,
                route_attention_weights,
            ) = self.route_branch(
                route_point_tokens
            )

            gate_input = torch.cat(
                [
                    depth_global,
                    depth_route,
                    intent_token,
                ],
                dim=-1,
            )

            fusion_gate = self.gate_mlp(
                gate_input
            )

            depth_token = self.output_norm(
                fusion_gate * depth_route
                + (
                    1.0 - fusion_gate
                ) * depth_global
            )
        else:
            # Global-only消融模式。
            depth_route = torch.zeros_like(
                depth_global
            )

            fusion_gate = torch.zeros_like(
                depth_global
            )

            depth_token = self.output_norm(
                depth_global
            )

            route_point_tokens = (
                torch.empty(
                    0,
                    device=depth_global.device,
                )
            )

            route_sequence_tokens = (
                torch.empty(
                    0,
                    device=depth_global.device,
                )
            )

            route_attention_weights = (
                torch.empty(
                    0,
                    device=depth_global.device,
                )
            )

            sample_coordinates = torch.empty(
                0,
                device=depth_global.device,
            )

        output = {
            "depth_token": depth_token,
            "depth_global": depth_global,
            "depth_route": depth_route,
            "fusion_gate": fusion_gate,
        }

        if return_debug:
            output.update(
                {
                    "depth_input": depth_input,
                    "p2": p2,
                    "p3": p3,
                    "p4": p4,
                    "route_point_tokens": (
                        route_point_tokens
                    ),
                    "route_sequence_tokens": (
                        route_sequence_tokens
                    ),
                    "route_attention_weights": (
                        route_attention_weights
                    ),
                    "sample_coordinates": (
                        sample_coordinates
                    ),
                }
            )

        return output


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


def check_finite(
    name: str,
    value: torch.Tensor,
) -> None:
    if not torch.isfinite(value).all():
        raise RuntimeError(
            f"{name} 存在 NaN 或 Inf"
        )


def smoke_test() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "========== IGMDE Smoke Test =========="
    )
    print("device:", device)

    batch_size = 2
    num_points = 100

    raw_depth = (
        torch.rand(
            batch_size,
            480,
            640,
            device=device,
        )
        * 180.0
        + 5.0
    )

    # 模拟天空/no-hit区域。
    raw_depth[:, :100, :] = 16384.0

    # 模拟局部无返回区域。
    raw_depth[
        :,
        180:240,
        250:390,
    ] = 16384.0

    progress = torch.linspace(
        0.0,
        1.0,
        steps=num_points,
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
            0.6 - 1.2 * progress,
            -0.3 + 0.6 * progress,
        ],
        dim=-1,
    )

    sketch_points_norm = torch.stack(
        [
            sketch_1,
            sketch_2,
        ],
        dim=0,
    )

    sketch_points_norm.requires_grad_()

    scene_point_tokens = torch.randn(
        batch_size,
        num_points,
        128,
        device=device,
        requires_grad=True,
    )

    intent_token = torch.randn(
        batch_size,
        256,
        device=device,
        requires_grad=True,
    )

    model = (
        IntentGuidedMultiScaleDepthEncoder()
        .to(device)
    )

    output = model(
        raw_depth=raw_depth,
        scene_point_tokens=(
            scene_point_tokens
        ),
        sketch_points_norm=(
            sketch_points_norm
        ),
        intent_token=intent_token,
        return_debug=True,
    )

    fields_to_print = (
        "depth_input",
        "p2",
        "p3",
        "p4",
        "route_point_tokens",
        "route_sequence_tokens",
        "sample_coordinates",
        "depth_global",
        "depth_route",
        "fusion_gate",
        "depth_token",
    )

    print("\n========== Output Shapes ==========")

    for field in fields_to_print:
        value = output[field]

        print(
            f"{field:28s}",
            tuple(value.shape),
        )

        check_finite(
            field,
            value,
        )

    assert output[
        "depth_input"
    ].shape == (
        batch_size,
        3,
        240,
        320,
    )

    assert output["p2"].shape == (
        batch_size,
        128,
        60,
        80,
    )

    assert output["p3"].shape == (
        batch_size,
        128,
        30,
        40,
    )

    assert output["p4"].shape == (
        batch_size,
        128,
        15,
        20,
    )

    assert output[
        "route_point_tokens"
    ].shape == (
        batch_size,
        num_points,
        128,
    )

    assert output[
        "sample_coordinates"
    ].shape == (
        batch_size,
        num_points,
        12,
        2,
    )

    assert output[
        "depth_global"
    ].shape == (
        batch_size,
        256,
    )

    assert output[
        "depth_route"
    ].shape == (
        batch_size,
        256,
    )

    assert output[
        "depth_token"
    ].shape == (
        batch_size,
        256,
    )

    gate = output["fusion_gate"]

    print("\n========== Numerical Check ==========")
    print(
        "depth_input min/max:",
        float(
            output["depth_input"].min()
        ),
        float(
            output["depth_input"].max()
        ),
    )

    print(
        "no-hit ratio:",
        float(
            output[
                "depth_input"
            ][:, 2].mean()
        ),
    )

    print(
        "fusion gate min/max/mean:",
        float(gate.min()),
        float(gate.max()),
        float(gate.mean()),
    )

    loss = (
        output["depth_token"]
        .square()
        .mean()
        + 0.1
        * output["depth_global"]
        .abs()
        .mean()
        + 0.1
        * output["depth_route"]
        .abs()
        .mean()
    )

    model.zero_grad(set_to_none=True)
    loss.backward()

    print("\n========== Gradient Check ==========")

    modules = {
        "backbone": model.backbone,
        "global_branch": (
            model.global_branch
        ),
        "intent_query": (
            model.intent_query
        ),
        "route_branch": (
            model.route_branch
        ),
        "gate_mlp": model.gate_mlp,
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

        if trainable == 0:
            raise RuntimeError(
                f"{name} 没有可训练参数"
            )

        if with_gradient == 0:
            raise RuntimeError(
                f"{name} 没有获得梯度"
            )

    if scene_point_tokens.grad is None:
        raise RuntimeError(
            "梯度没有传回 scene_point_tokens"
        )

    if intent_token.grad is None:
        raise RuntimeError(
            "梯度没有传回 intent_token"
        )

    if sketch_points_norm.grad is None:
        raise RuntimeError(
            "梯度没有传回 sketch_points_norm"
        )

    print(
        "scene_point_tokens grad mean:",
        float(
            scene_point_tokens.grad
            .abs()
            .mean()
        ),
    )

    print(
        "intent_token grad mean:",
        float(
            intent_token.grad
            .abs()
            .mean()
        ),
    )

    print(
        "sketch_points_norm grad mean:",
        float(
            sketch_points_norm.grad
            .abs()
            .mean()
        ),
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        "\nparameter count:",
        parameter_count,
    )

    print("IGMDE Smoke Test通过。")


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
            "models/intent_guided_depth_encoder.py "
            "--smoke"
        )


if __name__ == "__main__":
    main()
