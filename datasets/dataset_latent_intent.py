from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image


# ============================================================
# 路径
# ============================================================

MULTIMODAL_V2_ROOT = Path("/home/neu/SketchPlan/multimodal_v2")
EPISODES_ROOT = Path(
    "/home/neu/SketchPlan/"
    "airsim_dataset_project/airsim_dataset/episodes"
)

if str(MULTIMODAL_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(MULTIMODAL_V2_ROOT))

from dataset_v3 import AirSimTrajectoryDatasetV3  # noqa: E402


# ============================================================
# 固定图像与坐标设置
# ============================================================

ORIGINAL_WIDTH = 640
ORIGINAL_HEIGHT = 480

# 保持原图4:3比例，同时满足DINOv2 patch size=14
RGB_WIDTH = 448
RGB_HEIGHT = 336

DINO_MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32,
).view(3, 1, 1)

DINO_STD = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32,
).view(3, 1, 1)


def normalize_image_points(
    points: np.ndarray,
    width: int = ORIGINAL_WIDTH,
    height: int = ORIGINAL_HEIGHT,
    clip: bool = False,
) -> np.ndarray:
    """
    将原始图像像素坐标归一化到 [-1, 1]。

    输入:
        points: [N,2]，顺序为 [u,v]

    输出:
        normalized: [N,2]
    """
    points = np.asarray(points, dtype=np.float32).copy()

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"二维点格式应为 [N,2]，实际为 {points.shape}"
        )

    if not np.isfinite(points).all():
        raise ValueError("二维点中存在 NaN 或 Inf")

    if clip:
        points[:, 0] = np.clip(
            points[:, 0],
            0.0,
            float(width - 1),
        )
        points[:, 1] = np.clip(
            points[:, 1],
            0.0,
            float(height - 1),
        )

    normalized = np.empty_like(points, dtype=np.float32)

    normalized[:, 0] = (
        2.0 * points[:, 0] / float(width - 1) - 1.0
    )
    normalized[:, 1] = (
        2.0 * points[:, 1] / float(height - 1) - 1.0
    )

    return normalized


def load_dino_rgb(rgb_path: Path) -> torch.Tensor:
    """
    读取初始RGB图像，并转成DINOv2可用输入。

    输出:
        [3,336,448]
        已完成ImageNet mean/std标准化。
    """
    if not rgb_path.exists():
        raise FileNotFoundError(f"找不到RGB图像：{rgb_path}")

    image = Image.open(rgb_path).convert("RGB")

    if image.size != (ORIGINAL_WIDTH, ORIGINAL_HEIGHT):
        raise ValueError(
            f"RGB原始尺寸应为 "
            f"{ORIGINAL_WIDTH}×{ORIGINAL_HEIGHT}，"
            f"实际为 {image.size}"
        )

    if hasattr(Image, "Resampling"):
        interpolation = Image.Resampling.BICUBIC
    else:
        interpolation = Image.BICUBIC

    image = image.resize(
        (RGB_WIDTH, RGB_HEIGHT),
        interpolation,
    )

    image_np = np.asarray(
        image,
        dtype=np.float32,
    ) / 255.0

    image_tensor = torch.from_numpy(
        image_np
    ).permute(2, 0, 1).contiguous()

    image_tensor = (
        image_tensor - DINO_MEAN
    ) / DINO_STD

    return image_tensor


class AirSimLatentIntentDataset(
    AirSimTrajectoryDatasetV3
):
    """
    新实验数据集。

    继承原来的AirSimTrajectoryDatasetV3，保持：
        - 固定train=692
        - 固定test=78
        - 原深度输入
        - 原起始状态
        - 原三维轨迹标签
        - 原草图数据

    新增：
        rgb_image:
            [3,336,448]，DINO标准化RGB

        sketch_points_pixels:
            [100,2]，原图像像素坐标

        sketch_points_norm:
            [100,2]，归一化到[-1,1]

        projection_2d_pixels:
            [100,2]，真实三维轨迹的二维投影

        projection_2d_norm:
            [100,2]，归一化到[-1,1]

        projection_progress:
            [100,1]，从0到1的三维轨迹进度查询
    """

    def __init__(
        self,
        *args: Any,
        episodes_root: Path = EPISODES_ROOT,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.latent_intent_episodes_root = Path(
            episodes_root
        )

        if not self.latent_intent_episodes_root.exists():
            raise FileNotFoundError(
                "找不到episodes目录："
                f"{self.latent_intent_episodes_root}"
            )

    def _resolve_episode_name(
        self,
        index: int,
        sample: Dict[str, Any],
    ) -> str:
        """
        优先从原dataset返回结果读取episode名称。
        同时保留若干兼容方式。
        """
        for key in (
            "episode_name",
            "episode_id",
            "env_name",
        ):
            value = sample.get(key)

            if isinstance(value, str):
                return Path(value).name

            if isinstance(value, Path):
                return value.name

        candidate_attributes = (
            "episode_names",
            "episode_ids",
            "episode_dirs",
            "episodes",
            "samples",
        )

        for attr_name in candidate_attributes:
            if not hasattr(self, attr_name):
                continue

            collection = getattr(self, attr_name)

            try:
                item = collection[index]
            except (IndexError, TypeError, KeyError):
                continue

            if isinstance(item, Path):
                return item.name

            if isinstance(item, str):
                return Path(item).name

            if isinstance(item, dict):
                for key in (
                    "episode_name",
                    "episode_id",
                    "name",
                    "episode_dir",
                ):
                    value = item.get(key)

                    if isinstance(value, Path):
                        return value.name

                    if isinstance(value, str):
                        return Path(value).name

        raise RuntimeError(
            "无法确定当前样本的episode名称。"
            f" sample keys={list(sample.keys())}"
        )

    @staticmethod
    def _get_sketch_points(
        sample: Dict[str, Any],
    ) -> torch.Tensor:
        """
        从原V3数据结果中找到草图点。
        """
        sketch = None

        for key in (
            "sketch_points",
            "sketch",
            "human_sketch",
        ):
            if key in sample:
                sketch = sample[key]
                break

        if sketch is None:
            raise KeyError(
                "原V3 sample中找不到草图点。"
                f"现有keys={list(sample.keys())}"
            )

        if torch.is_tensor(sketch):
            sketch_tensor = (
                sketch.detach()
                .clone()
                .to(dtype=torch.float32)
            )
        else:
            sketch_tensor = torch.as_tensor(
                sketch,
                dtype=torch.float32,
            )

        if sketch_tensor.shape != (100, 2):
            raise ValueError(
                "草图shape应为[100,2]，"
                f"实际为{tuple(sketch_tensor.shape)}"
            )

        return sketch_tensor

    def __getitem__(
        self,
        index: int,
    ) -> Dict[str, Any]:
        sample = super().__getitem__(index)

        if not isinstance(sample, dict):
            raise TypeError(
                "原V3 dataset必须返回dict，"
                f"实际返回{type(sample)}"
            )

        episode_name = self._resolve_episode_name(
            index,
            sample,
        )

        episode_dir = (
            self.latent_intent_episodes_root
            / episode_name
        )

        rgb_path = (
            episode_dir
            / "rgb"
            / "start_rgb.png"
        )

        projection_path = (
            episode_dir
            / "executed_projection_2d.npy"
        )

        valid_mask_path = (
            episode_dir
            / "executed_projection_valid_mask.npy"
        )

        if not projection_path.exists():
            raise FileNotFoundError(
                f"缺少投影文件：{projection_path}"
            )

        if not valid_mask_path.exists():
            raise FileNotFoundError(
                f"缺少投影mask：{valid_mask_path}"
            )

        projection_pixels = np.load(
            projection_path
        ).astype(np.float32)

        projection_valid_mask = np.load(
            valid_mask_path
        ).astype(bool)

        if projection_pixels.shape != (100, 2):
            raise ValueError(
                f"{episode_name} 投影shape应为[100,2]，"
                f"实际为{projection_pixels.shape}"
            )

        if projection_valid_mask.shape != (100,):
            raise ValueError(
                f"{episode_name} mask shape应为[100]，"
                f"实际为{projection_valid_mask.shape}"
            )

        if not projection_valid_mask.all():
            invalid_count = int(
                (~projection_valid_mask).sum()
            )
            raise ValueError(
                f"{episode_name} 仍包含"
                f"{invalid_count}个无效投影点。"
                "固定692/78数据集不应出现此情况。"
            )

        if not np.isfinite(projection_pixels).all():
            raise ValueError(
                f"{episode_name} 投影包含NaN或Inf"
            )

        projection_norm = normalize_image_points(
            projection_pixels,
            clip=False,
        )

        sketch_pixels_tensor = self._get_sketch_points(
            sample
        )

        sketch_pixels_np = (
            sketch_pixels_tensor
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        # 草图已有一个越界样本，因此这里继续沿用裁剪策略。
        sketch_norm = normalize_image_points(
            sketch_pixels_np,
            clip=True,
        )

        projection_progress = torch.linspace(
            0.0,
            1.0,
            steps=100,
            dtype=torch.float32,
        ).unsqueeze(-1)

        rgb_image = load_dino_rgb(rgb_path)

        sample["episode_name"] = episode_name

        sample["rgb_image"] = rgb_image

        sample["sketch_points_pixels"] = (
            sketch_pixels_tensor
        )

        sample["sketch_points_norm"] = (
            torch.from_numpy(sketch_norm)
            .to(dtype=torch.float32)
        )

        sample["projection_2d_pixels"] = (
            torch.from_numpy(projection_pixels)
            .to(dtype=torch.float32)
        )

        sample["projection_2d_norm"] = (
            torch.from_numpy(projection_norm)
            .to(dtype=torch.float32)
        )

        sample["projection_valid_mask"] = (
            torch.from_numpy(
                projection_valid_mask
            ).to(dtype=torch.bool)
        )

        sample["projection_progress"] = (
            projection_progress
        )

        return sample


def print_tensor_info(
    name: str,
    value: Any,
) -> None:
    if torch.is_tensor(value):
        print(
            f"{name:28s}",
            f"shape={tuple(value.shape)}",
            f"dtype={value.dtype}",
            f"min={value.min().item():.6f}",
            f"max={value.max().item():.6f}",
        )
    else:
        print(
            f"{name:28s}",
            f"type={type(value).__name__}",
            f"value={value}",
        )


def main() -> None:
    print("========== Latent Intent Dataset Smoke Test ==========")

    train_dataset = AirSimLatentIntentDataset(
        split="train"
    )

    test_dataset = AirSimLatentIntentDataset(
        split="test"
    )

    print("train samples:", len(train_dataset))
    print("test samples :", len(test_dataset))

    if len(train_dataset) != 692:
        raise RuntimeError(
            f"训练集应为692，实际为{len(train_dataset)}"
        )

    if len(test_dataset) != 78:
        raise RuntimeError(
            f"测试集应为78，实际为{len(test_dataset)}"
        )

    sample = train_dataset[0]

    print("\n========== Sample Keys ==========")
    for key in sorted(sample.keys()):
        print(key)

    print("\n========== New Fields ==========")

    required_fields = (
        "episode_name",
        "rgb_image",
        "sketch_points_pixels",
        "sketch_points_norm",
        "projection_2d_pixels",
        "projection_2d_norm",
        "projection_valid_mask",
        "projection_progress",
    )

    for field in required_fields:
        if field not in sample:
            raise KeyError(f"缺少字段：{field}")

        print_tensor_info(
            field,
            sample[field],
        )

    assert sample["rgb_image"].shape == (
        3,
        RGB_HEIGHT,
        RGB_WIDTH,
    )

    assert sample[
        "sketch_points_norm"
    ].shape == (100, 2)

    assert sample[
        "projection_2d_norm"
    ].shape == (100, 2)

    assert sample[
        "projection_progress"
    ].shape == (100, 1)

    assert bool(
        sample[
            "projection_valid_mask"
        ].all()
    )

    print("\nSmoke Test通过。")


if __name__ == "__main__":
    main()
