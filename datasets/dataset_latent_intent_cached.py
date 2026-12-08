from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import torch


PROJECT_ROOT = Path(
    "/home/neu/SketchPlan/multimodal_v2/"
    "latent_intent_experiment"
)

CACHE_ROOT = (
    PROJECT_ROOT
    / "cache"
    / "dinov2_small_448x336"
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datasets.dataset_latent_intent import (  # noqa: E402
    AirSimLatentIntentDataset,
)


class AirSimCachedLatentIntentDataset(
    AirSimLatentIntentDataset
):
    """
    在 AirSimLatentIntentDataset 基础上读取预计算的
    DINOv2 patch feature。

    新增：
        rgb_patch_map [384,24,32]

    默认删除：
        rgb_image [3,336,448]

    正式训练时不再运行冻结的 DINOv2。
    """

    def __init__(
        self,
        *args: Any,
        cache_root: Path = CACHE_ROOT,
        remove_rgb_image: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.cache_root = Path(cache_root)
        self.remove_rgb_image = bool(
            remove_rgb_image
        )

        if not self.cache_root.exists():
            raise FileNotFoundError(
                f"找不到DINO缓存目录：{self.cache_root}"
            )

    @staticmethod
    def load_cache_file(
        cache_path: Path,
    ) -> Dict[str, Any]:
        try:
            payload = torch.load(
                cache_path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            payload = torch.load(
                cache_path,
                map_location="cpu",
            )

        if not isinstance(payload, dict):
            raise TypeError(
                f"缓存文件应保存dict：{cache_path}"
            )

        return payload

    def __getitem__(
        self,
        index: int,
    ) -> Dict[str, Any]:
        sample = super().__getitem__(index)

        episode_name = sample[
            "episode_name"
        ]

        cache_path = (
            self.cache_root
            / f"{episode_name}.pt"
        )

        if not cache_path.exists():
            raise FileNotFoundError(
                f"缺少DINO缓存：{cache_path}"
            )

        payload = self.load_cache_file(
            cache_path
        )

        if "patch_map" not in payload:
            raise KeyError(
                f"缓存中缺少patch_map：{cache_path}"
            )

        patch_map = payload["patch_map"]

        if not torch.is_tensor(patch_map):
            raise TypeError(
                f"patch_map必须是Tensor：{cache_path}"
            )

        if patch_map.shape != (
            384,
            24,
            32,
        ):
            raise ValueError(
                f"{episode_name} patch_map尺寸错误："
                f"{tuple(patch_map.shape)}"
            )

        if not torch.isfinite(
            patch_map
        ).all():
            raise ValueError(
                f"{episode_name} patch_map存在NaN或Inf"
            )

        # 磁盘中以float16保存，训练输入恢复为float32。
        sample["rgb_patch_map"] = (
            patch_map
            .to(dtype=torch.float32)
            .contiguous()
        )

        if self.remove_rgb_image:
            sample.pop(
                "rgb_image",
                None,
            )

        return sample


def print_tensor(
    name: str,
    value: torch.Tensor,
) -> None:
    print(
        f"{name:26s}",
        f"shape={tuple(value.shape)}",
        f"dtype={value.dtype}",
        f"min={float(value.min()):.6f}",
        f"max={float(value.max()):.6f}",
    )


def main() -> None:
    print(
        "========== Cached Dataset Smoke Test =========="
    )

    train_dataset = (
        AirSimCachedLatentIntentDataset(
            split="train"
        )
    )

    test_dataset = (
        AirSimCachedLatentIntentDataset(
            split="test"
        )
    )

    print(
        "train samples:",
        len(train_dataset),
    )
    print(
        "test samples :",
        len(test_dataset),
    )

    if len(train_dataset) != 692:
        raise RuntimeError(
            f"训练集应为692，实际为{len(train_dataset)}"
        )

    if len(test_dataset) != 78:
        raise RuntimeError(
            f"测试集应为78，实际为{len(test_dataset)}"
        )

    train_sample = train_dataset[0]
    test_sample = test_dataset[0]

    print(
        "\n========== Train Sample =========="
    )
    print(
        "episode:",
        train_sample["episode_name"],
    )

    print_tensor(
        "rgb_patch_map",
        train_sample["rgb_patch_map"],
    )

    print_tensor(
        "depth_map",
        train_sample["depth_map"],
    )

    print_tensor(
        "sketch_points_norm",
        train_sample["sketch_points_norm"],
    )

    print_tensor(
        "relative_trajectory",
        train_sample["relative_trajectory"],
    )

    if "rgb_image" in train_sample:
        raise RuntimeError(
            "缓存版数据集不应继续返回rgb_image"
        )

    print(
        "\n========== Test Sample =========="
    )
    print(
        "episode:",
        test_sample["episode_name"],
    )

    print_tensor(
        "rgb_patch_map",
        test_sample["rgb_patch_map"],
    )

    required_keys = (
        "rgb_patch_map",
        "sketch_points_norm",
        "projection_2d_norm",
        "projection_valid_mask",
        "projection_progress",
        "depth_map",
        "start_pos",
        "relative_trajectory",
    )

    for key in required_keys:
        if key not in train_sample:
            raise KeyError(
                f"训练样本缺少字段：{key}"
            )

        if key not in test_sample:
            raise KeyError(
                f"测试样本缺少字段：{key}"
            )

    print(
        "\n缓存版数据集测试通过。"
    )


if __name__ == "__main__":
    main()
