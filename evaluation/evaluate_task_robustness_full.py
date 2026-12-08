from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path(
    "/home/neu/SketchPlan/multimodal_v2/"
    "latent_intent_experiment"
)

TASK_ROOT = Path(
    "/home/neu/SketchPlan/airsim_dataset_project/"
    "task_robustness/airsim_dataset/episodes"
)

CACHE_ROOT = (
    PROJECT_ROOT
    / "cache"
    / "dinov2_small_448x336_task"
)

STATS_PATH = Path(
    "/home/neu/SketchPlan/"
    "multimodal_v2/relative_traj_stats_v2.npz"
)

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "latent_intent_full_xyz_v1"
    / "best_model.pt"
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datasets.dataset_latent_intent import (
    normalize_image_points,
)

from models.latent_intent_diffusion_model import (
    LatentIntentDiffusionModel,
)

from evaluation.evaluate_latent_intent import (
    load_checkpoint,
    move_batch_to_device,
    evaluate,
    compute_overall_metrics,
    compute_per_episode_metrics,
    write_per_episode_csv,
)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class TaskRobustnessDataset(Dataset):
    """
    Path-length robustness test set.

    只读取 Full Model 当前真正需要的字段：
      - DINO patch map
      - sketch
      - raw depth map
      - start position
      - GT relative xyz trajectory

    不读取旧：
      - clip_image_feature.npy
      - clip_text_feature_v2a.npy
      - depth_feature_v2.npy

    使用原训练集统计量进行归一化。
    """

    def __init__(self) -> None:
        super().__init__()

        if not TASK_ROOT.exists():
            raise FileNotFoundError(
                f"找不到 task dataset：{TASK_ROOT}"
            )

        if not CACHE_ROOT.exists():
            raise FileNotFoundError(
                f"找不到 DINO cache：{CACHE_ROOT}"
            )

        if not STATS_PATH.exists():
            raise FileNotFoundError(
                f"找不到训练统计量：{STATS_PATH}"
            )

        stats = np.load(STATS_PATH)

        self.start_pos_min = stats[
            "start_pos_min"
        ].astype(np.float32)

        self.start_pos_max = stats[
            "start_pos_max"
        ].astype(np.float32)

        relative_min = stats[
            "relative_traj_min"
        ].astype(np.float32)

        relative_max = stats[
            "relative_traj_max"
        ].astype(np.float32)

        self.relative_traj_scale = np.maximum(
            np.abs(relative_min),
            np.abs(relative_max),
        ).astype(np.float32)

        self.relative_traj_scale[
            self.relative_traj_scale < 1e-6
        ] = 1.0

        self.episode_dirs = sorted(
            p
            for p in TASK_ROOT.iterdir()
            if (
                p.is_dir()
                and p.name.startswith("task_")
            )
        )

        task_names = [
            "straight",
            "turn",
            "passthrough",
            "bypass",
            "overfly",
            "circle",
        ]

        counts = {
            task: 0
            for task in task_names
        }

        for ep in self.episode_dirs:
            matched = False

            for task in task_names:
                if ep.name.startswith(
                    f"task_{task}_"
                ):
                    counts[task] += 1
                    matched = True
                    break

            if not matched:
                raise RuntimeError(
                    f"未知 task episode：{ep.name}"
                )

        expected = {
            task: 10
            for task in task_names
        }

        if counts != expected:
            raise RuntimeError(
                f"task 数据数量错误：{counts}"
            )

        if len(self.episode_dirs) != 60:
            raise RuntimeError(
                f"应为60条，实际"
                f"{len(self.episode_dirs)}条"
            )

        print(
            "========== Task Robustness Dataset =========="
        )
        print("root:", TASK_ROOT)
        print(
            "samples:",
            len(self.episode_dirs)
        )

        for task in task_names:
            print(
                f"{task}:",
                counts[task]
            )

        print(
            "relative trajectory scale:",
            self.relative_traj_scale,
        )

    def __len__(self) -> int:
        return len(self.episode_dirs)

    def normalize_start_pos(
        self,
        start_pos: np.ndarray,
    ) -> np.ndarray:

        return (
            2.0
            * (
                start_pos
                - self.start_pos_min
            )
            / (
                self.start_pos_max
                - self.start_pos_min
                + 1e-8
            )
            - 1.0
        )

    def __getitem__(
        self,
        index: int,
    ) -> Dict[str, Any]:

        ep = self.episode_dirs[index]
        name = ep.name

        # --------------------------
        # depth
        # --------------------------
        depth_path = (
            ep
            / "depth"
            / "start_depth.npy"
        )

        depth_map = np.load(
            depth_path
        ).astype(np.float32)

        if depth_map.shape != (
            480,
            640,
        ):
            raise ValueError(
                f"{name} depth shape错误："
                f"{depth_map.shape}"
            )

        if not np.isfinite(
            depth_map
        ).all():
            raise ValueError(
                f"{name} depth存在NaN或Inf"
            )

        # --------------------------
        # sketch
        # --------------------------
        sketch_pixels = np.load(
            ep / "human_sketch_2d_100.npy"
        ).astype(np.float32)

        if sketch_pixels.shape != (
            100,
            2,
        ):
            raise ValueError(
                f"{name} sketch shape错误："
                f"{sketch_pixels.shape}"
            )

        # 与正式 Dataset 相同：
        # 草图允许一个越界情况，因此 clip=True
        sketch_norm = normalize_image_points(
            sketch_pixels,
            clip=True,
        ).astype(np.float32)

        # --------------------------
        # GT trajectory
        # --------------------------
        trajectory_raw = np.load(
            ep
            / "executed_trajectory_3d_100.npy"
        ).astype(np.float32)

        if trajectory_raw.shape != (
            100,
            3,
        ):
            raise ValueError(
                f"{name} trajectory shape错误："
                f"{trajectory_raw.shape}"
            )

        if not np.isfinite(
            trajectory_raw
        ).all():
            raise ValueError(
                f"{name} trajectory存在NaN或Inf"
            )

        start_pos_raw = (
            trajectory_raw[0]
            .copy()
        )

        relative_raw = (
            trajectory_raw
            - start_pos_raw[None, :]
        )

        start_pos_norm = (
            self.normalize_start_pos(
                start_pos_raw
            )
            .astype(np.float32)
        )

        relative_norm = (
            relative_raw
            / (
                self.relative_traj_scale[
                    None,
                    :
                ]
                + 1e-8
            )
        ).astype(np.float32)

        # --------------------------
        # DINO cache
        # --------------------------
        cache_path = (
            CACHE_ROOT
            / f"{name}.pt"
        )

        if not cache_path.exists():
            raise FileNotFoundError(
                f"缺少 DINO cache："
                f"{cache_path}"
            )

        try:
            payload = torch.load(
                cache_path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            payload = torch.load(
                cache_path,
                map_location="cpu",
            )

        if "patch_map" not in payload:
            raise KeyError(
                f"{name} cache缺少patch_map"
            )

        patch_map = payload[
            "patch_map"
        ]

        if tuple(
            patch_map.shape
        ) != (
            384,
            24,
            32,
        ):
            raise ValueError(
                f"{name} DINO shape错误："
                f"{tuple(patch_map.shape)}"
            )

        patch_map = (
            patch_map
            .to(dtype=torch.float32)
            .contiguous()
        )

        # 保持与训练时相同的100点 progress
        projection_progress = torch.linspace(
            0.0,
            1.0,
            steps=100,
            dtype=torch.float32,
        ).unsqueeze(-1)

        return {
            "episode_name": name,

            "rgb_patch_map": patch_map,

            "sketch_points_norm": (
                torch.from_numpy(
                    sketch_norm
                )
            ),

            "depth_map": torch.from_numpy(
                depth_map
            ),

            # Full Model实际只取 xyz
            "start_pos": torch.from_numpy(
                start_pos_norm
            ),

            # 这里只需要 xyz GT
            "relative_trajectory": (
                torch.from_numpy(
                    relative_norm
                )
            ),

            "projection_progress": (
                projection_progress
            ),
        }


def get_group(
    name: str,
) -> str:

    if name.startswith(
        "robust_len_5m_"
    ):
        return "5m"

    if name.startswith(
        "robust_len_10m_"
    ):
        return "10m"

    if name.startswith(
        "robust_len_20m_"
    ):
        return "20m"

    if name.startswith(
        "robust_len_30m_"
    ):
        return "30m"

    if name.startswith(
        "robust_len_40m_"
    ):
        return "40m"

    raise RuntimeError(
        f"未知 robustness episode: {name}"
    )


def write_group_summary(
    output_path: Path,
    rows: List[Dict[str, Any]],
) -> None:

    if not rows:
        return

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
    )

    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    set_random_seed(
        args.sampling_seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint_path = Path(
        args.checkpoint
    )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "task_robustness"
        / (
            "full_model_seed"
            f"{args.sampling_seed}"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\n========== Path-Length Robustness Evaluation =========="
    )
    print("device:", device)
    print("checkpoint:", checkpoint_path)
    print(
        "sampling seed:",
        args.sampling_seed,
    )
    print(
        "inference steps:",
        args.num_inference_steps,
    )
    print(
        "guidance scale:",
        args.guidance_scale,
    )
    print(
        "output:",
        output_dir,
    )

    dataset = (
        TaskRobustnessDataset()
    )

    # 先严格 smoke test
    sample = dataset[0]

    print(
        "\n========== Dataset Smoke Test =========="
    )
    print(
        "episode:",
        sample["episode_name"],
    )
    print(
        "rgb_patch_map:",
        tuple(
            sample[
                "rgb_patch_map"
            ].shape
        ),
    )
    print(
        "sketch:",
        tuple(
            sample[
                "sketch_points_norm"
            ].shape
        ),
    )
    print(
        "depth:",
        tuple(
            sample["depth_map"].shape
        ),
    )
    print(
        "start_pos:",
        tuple(
            sample["start_pos"].shape
        ),
    )
    print(
        "trajectory:",
        tuple(
            sample[
                "relative_trajectory"
            ].shape
        ),
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            args.num_workers > 0
        ),
        drop_last=False,
    )

    checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    config = checkpoint.get(
        "config",
        {},
    )

    model = LatentIntentDiffusionModel(
        traj_len=100,
        traj_dim=3,
        condition_dim=256,
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        prob_uncond=float(
            config.get(
                "prob_uncond",
                0.1,
            )
        ),
        projection_loss_weight=float(
            config.get(
                "projection_weight",
                0.1,
            )
        ),
        load_dino=False,
        use_rgb_interaction=bool(
            config.get(
                "use_rgb_interaction",
                True,
            )
        ),
        use_route_depth=bool(
            config.get(
                "use_route_depth",
                True,
            )
        ),
    ).to(device)

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    model.eval()

    (
        episode_names,
        pred_norm,
        gt_norm,
        start_pos,
    ) = evaluate(
        model=model,
        loader=loader,
        device=device,
        num_inference_steps=(
            args.num_inference_steps
        ),
        guidance_scale=(
            args.guidance_scale
        ),
    )

    if len(episode_names) != 60:
        raise RuntimeError(
            f"应生成100条预测，"
            f"实际为{len(episode_names)}"
        )

    scale = (
        dataset.relative_traj_scale
        .reshape(
            1,
            1,
            3,
        )
    )

    pred_m = (
        pred_norm * scale
    )

    gt_m = (
        gt_norm * scale
    )

    # --------------------------
    # 保存100条预测
    # --------------------------
    predictions_path = (
        output_dir
        / "predictions.npz"
    )

    np.savez_compressed(
        predictions_path,
        episode_names=np.asarray(
            episode_names
        ),
        pred_relative_xyz_norm=(
            pred_norm
        ),
        gt_relative_xyz_norm=(
            gt_norm
        ),
        pred_relative_xyz_meter=(
            pred_m
        ),
        gt_relative_xyz_meter=(
            gt_m
        ),
        start_pos_input=(
            start_pos
        ),
        relative_trajectory_scale=(
            dataset.relative_traj_scale
        ),
    )

    print(
        "\n========== TASK INFERENCE DONE =========="
    )
    print(
        "episodes:",
        len(episode_names)
    )
    print(
        "predictions:",
        predictions_path
    )
    print(
        "legacy path-length grouping skipped"
    )
    return


    # --------------------------
    # 整体指标
    # --------------------------
    overall_metrics = (
        compute_overall_metrics(
            pred_m=pred_m,
            gt_m=gt_m,
            pred_norm=pred_norm,
        )
    )

    # --------------------------
    # 每条轨迹指标
    # --------------------------
    per_episode_rows = (
        compute_per_episode_metrics(
            episode_names=episode_names,
            pred_m=pred_m,
            gt_m=gt_m,
        )
    )

    write_per_episode_csv(
        rows=per_episode_rows,
        output_path=(
            output_dir
            / "per_episode_metrics.csv"
        ),
    )

    # --------------------------
    # 5/10/20/30/40m分别算
    # --------------------------
    group_results = {}

    for group in [
        "5m",
        "10m",
        "20m",
        "30m",
        "40m",
    ]:

        indices = [
            i
            for i, name
            in enumerate(
                episode_names
            )
            if get_group(name) == group
        ]

        if len(indices) != 20:
            raise RuntimeError(
                f"{group}应为20条，"
                f"实际{len(indices)}条"
            )

        indices_np = np.asarray(
            indices,
            dtype=np.int64,
        )

        group_metrics = (
            compute_overall_metrics(
                pred_m=pred_m[
                    indices_np
                ],
                gt_m=gt_m[
                    indices_np
                ],
                pred_norm=pred_norm[
                    indices_np
                ],
            )
        )

        group_results[group] = {
            "samples": 20,
            "metrics": (
                group_metrics
            ),
        }

    summary = {
        "experiment": (
            "task_robustness"
        ),
        "checkpoint": str(
            checkpoint_path
        ),
        "sampling_seed": (
            args.sampling_seed
        ),
        "num_inference_steps": (
            args.num_inference_steps
        ),
        "guidance_scale": (
            args.guidance_scale
        ),
        "samples": 100,
        "groups": {
            "5m": 20,
            "10m": 20,
            "20m": 20,
            "30m": 20,
            "40m": 20,
        },
        "relative_trajectory_scale": (
            dataset
            .relative_traj_scale
            .tolist()
        ),
        "overall": (
            overall_metrics
        ),
        "by_path_length": (
            group_results
        ),
    }

    summary_path = (
        output_dir
        / "evaluation_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n========== Robustness Results =========="
    )

    for group in [
        "5m",
        "10m",
        "20m",
        "30m",
        "40m",
    ]:
        print(
            f"\n----- {group} -----"
        )

        metrics = (
            group_results[
                group
            ]["metrics"]
        )

        for key, value in (
            metrics.items()
        ):
            print(
                f"{key}: {value}"
            )

    print(
        "\n========== Saved =========="
    )
    print(
        "predictions:",
        predictions_path,
    )
    print(
        "summary:",
        summary_path,
    )
    print(
        "per episode:",
        output_dir
        / "per_episode_metrics.csv",
    )


if __name__ == "__main__":
    main()
