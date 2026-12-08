from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(
    "/home/neu/SketchPlan/multimodal_v2/"
    "latent_intent_experiment"
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datasets.dataset_latent_intent_cached import (  # noqa: E402
    AirSimCachedLatentIntentDataset,
)
from models.latent_intent_diffusion_model import (  # noqa: E402
    LatentIntentDiffusionModel,
)


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "latent_intent_full_xyz_v1"
    / "best_model.pt"
)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def move_batch_to_device(
    batch: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}

    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(
                device=device,
                non_blocking=True,
            )
        else:
            moved[key] = value

    return moved


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"找不到模型：{checkpoint_path}"
        )

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

    required_keys = (
        "model_state_dict",
        "epoch",
    )

    for key in required_keys:
        if key not in checkpoint:
            raise KeyError(
                f"checkpoint缺少字段：{key}"
            )

    return checkpoint


def get_relative_scale(
    dataset: AirSimCachedLatentIntentDataset,
) -> np.ndarray:
    if hasattr(dataset, "relative_traj_scale"):
        scale = np.asarray(
            dataset.relative_traj_scale,
            dtype=np.float32,
        ).reshape(-1)

        if scale.size >= 3:
            return scale[:3]

    # 与当前固定数据集打印出的尺度一致。
    return np.asarray(
        [
            67.00827,
            25.99674,
            5.449364,
        ],
        dtype=np.float32,
    )


def compute_overall_metrics(
    pred_m: np.ndarray,
    gt_m: np.ndarray,
    pred_norm: np.ndarray,
) -> Dict[str, Any]:
    difference = pred_m - gt_m
    point_distance = np.linalg.norm(
        difference,
        axis=-1,
    )

    axis_mse = np.mean(
        difference ** 2,
        axis=(0, 1),
    )

    axis_mae = np.mean(
        np.abs(difference),
        axis=(0, 1),
    )

    metrics: Dict[str, Any] = {
        "MSE": float(
            np.mean(difference ** 2)
        ),
        "MAE": float(
            np.mean(np.abs(difference))
        ),
        "ADE": float(
            np.mean(point_distance)
        ),
        "FDE": float(
            np.mean(point_distance[:, -1])
        ),
        "Start_Error": float(
            np.mean(point_distance[:, 0])
        ),
        "X_MSE": float(axis_mse[0]),
        "Y_MSE": float(axis_mse[1]),
        "Z_MSE": float(axis_mse[2]),
        "X_MAE": float(axis_mae[0]),
        "Y_MAE": float(axis_mae[1]),
        "Z_MAE": float(axis_mae[2]),
        "Pred_Normalized_Min": float(
            pred_norm.min()
        ),
        "Pred_Normalized_Max": float(
            pred_norm.max()
        ),
        "Pred_Saturation_Ratio": float(
            np.mean(
                np.abs(pred_norm) >= 0.999
            )
        ),
    }

    return metrics


def compute_per_episode_metrics(
    episode_names: List[str],
    pred_m: np.ndarray,
    gt_m: np.ndarray,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for index, episode_name in enumerate(
        episode_names
    ):
        difference = (
            pred_m[index]
            - gt_m[index]
        )

        point_distance = np.linalg.norm(
            difference,
            axis=-1,
        )

        axis_mse = np.mean(
            difference ** 2,
            axis=0,
        )

        axis_mae = np.mean(
            np.abs(difference),
            axis=0,
        )

        rows.append(
            {
                "episode_name": episode_name,
                "MSE": float(
                    np.mean(difference ** 2)
                ),
                "MAE": float(
                    np.mean(
                        np.abs(difference)
                    )
                ),
                "ADE": float(
                    np.mean(point_distance)
                ),
                "FDE": float(
                    point_distance[-1]
                ),
                "Start_Error": float(
                    point_distance[0]
                ),
                "X_MSE": float(
                    axis_mse[0]
                ),
                "Y_MSE": float(
                    axis_mse[1]
                ),
                "Z_MSE": float(
                    axis_mse[2]
                ),
                "X_MAE": float(
                    axis_mae[0]
                ),
                "Y_MAE": float(
                    axis_mae[1]
                ),
                "Z_MAE": float(
                    axis_mae[2]
                ),
            }
        )

    return rows


def write_per_episode_csv(
    rows: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    if not rows:
        raise RuntimeError(
            "没有可保存的逐样本结果"
        )

    fieldnames = list(
        rows[0].keys()
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(
    model: LatentIntentDiffusionModel,
    loader: DataLoader,
    device: torch.device,
    num_inference_steps: int,
    guidance_scale: float,
) -> Tuple[
    List[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    model.eval()

    episode_names: List[str] = []
    pred_norm_batches: List[np.ndarray] = []
    gt_norm_batches: List[np.ndarray] = []
    start_pos_batches: List[np.ndarray] = []

    for batch_index, batch in enumerate(
        loader,
        start=1,
    ):
        names = list(
            batch["episode_name"]
        )

        batch = move_batch_to_device(
            batch,
            device,
        )

        sampled_xyz = model.sample(
            batch=batch,
            num_inference_steps=(
                num_inference_steps
            ),
            guidance_scale=guidance_scale,
        )

        gt_xyz = batch[
            "relative_trajectory"
        ][:, :, :3]

        if sampled_xyz.shape != gt_xyz.shape:
            raise RuntimeError(
                "预测和标签尺寸不一致："
                f"{tuple(sampled_xyz.shape)} vs "
                f"{tuple(gt_xyz.shape)}"
            )

        if not torch.isfinite(
            sampled_xyz
        ).all():
            raise RuntimeError(
                f"第{batch_index}批预测存在NaN或Inf"
            )

        episode_names.extend(names)

        pred_norm_batches.append(
            sampled_xyz
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        gt_norm_batches.append(
            gt_xyz
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        start_pos_batches.append(
            batch["start_pos"][:, :3]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        print(
            f"\rEvaluation "
            f"[{batch_index:02d}/{len(loader):02d}] "
            f"samples={len(episode_names)}",
            end="",
            flush=True,
        )

    print()

    pred_norm = np.concatenate(
        pred_norm_batches,
        axis=0,
    )

    gt_norm = np.concatenate(
        gt_norm_batches,
        axis=0,
    )

    start_pos = np.concatenate(
        start_pos_batches,
        axis=0,
    )

    return (
        episode_names,
        pred_norm,
        gt_norm,
        start_pos,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=(
            "latent_intent_full_xyz_v1"
        ),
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
        default=8,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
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
    ).resolve()

    output_dir = (
        PROJECT_ROOT
        / "results"
        / args.run_name
        / (
            "evaluation_seed"
            f"{args.sampling_seed}"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    snapshot_dir = (
        output_dir
        / "source_snapshot"
    )

    snapshot_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "========== Formal Trajectory Evaluation =========="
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

    dataset = (
        AirSimCachedLatentIntentDataset(
            split="test",
            remove_rgb_image=True,
        )
    )

    if len(dataset) != 78:
        raise RuntimeError(
            f"固定测试集应为78，实际为{len(dataset)}"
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
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    checkpoint_epoch = int(
        checkpoint["epoch"]
    )

    best_val_diffusion = float(
        checkpoint.get(
            "best_val_diffusion",
            float("nan"),
        )
    )

    print(
        "checkpoint epoch:",
        checkpoint_epoch,
    )
    print(
        "checkpoint best val diffusion:",
        best_val_diffusion,
    )
    print(
        "test samples:",
        len(dataset),
    )
    print(
        "test batches:",
        len(loader),
    )

    relative_scale = get_relative_scale(
        dataset
    )

    print(
        "relative trajectory scale:",
        relative_scale.tolist(),
    )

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

    if len(episode_names) != 78:
        raise RuntimeError(
            "评估样本数量不是78"
        )

    scale = relative_scale.reshape(
        1,
        1,
        3,
    )

    pred_m = pred_norm * scale
    gt_m = gt_norm * scale

    metrics = compute_overall_metrics(
        pred_m=pred_m,
        gt_m=gt_m,
        pred_norm=pred_norm,
    )

    per_episode_rows = (
        compute_per_episode_metrics(
            episode_names=episode_names,
            pred_m=pred_m,
            gt_m=gt_m,
        )
    )

    summary = {
        "run_name": args.run_name,
        "checkpoint": str(
            checkpoint_path
        ),
        "checkpoint_epoch": (
            checkpoint_epoch
        ),
        "best_val_diffusion_loss": (
            best_val_diffusion
        ),
        "test_samples": len(
            episode_names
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
        "batch_size": (
            args.batch_size
        ),
        "trajectory_shape": [
            100,
            3,
        ],
        "relative_trajectory_scale": (
            relative_scale.tolist()
        ),
        "coordinate_unit": "meter",
        "metrics": metrics,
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

    per_episode_path = (
        output_dir
        / "per_episode_metrics.csv"
    )

    write_per_episode_csv(
        rows=per_episode_rows,
        output_path=per_episode_path,
    )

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
        gt_relative_xyz_norm=gt_norm,
        pred_relative_xyz_meter=pred_m,
        gt_relative_xyz_meter=gt_m,
        start_pos_input=start_pos,
        relative_trajectory_scale=(
            relative_scale
        ),
    )

    shutil.copy2(
        Path(__file__).resolve(),
        snapshot_dir
        / "evaluate_latent_intent.py",
    )

    shutil.copy2(
        PROJECT_ROOT
        / "models"
        / "latent_intent_diffusion_model.py",
        snapshot_dir
        / "latent_intent_diffusion_model.py",
    )

    shutil.copy2(
        PROJECT_ROOT
        / "datasets"
        / "dataset_latent_intent_cached.py",
        snapshot_dir
        / "dataset_latent_intent_cached.py",
    )

    print(
        "\n========== Formal Evaluation Results =========="
    )
    print(
        f"MSE:         {metrics['MSE']:.6f}"
    )
    print(
        f"MAE:         {metrics['MAE']:.6f}"
    )
    print(
        f"ADE:         {metrics['ADE']:.6f}"
    )
    print(
        f"FDE:         {metrics['FDE']:.6f}"
    )
    print(
        f"Start Error: {metrics['Start_Error']:.6f}"
    )

    print(
        "\n========== Per-axis Metrics =========="
    )
    print(
        f"X MSE/MAE: {metrics['X_MSE']:.6f} / "
        f"{metrics['X_MAE']:.6f}"
    )
    print(
        f"Y MSE/MAE: {metrics['Y_MSE']:.6f} / "
        f"{metrics['Y_MAE']:.6f}"
    )
    print(
        f"Z MSE/MAE: {metrics['Z_MSE']:.6f} / "
        f"{metrics['Z_MAE']:.6f}"
    )

    print(
        "\npred normalized min/max:",
        metrics["Pred_Normalized_Min"],
        metrics["Pred_Normalized_Max"],
    )
    print(
        "pred saturation ratio:",
        metrics[
            "Pred_Saturation_Ratio"
        ],
    )

    print(
        "\nsummary:",
        summary_path,
    )
    print(
        "per episode:",
        per_episode_path,
    )
    print(
        "predictions:",
        predictions_path,
    )
    print(
        "正式轨迹评估完成。"
    )


if __name__ == "__main__":
    main()
