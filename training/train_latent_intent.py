from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader


# ============================================================
# 路径
# ============================================================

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


# ============================================================
# 随机性
# ============================================================

def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 尽可能提高复现稳定性，但不启用可能导致
    # grid_sample 报错的 deterministic_algorithms。
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    worker_seed = (
        torch.initial_seed() % (2 ** 32)
    )

    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# Batch处理
# ============================================================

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


# ============================================================
# 统计
# ============================================================

class LossAccumulator:
    def __init__(self) -> None:
        self.sample_count = 0
        self.total_loss = 0.0
        self.diffusion_loss = 0.0
        self.projection_loss = 0.0

    def update(
        self,
        batch_size: int,
        loss_info: Dict[str, torch.Tensor],
    ) -> None:
        self.sample_count += batch_size

        self.total_loss += (
            float(loss_info["loss"])
            * batch_size
        )

        self.diffusion_loss += (
            float(
                loss_info["diffusion_loss"]
            )
            * batch_size
        )

        self.projection_loss += (
            float(
                loss_info["projection_loss"]
            )
            * batch_size
        )

    def averages(self) -> Dict[str, float]:
        if self.sample_count == 0:
            raise RuntimeError(
                "没有可用于统计的样本"
            )

        return {
            "loss": (
                self.total_loss
                / self.sample_count
            ),
            "diffusion_loss": (
                self.diffusion_loss
                / self.sample_count
            ),
            "projection_loss": (
                self.projection_loss
                / self.sample_count
            ),
        }


# ============================================================
# 单个训练Epoch
# ============================================================

def train_one_epoch(
    model: LatentIntentDiffusionModel,
    loader: DataLoader,
    optimizer: AdamW,
    device: torch.device,
    grad_clip: float,
    epoch: int,
    print_every: int,
) -> Dict[str, float]:
    model.train()

    accumulator = LossAccumulator()

    start_time = time.time()

    for batch_index, batch in enumerate(
        loader,
        start=1,
    ):
        batch = move_batch_to_device(
            batch,
            device,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        (
            total_loss,
            _,
            loss_info,
        ) = model.training_loss(batch)

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                "训练损失出现 NaN 或 Inf："
                f"epoch={epoch}, "
                f"batch={batch_index}"
            )

        total_loss.backward()

        gradient_norm = (
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip,
            )
        )

        if not torch.isfinite(
            gradient_norm
        ):
            raise RuntimeError(
                "梯度范数出现 NaN 或 Inf："
                f"epoch={epoch}, "
                f"batch={batch_index}"
            )

        optimizer.step()

        batch_size = batch[
            "sketch_points_norm"
        ].shape[0]

        accumulator.update(
            batch_size=batch_size,
            loss_info=loss_info,
        )

        if (
            batch_index == 1
            or batch_index % print_every == 0
            or batch_index == len(loader)
        ):
            current = (
                accumulator.averages()
            )

            print(
                f"\rEpoch {epoch:03d} "
                f"Train "
                f"[{batch_index:03d}/{len(loader):03d}] "
                f"loss={current['loss']:.6f} "
                f"diff={current['diffusion_loss']:.6f} "
                f"proj={current['projection_loss']:.6f} "
                f"grad={float(gradient_norm):.4f}",
                end="",
                flush=True,
            )

    print()

    result = accumulator.averages()
    result["seconds"] = (
        time.time() - start_time
    )

    return result


# ============================================================
# 固定随机噪声验证
# ============================================================

@torch.no_grad()
def validate(
    model: LatentIntentDiffusionModel,
    loader: DataLoader,
    device: torch.device,
    validation_seed: int,
) -> Dict[str, float]:
    model.eval()

    accumulator = LossAccumulator()

    cuda_devices = []

    if device.type == "cuda":
        cuda_devices = [
            (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
        ]

    # 每个Epoch使用相同的验证随机噪声和扩散时间步，
    # 验证损失才可以跨Epoch直接比较。
    with torch.random.fork_rng(
        devices=cuda_devices,
        enabled=True,
    ):
        torch.manual_seed(
            validation_seed
        )

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(
                validation_seed
            )

        start_time = time.time()

        for batch in loader:
            batch = move_batch_to_device(
                batch,
                device,
            )

            (
                _,
                _,
                loss_info,
            ) = model.training_loss(batch)

            batch_size = batch[
                "sketch_points_norm"
            ].shape[0]

            accumulator.update(
                batch_size=batch_size,
                loss_info=loss_info,
            )

    result = accumulator.averages()
    result["seconds"] = (
        time.time() - start_time
    )

    return result


# ============================================================
# Checkpoint
# ============================================================

def atomic_torch_save(
    payload: Dict[str, Any],
    target_path: Path,
) -> None:
    temporary_path = target_path.with_suffix(
        target_path.suffix + ".tmp"
    )

    torch.save(
        payload,
        temporary_path,
    )

    temporary_path.replace(
        target_path
    )


def build_checkpoint(
    epoch: int,
    model: LatentIntentDiffusionModel,
    optimizer: AdamW,
    best_val_diffusion: float,
    history: list[Dict[str, Any]],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    checkpoint: Dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": (
            model.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "best_val_diffusion": (
            best_val_diffusion
        ),
        "history": history,
        "config": config,
        "python_random_state": (
            random.getstate()
        ),
        "numpy_random_state": (
            np.random.get_state()
        ),
        "torch_random_state": (
            torch.get_rng_state()
        ),
    }

    if torch.cuda.is_available():
        checkpoint[
            "cuda_random_state_all"
        ] = torch.cuda.get_rng_state_all()

    return checkpoint


def load_checkpoint(
    checkpoint_path: Path,
    model: LatentIntentDiffusionModel,
    optimizer: AdamW,
    device: torch.device,
) -> Tuple[
    int,
    float,
    list[Dict[str, Any]],
]:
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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if "python_random_state" in checkpoint:
        random.setstate(
            checkpoint[
                "python_random_state"
            ]
        )

    if "numpy_random_state" in checkpoint:
        np.random.set_state(
            checkpoint[
                "numpy_random_state"
            ]
        )

    if "torch_random_state" in checkpoint:
        torch.set_rng_state(
            checkpoint[
                "torch_random_state"
            ]
        )

    if (
        torch.cuda.is_available()
        and "cuda_random_state_all"
        in checkpoint
    ):
        torch.cuda.set_rng_state_all(
            checkpoint[
                "cuda_random_state_all"
            ]
        )

    next_epoch = (
        int(checkpoint["epoch"]) + 1
    )

    best_val_diffusion = float(
        checkpoint.get(
            "best_val_diffusion",
            float("inf"),
        )
    )

    history = list(
        checkpoint.get(
            "history",
            [],
        )
    )

    print(
        "已恢复 checkpoint：",
        checkpoint_path,
    )
    print(
        "下一Epoch：",
        next_epoch,
    )
    print(
        "历史最佳验证 diffusion loss：",
        best_val_diffusion,
    )

    return (
        next_epoch,
        best_val_diffusion,
        history,
    )


# ============================================================
# 日志
# ============================================================

def write_history_csv(
    history: Iterable[Dict[str, Any]],
    output_path: Path,
) -> None:
    rows = list(history)

    if not rows:
        return

    fieldnames = [
        "epoch",
        "learning_rate",
        "train_loss",
        "train_diffusion_loss",
        "train_projection_loss",
        "val_loss",
        "val_diffusion_loss",
        "val_projection_loss",
        "train_seconds",
        "val_seconds",
        "is_best",
    ]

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


# ============================================================
# 主函数
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        type=str,
        default="latent_intent_full_xyz_v1",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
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

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--projection-weight",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--prob-uncond",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--validation-seed",
        type=int,
        default=20260802,
    )

    parser.add_argument(
        "--print-every",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--resume",
        type=str,
        default="",
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError(
            "epochs必须大于0"
        )

    if args.batch_size <= 0:
        raise ValueError(
            "batch-size必须大于0"
        )

    set_random_seed(args.seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint_dir = (
        PROJECT_ROOT
        / "checkpoints"
        / args.run_name
    )

    log_dir = (
        PROJECT_ROOT
        / "logs"
        / args.run_name
    )

    result_dir = (
        PROJECT_ROOT
        / "results"
        / args.run_name
    )

    for directory in (
        checkpoint_dir,
        log_dir,
        result_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    config = {
        "run_name": args.run_name,
        "device": str(device),
        "train_samples": 692,
        "test_samples": 78,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": (
            args.num_workers
        ),
        "learning_rate": (
            args.learning_rate
        ),
        "weight_decay": (
            args.weight_decay
        ),
        "grad_clip": args.grad_clip,
        "projection_weight": (
            args.projection_weight
        ),
        "prob_uncond": (
            args.prob_uncond
        ),
        "seed": args.seed,
        "validation_seed": (
            args.validation_seed
        ),
        "traj_len": 100,
        "traj_dim": 3,
        "condition_dim": 256,
        "num_train_timesteps": 100,
        "beta_schedule": (
            "squaredcos_cap_v2"
        ),
        "use_rgb_interaction": True,
        "use_route_depth": True,
        "dino_cached": True,
        "dino_cache_shape": [
            384,
            24,
            32,
        ],
        "dino_storage_dtype": (
            "float16"
        ),
        "training_compute_dtype": (
            "float32"
        ),
        "model_selection_metric": (
            "val_diffusion_loss"
        ),
    }

    config_path = (
        result_dir
        / "config.json"
    )

    config_path.write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "========== Latent Intent Training =========="
    )
    print("run name:", args.run_name)
    print("device:", device)
    print("epochs:", args.epochs)
    print("batch size:", args.batch_size)
    print(
        "projection weight:",
        args.projection_weight,
    )
    print(
        "config:",
        config_path,
    )

    train_dataset = (
        AirSimCachedLatentIntentDataset(
            split="train",
            remove_rgb_image=True,
        )
    )

    val_dataset = (
        AirSimCachedLatentIntentDataset(
            split="test",
            remove_rgb_image=True,
        )
    )

    loader_generator = (
        torch.Generator()
    )
    loader_generator.manual_seed(
        args.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            args.num_workers > 0
        ),
        worker_init_fn=seed_worker,
        generator=loader_generator,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            args.num_workers > 0
        ),
        worker_init_fn=seed_worker,
        drop_last=False,
    )

    model = LatentIntentDiffusionModel(
        traj_len=100,
        traj_dim=3,
        condition_dim=256,
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        prob_uncond=args.prob_uncond,
        projection_loss_weight=(
            args.projection_weight
        ),
        load_dino=False,
        use_rgb_interaction=True,
        use_route_depth=True,
    ).to(device)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_count = sum(
        parameter.numel()
        for parameter in trainable_parameters
    )

    print(
        "total parameters:",
        parameter_count,
    )
    print(
        "trainable parameters:",
        trainable_count,
    )
    print(
        "train batches:",
        len(train_loader),
    )
    print(
        "validation batches:",
        len(val_loader),
    )

    start_epoch = 1
    best_val_diffusion = float("inf")
    history: list[Dict[str, Any]] = []

    if args.resume:
        (
            start_epoch,
            best_val_diffusion,
            history,
        ) = load_checkpoint(
            checkpoint_path=Path(
                args.resume
            ),
            model=model,
            optimizer=optimizer,
            device=device,
        )

    last_checkpoint_path = (
        checkpoint_dir
        / "last_checkpoint.pt"
    )

    best_model_path = (
        checkpoint_dir
        / "best_model.pt"
    )

    history_path = (
        result_dir
        / "history.csv"
    )

    for epoch in range(
        start_epoch,
        args.epochs + 1,
    ):
        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        train_result = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            grad_clip=args.grad_clip,
            epoch=epoch,
            print_every=args.print_every,
        )

        val_result = validate(
            model=model,
            loader=val_loader,
            device=device,
            validation_seed=(
                args.validation_seed
            ),
        )

        is_best = (
            val_result[
                "diffusion_loss"
            ]
            < best_val_diffusion
        )

        if is_best:
            best_val_diffusion = (
                val_result[
                    "diffusion_loss"
                ]
            )

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": (
                train_result["loss"]
            ),
            "train_diffusion_loss": (
                train_result[
                    "diffusion_loss"
                ]
            ),
            "train_projection_loss": (
                train_result[
                    "projection_loss"
                ]
            ),
            "val_loss": (
                val_result["loss"]
            ),
            "val_diffusion_loss": (
                val_result[
                    "diffusion_loss"
                ]
            ),
            "val_projection_loss": (
                val_result[
                    "projection_loss"
                ]
            ),
            "train_seconds": (
                train_result["seconds"]
            ),
            "val_seconds": (
                val_result["seconds"]
            ),
            "is_best": int(is_best),
        }

        history.append(row)

        print(
            f"Epoch {epoch:03d} Summary | "
            f"train={row['train_loss']:.6f} | "
            f"val={row['val_loss']:.6f} | "
            f"val_diff={row['val_diffusion_loss']:.6f} | "
            f"val_proj={row['val_projection_loss']:.6f} | "
            f"best={best_val_diffusion:.6f} | "
            f"time={row['train_seconds']:.1f}s"
        )

        checkpoint = build_checkpoint(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            best_val_diffusion=(
                best_val_diffusion
            ),
            history=history,
            config=config,
        )

        atomic_torch_save(
            checkpoint,
            last_checkpoint_path,
        )

        if is_best:
            atomic_torch_save(
                checkpoint,
                best_model_path,
            )

            print(
                "已保存最佳模型：",
                best_model_path,
            )

        write_history_csv(
            history=history,
            output_path=history_path,
        )

    summary = {
        "run_name": args.run_name,
        "completed_epochs": (
            args.epochs
        ),
        "best_val_diffusion_loss": (
            best_val_diffusion
        ),
        "best_model": str(
            best_model_path
        ),
        "last_checkpoint": str(
            last_checkpoint_path
        ),
        "history_csv": str(
            history_path
        ),
    }

    summary_path = (
        result_dir
        / "training_summary.json"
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
        "\n========== Training Complete =========="
    )
    print(
        "best val diffusion loss:",
        best_val_diffusion,
    )
    print(
        "best model:",
        best_model_path,
    )
    print(
        "history:",
        history_path,
    )


if __name__ == "__main__":
    main()
