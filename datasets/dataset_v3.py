from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset


class AirSimTrajectoryDatasetV3(Dataset):
    """
    V3 数据集。

    正式数据划分：
        train:
            OpenVLA train split 共 720 个 episode
            过滤 projection mask 非全有效的 28 个
            最终保留 692 个

        test:
            OpenVLA val split 共 80 个 episode
            过滤 projection mask 非全有效的 2 个：
                msbuild_field_000178
                msbuild_field_000616
            最终保留 78 个

    与 V2 相比：
        1. 保留旧的 218 维 depth_feature_v2.npy，用于基线对比；
        2. 新增原始深度图 depth/start_depth.npy；
        3. 新增人工草图 human_sketch_2d_100.npy；
        4. 不再随机划分训练集和测试集；
        5. 不使用 executed_projection_2d.npy 作为模型输入。

    模型输入：
        image_feature    [512]
        text_feature     [512]
        depth_feature    [218]，旧基线
        depth_map        [1, 480, 640]
        sketch_points    [100, 2]
        start_pos        [5]

    训练目标：
        relative_trajectory [100, 5]
    """

    def __init__(
        self,
        episodes_root=(
            "/home/neu/SketchPlan/"
            "airsim_dataset_project/airsim_dataset/episodes"
        ),
        stats_path=(
            "/home/neu/SketchPlan/"
            "multimodal_v2/relative_traj_stats_v2.npz"
        ),
        split_root=(
            "/home/neu/SketchPlan/"
            "airsim_dataset_project/airsim_dataset/openvla_prepared"
        ),
        split="train",
    ):
        super().__init__()

        self.episodes_root = Path(episodes_root)
        self.stats_path = Path(stats_path)
        self.split_root = Path(split_root)
        self.split = split

        self.depth_feature_dim = 218
        self.depth_height = 480
        self.depth_width = 640
        self.sketch_num_points = 100
        self.sketch_dim = 2

        if split not in ["train", "test", "all"]:
            raise ValueError("split 必须是 train / test / all")

        if not self.episodes_root.exists():
            raise FileNotFoundError(
                f"episodes_root 不存在: {self.episodes_root}"
            )

        if not self.stats_path.exists():
            raise FileNotFoundError(
                f"stats_path 不存在: {self.stats_path}"
            )

        if not self.split_root.exists():
            raise FileNotFoundError(
                f"split_root 不存在: {self.split_root}"
            )

        self.train_index_path = (
            self.split_root / "train_index_sketch.jsonl"
        )

        self.test_index_path = (
            self.split_root / "val_index_sketch.jsonl"
        )

        if not self.train_index_path.exists():
            raise FileNotFoundError(
                f"训练划分文件不存在: {self.train_index_path}"
            )

        if not self.test_index_path.exists():
            raise FileNotFoundError(
                f"测试划分文件不存在: {self.test_index_path}"
            )

        # -------------------------------
        # 读取轨迹归一化统计量
        # -------------------------------
        stats = np.load(self.stats_path)

        self.start_pos_min = stats[
            "start_pos_min"
        ].astype(np.float32)

        self.start_pos_max = stats[
            "start_pos_max"
        ].astype(np.float32)

        self.relative_traj_min = stats[
            "relative_traj_min"
        ].astype(np.float32)

        self.relative_traj_max = stats[
            "relative_traj_max"
        ].astype(np.float32)

        self.relative_traj_scale = np.maximum(
            np.abs(self.relative_traj_min),
            np.abs(self.relative_traj_max),
        ).astype(np.float32)

        self.relative_traj_scale[
            self.relative_traj_scale < 1e-6
        ] = 1.0

        # -------------------------------
        # 读取 OpenVLA 固定划分
        # -------------------------------
        train_episode_names = self.load_episode_names(
            self.train_index_path
        )

        test_episode_names = self.load_episode_names(
            self.test_index_path
        )

        if len(train_episode_names) != 720:
            raise RuntimeError(
                "OpenVLA train episode 数量不是720，"
                f"实际为: {len(train_episode_names)}"
            )

        if len(test_episode_names) != 80:
            raise RuntimeError(
                "OpenVLA test episode 数量不是80，"
                f"实际为: {len(test_episode_names)}"
            )

        train_set = set(train_episode_names)
        test_set = set(test_episode_names)

        overlap = train_set.intersection(test_set)

        if overlap:
            raise RuntimeError(
                "OpenVLA train/test 存在重复 episode: "
                f"{sorted(overlap)[:10]}"
            )

        # -------------------------------
        # 分别过滤 projection 无效样本
        # -------------------------------
        (
            valid_train_dirs,
            invalid_train_names,
            missing_train_names,
        ) = self.filter_episode_names(train_episode_names)

        (
            valid_test_dirs,
            invalid_test_names,
            missing_test_names,
        ) = self.filter_episode_names(test_episode_names)

        # 正式划分必须严格为692/78
        if len(valid_train_dirs) != 692:
            raise RuntimeError(
                "过滤后的训练集数量不是692。\n"
                f"当前数量: {len(valid_train_dirs)}\n"
                f"projection无效: {len(invalid_train_names)}\n"
                f"缺少文件: {len(missing_train_names)}"
            )

        if len(valid_test_dirs) != 78:
            raise RuntimeError(
                "过滤后的测试集数量不是78。\n"
                f"当前数量: {len(valid_test_dirs)}\n"
                f"projection无效: {len(invalid_test_names)}\n"
                f"缺少文件: {len(missing_test_names)}"
            )

        expected_invalid_test = {
            "msbuild_field_000178",
            "msbuild_field_000616",
        }

        if set(invalid_test_names) != expected_invalid_test:
            raise RuntimeError(
                "测试集被过滤的 episode 与预期不一致。\n"
                f"预期: {sorted(expected_invalid_test)}\n"
                f"实际: {sorted(invalid_test_names)}"
            )

        if missing_train_names:
            raise RuntimeError(
                "训练集中存在缺文件 episode: "
                f"{missing_train_names[:10]}"
            )

        if missing_test_names:
            raise RuntimeError(
                "测试集中存在缺文件 episode: "
                f"{missing_test_names[:10]}"
            )

        # -------------------------------
        # 选择当前 split
        # -------------------------------
        if split == "train":
            self.episode_dirs = valid_train_dirs

        elif split == "test":
            self.episode_dirs = valid_test_dirs

        else:
            self.episode_dirs = (
                valid_train_dirs + valid_test_dirs
            )

        self.valid_train_dirs = valid_train_dirs
        self.valid_test_dirs = valid_test_dirs

        self.invalid_train_names = invalid_train_names
        self.invalid_test_names = invalid_test_names

        print("[AirSimTrajectoryDatasetV3]")
        print("数据划分方式: OpenVLA固定split + projection有效性过滤")
        print(f"OpenVLA原始train: {len(train_episode_names)}")
        print(f"projection无效train: {len(invalid_train_names)}")
        print(f"最终可用train: {len(valid_train_dirs)}")
        print(f"OpenVLA原始test: {len(test_episode_names)}")
        print(f"projection无效test: {len(invalid_test_names)}")
        print(f"最终可用test: {len(valid_test_dirs)}")
        print(f"当前 split: {split}")
        print(f"当前样本数量: {len(self.episode_dirs)}")
        print(f"无效test episode: {invalid_test_names}")
        print(f"start_pos_min: {self.start_pos_min}")
        print(f"start_pos_max: {self.start_pos_max}")
        print(f"relative_traj_scale: {self.relative_traj_scale}")
        print(f"旧 depth_feature_dim: {self.depth_feature_dim}")
        print(
            f"原始深度图尺寸: "
            f"{self.depth_height} × {self.depth_width}"
        )
        print(
            f"人工草图尺寸: "
            f"{self.sketch_num_points} × {self.sketch_dim}"
        )

    @staticmethod
    def load_episode_names(index_path):
        """
        从 OpenVLA jsonl 中按首次出现顺序提取唯一 episode 名称。
        """
        episode_names = []
        seen = set()

        with open(index_path, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                item = json.loads(line)

                if "episode" not in item:
                    raise KeyError(
                        f"{index_path} 第{line_number}行"
                        "缺少 episode 字段"
                    )

                episode_name = str(item["episode"])

                if episode_name not in seen:
                    seen.add(episode_name)
                    episode_names.append(episode_name)

        return episode_names

    def required_files_for_episode(self, ep_dir):
        """
        每个样本必须具备的文件。
        """
        return [
            ep_dir / "clip_image_feature.npy",
            ep_dir / "clip_text_feature_v2a.npy",

            # 旧基线
            ep_dir / "depth_feature_v2.npy",

            # 新深度编码器输入
            ep_dir / "depth" / "start_depth.npy",
            ep_dir / "human_sketch_2d_100.npy",

            # projection mask只用于恢复正式692/78划分
            ep_dir / "executed_projection_valid_mask.npy",

            # 轨迹和状态
            ep_dir / "executed_trajectory_3d_100.npy",
            ep_dir / "executed_yaw_100.npy",
            ep_dir / "start_yaw_feature.npy",
        ]

    def filter_episode_names(self, episode_names):
        """
        按以下条件过滤：
            1. episode目录及必需文件完整；
            2. executed_projection_valid_mask.npy 全部为有效。

        注意：
            projection mask只用于复现之前的固定数据子集，
            不作为新模型输入。
        """
        valid_dirs = []
        invalid_projection_names = []
        missing_file_names = []

        for episode_name in episode_names:
            ep_dir = self.episodes_root / episode_name

            if not ep_dir.exists():
                missing_file_names.append(episode_name)
                continue

            required_files = self.required_files_for_episode(
                ep_dir
            )

            if not all(path.exists() for path in required_files):
                missing_file_names.append(episode_name)
                continue

            projection_mask = np.load(
                ep_dir / "executed_projection_valid_mask.npy"
            )

            if projection_mask.size == 0:
                invalid_projection_names.append(episode_name)
                continue

            if not bool(np.all(projection_mask)):
                invalid_projection_names.append(episode_name)
                continue

            valid_dirs.append(ep_dir)

        return (
            valid_dirs,
            invalid_projection_names,
            missing_file_names,
        )

    def __len__(self):
        return len(self.episode_dirs)

    def normalize_start_pos(self, start_pos):
        """
        start_pos [3] -> [-1, 1]
        """
        return (
            2.0
            * (start_pos - self.start_pos_min)
            / (
                self.start_pos_max
                - self.start_pos_min
                + 1e-8
            )
            - 1.0
        )

    def denormalize_start_pos(self, start_pos_norm):
        return (
            (start_pos_norm + 1.0)
            / 2.0
            * (
                self.start_pos_max
                - self.start_pos_min
                + 1e-8
            )
            + self.start_pos_min
        )

    def normalize_relative_traj(self, relative_traj):
        return (
            relative_traj
            / (self.relative_traj_scale + 1e-8)
        )

    def denormalize_relative_traj(
        self,
        relative_traj_norm,
    ):
        return (
            relative_traj_norm
            * (self.relative_traj_scale + 1e-8)
        )

    def __getitem__(self, idx):
        ep_dir = self.episode_dirs[idx]

        image_feature = np.load(
            ep_dir / "clip_image_feature.npy"
        ).astype(np.float32)

        text_feature = np.load(
            ep_dir / "clip_text_feature_v2a.npy"
        ).astype(np.float32)

        # 原来的218维粗粒度深度特征
        depth_feature = np.load(
            ep_dir / "depth_feature_v2.npy"
        ).astype(np.float32)

        # 原始深度图
        depth_map = np.load(
            ep_dir / "depth" / "start_depth.npy"
        ).astype(np.float32)

        # 人工草图像素坐标
        sketch_points = np.load(
            ep_dir / "human_sketch_2d_100.npy"
        ).astype(np.float32)

        trajectory_raw = np.load(
            ep_dir / "executed_trajectory_3d_100.npy"
        ).astype(np.float32)

        yaw_raw = np.load(
            ep_dir / "executed_yaw_100.npy"
        ).astype(np.float32)

        start_yaw_feature = np.load(
            ep_dir / "start_yaw_feature.npy"
        ).astype(np.float32)

        # -------------------------------
        # 形状检查
        # -------------------------------
        if image_feature.shape != (512,):
            raise ValueError(
                f"{ep_dir.name} image_feature shape错误: "
                f"{image_feature.shape}"
            )

        if text_feature.shape != (512,):
            raise ValueError(
                f"{ep_dir.name} text_feature shape错误: "
                f"{text_feature.shape}"
            )

        if depth_feature.shape != (218,):
            raise ValueError(
                f"{ep_dir.name} depth_feature shape错误: "
                f"{depth_feature.shape}"
            )

        if depth_map.shape != (480, 640):
            raise ValueError(
                f"{ep_dir.name} depth_map shape错误: "
                f"{depth_map.shape}"
            )

        if sketch_points.shape != (100, 2):
            raise ValueError(
                f"{ep_dir.name} sketch_points shape错误: "
                f"{sketch_points.shape}"
            )

        if trajectory_raw.shape != (100, 3):
            raise ValueError(
                f"{ep_dir.name} trajectory shape错误: "
                f"{trajectory_raw.shape}"
            )

        if yaw_raw.shape != (100,):
            raise ValueError(
                f"{ep_dir.name} yaw shape错误: "
                f"{yaw_raw.shape}"
            )

        if start_yaw_feature.shape != (2,):
            raise ValueError(
                f"{ep_dir.name} start_yaw_feature shape错误: "
                f"{start_yaw_feature.shape}"
            )

        arrays_to_check = {
            "image_feature": image_feature,
            "text_feature": text_feature,
            "depth_feature": depth_feature,
            "depth_map": depth_map,
            "sketch_points": sketch_points,
            "trajectory_raw": trajectory_raw,
            "yaw_raw": yaw_raw,
            "start_yaw_feature": start_yaw_feature,
        }

        for name, array in arrays_to_check.items():
            if not np.isfinite(array).all():
                raise ValueError(
                    f"{ep_dir.name} 的 {name} 包含NaN或Inf"
                )

        # 将人工草图坐标裁剪到深度图有效范围。
        # 当前数据中msbuild_field_000448的最大x为649，
        # 超出640像素图像右边界10像素。
        # 对越界点使用最近的图像边界位置，不删除该episode。
        sketch_points = sketch_points.copy()

        sketch_points[:, 0] = np.clip(
            sketch_points[:, 0],
            0.0,
            float(self.depth_width - 1),
        )

        sketch_points[:, 1] = np.clip(
            sketch_points[:, 1],
            0.0,
            float(self.depth_height - 1),
        )

        # -------------------------------
        # xyz相对轨迹
        # -------------------------------
        start_pos_raw = trajectory_raw[0]

        relative_traj_raw = (
            trajectory_raw - start_pos_raw
        )

        start_pos = self.normalize_start_pos(
            start_pos_raw
        )

        relative_xyz_norm = (
            self.normalize_relative_traj(
                relative_traj_raw
            )
        )

        # -------------------------------
        # yaw相对目标
        # -------------------------------
        yaw0 = yaw_raw[0]

        delta_yaw = yaw_raw - yaw0

        delta_yaw = (
            delta_yaw + np.pi
        ) % (2.0 * np.pi) - np.pi

        yaw_target = np.stack(
            [
                np.sin(delta_yaw),
                np.cos(delta_yaw),
            ],
            axis=-1,
        ).astype(np.float32)

        start_state = np.concatenate(
            [
                start_pos,
                start_yaw_feature,
            ],
            axis=0,
        ).astype(np.float32)

        relative_trajectory = np.concatenate(
            [
                relative_xyz_norm,
                yaw_target,
            ],
            axis=-1,
        ).astype(np.float32)

        sample = {
            "episode_name": ep_dir.name,

            "image_feature": torch.from_numpy(
                image_feature
            ),

            "text_feature": torch.from_numpy(
                text_feature
            ),

            # 旧基线输入
            "depth_feature": torch.from_numpy(
                depth_feature
            ),

            # 新深度编码器输入
            "depth_map": torch.from_numpy(
                depth_map
            ).unsqueeze(0),

            "sketch_points": torch.from_numpy(
                sketch_points
            ),

            "start_pos": torch.from_numpy(
                start_state
            ),

            "relative_trajectory": torch.from_numpy(
                relative_trajectory
            ),

            # 评价使用
            "start_pos_raw": torch.from_numpy(
                start_pos_raw
            ),

            "relative_trajectory_raw": torch.from_numpy(
                relative_traj_raw
            ),

            "trajectory_raw": torch.from_numpy(
                trajectory_raw
            ),

            "yaw_raw": torch.from_numpy(
                yaw_raw
            ),
        }

        return sample