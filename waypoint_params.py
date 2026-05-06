# '''
# ⚠️ 此为训练参数配置文件，不是训练脚本，对应train_sb3_ppo_waypoint.py
# ========== 训练命令示例 ==========
# python train_sb3_ppo_waypoint.py ^
#     --mode train ^
#     --n_agents 10 ^
#     --max_steps 3000 ^
#     --total_timesteps 8000000 ^
#     --device cpu ^
#     --obstacle_rule hybrid ^
#     --num_obstacles 0 ^
#     --terrain_enabled True ^
#     --terrain_csv_path Envs\jiangning_mountain_simplified_smoother.csv ^
#     --space_x 100.0 --space_y 100.0 --space_z 100.0 ^
#     --lidar_rays 24 --lidar_range 0.2 ^
#     --uav_speed 0.06 --decision_period 1.0 --goal_threshold 1.0 ^
#     --step_penalty -0.02 ^
#     --progress_reward_scale 2.0 ^
#     --obstacle_collision_penalty 80 ^
#     --agent_collision_penalty 160 ^
#     --goal_reward 1500 ^
#     --timeout_penalty_scale 10 ^
#     --collision_radius 0.02 ^
#     --eval_freq 10000

# ========== 从 checkpoint 恢复训练 ==========
# python train_sb3_ppo_waypoint.py ^
#     --mode train ^
#     --resume_run_id 20260428_103800 ^
#     --resume_model_path sb3_models_waypoint\20260428_103800\checkpoints\uav_waypoint_ppo_50000_steps.zip ^
#     --total_timesteps 12000000

# ========== 评估/测试命令示例 ==========
#     python train_sb3_ppo_waypoint.py ^
#     --mode eval ^
#     --n_agents 10 ^
#     --max_steps 3000 ^
#     --device cpu ^
#     --run_id "" ^
#     --eval_model_path "" ^
#     --eval_gif_fps 10 ^
#     --eval_render_every 5 ^
#     --eval_capture_every 5 ^
#     --eval_history_stride 3 ^
#     --eval_terrain_stride 2 ^
#     --eval_pause 0.0 ^
#     --eval_render_mode False ^
#     --eval_deadlock_window 10 ^
#     --eval_deadlock_motion_epsilon 0.01 ^
#     --eval_deadlock_distance_epsilon 0.001

# ========== 指定 run_id 评估 ==========
# python train_sb3_ppo_waypoint.py ^
#     --mode eval ^
#     --run_id 20260428_103800 ^
#     --max_steps 5000 ^
#     --eval_render_mode True ^
#     --eval_pause 0.05
# '''

import argparse
import json
import os
import re

DEFAULT_TERRAIN_CSV = os.path.join("Envs", "jiangning_mountain_simplified_smoother.csv")
ICON_DIR = "icons"
UAV_ICON_PATH = os.path.join(ICON_DIR, "固定翼无人机.svg")
TASK_ICON_PATH = os.path.join(ICON_DIR, "旗子.svg")


def _parse_bool_arg(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def _extract_explicit_cli_dests(argv, parser):
    option_to_dest = {}
    for action in parser._actions:
        for option in action.option_strings:
            option_to_dest[option] = action.dest

    explicit_dests = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0]
        dest = option_to_dest.get(option)
        if dest:
            explicit_dests.add(dest)
    return explicit_dests


def _merge_args_from_config_json(args, parser, argv):
    config_path = getattr(args, "config_json", "")
    if not config_path:
        return args

    with open(config_path, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"config_json must contain a JSON object, got {type(loaded).__name__}")
    setattr(args, "_loaded_config_json", loaded)

    loaded_args = loaded.get("args")
    if isinstance(loaded_args, dict):
        merged = dict(loaded_args)
        for key, value in loaded.items():
            if key == "args":
                continue
            if key not in merged:
                merged[key] = value
        loaded = merged

    explicit_dests = _extract_explicit_cli_dests(argv, parser)
    explicit_dests.add("config_json")

    for key, value in loaded.items():
        if not hasattr(args, key):
            continue
        if key in explicit_dests:
            continue
        setattr(args, key, value)

    return args


def build_waypoint_env_kwargs(args_or_none=None, n_agents=5, max_steps=200):
    args = args_or_none
    terrain_csv_path = (
        getattr(args, "terrain_csv_path", DEFAULT_TERRAIN_CSV)
        if args is not None
        else DEFAULT_TERRAIN_CSV
    )
    return {
        "space_dim": (
            getattr(args, "space_x", 100.0),
            getattr(args, "space_y", 100.0),
            getattr(args, "space_z", 15.0),
        )
        if args is not None
        else (100.0, 100.0, 15.0),
        "n_agents": n_agents,
        "max_steps": max_steps,
        "render_mode": None,
        "obstacle_rule": getattr(args, "obstacle_rule", "terrain") if args is not None else "terrain",
        "num_obstacles": getattr(args, "num_obstacles", 0) if args is not None else 0,
        "hemisphere_fraction": getattr(args, "hemisphere_fraction", 0.5) if args is not None else 0.5,
        "obs_radius_range": (
            getattr(args, "obs_radius_min", 2.0),
            getattr(args, "obs_radius_max", 8.0),
        )
        if args is not None
        else (2.0, 8.0),
        "obs_height_range": (
            getattr(args, "obs_height_min", 10.0),
            getattr(args, "obs_height_max", 40.0),
        )
        if args is not None
        else (10.0, 40.0),
        "hemisphere_radius_range": (
            getattr(args, "hemisphere_radius_min", 4.0),
            getattr(args, "hemisphere_radius_max", 10.0),
        )
        if args is not None
        else (4.0, 10.0),
        "hemisphere_height_range": (
            getattr(args, "hemisphere_height_min", 10.0),
            getattr(args, "hemisphere_height_max", 10.0),
        )
        if args is not None
        else (10.0, 10.0),
        "terrain_enabled": getattr(args, "terrain_enabled", True) if args is not None else True,
        "terrain_source": getattr(args, "terrain_source", "csv") if args is not None else "csv",
        "terrain_csv_path": terrain_csv_path,
        "terrain_origin": (
            getattr(args, "terrain_origin_x", 0.0),
            getattr(args, "terrain_origin_y", 0.0),
        )
        if args is not None
        else (0.0, 0.0),
        "terrain_grid_resolution": getattr(args, "terrain_grid_resolution", 1.0)
        if args is not None
        else 1.0,
        "terrain_csv_target_x": getattr(args, "terrain_csv_target_x", None)
        if args is not None
        else None,
        "terrain_csv_target_y": getattr(args, "terrain_csv_target_y", None)
        if args is not None
        else None,
        "terrain_csv_target_z": getattr(args, "terrain_csv_target_z", None)
        if args is not None
        else None,
        "terrain_csv_z_scale": getattr(args, "terrain_csv_z_scale", 0.001)
        if args is not None
        else 0.001,
        "terrain_min_clearance": getattr(args, "terrain_min_clearance", 10.0)
        if args is not None
        else 10.0,
        "terrain_max_clearance": getattr(args, "terrain_max_clearance", 100.0)
        if args is not None
        else 100.0,
        "terrain_match_space_dim": getattr(args, "terrain_match_space_dim", True)
        if args is not None
        else True,
        "terrain_spawn_clearance": getattr(args, "terrain_spawn_clearance", 1.0)
        if args is not None
        else 1.0,
        "spawn_max_height": getattr(args, "spawn_max_height", None)
        if args is not None
        else None,
        "ground_target_clearance": getattr(args, "ground_target_clearance", 0.5)
        if args is not None
        else 0.5,
        "terrain_num_hemispheres": getattr(args, "terrain_num_hemispheres", 0)
        if args is not None
        else 0,
        "terrain_radius_range": (
            getattr(args, "terrain_radius_min", 250.0),
            getattr(args, "terrain_radius_max", 400.0),
        )
        if args is not None
        else (25.0, 40.0),
        "terrain_height_range": (
            getattr(args, "terrain_height_min", 10.0),
            getattr(args, "terrain_height_max", 10.0),
        )
        if args is not None
        else (10.0, 10.0),
        "uav_speed": getattr(args, "uav_speed", 0.06) if args is not None else 0.06,
        "decision_period": getattr(args, "decision_period", 1.0) if args is not None else 1.0,
        "lidar_rays": getattr(args, "lidar_rays", 24) if args is not None else 24,
        "lidar_range": getattr(args, "lidar_range", 0.2) if args is not None else 0.2,
        "lidar_step_size": getattr(args, "lidar_step_size", None) if args is not None else None,
        "goal_threshold": getattr(args, "goal_threshold", 1.0) if args is not None else 1.0,
        "step_penalty": getattr(args, "step_penalty", -0.001) if args is not None else -0.001,
        "progress_reward_scale": getattr(args, "progress_reward_scale", 1.0)
        if args is not None
        else 1.0,
        "obstacle_collision_penalty": getattr(args, "obstacle_collision_penalty", 3.0)
        if args is not None
        else 3.0,
        "agent_collision_penalty": getattr(args, "agent_collision_penalty", 3.0)
        if args is not None
        else 3.0,
        "goal_reward": getattr(args, "goal_reward", 30.0) if args is not None else 30.0,
        "timeout_penalty_scale": getattr(args, "timeout_penalty_scale", 2.0)
        if args is not None
        else 2.0,
        "collision_radius": getattr(args, "collision_radius", 2.0) if args is not None else 2.0,
        "near_goal_collision_free_radius": getattr(args, "near_goal_collision_free_radius", 1.0)
        if args is not None
        else 1.0,
        "hemisphere_exclusion_buffer": getattr(args, "hemisphere_exclusion_buffer", 5.0)
        if args is not None
        else 5.0,
        "avoid_mountain_basins": getattr(args, "avoid_mountain_basins", True)
        if args is not None
        else True,
        "basin_window_radius": getattr(args, "basin_window_radius", 4)
        if args is not None
        else 4,
        "basin_highland_threshold": getattr(args, "basin_highland_threshold", 20.0)
        if args is not None
        else 20.0,
        "basin_relief_threshold": getattr(args, "basin_relief_threshold", 3.0)
        if args is not None
        else 3.0,
        "basin_high_neighbor_ratio": getattr(args, "basin_high_neighbor_ratio", 0.35)
        if args is not None
        else 0.35,
    }


def add_waypoint_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config_json",
        type=str,
        default="",
        help="从保存的 config.json 恢复参数；命令行显式传入的参数会覆盖 JSON 中的值",
    )
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval"])
    parser.add_argument("--n_agents", type=int, default=10, help="训练/测试的无人机数量")
    parser.add_argument("--max_steps", type=int, default=3000, help="每回合最大步数")
    parser.add_argument("--model_dir", type=str, default=None, help="给定模型位置")
    parser.add_argument(
        "--eval_model_path",
        type=str,
        default="",
        help="评估模式下显式指定要加载的模型文件路径（例如某个 checkpoint zip）",
    )

    parser.add_argument("--space_x", type=float, default=100.0, help="环境 X 尺寸")
    parser.add_argument("--space_y", type=float, default=100.0, help="环境 Y 尺寸")
    parser.add_argument("--space_z", type=float, default=100.0, help="环境 Z 尺寸")  # km

    parser.add_argument(
        "--obstacle_rule",
        type=str,
        default="hybrid",
        choices=["primitives", "terrain", "hybrid"],
        help="障碍物规则",
    )
    parser.add_argument(
        "--num_obstacles",
        type=int,
        default=0,
        help="原始几何障碍数量，仅 primitives/hybrid 生效",
    )
    parser.add_argument("--eval_freq", type=float, default=10000, help="训练过程的验证频率")

    parser.add_argument("--hemisphere_fraction", type=float, default=0.5, help="半球障碍占比")
    parser.add_argument("--obs_radius_min", type=float, default=2.0, help="圆柱障碍最小半径")
    parser.add_argument("--obs_radius_max", type=float, default=8.0, help="圆柱障碍最大半径")
    parser.add_argument("--obs_height_min", type=float, default=10.0, help="圆柱障碍最小高度")
    parser.add_argument("--obs_height_max", type=float, default=40.0, help="圆柱障碍最大高度")
    parser.add_argument("--hemisphere_radius_min", type=float, default=4.0, help="半球障碍最小半径")
    parser.add_argument("--hemisphere_radius_max", type=float, default=10.0, help="半球障碍最大半径")
    parser.add_argument("--hemisphere_height_min", type=float, default=10.0, help="半球障碍最小高度")
    parser.add_argument("--hemisphere_height_max", type=float, default=10.0, help="半球障碍最大高度")
    parser.add_argument(
        "--terrain_enabled",
        type=lambda x: str(x).lower() in {"1", "true", "yes", "y"},
        default=True,
        help="是否启用地形障碍",
    )
    parser.add_argument(
        "--terrain_source",
        type=str,
        default="csv",
        choices=["procedural", "csv"],
        help="地形来源",
    )
    parser.add_argument(
        "--terrain_csv_path",
        type=str,
        default=DEFAULT_TERRAIN_CSV,
        help="CSV 高度图路径",
    )
    parser.add_argument(
        "--terrain_grid_resolution",
        type=float,
        default=1.0,
        help="CSV 栅格分辨率",
    )
    parser.add_argument(
        "--terrain_csv_target_x",
        type=float,
        default=None,
        help="将 CSV 地形重采样到目标 X 尺寸；不填则保持原始尺寸",
    )
    parser.add_argument(
        "--terrain_csv_target_y",
        type=float,
        default=None,
        help="将 CSV 地形重采样到目标 Y 尺寸；不填则保持原始尺寸",
    )
    parser.add_argument(
        "--terrain_csv_target_z",
        type=float,
        default=None,
        help="将 CSV 高度线性压缩到 0~目标 Z；不填则保持原始高度范围",
    )
    parser.add_argument(
        "--terrain_csv_z_scale",
        type=float,
        default=0.001,
        help="CSV 高度图 z 缩放因子；默认 0.001，表示将米换算为千米",
    )
    parser.add_argument("--terrain_origin_x", type=float, default=0.0, help="CSV 地形原点 X")
    parser.add_argument("--terrain_origin_y", type=float, default=0.0, help="CSV 地形原点 Y")
    parser.add_argument(
        "--terrain_min_clearance",
        type=float,
        default=0.01,
        help="最低离地高度",
    )
    parser.add_argument(
        "--terrain_max_clearance",
        type=float,
        default=1.0,
        help="最高离地高度",
    )
    parser.add_argument(
        "--terrain_match_space_dim",
        type=lambda x: str(x).lower() in {"1", "true", "yes", "y"},
        default=True,
        help="是否使用 CSV 地形尺寸覆盖空间尺寸",
    )
    parser.add_argument(
        "--terrain_spawn_clearance",
        type=float,
        default=0.1,
        help="起点采样离地余量",
    )
    parser.add_argument(
        "--spawn_max_height",
        type=float,
        default=None,
        help="起点采样高度上限（km）；默认不限制",
    )
    parser.add_argument(
        "--ground_target_clearance",
        type=float,
        default=0.5,
        help="目标点离地高度，默认 0.5 km（500 m）",
    )
    parser.add_argument(
        "--lidar_step_size",
        type=float,
        default=None,
        help="LiDAR 采样步长，不填则自动根据地形模式设置",
    )

    parser.add_argument("--lidar_rays", type=int, default=24, help="LiDAR 射线数量")
    parser.add_argument("--lidar_range", type=float, default=0.2, help="LiDAR 探测范围")

    parser.add_argument(
        "--terrain_num_hemispheres",
        type=int,
        default=0,
        help="叠加到地形上的随机半球数量",
    )
    parser.add_argument("--terrain_radius_min", type=float, default=5.0, help="随机半球最小半径")
    parser.add_argument("--terrain_radius_max", type=float, default=10.0, help="随机半球最大半径")
    parser.add_argument("--terrain_height_min", type=float, default=10.0, help="随机半球最小高度")
    parser.add_argument("--terrain_height_max", type=float, default=10.0, help="随机半球最大高度")

    parser.add_argument("--uav_speed", type=float, default=0.06, help="路点模型标称速度")
    parser.add_argument("--decision_period", type=float, default=1.0, help="单次决策周期，s")
    parser.add_argument("--goal_threshold", type=float, default=1.0, help="到达目标阈值")

    parser.add_argument("--step_penalty", type=float, default=-0.02, help="每步惩罚")
    parser.add_argument("--progress_reward_scale", type=float, default=2.0, help="进度奖励权重")
    parser.add_argument("--obstacle_collision_penalty", type=float, default=80, help="障碍碰撞惩罚")
    parser.add_argument("--agent_collision_penalty", type=float, default=160, help="机间碰撞惩罚")
    parser.add_argument("--goal_reward", type=float, default=1500, help="到达目标奖励")
    parser.add_argument("--timeout_penalty_scale", type=float, default=10, help="超时惩罚系数")

    parser.add_argument("--collision_radius", type=float, default=0.02, help="机间碰撞半径，km")

    parser.add_argument(
        "--hemisphere_exclusion_buffer",
        type=float,
        default=5.0,
        help="起点和目标点避开障碍物边缘的最小水平缓冲距离",
    )
    parser.add_argument(
        "--avoid_mountain_basins",
        type=lambda x: str(x).lower() in {"1", "true", "yes", "y"},
        default=True,
        help="是否避免在高海拔山地区域的低洼地带生成起点和目标点",
    )
    parser.add_argument(
        "--basin_window_radius",
        type=int,
        default=4,
        help="判定山区低洼地带时使用的局部窗口半径（栅格）",
    )
    parser.add_argument(
        "--basin_highland_threshold",
        type=float,
        default=20.0,
        help="局部平均高度超过该阈值时，区域被视为高海拔山地",
    )
    parser.add_argument(
        "--basin_relief_threshold",
        type=float,
        default=3.0,
        help="若局部最高点与当前位置高差超过该阈值，则视为低洼候选",
    )
    parser.add_argument(
        "--basin_high_neighbor_ratio",
        type=float,
        default=0.35,
        help="局部窗口内高于高海拔阈值的格点比例要求",
    )

    parser.add_argument(
        "--total_timesteps",
        type=int,
        default=8_000_000,
        help="训练总步数",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default="",
        help="评估模式下指定训练 run_id，不填则自动选择最新模型",
    )
    parser.add_argument(
        "--resume_run_id",
        type=str,
        default="",
        help="训练模式下恢复指定 run_id 的训练，日志和模型会继续写入该目录",
    )
    parser.add_argument(
        "--resume_model_path",
        type=str,
        default="",
        help="训练模式下从指定模型文件恢复训练；不填则在 resume_run_id 目录下自动查找",
    )

    parser.add_argument(
        "--eval_gif_fps",
        type=int,
        default=10,
        help="eval 导出 GIF 的帧率",
    )
    parser.add_argument(
        "--eval_render_every",
        type=int,
        default=5,
        help="eval 可视化每隔多少步刷新一次图像",
    )
    parser.add_argument(
        "--eval_capture_every",
        type=int,
        default=5,
        help="eval 每隔多少步抓取一帧写入 GIF",
    )
    parser.add_argument(
        "--eval_history_stride",
        type=int,
        default=3,
        help="eval 绘制轨迹时的下采样步长",
    )
    parser.add_argument(
        "--eval_terrain_stride",
        type=int,
        default=2,
        help="eval 绘制地形时的网格下采样步长",
    )
    parser.add_argument(
        "--eval_pause",
        type=float,
        default=0.0,
        help="eval 每次渲染后的暂停时长，0 表示尽快刷新",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PPO 训练/评估设备，例如 cpu、cuda、auto",
    )
    parser.add_argument(
        "--eval_render_mode",
        type=_parse_bool_arg,
        default=False,
        help="是否在 eval 回放阶段实时显示 matplotlib 窗口",
    )
    parser.add_argument(
        "--eval_deadlock_window",
        type=int,
        default=10,
        help="eval 死锁检测窗口长度",
    )
    parser.add_argument(
        "--eval_deadlock_motion_epsilon",
        type=float,
        default=0.01,
        help="eval 死锁检测的运动量阈值",
    )
    parser.add_argument(
        "--eval_deadlock_distance_epsilon",
        type=float,
        default=0.001,
        help="eval 死锁检测的剩余距离变化阈值",
    )
    parser.add_argument(
        "--near_goal_collision_free_radius",
        type=float,
        default=1.0,
        help="到达目标附近时用于判定无碰撞到达的半径阈值",
    )
