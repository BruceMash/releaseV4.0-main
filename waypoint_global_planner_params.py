# """
# ⚠️ 此为训练参数配置文件，不是训练脚本，对应 train_sb3_ppo_waypoint_global_planner.py

# ========== 训练命令示例 ==========
# python train_sb3_ppo_waypoint_global_planner.py ^
#     --mode train ^
#     --n_agents 10 ^
#     --max_steps 200 ^
#     --total_timesteps 4000000 ^
#     --terrain_enabled True ^
#     --terrain_csv_path Envs\jiangning_mountain_simplified_smoother.csv

# ========== 评估/测试命令示例（自动选最新模型）==========
# python train_sb3_ppo_waypoint_global_planner.py ^
#     --mode eval ^
#     --n_agents 10 ^
#     --max_steps 200 ^
#     --scenario_json Configs\fixed_task_scenarios\scenario_A.json

# ========== 评估（指定 run_id）==========
# python train_sb3_ppo_waypoint_global_planner.py ^
#     --mode eval ^
#     --run_id 20260428_103800 ^
#     --n_agents 10 ^
#     --max_steps 500

# ========== 评估（指定模型路径）==========
# python train_sb3_ppo_waypoint_global_planner.py ^
#     --mode eval ^
#     --eval_model_path sb3_models_waypoint\model\best_model.zip ^
#     --n_agents 10 ^
#     --max_steps 200
# """

import argparse
import os

DEFAULT_TERRAIN_CSV = os.path.join("Envs", "jiangning_mountain_simplified_smoother.csv")
DEFAULT_EVAL_MODEL_PATH = os.path.join("sb3_models_waypoint_global", "model", "best_model.zip")
DEFAULT_OBSTACLES_PATH = os.path.join("Configs", "fixed_task_scenarios", "scenario_A.json")


def add_global_planner_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval"])
    parser.add_argument("--n_agents", type=int, default=10, help="训练/测试的无人机数量")
    parser.add_argument("--max_steps", type=int, default=200, help="每回合最大步数")
    parser.add_argument("--scenario_json", type=str, default=DEFAULT_OBSTACLES_PATH,
                        help="读取固定起始点和障碍物配置的 JSON 路径")
    parser.add_argument("--terrain_enabled",
                        type=lambda x: str(x).lower() in {"1", "true", "yes", "y"},
                        default=True, help="是否启用 CSV 高度图地形")
    parser.add_argument("--terrain_csv_path", type=str, default=DEFAULT_TERRAIN_CSV,
                        help="高度图 CSV 路径")
    parser.add_argument("--eval_model_path", type=str, default=DEFAULT_EVAL_MODEL_PATH,
                        help="评估时优先加载的模型路径")
    parser.add_argument("--total_timesteps", type=int, default=4_000_000, help="训练总步数")
    parser.add_argument("--run_id", type=str, default="",
                        help="评估模式下指定训练 run_id，不填则自动选择最新模型目录")


def build_global_planner_env_kwargs(args_or_none=None, n_agents=5, max_steps=200):
    args = args_or_none
    return {
        "space_dim": (100.0, 100.0, 50.0),
        "n_agents": int(n_agents),
        "max_steps": int(max_steps),
        "num_obstacles": 3,
        "render_mode": None,
        "scenario_json": getattr(args, "scenario_json", DEFAULT_OBSTACLES_PATH)
        if args is not None
        else DEFAULT_OBSTACLES_PATH,
        "terrain_enabled": getattr(args, "terrain_enabled", True) if args is not None else True,
        "terrain_csv_path": getattr(args, "terrain_csv_path", DEFAULT_TERRAIN_CSV)
        if args is not None
        else DEFAULT_TERRAIN_CSV,
        "terrain_z_scale": 0.001,
    }
