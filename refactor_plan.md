# 参数整理重构方案

## 目标

将 `train_sb3_ppo_waypoint.py` 和 `train_sb3_ppo_waypoint_global_planner.py` 中的参数定义、env kwargs 构建逻辑、常量和辅助函数提取到两个独立的参数文件中，保持训练脚本的 argparse 形式不变。

---

## 文件变更清单

| 操作 | 文件 |
|---|---|
| 创建 | `Configs/waypoint_params.py` |
| 创建 | `Configs/waypoint_global_planner_params.py` |
| 修改 | `train_sb3_ppo_waypoint.py` |
| 修改 | `train_sb3_ppo_waypoint_global_planner.py` |

---

## 1. 创建 `Configs/waypoint_params.py`

### 1.1 常量（从 `train_sb3_ppo_waypoint.py:47-50` 移入）

```python
DEFAULT_TERRAIN_CSV = os.path.join("Envs", "jiangning_mountain_simplified_smoother.csv")
ICON_DIR = "icons"
UAV_ICON_PATH = os.path.join(ICON_DIR, "固定翼无人机.svg")
TASK_ICON_PATH = os.path.join(ICON_DIR, "旗子.svg")
```

### 1.2 辅助函数（从 `train_sb3_ppo_waypoint.py:53-211` 移入）

- `_parse_bool_arg(value)` — 布尔值解析
- `_extract_explicit_cli_dests(argv, parser)` — 提取 CLI 显式传参的 dest
- `_merge_args_from_config_json(args, parser, argv)` — JSON 配置合并逻辑

### 1.3 `add_waypoint_arguments(parser)` 函数

将 `train_sb3_ppo_waypoint.py:2823-3122` 的全部 `parser.add_argument(...)` 调用封装到此函数中。结构如下：

```python
def add_waypoint_arguments(parser: argparse.ArgumentParser) -> None:
    # --- Mode & Basic ---
    parser.add_argument("--config_json", type=str, default="", ...)
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval"])
    parser.add_argument("--n_agents", type=int, default=10, ...)
    parser.add_argument("--max_steps", type=int, default=3000, ...)
    parser.add_argument("--model_dir", type=str, default=None, ...)
    parser.add_argument("--eval_model_path", type=str, default="", ...)

    # --- Space ---
    parser.add_argument("--space_x", type=float, default=100.0, ...)
    parser.add_argument("--space_y", type=float, default=100.0, ...)
    parser.add_argument("--space_z", type=float, default=100.0, ...)

    # --- Obstacle ---
    parser.add_argument("--obstacle_rule", type=str, default="terrain", choices=["primitives", "terrain", "hybrid"], ...)
    parser.add_argument("--num_obstacles", type=int, default=0, ...)
    parser.add_argument("--hemisphere_fraction", type=float, default=0.5, ...)
    parser.add_argument("--obs_radius_min", type=float, default=2.0, ...)
    parser.add_argument("--obs_radius_max", type=float, default=8.0, ...)
    parser.add_argument("--obs_height_min", type=float, default=10.0, ...)
    parser.add_argument("--obs_height_max", type=float, default=40.0, ...)
    parser.add_argument("--hemisphere_radius_min", type=float, default=4.0, ...)
    parser.add_argument("--hemisphere_radius_max", type=float, default=10.0, ...)
    parser.add_argument("--hemisphere_height_min", type=float, default=10.0, ...)
    parser.add_argument("--hemisphere_height_max", type=float, default=10.0, ...)

    # --- Terrain ---
    parser.add_argument("--terrain_enabled", type=lambda x: str(x).lower() in {"1", "true", "yes", "y"}, default=True, ...)
    parser.add_argument("--terrain_source", type=str, default="csv", choices=["procedural", "csv"], ...)
    parser.add_argument("--terrain_csv_path", type=str, default=DEFAULT_TERRAIN_CSV, ...)
    parser.add_argument("--terrain_grid_resolution", type=float, default=1.0, ...)
    parser.add_argument("--terrain_csv_target_x", type=float, default=None, ...)
    parser.add_argument("--terrain_csv_target_y", type=float, default=None, ...)
    parser.add_argument("--terrain_csv_target_z", type=float, default=None, ...)
    parser.add_argument("--terrain_csv_z_scale", type=float, default=0.001, ...)
    parser.add_argument("--terrain_origin_x", type=float, default=0.0, ...)
    parser.add_argument("--terrain_origin_y", type=float, default=0.0, ...)
    parser.add_argument("--terrain_min_clearance", type=float, default=0.01, ...)
    parser.add_argument("--terrain_max_clearance", type=float, default=1.0, ...)
    parser.add_argument("--terrain_match_space_dim", type=lambda x: ..., default=True, ...)
    parser.add_argument("--terrain_spawn_clearance", type=float, default=0.1, ...)
    parser.add_argument("--spawn_max_height", type=float, default=30.0, ...)
    parser.add_argument("--ground_target_clearance", type=float, default=0.5, ...)
    parser.add_argument("--terrain_num_hemispheres", type=int, default=0, ...)
    parser.add_argument("--terrain_radius_min", type=float, default=5.0, ...)
    parser.add_argument("--terrain_radius_max", type=float, default=10.0, ...)
    parser.add_argument("--terrain_height_min", type=float, default=10.0, ...)
    parser.add_argument("--terrain_height_max", type=float, default=10.0, ...)

    # --- LiDAR ---
    parser.add_argument("--lidar_rays", type=int, default=24, ...)
    parser.add_argument("--lidar_range", type=float, default=0.2, ...)
    parser.add_argument("--lidar_step_size", type=float, default=None, ...)

    # --- UAV Dynamics ---
    parser.add_argument("--uav_speed", type=float, default=0.06, ...)
    parser.add_argument("--decision_period", type=float, default=1.0, ...)
    parser.add_argument("--goal_threshold", type=float, default=1.0, ...)

    # --- Reward ---
    parser.add_argument("--step_penalty", type=float, default=-0.02, ...)
    parser.add_argument("--progress_reward_scale", type=float, default=2.0, ...)
    parser.add_argument("--obstacle_collision_penalty", type=float, default=80, ...)
    parser.add_argument("--agent_collision_penalty", type=float, default=160, ...)
    parser.add_argument("--goal_reward", type=float, default=1500, ...)
    parser.add_argument("--timeout_penalty_scale", type=float, default=10, ...)
    parser.add_argument("--collision_radius", type=float, default=0.02, ...)
    parser.add_argument("--hemisphere_exclusion_buffer", type=float, default=5.0, ...)

    # --- Basin Avoidance ---
    parser.add_argument("--avoid_mountain_basins", type=lambda x: ..., default=True, ...)
    parser.add_argument("--basin_window_radius", type=int, default=4, ...)
    parser.add_argument("--basin_highland_threshold", type=float, default=20.0, ...)
    parser.add_argument("--basin_relief_threshold", type=float, default=3.0, ...)
    parser.add_argument("--basin_high_neighbor_ratio", type=float, default=0.35, ...)

    # --- Training Control ---
    parser.add_argument("--eval_freq", type=float, default=10000, ...)
    parser.add_argument("--total_timesteps", type=int, default=8_000_000, ...)
    parser.add_argument("--run_id", type=str, default="", ...)
    parser.add_argument("--resume_run_id", type=str, default="", ...)
    parser.add_argument("--resume_model_path", type=str, default="", ...)

    # --- Eval ---
    parser.add_argument("--eval_gif_fps", type=int, default=10, ...)
    parser.add_argument("--eval_render_every", type=int, default=5, ...)
    parser.add_argument("--eval_capture_every", type=int, default=5, ...)
    parser.add_argument("--eval_history_stride", type=int, default=3, ...)
    parser.add_argument("--eval_terrain_stride", type=int, default=2, ...)
    parser.add_argument("--eval_pause", type=float, default=0.0, ...)
    parser.add_argument("--device", type=str, default="cpu", ...)
    parser.add_argument("--eval_render_mode", type=_parse_bool_arg, default=False, ...)
    parser.add_argument("--eval_deadlock_window", type=int, default=10, ...)
    parser.add_argument("--eval_deadlock_motion_epsilon", type=float, default=0.01, ...)
    parser.add_argument("--eval_deadlock_distance_epsilon", type=float, default=0.001, ...)
```

### 1.4 `build_waypoint_env_kwargs(args, n_agents, max_steps)` 函数

从 `train_sb3_ppo_waypoint.py:428-572` 移入，签名和逻辑不变。

> **注意**：当前 `_build_waypoint_env_kwargs` 中有两个默认值与 argparse 不一致，建议统一：
> - `near_goal_collision_free_radius`（默认 1.0）— 在 kwargs 中存在但 argparse 中缺失，需补充到 `add_waypoint_arguments()`
> - `terrain_radius_min/max`：kwargs 中 args=None 时默认 `(25.0, 40.0)`，但 argparse 中默认 `(5.0, 10.0)`，需确认哪个是正确的

---

## 2. 创建 `Configs/waypoint_global_planner_params.py`

### 2.1 常量（从 `train_sb3_ppo_waypoint_global_planner.py:23-25` 移入）

```python
DEFAULT_TERRAIN_CSV = os.path.join("Envs", "jiangning_mountain_simplified_smoother.csv")
DEFAULT_EVAL_MODEL_PATH = os.path.join("sb3_models_waypoint", "model", "best_model.zip")
DEFAULT_OBSTACLES_PATH = os.path.join("Configs", "fixed_task_scenarios", "scenario_A.json")
```

### 2.2 `add_global_planner_arguments(parser)` 函数

```python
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
```

### 2.3 `build_global_planner_env_kwargs(args, n_agents, max_steps)` 函数

从 `train_sb3_ppo_waypoint_global_planner.py:105-121` 移入，签名和逻辑不变。

---

## 3. 修改 `train_sb3_ppo_waypoint.py`

### 3.1 文件头部变更

**移除**以下不再需要的 import：
- 不需要移除额外 import（argparse/json/re/sys 等在训练函数中仍可能用到）

**移除**以下定义（已移入参数文件）：
- `DEFAULT_TERRAIN_CSV` (line 47)
- `ICON_DIR`, `UAV_ICON_PATH`, `TASK_ICON_PATH` (lines 48-50)
- `_parse_bool_arg` (lines 53-61)
- `_extract_explicit_cli_dests` (lines 163-177)
- `_merge_args_from_config_json` (lines 180-211)
- `_build_waypoint_env_kwargs` (lines 428-572)

### 3.2 文件头部新增 import

```python
from Configs.waypoint_params import (
    add_waypoint_arguments,
    build_waypoint_env_kwargs,
    _merge_args_from_config_json,
    DEFAULT_TERRAIN_CSV,
)
```

### 3.3 修改 `make_env` 函数

将 `_build_waypoint_env_kwargs` 替换为 `build_waypoint_env_kwargs`：

```python
def make_env(n_agents=5, max_steps=200, args=None):
    env = UAVWaypoint3DMAPFEnv(
        **build_waypoint_env_kwargs(args_or_none=args, n_agents=n_agents, max_steps=max_steps)
    )
    ...
```

### 3.4 修改 `train` 函数

将 `_build_waypoint_env_kwargs` 替换为 `build_waypoint_env_kwargs`（line 2282）。

### 3.5 替换 `__main__` 部分（lines 2823-3128）

```python
if __name__ == "__main__":
    from Configs.waypoint_params import add_waypoint_arguments, _merge_args_from_config_json

    parser = argparse.ArgumentParser(description="Waypoint 3D UAV PPO 训练与评估脚本")
    add_waypoint_arguments(parser)
    args = parser.parse_args()
    args = _merge_args_from_config_json(args, parser, sys.argv[1:])

    if args.mode == "train":
        train(args)
    else:
        evaluate(args)
```

---

## 4. 修改 `train_sb3_ppo_waypoint_global_planner.py`

### 4.1 文件头部变更

**移除**以下定义：
- `DEFAULT_TERRAIN_CSV` (line 23)
- `DEFAULT_EVAL_MODEL_PATH` (line 24)
- `DEFAULT_OBSTACLES_PATH` (line 25)

**新增 import**：

```python
from Configs.waypoint_global_planner_params import (
    add_global_planner_arguments,
    build_global_planner_env_kwargs,
    DEFAULT_TERRAIN_CSV,
    DEFAULT_EVAL_MODEL_PATH,
    DEFAULT_OBSTACLES_PATH,
)
```

### 4.2 修改 `make_env` 函数

将 `_build_global_planner_env_kwargs` 替换为 `build_global_planner_env_kwargs`。

### 4.3 修改 `train` 函数

将 `_build_global_planner_env_kwargs` 替换为 `build_global_planner_env_kwargs`。

### 4.4 修改 `_resolve_eval_model_path` 和 `evaluate` 函数

将 `DEFAULT_EVAL_MODEL_PATH` 的引用更新为从参数文件导入。

### 4.5 替换 `__main__` 部分（lines 356-387）

```python
if __name__ == "__main__":
    from Configs.waypoint_global_planner_params import add_global_planner_arguments

    parser = argparse.ArgumentParser(description="Waypoint 3D UAV PPO 训练与评估脚本")
    add_global_planner_arguments(parser)
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    else:
        evaluate(args)
```

---

## 5. 改动汇总

| 文件 | 增减行数估算 | 说明 |
|---|---|---|
| `Configs/waypoint_params.py` | **+350 行** | 新增参数文件 |
| `Configs/waypoint_global_planner_params.py` | **+50 行** | 新增参数文件 |
| `train_sb3_ppo_waypoint.py` | **-260 行** | 移除参数定义、辅助函数、env_kwargs 构建 |
| `train_sb3_ppo_waypoint_global_planner.py` | **-25 行** | 移除参数定义、env_kwargs 构建 |

净减少约 **+115 行**（新增 400 行，移除 285 行），但训练脚本的维护复杂度大幅降低。

---

## 6. 注意事项

1. **`near_goal_collision_free_radius`** 在 `_build_waypoint_env_kwargs` 中有默认值 1.0，但在 argparser 中缺失。提取时建议在 `add_waypoint_arguments()` 中补充此项。
2. **`terrain_radius_min/max` 默认值不一致**：kwargs 中 args=None 时默认 `(25.0, 40.0)`，argparse 中默认 `(5.0, 10.0)`。需确认为 bug 还是有意为之。
3. **`hemisphere_height_min/max`** 在 kwargs 中 args=None 时默认 `(10.0, 10.0)`，与 argparse 一致，无需处理。
4. **`_uses_raw_csv_heightmap_z`** 函数在 `train_sb3_ppo_waypoint.py` 中被 `_plot_waypoint_env` 使用，不是参数相关代码，保留在原文件。
