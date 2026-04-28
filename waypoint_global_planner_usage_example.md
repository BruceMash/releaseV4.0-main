# `waypoint_global_planner_params.py` 调用示例

## 1. 修改后的 `train_sb3_ppo_waypoint_global_planner.py` 代码结构

### 文件头部（替换常量定义 + import）

```python
import argparse
import datetime
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import supersuit as ss

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import VecMonitor
from stable_baselines3.ppo import MlpPolicy

from Envs.continuous_3d_waypoint_env_global_planner import UAVWaypoint3DMAPFEnv

# ---- 替换原来的常量 + _build_global_planner_env_kwargs ----
from Configs.waypoint_global_planner_params import (
    add_global_planner_arguments,
    build_global_planner_env_kwargs,
    DEFAULT_TERRAIN_CSV,
    DEFAULT_EVAL_MODEL_PATH,
    DEFAULT_OBSTACLES_PATH,
)
```

### `make_env` 函数

```python
def make_env(n_agents=5, max_steps=200, args=None):
    env = UAVWaypoint3DMAPFEnv(
        **build_global_planner_env_kwargs(       # ← 去掉前导下划线
            args_or_none=args,
            n_agents=n_agents,
            max_steps=max_steps,
        )
    )
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=1, base_class="stable_baselines3")
    return env
```

### `train` 函数中的 kwargs 构建

```python
    config.update(
        build_global_planner_env_kwargs(          # ← 去掉前导下划线
            args_or_none=args,
            n_agents=args.n_agents,
            max_steps=args.max_steps,
        )
    )
```

### `evaluate` 函数中的 kwargs 构建

```python
    raw_env = UAVWaypoint3DMAPFEnv(
        **build_global_planner_env_kwargs(        # ← 去掉前导下划线
            args_or_none=args,
            n_agents=args.n_agents,
            max_steps=args.max_steps,
        )
    )
```

### `__main__` 部分（替换整个 argparse 块）

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Waypoint 3D UAV PPO 训练与评估脚本")
    add_global_planner_arguments(parser)           # ← 替换原来的一堆 add_argument
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    else:
        evaluate(args)
```

---

## 2. 命令行调用示例

### 2.1 训练

```bash
python train_sb3_ppo_waypoint_global_planner.py ^
    --mode train ^
    --n_agents 10 ^
    --max_steps 200 ^
    --total_timesteps 4000000 ^
    --scenario_json Configs\fixed_task_scenarios\scenario_A.json ^
    --terrain_enabled True ^
    --terrain_csv_path Envs\jiangning_mountain_simplified_smoother.csv
```

### 2.2 评估（自动选最新模型）

```bash
python train_sb3_ppo_waypoint_global_planner.py ^
    --mode eval ^
    --n_agents 10 ^
    --max_steps 200 ^
    --scenario_json Configs\fixed_task_scenarios\scenario_A.json ^
    --terrain_enabled True
```

### 2.3 评估（指定 run_id）

```bash
python train_sb3_ppo_waypoint_global_planner.py ^
    --mode eval ^
    --run_id 20260428_103800 ^
    --n_agents 10 ^
    --max_steps 500
```

### 2.4 评估（指定模型路径）

```bash
python train_sb3_ppo_waypoint_global_planner.py ^
    --mode eval ^
    --eval_model_path sb3_models_waypoint\model\best_model.zip ^
    --n_agents 10 ^
    --max_steps 200
```

---

## 3. `add_global_planner_arguments` 注册的全部参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--mode` | `"train"` | 训练/评估模式 |
| `--n_agents` | `10` | 无人机数量 |
| `--max_steps` | `200` | 每回合最大步数 |
| `--scenario_json` | `Configs/fixed_task_scenarios/scenario_A.json` | 障碍物与任务 JSON |
| `--terrain_enabled` | `True` | 是否启用 CSV 地形 |
| `--terrain_csv_path` | `Envs/jiangning_mountain_simplified_smoother.csv` | 地形 CSV 路径 |
| `--eval_model_path` | `sb3_models_waypoint/model/best_model.zip` | 评估模型路径 |
| `--total_timesteps` | `4000000` | 训练总步数 |
| `--run_id` | `""` | 指定评估的 run_id |
