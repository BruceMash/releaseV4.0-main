# 各文件新增与减少详细清单

## 文件 1: `train_sb3_ppo_waypoint.py`（3128 行 → 预计 ~2860 行）

### 删除（共 ~268 行）

| 行号范围 | 内容 | 行数 | 移入目标文件 |
|---|---|---|---|
| 47 | `DEFAULT_TERRAIN_CSV = ...` | 1 | `waypoint_params.py` |
| 48-50 | `ICON_DIR`, `UAV_ICON_PATH`, `TASK_ICON_PATH` | 3 | `waypoint_params.py` |
| 53-61 | `_parse_bool_arg(value)` | 9 | `waypoint_params.py` |
| 163-177 | `_extract_explicit_cli_dests(argv, parser)` | 15 | `waypoint_params.py` |
| 180-211 | `_merge_args_from_config_json(args, parser, argv)` | 32 | `waypoint_params.py` |
| 428-572 | `_build_waypoint_env_kwargs(args_or_none, n_agents, max_steps)` | 145 | `waypoint_params.py`（重命名为 `build_waypoint_env_kwargs`） |
| 2823-3122 | `__main__` 中的 `parser.add_argument(...)` 全部调用 | ~300 行 → 替换为 ~10 行 | `waypoint_params.py`（封装为 `add_waypoint_arguments`） |

### 新增（共 ~10 行）

| 位置 | 内容 | 行数 |
|---|---|---|
| 文件头部（约 line 46 后） | `from Configs.waypoint_params import add_waypoint_arguments, build_waypoint_env_kwargs, _merge_args_from_config_json, DEFAULT_TERRAIN_CSV` | 1 |
| `make_env` 函数（line 577） | 将 `_build_waypoint_env_kwargs` → `build_waypoint_env_kwargs` | 0（仅改名） |
| `train` 函数（line 2282） | 将 `_build_waypoint_env_kwargs` → `build_waypoint_env_kwargs` | 0（仅改名） |
| `evaluate` 函数（line 2396, 2600） | 将 `_build_waypoint_env_kwargs` → `build_waypoint_env_kwargs` | 0（仅改名） |
| `__main__` 部分（原 2823-3122） | 替换为：`from Configs.waypoint_params import ...; parser = ...; add_waypoint_arguments(parser); ...` | ~10 |

---

## 文件 2: `train_sb3_ppo_waypoint_global_planner.py`（387 行 → 预计 ~360 行）

### 删除（共 ~27 行）

| 行号范围 | 内容 | 行数 | 移入目标文件 |
|---|---|---|---|
| 23 | `DEFAULT_TERRAIN_CSV = ...` | 1 | `waypoint_global_planner_params.py` |
| 24 | `DEFAULT_EVAL_MODEL_PATH = ...` | 1 | `waypoint_global_planner_params.py` |
| 25 | `DEFAULT_OBSTACLES_PATH = ...` | 1 | `waypoint_global_planner_params.py` |
| 105-121 | `_build_global_planner_env_kwargs(args_or_none, n_agents, max_steps)` | 17 | `waypoint_global_planner_params.py`（重命名为 `build_global_planner_env_kwargs`） |
| 357-382 | `__main__` 中的 `parser.add_argument(...)` 全部调用 | ~26 行 → 替换为 ~5 行 | `waypoint_global_planner_params.py`（封装为 `add_global_planner_arguments`） |

### 新增（共 ~7 行）

| 位置 | 内容 | 行数 |
|---|---|---|
| 文件头部（约 line 1） | `from Configs.waypoint_global_planner_params import add_global_planner_arguments, build_global_planner_env_kwargs, DEFAULT_TERRAIN_CSV, DEFAULT_EVAL_MODEL_PATH, DEFAULT_OBSTACLES_PATH` | 1 |
| `make_env` 函数（line 124） | 将 `_build_global_planner_env_kwargs` → `build_global_planner_env_kwargs` | 0（仅改名） |
| `train` 函数（line 155） | 将 `_build_global_planner_env_kwargs` → `build_global_planner_env_kwargs` | 0（仅改名） |
| `evaluate` 函数（line 270） | 将 `_build_global_planner_env_kwargs` → `build_global_planner_env_kwargs` | 0（仅改名） |
| `__main__` 部分（原 356-387） | 替换为：`from Configs.waypoint_global_planner_params import ...; parser = ...; add_global_planner_arguments(parser); ...` | ~5 |
| 所有使用 `DEFAULT_*` 常量的地方 | 原来引用全局变量，现在通过 import 获得 | 0（仅改写引用来源） |

---

## 文件 3: `Configs/waypoint_params.py`（新增，~350 行）

### 新增全部内容

| 内容 | 行数估算 | 来源 |
|---|---|---|
| `import os, argparse` | 2 | 新建 |
| `DEFAULT_TERRAIN_CSV`, `ICON_DIR`, `UAV_ICON_PATH`, `TASK_ICON_PATH` | 4 | `train_sb3_ppo_waypoint.py:47-50` |
| `_parse_bool_arg(value)` | 9 | `train_sb3_ppo_waypoint.py:53-61` |
| `_extract_explicit_cli_dests(argv, parser)` | 15 | `train_sb3_ppo_waypoint.py:163-177` |
| `_merge_args_from_config_json(args, parser, argv)` | 32 | `train_sb3_ppo_waypoint.py:180-211` |
| `build_waypoint_env_kwargs(args, n_agents, max_steps)` | 145 | `train_sb3_ppo_waypoint.py:428-572`（去掉前导 `_`） |
| `add_waypoint_arguments(parser)` | ~150 | `train_sb3_ppo_waypoint.py:2823-3122` |

---

## 文件 4: `Configs/waypoint_global_planner_params.py`（新增，~50 行）

### 新增全部内容

| 内容 | 行数估算 | 来源 |
|---|---|---|
| `import os, argparse` | 2 | 新建 |
| `DEFAULT_TERRAIN_CSV`, `DEFAULT_EVAL_MODEL_PATH`, `DEFAULT_OBSTACLES_PATH` | 3 | `train_sb3_ppo_waypoint_global_planner.py:23-25` |
| `build_global_planner_env_kwargs(args, n_agents, max_steps)` | 17 | `train_sb3_ppo_waypoint_global_planner.py:105-121`（去掉前导 `_`） |
| `add_global_planner_arguments(parser)` | ~26 | `train_sb3_ppo_waypoint_global_planner.py:357-382` |

---

## 净变化汇总

| 文件 | 删除行数 | 新增行数 | 净变化 |
|---|---|---|---|
| `train_sb3_ppo_waypoint.py` | -268 | +10 | **-258 行** |
| `train_sb3_ppo_waypoint_global_planner.py` | -27 | +7 | **-20 行** |
| `Configs/waypoint_params.py` | 0 | +350 | **+350 行**（新文件） |
| `Configs/waypoint_global_planner_params.py` | 0 | +50 | **+50 行**（新文件） |
| **合计** | -295 | +417 | **+122 行净增** |
