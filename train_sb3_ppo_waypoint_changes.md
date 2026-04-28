# `train_sb3_ppo_waypoint.py` 修改清单

## 修改 1：文件顶部删除 + 添加 import

### 删除

| 行号 | 内容 | 行数 |
|---|---|---|
| 47 | `DEFAULT_TERRAIN_CSV = ...` | 1 |
| 48-50 | `ICON_DIR`, `UAV_ICON_PATH`, `TASK_ICON_PATH` | 3 |
| 53-61 | `_parse_bool_arg` 函数 | 9 |
| 163-177 | `_extract_explicit_cli_dests` 函数 | 15 |
| 180-211 | `_merge_args_from_config_json` 函数 | 32 |
| 428-572 | `_build_waypoint_env_kwargs` 函数 | 145 |

共删除 **205 行**。

### 在第 45 行后（`from Envs.terrain_heightmap import CSVTerrainMap` 之后）添加：

```python
from Configs.waypoint_params import (
    add_waypoint_arguments,
    build_waypoint_env_kwargs,
    _merge_args_from_config_json,
    DEFAULT_TERRAIN_CSV,
)
```

---

## 修改 2：`make_env` 函数（第 577 行）

**当前：**
```python
        **_build_waypoint_env_kwargs(args_or_none=args, n_agents=n_agents, max_steps=max_steps)
```

**改为：**
```python
        **build_waypoint_env_kwargs(args_or_none=args, n_agents=n_agents, max_steps=max_steps)
```

---

## 修改 3：`train` 函数（第 2282 行）

**当前：**
```python
    config.update(_build_waypoint_env_kwargs(args_or_none=args, n_agents=args.n_agents, max_steps=args.max_steps))
```

**改为：**
```python
    config.update(build_waypoint_env_kwargs(args_or_none=args, n_agents=args.n_agents, max_steps=args.max_steps))
```

---

## 修改 4：第一个 `evaluate` 函数（第 2396 行）

**当前：**
```python
    raw_env = UAVWaypoint3DMAPFEnv(
        **_build_waypoint_env_kwargs(
```

**改为：**
```python
    raw_env = UAVWaypoint3DMAPFEnv(
        **build_waypoint_env_kwargs(
```

---

## 修改 5：第二个 `evaluate` 函数（第 2600 行）

**当前：**
```python
    raw_env = UAVWaypoint3DMAPFEnv(
        **_build_waypoint_env_kwargs(
```

**改为：**
```python
    raw_env = UAVWaypoint3DMAPFEnv(
        **build_waypoint_env_kwargs(
```

---

## 修改 6：`__main__` 部分（第 2823-3128 行）

**删除第 2823-3128 行全部内容**（原 argparse 参数定义 + 主逻辑），替换为：

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Waypoint 3D UAV PPO 训练与评估脚本")
    add_waypoint_arguments(parser)
    args = parser.parse_args()
    args = _merge_args_from_config_json(args, parser, sys.argv[1:])

    if args.mode == "train":
        train(args)
    else:
        evaluate(args)
```
