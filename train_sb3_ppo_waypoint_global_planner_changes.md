# `train_sb3_ppo_waypoint_global_planner.py` 修改清单

## 修改 1：文件顶部删除 + 添加 import

### 删除

| 行号 | 内容 | 行数 |
|---|---|---|
| 23-25 | `DEFAULT_TERRAIN_CSV`, `DEFAULT_EVAL_MODEL_PATH`, `DEFAULT_OBSTACLES_PATH` | 3 |
| 105-121 | `_build_global_planner_env_kwargs` 函数 | 17 |

共删除 **20 行**。

### 在第 21 行后（`from Envs... import UAVWaypoint3DMAPFEnv` 之后）添加：

```python
from Configs.waypoint_global_planner_params import (
    add_global_planner_arguments,
    build_global_planner_env_kwargs,
    DEFAULT_TERRAIN_CSV,
    DEFAULT_EVAL_MODEL_PATH,
    DEFAULT_OBSTACLES_PATH,
)
```

---

## 修改 2：`make_env` 函数（第 126 行）

**当前：**
```python
        **_build_global_planner_env_kwargs(
```

**改为：**
```python
        **build_global_planner_env_kwargs(
```

---

## 修改 3：`train` 函数（第 156 行）

**当前：**
```python
        _build_global_planner_env_kwargs(
```

**改为：**
```python
        build_global_planner_env_kwargs(
```

---

## 修改 4：`evaluate` 函数（第 270 行）

**当前：**
```python
        **_build_global_planner_env_kwargs(
```

**改为：**
```python
        **build_global_planner_env_kwargs(
```

---

## 修改 5：`__main__` 部分（第 356-387 行）

**删除第 356-387 行全部内容**（原 argparse 参数定义 + 主逻辑），替换为：

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Waypoint 3D UAV PPO 训练与评估脚本")
    add_global_planner_arguments(parser)
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    else:
        evaluate(args)
```
