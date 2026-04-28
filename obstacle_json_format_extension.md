# 障碍物 JSON 格式扩展方案 —— 支持指定类型/半径/高度

## 1. 现状分析

### 1.1 当前 JSON 字段

```json
"obstacle_xy": [
    [44.0, 18.0],
    [42.0, 55.0]
]
```

只传入 `[x, y]`，**不包含类型、半径、高度**。

### 1.2 当前障碍物创建逻辑（两套独立实现）

| 位置 | 函数 | 行为 |
|---|---|---|
| `continuous_3d_waypoint_env_global_planner.py:234-250` | `_build_obstacles_from_xy()` | 总是 **CylinderObstacle**，radius/height 取 env 均值 |
| `test_waypoint_task_scenarios_common.py:2911-2938` | `build_obstacles_from_xy()` | 根据地形高度判断 Cylinder 或 Hemisphere，radius/height 从 args 随机 |

**问题**：用户无法精确控制障碍物的类型、半径、高度。

### 1.3 已存在的 Rich 格式支持

```json
"obstacles": [
    {"kind": "cylinder",   "x": 44.0, "y": 18.0, "radius": 3.0, "height": 10.0},
    {"kind": "hemisphere", "x": 42.0, "y": 55.0, "radius": 5.0, "height": 8.0, "z": 0.0}
]
```

env 内的 `_build_obstacles_from_payload()` 已解析此格式但 **test 链路未使用**。

---

## 2. 需要修改的文件

| # | 文件 | 操作 | 行数 |
|---|---|---|---|
| 1 | `scenario_A_collaborate.json` | `obstacle_xy` → `obstacles`，加 kind/radius/height | ~15 行 |
| 2 | `test_waypoint_task_scenarios_common.py` | **新增** `build_obstacles_from_payload()` | **+15 行** |
| 3 | `test_waypoint_task_scenarios_common.py` | 主场景设置处增加 `"obstacles"` 优先级分支 | **+5 行** |
| 4 | `test_waypoint_task_scenarios_common.py` | `_resolve_collaborative_obstacle_centers()` 兼容新格式 | **+5 行** |
| 5 | `test_waypoint_collaborative_tasks.py` | 同上 | **+5 行** |

**净增约 40-50 行，不涉及架构变动。**

---

## 3. 不需要改的文件

| 文件 | 原因 |
|---|---|
| `continuous_3d_waypoint_env_global_planner.py` | 已支持 rich 格式 |
| `continuous_3d_waypoint_env.py` | 不走 JSON 场景 |
| `train_sb3_ppo_waypoint*.py` | 训练不依赖此 JSON |

---

## 4. 核心改动点

### 4.1 JSON 格式

```json
"obstacles": [
    {"kind": "cylinder",   "x": 44.0, "y": 18.0, "radius": 4.0, "height": 20.0},
    {"kind": "hemisphere", "x": 42.0, "y": 55.0, "radius": 6.0, "height": 10.0, "z": 0.0}
]
```

### 4.2 test_waypoint_task_scenarios_common.py 新增函数

```python
def build_obstacles_from_payload(env, obstacle_payloads):
    obstacles = []
    for item in obstacle_payloads:
        kind = str(item.get("kind", item.get("type", ""))).lower()
        x, y = float(item["x"]), float(item["y"])
        radius, height = float(item["radius"]), float(item["height"])
        if "hemisphere" in kind:
            obs = EllipsoidalHemisphereObstacle(x, y, radius, height)
            obs.z = float(item.get("z", 0.0))
        else:
            obs = CylinderObstacle(x, y, radius, height)
        obstacles.append(obs)
    return obstacles
```

### 4.3 主场景设置处的优先级逻辑

```python
if "obstacles" in payload:
    env.obstacles = build_obstacles_from_payload(env, payload["obstacles"])
elif "obstacle_xy" in payload:
    env.obstacles = build_obstacles_from_xy(env, payload["obstacle_xy"], args)
else:
    # fallback 随机生成
    ...
```

### 4.4 _resolve_collaborative_obstacle_centers() 兼容

```python
obstacle_xy = payload.get("obstacle_xy", [])
obstacles_rich = payload.get("obstacles", [])
if obstacles_rich:
    centers = [np.array([item["x"], item["y"]], dtype=np.float32) for item in obstacles_rich]
elif obstacle_xy:
    centers = [np.array(item, dtype=np.float32) for item in obstacle_xy]
else:
    centers = []
```

---

## 5. 兼容性

| 场景 | 兼容 |
|---|---|
| 旧 JSON 只有 `obstacle_xy` | ✅ |
| 新 JSON 有 `obstacles` | ✅ |
| 同时有两者 | ✅ `obstacles` 优先 |
| 都没有 | ✅ fallback 随机生成 |
| 训练流程 | ✅ 不受影响 |
