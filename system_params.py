"""
system_params.py
- 全局参数统一配置文件
- 修改本文件中的参数值即可调整整个系统的行为
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict

# ============================================================
# 0. 任务分配的设备与随机种子（调试时使用）
# ============================================================
DEVICE: str = "cpu"  # 计算设备 ['cuda' | 'cpu']，对接端建议统一用cpu避免兼容性问题
RANDOM_SEED: int = 42  # 随机种子 [无量纲]，范围：0~9999，用于复现实验结果

# ============================================================
# 1. 场景/地图参数
# ============================================================
MAP_SIZE_X: float = 100e3  # X方向地图边长 [m]，经验范围：50e3 ~ 200e3 (50~200km)
MAP_SIZE_Y: float = 100e3  # Y方向地图边长 [m]，经验范围：50e3 ~ 200e3
MAP_HEIGHT: float = 100e3  # 最大飞行高度 [m]，经验范围：10e3 ~ 150e3

COORD_SCALE: float = 1000.0  # 坐标单位转换系数 [无量纲]，scenario_json中坐标为km，需转为m（×1000）

# 地形模式
USE_REAL_TERRAIN: bool = False  # 是否使用真实CSV地形 [bool]，False=使用100km×100km模拟地形
TERRAIN_CSV_PATH: str = '江宁.csv'  # 真实地形CSV文件路径 [字符串]，仅在USE_REAL_TERRAIN=True时生效

# ============================================================
# 2. 平台参数
# ============================================================
N_PLATFORMS: int = 10  # 平台数量 [无量纲]，经验范围：8~12（申请书指标：10个平台）

# 平台类型分配比例（总和必须=100%）
PLATFORM_TYPE_RATIO: Dict[str, float] = {
    '侦察': 0.30,    # 30% 侦察平台
    '打击': 0.20,    # 20% 打击平台
    '察打一体': 0.50  # 50% 察打一体平台
}

# 平台默认性能参数（按类型）
PLATFORM_DEFAULT_MAX_RANGE: Dict[str, float] = {
    '侦察': 150e3,     # 最大航程 [m]，侦察平台通常航程较短
    '打击': 200e3,     # 最大航程 [m]，打击平台航程最长
    '察打一体': 180e3   # 最大航程 [m]，中等航程
}
PLATFORM_DEFAULT_SPEED: Dict[str, float] = {
    '侦察': 300.0,     # 飞行速度 [m/s]，侦察平台速度最快
    '打击': 250.0,     # 飞行速度 [m/s]
    '察打一体': 280.0   # 飞行速度 [m/s]
}
PLATFORM_DEFAULT_PAYLOAD: Dict[str, int] = {
    '侦察': 4,         # 最大任务载荷 [无量纲，任务容量计数]
    '打击': 6,         # 最大任务载荷 [无量纲]
    '察打一体': 5       # 最大任务载荷 [无量纲]
}

# ============================================================
# 3. 目标参数
# ============================================================
N_GEO_TARGETS: int = 16  # 地理目标数量 [无量纲]，经验范围：14~18（申请书指标：16个目标）
# 注意：内部节点数 = 侦察目标×1 + 察打一体目标×2，通常为 6 + 10×2 = 26

# 目标类型分配比例（总和必须=100%）
TARGET_TYPE_RATIO: Dict[str, float] = {
    '侦察': 0.40,      # 40% 纯侦察目标
    '察打一体': 0.60    # 60% 察打一体目标（含侦察+打击两个内部节点）
}

# 目标默认属性
TARGET_DEFAULT_TIME_WIN_START: float = 0.0    # 时间窗口起始 [s]，默认0秒开始
TARGET_DEFAULT_TIME_WIN_END: float = 1000.0   # 时间窗口结束 [s]，默认1000秒
TARGET_DEFAULT_REQ_PAYLOAD_RECON: int = 1     # 侦察任务所需载荷 [无量纲]
TARGET_DEFAULT_REQ_PAYLOAD_STRIKE: int = 2    # 打击任务所需载荷 [无量纲]
TARGET_DEFAULT_VALUE_RECON: float = 0.5       # 侦察任务基础价值 [无量纲，0~1]
TARGET_DEFAULT_VALUE_MULTI: float = 0.8       # 察打一体任务基础价值 [无量纲，0~1]

# ============================================================
# 4. 网络维度参数（GNN + MASAC）
# ============================================================
PLATFORM_DIM: int = 11  # 平台状态向量维度 [无量纲]，固定编码：
# pos(3) + payload(1) + fuel(1) + type_onehot(4) + n_tasks(1) + avail(1) = 11
TARGET_DIM: int = 16    # 目标状态向量维度 [无量纲]，固定编码：
# pos(3) + threat(1) + value(1) + time_win(2) + req_payload(1) + type_onehot(3) + flags(5) = 16
HIDDEN_DIM: int = 256   # GNN隐藏层维度 [无量纲]，经验范围：128~512（显存允许时越大拟合能力越强）

# ACTION_DIM 由程序动态计算：N_INTERNAL_TARGETS + 1 (idle动作)，初始默认值如下
ACTION_DIM_BASE: int = 17  # 基础动作维度 [无量纲]，= N_GEO_TARGETS(16) + 1，实际运行时动态调整

# ============================================================
# 5. MASAC 算法参数
# ============================================================
GAMMA: float = 0.99         # 折扣因子 [0~1]，经验范围：0.95~0.999
TAU: float = 0.005          # 软更新系数 [0~1]，经验范围：0.001~0.01（越小越稳定，收敛越慢）
LR_ACTOR: float = 3e-4      # Actor学习率 [无量纲]，经验范围：1e-5 ~ 1e-3
LR_CRITIC: float = 3e-4     # Critic学习率 [无量纲]，经验范围：1e-5 ~ 1e-3
BUFFER_SIZE: int = 500000   # 经验回放缓冲区容量 [条]，经验范围：100000~1000000
BATCH_SIZE: int = 128       # 训练批次大小 [条]，经验范围：64~512（受显存限制）

# ============================================================
# 6. 训练控制参数
# ============================================================
MAX_EPISODES: int = 3000    # 最大训练回合数 [回合]，经验范围：200~10000
MAX_STEPS: int = 1          # 每回合最大步数 [步]，任务分配通常单步决策，范围：1~5
WARMUP_STEPS: int = 200     # 预热步数 [步]，经验范围：100~1000（需 > BATCH_SIZE）
UPDATE_INTERVAL: int = 1    # 网络更新间隔 [步]，经验范围：1~10（1表示每步都更新）

# ============================================================
# 7. 探索率衰减参数 (Epsilon-Greedy)
# ============================================================
EPSILON_START: float = 0.7      # 初始探索率 [0~1]，经验范围：0.5~1.0
EPSILON_END: float = 0.35       # 最小探索率 [0~1]，经验范围：0.05~0.5
EPSILON_DECAY: float = 0.998    # 探索率衰减系数 [0~1]，经验范围：0.99~0.9999（越接近1衰减越慢）
PARAM_NOISE_SCALE: float = 0.07  # 参数噪声强度 [无量纲]，经验范围：0.01~0.2（重启探索时使用）
ACTION_NOISE_TEMP: float = 1.5   # 动作选择温度 [无量纲]，经验范围：0.5~3.0（越大分布越均匀，越随机）

# 探索重启机制
EXPLORATION_RESTART_EVERY: int = 600  # 探索重启周期 [回合]，经验范围：300~1000
RESTART_EPSILON: float = 0.5          # 重启后初始探索率 [0~1]，经验范围：0.3~0.8

# ============================================================
# 8. 约束惩罚参数（硬约束，数值越大惩罚越重）
# ============================================================
PENALTY_TEMPORAL: float = 100.0       # 时序违反惩罚系数 [无量纲]，经验范围：50~500
REWARD_TEMPORAL: float = 10.0         # 时序满足奖励系数 [无量纲]，经验范围：5~50
PENALTY_DUPLICATE: float = 500.0      # 重复分配惩罚 [无量纲]，经验范围：100~1000
PENALTY_DUPLICATE_EXP: float = 2.0    # 重复分配惩罚指数 [无量纲]，经验范围：1.0~3.0
PENALTY_CAPABILITY: float = 50.0      # 能力不匹配惩罚 [无量纲]，经验范围：10~200
PENALTY_PAYLOAD: float = 30.0         # 载荷不足惩罚 [无量纲]，经验范围：10~100
PENALTY_RANGE: float = 40.0           # 航程超限惩罚 [无量纲]，经验范围：10~100

# ============================================================
# 9. 奖励缩放与裁剪参数（数值稳定性）
# ============================================================
REWARD_SCALE: float = 10.0      # 奖励缩放因子 [无量纲]，经验范围：1~50
REWARD_MAX: float = 50.0        # 奖励上限 [无量纲]，经验范围：10~100
REWARD_MIN: float = -20.0       # 奖励下限 [无量纲]，经验范围：-50~-10
REWARD_NORM_WINDOW: int = 1000  # 奖励归一化窗口 [回合]，经验范围：100~5000

# ============================================================
# 10. 收敛监控参数
# ============================================================
CONVERGENCE_WINDOW: int = 50      # 收敛检查窗口 [回合]，经验范围：20~200
CONVERGENCE_THRESHOLD: float = 0.01  # 收敛阈值 [无量纲]，经验范围：0.001~0.05
PATIENCE: int = 1000              # 早停耐心值 [回合]，经验范围：100~5000
MIN_EPISODES: int = 1500          # 最少训练回合 [回合]，经验范围：500~5000
SAVE_BEST: bool = True            # 是否保存最佳模型 [bool]，建议：True

# ============================================================
# 11. 路径规划参数 (RoutePlanner / RouteEstimator)
# ============================================================
# RoutePlanner 知识引导参数
PLANNER_SAFETY_MARGIN: float = 2000.0     # 威胁区安全余量 [m]，经验范围：1000~5000
PLANNER_MIN_TURN_RADIUS: float = 500.0      # 最小转弯半径 [m]，经验范围：300~1000
PLANNER_MAX_CLIMB_RATE: float = 30.0       # 最大爬升率 [m/s]，经验范围：10~50
PLANNER_TERRAIN_CLEARANCE: float = 100.0    # 地形安全高度 [m]，经验范围：50~300

# RouteEstimator 航程估计参数
ESTIMATOR_LAMBDA_T: float = 0.3   # 地形惩罚系数 [无量纲]，经验范围：0.1~1.0
ESTIMATOR_LAMBDA_N: float = 0.5   # 威胁惩罚系数 [无量纲]，经验范围：0.1~1.0
ESTIMATOR_MIN_DS: float = 100.0  # 二分搜索最小步长 [m]，经验范围：50~500

# ============================================================
# 12. 对接端参数 (assignment_provider.py 专用)
# ============================================================
DEFAULT_MODEL_PATH: str = "best_model_checkpoint.pth"
"""训练好的最优模型文件路径（含 Encoder + Actor + Critic 权重）"""

DEFAULT_SCENARIO_PATH: str = r"D:\PythonProject2\scenario_A_collaborate.json"
"""默认场景 JSON 文件路径；独立运行测试时使用"""

# 平台类型分配规则（10平台示例；如平台数变化会自动按百分比循环）
DEFAULT_PLATFORM_TYPES: List[str] = [
    '侦察', '侦察', '侦察',
    '打击', '打击', '察打一体',
    '察打一体', '察打一体', '察打一体', '察打一体'
]

# 目标类型分配规则（16目标示例；侦察在前，察打一体在后）
DEFAULT_TARGET_TYPES: List[str] = ['侦察'] * 6 + ['察打一体'] * 10

# 就近修正阈值（_apply_nearest_fallback 函数）
FALLBACK_DISTANCE_THRESHOLD: float = 20e3   # "跑远"判定距离 [m]，默认20km
FALLBACK_IMPROVE_RATIO: float = 0.8         # 修正距离比例阈值 [无量纲]，必须<当前距离的80%才修正
FALLBACK_MIN_DISTANCE: float = 15e3         # 最小触发距离 [m]，必须>15km才考虑修正

# ============================================================
# 13. 威胁区域预设（固定威胁，每次重置环境时加载）
# ============================================================
FIXED_THREATS: List[Dict] = [
    {'center': [20000, 20000, 0], 'radius': 13000, 'type': 'radar'},
    {'center': [20000, 80000, 0], 'radius': 9000, 'type': 'no_fly'},
    {'center': [80000, 20000, 0], 'radius': 13000, 'type': 'radar'},
    {'center': [80000, 80000, 0], 'radius': 13000, 'type': 'no_fly'},
    {'center': [50000, 50000, 0], 'radius': 15000, 'type': 'radar'},
    {'center': [50000, 15000, 0], 'radius': 9000, 'type': 'no_fly'},
]

# ============================================================
# 14. 配置类（供 bibi.py 使用）
# ============================================================
@dataclass
class Config:
    """
    全局超参数配置类。
    所有默认值自动引用本文件上方的常量，修改上方常量即可影响系统行为。
    """
    MAP_SIZE_X: float = MAP_SIZE_X
    MAP_SIZE_Y: float = MAP_SIZE_Y
    MAP_HEIGHT: float = MAP_HEIGHT

    # 实体数量
    N_PLATFORMS: int = N_PLATFORMS
    N_TARGETS: int = N_GEO_TARGETS  # 注意：这里是地理目标数，内部节点数由程序动态计算

    # 网络维度
    PLATFORM_DIM: int = PLATFORM_DIM
    TARGET_DIM: int = TARGET_DIM
    HIDDEN_DIM: int = HIDDEN_DIM
    ACTION_DIM: int = ACTION_DIM_BASE  # 运行时会被覆盖为实际内部节点数+1

    # 时序约束
    PENALTY_TEMPORAL: float = PENALTY_TEMPORAL
    REWARD_TEMPORAL: float = REWARD_TEMPORAL

    # 探索重启机制
    EXPLORATION_RESTART_EVERY: int = EXPLORATION_RESTART_EVERY
    RESTART_EPSILON: float = RESTART_EPSILON

    # SAC 算法参数
    GAMMA: float = GAMMA
    TAU: float = TAU
    LR_ACTOR: float = LR_ACTOR
    LR_CRITIC: float = LR_CRITIC
    BUFFER_SIZE: int = BUFFER_SIZE
    BATCH_SIZE: int = BATCH_SIZE

    # 训练控制
    MAX_EPISODES: int = MAX_EPISODES
    MAX_STEPS: int = MAX_STEPS
    WARMUP_STEPS: int = WARMUP_STEPS
    UPDATE_INTERVAL: int = UPDATE_INTERVAL

    # 探索率衰减
    EPSILON_START: float = EPSILON_START
    EPSILON_END: float = EPSILON_END
    EPSILON_DECAY: float = EPSILON_DECAY
    PARAM_NOISE_SCALE: float = PARAM_NOISE_SCALE
    ACTION_NOISE_TEMP: float = ACTION_NOISE_TEMP

    # 约束惩罚
    PENALTY_DUPLICATE: float = PENALTY_DUPLICATE
    PENALTY_DUPLICATE_EXP: float = PENALTY_DUPLICATE_EXP
    PENALTY_CAPABILITY: float = PENALTY_CAPABILITY
    PENALTY_PAYLOAD: float = PENALTY_PAYLOAD
    PENALTY_RANGE: float = PENALTY_RANGE

    # 奖励缩放与裁剪
    REWARD_SCALE: float = REWARD_SCALE
    REWARD_MAX: float = REWARD_MAX
    REWARD_MIN: float = REWARD_MIN
    REWARD_NORM_WINDOW: int = REWARD_NORM_WINDOW

    # 收敛监控
    CONVERGENCE_WINDOW: int = CONVERGENCE_WINDOW
    CONVERGENCE_THRESHOLD: float = CONVERGENCE_THRESHOLD
    PATIENCE: int = PATIENCE
    MIN_EPISODES: int = MIN_EPISODES
    SAVE_BEST: bool = SAVE_BEST


# 创建全局配置实例（供 bibi.py 全局使用）
config = Config()

# ============================================================
# 15. 辅助函数：按百分比分配类型（供对接端使用）
# ============================================================
def assign_platform_types(n: int) -> List[str]:
    """
    按百分比分配平台类型：30%侦察, 20%打击, 50%察打一体（取整，总和=n）。
    参数来自 PLATFORM_TYPE_RATIO。
    """
    if n <= 0:
        return []
    n_recon = round(n * PLATFORM_TYPE_RATIO['侦察'])
    n_strike = round(n * PLATFORM_TYPE_RATIO['打击'])
    n_multi = n - n_recon - n_strike
    # 修正取整误差
    while n_recon + n_strike + n_multi != n:
        if n_recon + n_strike + n_multi < n:
            n_multi += 1
        else:
            if n_strike > 0:
                n_strike -= 1
            elif n_recon > 0:
                n_recon -= 1
            else:
                n_multi -= 1
    return ['侦察'] * n_recon + ['打击'] * n_strike + ['察打一体'] * n_multi


def assign_target_types(n: int) -> List[str]:
    """
    按百分比分配目标类型：40%侦察, 60%察打一体（取整，总和=n）。
    参数来自 TARGET_TYPE_RATIO。
    """
    if n <= 0:
        return []
    n_recon = round(n * TARGET_TYPE_RATIO['侦察'])
    n_multi = n - n_recon
    while n_recon + n_multi != n:
        if n_recon + n_multi < n:
            n_multi += 1
        else:
            if n_recon > 0:
                n_recon -= 1
            else:
                n_multi -= 1
    return ['侦察'] * n_recon + ['察打一体'] * n_multi