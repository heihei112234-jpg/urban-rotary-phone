#!/usr/bin/env python3
"""
FirstOrderLifeProxy.py

用途：
1. 执行"初始几何 + 单次瞬态逼近稳态电热耦合"求解
2. 提取一阶解析寿命预测法所需的关键代理参数
3. 供强化学习/快速评估使用

说明：
- 不做蒸发退化循环
- 不做失效判据判断
- 不做寿命全过程仿真
- 使用 3D SDF / level-set -> Marching Cubes 光滑表面 -> Gmsh 体网格链路
- 控制表面三角面数量，避免 Radiosity 视角因子计算量 O(N^2) 爆炸
- 统一按真实 3D 外表面计算辐射功率与表面温度统计
- 采用瞬态求解逼近稳态，数值稳定性优于直接稳态求解
"""

import csv
import json
import math
import os
import re
import socket
import subprocess
import sys
import warnings
from datetime import datetime

import numpy as np
from ansys.mapdl.core import launch_mapdl

warnings.filterwarnings("ignore")

# Windows cmd 重定向默认可能是 GBK，部分单位符号（如 m²）会触发 UnicodeEncodeError，导致求解后报告阶段中断。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

def _env_flag_early(name, default=False):
    text = os.environ.get(name, "1" if default else "0").strip().lower()
    return text in {"1", "true", "yes", "on"}


def _env_int_early(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return int(default)


def _env_float_early(name, default):
    try:
        return float(os.environ.get(name, str(default)))
    except Exception:
        return float(default)


# ==================== 物理常数 ====================
RHO_W = 19350.0
SIGMA = 5.67e-8
W_MELTING_POINT_C = 3422.0
EMIS_0_3UM = 0.35
EMIS_GT_3UM = 0.15
LAMBDA_CUT = 3.0e-6  # m
ABS0 = 273.15

A_LANG = 3.9e9  # kg/(m²·s)
B_LANG = 1.023e5  # K
MOLAR_MASS_W = 183.85
PLANCK_H = 6.62607015e-34
PLANCK_C = 2.99792458e8
PLANCK_K = 1.380649e-23
_BB_FRACTION_CACHE = {}

# ==================== 基本设置 ====================
R0 = 2.5e-3
H0 = 15e-3
T0 = 27.0

# 【方向B：多步爬升续接模式】
# 不再用单步稳态直达，而是分步加载，每步用前一步的温度场续接
MULTI_STEP_MODE = False  # 【修正】关闭 Python 层多步循环，改用 ANSYS 内部时间步自动爬升

# 多步爬升序列：(电压V, 初始温度℃)
# 当前单步模式下只用 FIXED_VOLTAGE，这些序列保留作为本文件内诊断参考
VOLTAGE_STEPS = [0.19]
TEMP_STEPS = [27]

# 单步模式下的参数（如果 MULTI_STEP_MODE=False）
FIXED_VOLTAGE = 100  # 保持本文件当前 RDSF 可运行配置，不借用其他脚本的控压/目标温度策略
INITIAL_SOLVE_TEMP = 27.0  # 从室温开始，纯净冷启动

LOCAL_FEATURE_SIZE_M = None

# ==================== 分层蒸发寿命模型配置 ====================
# 固定使用 60 个轴向分层，便于检查侧壁温度峰值/寿命对分层精度的收敛性。
STRATIFIED_FAILURE_N_LAYERS = 60

# ==================== 3D SDF / 外部构型配置 ====================
# 若外部直接给 SDF，则传入 (sdf_matrix, origin, spacing)
SDF_MATRIX = None

# 默认评估当前工作目录下的 final_design.stl；若要复算原始圆柱基线，设置 FIRSTORDER_SAMPLE_GEOMETRY=solid_cylinder。
# RL open-cage 导出目录包含 sidecar JSON/CSV，本脚本会自动读取这些文件来修正特征尺度和网格尺寸。
SAMPLE_GEOMETRY = os.environ.get("FIRSTORDER_SAMPLE_GEOMETRY", "final_design").strip() or "final_design"
# 可选: solid_cylinder / final_design / final_design_stl / external_stl / hollow_cylinder / finned_cylinder / pitted_cylinder / ml_optimized_hollow
FINAL_DESIGN_STEP_FILE = "final_design.step"
FINAL_DESIGN_STL_FILE = "final_design.stl"
FINAL_DESIGN_PROFILE_N_THETA = 32
FINAL_DESIGN_PROFILE_N_Z = 16
FINAL_DESIGN_GEOMETRY_TOL_M = 0.10e-3
FINAL_DESIGN_VOLUME_MATCH_REFERENCE = True
FINAL_DESIGN_VOLUME_REFERENCE_M3 = math.pi * R0 * R0 * H0
FINAL_DESIGN_VOLUME_WARN_REL_TOL = 0.02
OPEN_CAGE_SIDECAR_FILES = (
    "fourier_open_cage_rl_best_metrics.json",
    "fourier_open_cage_candidate_metrics.json",
    "outer_helix_final_23_margin_metrics.json",
    "outer_helix_final_23_high_power_metrics.json",
    "outer_helix_final_22_clearance_metrics.json",
    "proxy_metrics.json",
)
OPEN_CAGE_CENTERLINE_FILES = (
    "fourier_open_cage_rl_best_centerline.csv",
    "fourier_open_cage_candidate_centerline.csv",
    "outer_helix_final_23_margin_centerline.csv",
    "outer_helix_final_23_high_power_centerline.csv",
    "outer_helix_final_22_clearance_centerline.csv",
)
OPEN_CAGE_MAX_SURFACE_TRIANGLES = 8000
OPEN_CAGE_UNION_SDF_MAX_GRID_POINTS = 12000000
OPEN_CAGE_UNION_SDF_MAX_SURFACE_TRIANGLES = 80000
# 低面数 RDSF 验证只用于“视角因子能否跑通/偏差量级”探针；默认关闭，避免污染常规 FO 结果。
OPEN_CAGE_LOW_RDSF_VALIDATE = _env_flag_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_VALIDATE", False)
# 粗化全侧壁 RDSF 复核：保留全部粗化侧壁面参与 RDSF，并加载完整 sidecar 功率；用于实际辐射慢速复核。
OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE = _env_flag_early("FIRSTORDER_OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE", False)
OPEN_CAGE_LOW_RDSF_SURFACE_TRIANGLES = max(800, _env_int_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_SURFACE_TRIANGLES", 3000))
OPEN_CAGE_LOW_RDSF_MAX_NODES = max(1000, _env_int_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_MAX_NODES", 12000))
OPEN_CAGE_LOW_RDSF_MESH_MAX_M = max(0.35e-3, _env_int_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_MESH_MAX_UM", 850) * 1.0e-6)
OPEN_CAGE_FORCE_TETRA4_FOR_THERMAL_ONLY = _env_flag_early("FIRSTORDER_OPEN_CAGE_FORCE_TETRA4_FOR_THERMAL_ONLY", True)
OPEN_CAGE_COARSE_FULL_RDSF_SDF_SPACING_M = max(
    0.35e-3,
    _env_int_early("FIRSTORDER_OPEN_CAGE_COARSE_FULL_RDSF_SDF_SPACING_UM", 600) * 1.0e-6,
)
# MAPDL RDSF 仍过大时的自动兜底重跑：继续降低表面目标和网格阶次，避免用户手动反复试参数。
OPEN_CAGE_LOW_RDSF_AUTO_RETRY = _env_flag_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_AUTO_RETRY", True)
OPEN_CAGE_LOW_RDSF_RETRY_SURFACE_TRIANGLES = max(300, _env_int_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_RETRY_SURFACE_TRIANGLES", 700))
OPEN_CAGE_LOW_RDSF_RETRY_MAX_NODES = max(500, _env_int_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_RETRY_MAX_NODES", 9000))
OPEN_CAGE_LOW_RDSF_RETRY_MESH_MAX_M = max(0.45e-3, _env_int_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_RETRY_MESH_MAX_UM", 1300) * 1.0e-6)
# open-cage 的 union-SDF 体模型会把近邻管段熔并成电学捷径；正式温度代理改用 sidecar 100V 串联功率作均匀体热源。
OPEN_CAGE_SIDECAR_POWER_THERMAL_OVERRIDE = True
# open-cage sidecar HGEN + 热辐射路径不需要 VOLT 自由度；热-only 体单元可避开 SOLID227 在全零电压/熔并网格下的 small-pivot/非物理电场干扰。
OPEN_CAGE_SIDECAR_THERMAL_ONLY_DEVICE = _env_flag_early(
    "FIRSTORDER_OPEN_CAGE_SIDECAR_THERMAL_ONLY_DEVICE",
    True,
)
OPEN_CAGE_FE_SHORTCUT_RESISTANCE_RATIO_WARN = 0.70
OPEN_CAGE_FE_SHORTCUT_POWER_RATIO_WARN = 1.50

# 体素/SDF 采样分辨率（仅旧内置 SDF 构型使用）
SDF_GRID_NX = 28
SDF_GRID_NY = 28
SDF_GRID_NZ = 56

# 控制 Marching Cubes / 外部 STL 降面后的表面三角面数量，避免 Radiosity O(N^2) 爆炸
MAX_SURFACE_TRIANGLES = 1500  # 恢复到合理范围，保证网格质量

# 体单元阶次：
# "tetra10" = 二阶四面体（正式高精度路径）
# "tetra4"  = Radiosity 诊断用一阶四面体（曾用于排查 SURF252/中点节点问题）
# open-cage sidecar thermal-only 默认切到 tetra4；SOLID70 不能读取 tetra10 的 10 节点四面体，强行导入会出现 nodes>0 但 elems=0。
MESH_ELEMENT_ORDER = os.environ.get(
    "FIRSTORDER_MESH_ELEMENT_ORDER",
    "tetra4" if (OPEN_CAGE_LOW_RDSF_VALIDATE or OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE or OPEN_CAGE_FORCE_TETRA4_FOR_THERMAL_ONLY) else "tetra10",
).strip().lower()
if MESH_ELEMENT_ORDER not in {"tetra10", "tetra4"}:
    MESH_ELEMENT_ORDER = "tetra10"

TEMP_POINTS_C = np.array(
    [
        27.0,
        500.0,
        1000.0,
        1500.0,
        2000.0,
        2500.0,
        3000.0,
        10000.0,  # 💥【救命稻草】：加上这一项！保证高温外推时导热系数不为负，彻底消灭 pivot 崩溃！
    ]
)

# ==================== Radiosity 显式黑体外包络配置 ====================
# 当前正式诊断路径：规则圆柱侧壁实体节点 SF,RDSF + 固定 T0 黑体外包络。
# 硬约束：两端电极为直径 5mm 圆盘；器件端面不强制为完整圆面，只要求两端存在电极接触区域。
# 顶/底端面不参与向外辐射和蒸发；RDSF 正式求解面只能是器件侧壁。
# 仅用 SPCTEMP open-enclosure 时，外凸侧壁面之间互不可见，MAPDL 会给出 view-factor zero-row / radiosity diverging；
# 因此默认启用轻量黑体盒给每个侧壁 RDSF 面提供真实可见的固定温吸收面，同时不改变器件顶/底不辐射硬约束。
RADIOSITY_EXPLICIT_BLACKBODY_ENCLOSURE = True
RADIOSITY_ENCLOSURE_FACTOR = 3.0  # 外包络 padding = 该系数 * 器件最大跨度；黑体等温环境下净辐射不依赖远距离盒子
RADIOSITY_ENCLOSURE_MARGIN_MIN = 2.5e-3  # 外包络最小 padding，避免复杂小几何贴近黑体壁
RADIOSITY_ENCLOSURE_ELEMENT_DIVISIONS = 4  # 每个黑体盒面划分数；4 -> 96 个环境面/768 个固定温环境节点，兼顾 zero-row 修复与耗时

# Radiosity 求解器参数
# 默认优先避免 SOLVE 阶段长时间无响应：HEMI=80 和 100s 极细瞬态步长会使 576 个 RDSF 面的视角因子/辐射迭代成本过高。
# HEMI=30 已验证能快速返回；低面数 open-cage RDSF 验证先用更轻的 HEMI=12，确认能否跑通。
RADIOSITY_SPACE_NODE_FACTOR = _env_int_early("FIRSTORDER_RADIOSITY_HEMI", 12 if (OPEN_CAGE_LOW_RDSF_VALIDATE or OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE) else 30)
RADIOSITY_RADOPT_RELAX = _env_float_early("FIRSTORDER_RADOPT_RELAX", 0.5)
RADIOSITY_RADOPT_TOL = _env_float_early("FIRSTORDER_RADOPT_TOL", 1.0e-3)
RADIOSITY_RADOPT_MAX_ITER = _env_int_early("FIRSTORDER_RADOPT_MAX_ITER", 20)
# open-cage 体网格外表面节点可能达到 10万+；MAPDL RDSF 视因子会近似 O(N^2) 卡死。
# 超过该阈值时自动改用 sidecar escape factor 的线性化辐射冷却，保留侧壁-only 口径。
OPEN_CAGE_MAPDL_RDSF_MAX_NODES = _env_int_early(
    "FIRSTORDER_OPEN_CAGE_RDSF_MAX_NODES",
    OPEN_CAGE_LOW_RDSF_MAX_NODES if (OPEN_CAGE_LOW_RDSF_VALIDATE or OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE) else 20000,
)
RDSF_TRANS_RAMP_TIME_S = _env_float_early("FIRSTORDER_RDSF_RAMP_TIME_S", 10.0)  # 第1载荷步：线性爬升到目标电压，已验证可快速返回
RDSF_TRANS_HOLD_TIME_S = _env_float_early("FIRSTORDER_RDSF_HOLD_TIME_S", 60.0)  # 第2载荷步：保持目标电压，让温度场接近稳态
RDSF_TRANS_RAMP_DELTIM = (5.0e-2, 5.0e-3, 5.0e-1)
RDSF_TRANS_HOLD_DELTIM = (1.0, 5.0e-2, 5.0)
RDSF_TRANS_RAMP_NSUBST = (40, 240, 10)
RDSF_TRANS_HOLD_NSUBST = (30, 180, 10)
RDSF_TRANS_NEQIT = _env_int_early("FIRSTORDER_RDSF_TRANS_NEQIT", 240)
TEMPERATURE_FORMAL_LIMIT_C = 3000.0
RDSF_VALIDATION_SAFE_ABORT_TEMP_C = _env_int_early("FIRSTORDER_RDSF_VALIDATION_SAFE_ABORT_TEMP_C", int(W_MELTING_POINT_C))
SIDE_HOTSPOT_UNIFORM_ABS_TOL_C = 5.0
SIDE_HOTSPOT_UNIFORM_REL_TOL = 2.0e-3
SIDE_FAILURE_THICKNESS_UNIFORM_REL_TOL = 0.02
STEADY_POWER_BALANCE_WARN_RATIO = 0.05
STEADY_POWER_BALANCE_FAIL_RATIO = 0.15
STEADY_PLATFORM_HISTORY_POINTS = 6
STEADY_PLATFORM_MIN_SAMPLES = 3
STEADY_PLATFORM_CONFIRMED_SLOPE_C_PER_S = 0.05
STEADY_PLATFORM_QUASI_SLOPE_C_PER_S = 0.20

# RDSF 求解面范围硬约束：顶/底帽面不向外辐射，正式求解只能对侧壁施加 RDSF。
# 注意：如果最高温仍出现在端部，只能通过网格质量、侧壁 RDSF 面选择、求解收敛和温度场有效性诊断处理，
# 禁止通过开启顶/底帽面辐射来修正热点位置。
RDSF_INCLUDE_CAPS = False

# 电极/长度硬约束：两端电极直径 5 mm，轴向长度 15 mm；器件端面不强制为完整圆面。
ELECTRODE_RADIUS_M = R0
ELECTRODE_AREA_M = math.pi * ELECTRODE_RADIUS_M * ELECTRODE_RADIUS_M
FIXED_HEIGHT_M = H0
# 严格两端无热学作用模式：端面只作为电压接触边界，不施加 TEMP 耦合、导热热阻、固定温度或端面辐射。
# 若后续要恢复“无接触热阻电极”等温面，可将 IMPLICIT_ELECTRODE_THERMAL_COUPLING 改回 True。
IMPLICIT_ELECTRODE_THERMAL_COUPLING = False
# 仅在启用 IMPLICIT_ELECTRODE_THERMAL_COUPLING 时生效；False 表示顶/底两个电极热学自由度不合并。
IMPLICIT_ELECTRODE_COMMON_TEMPERATURE = False
# 严格绝热端面下关闭一维导热热沉；若后续考虑电极带热，再改回 True 并使用下方等效热导参数。
IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK = False
IMPLICIT_ELECTRODE_ANCHOR_TEMP_C = T0  # 仅在 IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK=True 时作为远端热锚温度
# 默认直接给每端 0.05 W/K 的等效固体导热能力，避免按铜/钨完整截面估算导致端面近似恒温热沉。
# 若需要材料/长度公式，设 IMPLICIT_ELECTRODE_USE_DIRECT_CONDUCTANCE=False，并调整 k/A/L。
IMPLICIT_ELECTRODE_USE_DIRECT_CONDUCTANCE = True
IMPLICIT_ELECTRODE_CONDUCTANCE_W_PER_K = 0.05
IMPLICIT_ELECTRODE_EQUIV_K_W_MK = 120.0
IMPLICIT_ELECTRODE_EQUIV_LENGTH_M = 5.0e-2
IMPLICIT_ELECTRODE_EQUIV_AREA_SCALE = 1.0
IMPLICIT_ELECTRODE_LINK_TYPE_ID = 4
IMPLICIT_ELECTRODE_LINK_MAT_ID = 4
IMPLICIT_ELECTRODE_LINK_REAL_BASE = 40
GEOMETRY_HARD_CONSTRAINT_REL_TOL = 0.08
TEMP_FIELD_MIN_ALLOWED_C = T0 - 5.0
TEMP_FIELD_COLD_PIN_TOL_C = 1.0e-6

# 【辐射强度诊断参数】
# 用于诊断"辐射项强度"是否导致数值失稳
# 物理意义：将有效发射率整体乘以该系数
# - 0.0: 关闭辐射，彻底跳过 SURF252 / RDSF / radiosity solver（真正的无辐射基线）
# - 0.1/0.2/0.5: 弱辐射诊断
# - 1.0: 当前真实辐射强度
# 【已删除】不再使用 RADIATION_SCALE，改为直接使用公式发射率


# 【辐射模式】
# 可选: "none" / "radiosity"
# 当前项目明确保留 Radiosity/RDSF 视角因子路径，后续肋片/复杂几何依赖该路径；不再使用 SURF152 直接辐射近似。
RADIATION_MODE = "radiosity"

# 【辐射路径基线对比】
# Debug 用：同一几何、同一电压下只比较无辐射与 Radiosity/RDSF，避免误用 SURF152。
RUN_RADIATION_BASELINE_COMPARISON = False
RADIATION_BASELINE_MODES = ("none", "radiosity")
BASELINE_RADIATION_REF_TEMP = 3000.0
ALLOW_OVERTEMP_FOR_BASELINE = True

# 【诊断参数】用于快速测试不同场景
DIAGNOSTIC_MODE = False  # 设为 True 时运行诊断测试
DIAGNOSTIC_VOLTAGE = 0.64  # 诊断电压
DIAGNOSTIC_INIT_TEMP = 2500.0  # 诊断初温

# 【Radiosity 一致性检查】用于验证求解面与后处理面是否同源
RADIOSITY_CONSISTENCY_CHECK = True  # 是否输出面数量一致性日志
TERMINAL_VERBOSE_DIAGNOSTICS = False  # False 时隐藏低价值 INFO 卡点日志；WARN/ERROR 仍正常输出


# ==================== 调试日志 ====================
def log_debug(msg, level="INFO"):
    level_text = str(level).upper()
    if not TERMINAL_VERBOSE_DIAGNOSTICS and level_text == "INFO":
        msg_text = str(msg)
        quiet_markers = (
            "从 SDF 计算得到最小局部特征尺寸",
            "SDF 网格生成",
            "内置 solid_cylinder",
            "STL 已写出",
            "STL 导入完成",
            "检测到",
            "Volume 建立完成",
            "Delaunay",
            "HXT",
            "准备写出 MSH",
            "Gmsh",
            "tetra10",
            "tetra4",
            "电极接触/长度硬约束通过",
            "侧壁辐射面几何诊断",
            "开始电热耦合求解",
            "电极/RDSF分区诊断",
            "电极已施加",
            "隐式无接触热阻电极导热",
            "隐式电极热耦合模式",
            "隐式一维固体导热电极",
            "【辐射诊断】",
            "Radiosity/RDSF",
            "Radiosity 已配置",
            "Radiosity 诊断",
            "【Radiosity显式enclosure】",
            "实体节点 SF,RDSF 已施加",
            "【RDSF zero-row定位】",
            "边界已施加",
            "【Radiosity 诊断汇总】",
            "TRANS/RDSF",
            "初值:",
            "电热耦合求解中",
            "RDSF 爬升载荷步完成",
            "【Radiosity求解输出诊断】",
            "【Radiosity物理一致性】view-factor诊断",
            "后处理卡点诊断",
            "返回文本: lines=",
            "返回文本中未检索到",
            "ELIST 摘要",
            "MAPDL 运行目录诊断",
            "网格质量汇总已输出",
        )
        if any(marker in msg_text for marker in quiet_markers):
            return
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    try:
        print(f"[{timestamp}] [{level}] {msg}", flush=True)
    except UnicodeEncodeError:
        # 如果编码失败，用 ASCII 替代
        msg_ascii = msg.encode('ascii', 'replace').decode('ascii')
        print(f"[{timestamp}] [{level}] {msg_ascii}", flush=True)


def _temperature_uniform_tolerance(mean_temp_c):
    """侧壁温差低于该阈值时，热点 z 位置只代表网格噪声，不应解释为物理热点。"""
    mean_abs = max(abs(float(mean_temp_c)), 1.0) if np.isfinite(mean_temp_c) else 1.0
    return max(float(SIDE_HOTSPOT_UNIFORM_ABS_TOL_C), float(SIDE_HOTSPOT_UNIFORM_REL_TOL) * mean_abs)


def _temperature_limit_status(temp_c):
    """只检查本文件正式可信所需的硬上限，不引入其他脚本的目标温度窗口。"""
    if not np.isfinite(temp_c):
        return "unknown"
    temp_c = float(temp_c)
    if temp_c > TEMPERATURE_FORMAL_LIMIT_C:
        return "over_limit"
    return "within_limit"


# ==================== 材料属性 ====================
def k_w(t_celsius):
    # 严格按赛题范围 27-3000℃，不做高温外推
    t = max(27.0, min(3000.0, float(t_celsius)))
    if t <= 100:
        return 173 - 0.13 * (t - 25)
    if t <= 1000:
        return 160 - 0.055 * (t - 100)
    if t <= 2000:
        return 110 - 0.03 * (t - 1000)
    if t <= 3000:
        return max(50.0, 80 - 0.03 * (t - 2000))
    # 不再外推，直接返回 3000℃ 处的值
    return max(50.0, 80 - 0.03 * (3000.0 - 2000.0))


def rho_e(t_celsius):
    t = max(27.0, min(3000.0, float(t_celsius)))
    t_k = t + ABS0
    rho = (
        -0.9680
        + 1.9274e-2 * t_k
        + 7.8260e-6 * t_k**2
        - 1.8517e-9 * t_k**3
        + 2.0790e-13 * t_k**4
    )
    rho_ohm_m = rho * 1e-8
    return max(5.6e-8, min(rho_ohm_m, 1.5e-6))


def cp_w(t_celsius):
    t = max(27.0, min(3000.0, float(t_celsius)))
    t_k = t + ABS0
    cp_mol = (
        21.868372
        + 8.068661e-3 * t_k
        - 3.756196e-6 * t_k**2
        + 1.075862e-9 * t_k**3
        + 1.406637e4 / t_k**2
    )
    cp_mass = cp_mol * 1000.0 / MOLAR_MASS_W
    return max(134.0, min(cp_mass, 250.0))


# ==================== 辐射光谱工具 ====================
def _trapz_compat(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.size < 2 or x.size < 2 or y.size != x.size:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))


def _bb_spectral_exitance_lambda(lam_m, t_k):
    lam = np.asarray(lam_m, dtype=float)
    expo = PLANCK_H * PLANCK_C / (lam * PLANCK_K * t_k)
    expo = np.clip(expo, 1e-12, 700.0)
    denom = np.expm1(expo)
    return (2.0 * math.pi * PLANCK_H * PLANCK_C**2) / (lam**5 * denom)


def blackbody_fraction_0_3um(t_k):
    """计算黑体 0-3μm 波段辐射占比，支持标量和数组输入"""
    # 支持数组输入
    if isinstance(t_k, np.ndarray):
        return np.array(
            [blackbody_fraction_0_3um(float(tk)) for tk in t_k.flat]
        ).reshape(t_k.shape)

    t_k = float(max(1.0, t_k))
    key = round(t_k, 3)
    cached = _BB_FRACTION_CACHE.get(key)
    if cached is not None:
        return cached

    lam_min = 1.0e-9
    lam_max = 1.0e-4
    lam_all = np.geomspace(lam_min, lam_max, 2000)
    eb_all = _bb_spectral_exitance_lambda(lam_all, t_k)
    total = float(_trapz_compat(eb_all, lam_all))
    if total <= 0.0 or not np.isfinite(total):
        frac = 0.0
    else:
        lam_band = lam_all[lam_all <= LAMBDA_CUT]
        eb_band = eb_all[: len(lam_band)]
        band = float(_trapz_compat(eb_band, lam_band)) if len(lam_band) >= 2 else 0.0
        frac = min(1.0, max(0.0, band / total))
    _BB_FRACTION_CACHE[key] = frac
    return frac


def emissivity_eff_total(t_k):
    f03 = blackbody_fraction_0_3um(t_k)
    return EMIS_0_3UM * f03 + EMIS_GT_3UM * (1.0 - f03)


def net_radiation_flux_dual_band(t_hot_k, t_env_k):
    f_hot = blackbody_fraction_0_3um(t_hot_k)
    f_env = blackbody_fraction_0_3um(t_env_k)
    q_03 = EMIS_0_3UM * SIGMA * (f_hot * t_hot_k**4 - f_env * t_env_k**4)
    q_gt = (
        EMIS_GT_3UM * SIGMA * ((1.0 - f_hot) * t_hot_k**4 - (1.0 - f_env) * t_env_k**4)
    )
    return q_03 + q_gt


def net_radiation_flux_0_3um(t_hot_k, t_env_k):
    f_hot = blackbody_fraction_0_3um(t_hot_k)
    f_env = blackbody_fraction_0_3um(t_env_k)
    return EMIS_0_3UM * SIGMA * (f_hot * t_hot_k**4 - f_env * t_env_k**4)


def _cylinder_side_area_from_geometry(geometry_info):
    """基于侧壁参考半径估算圆柱侧面积，用于 Stefan-Boltzmann 解析一致性诊断。"""
    height = max(float(geometry_info.get("height", H0)), 1e-12)
    side_area_ref = float(geometry_info.get("radiating_side_area_ref", float("nan")))
    if np.isfinite(side_area_ref) and side_area_ref > 0.0:
        radius_eff = side_area_ref / max(2.0 * math.pi * height, 1e-30)
        return float(side_area_ref), float(radius_eff), float(height)

    radius_eff = float(geometry_info.get("side_radius_ref", float("nan")))
    if not (np.isfinite(radius_eff) and radius_eff > 0.0):
        points = np.asarray(geometry_info.get("points", []), dtype=float)
        if points.ndim == 2 and points.shape[1] >= 3 and points.size > 0:
            boundary_node_ids = np.asarray(geometry_info.get("radiating_node_ids", []), dtype=int)
            if boundary_node_ids.size:
                valid = (boundary_node_ids >= 1) & (boundary_node_ids <= len(points))
                radii = np.linalg.norm(points[boundary_node_ids[valid] - 1, :2], axis=1)
            else:
                radii = np.linalg.norm(points[:, :2], axis=1)
            radius_eff = float(np.mean(radii)) if radii.size else float(R0)
        else:
            radius_eff = float(R0)
    side_area = float(2.0 * math.pi * max(radius_eff, 1e-12) * height)
    return side_area, radius_eff, height


def stefan_boltzmann_cylinder_side_power(t_side_c, geometry_info, emis_val=None, t_env_c=T0):
    """圆柱侧壁对大环境的 Stefan-Boltzmann 解析功率，用于物理一致性诊断。"""
    t_side_k = float(t_side_c) + ABS0
    t_env_k = float(t_env_c) + ABS0
    emis = float(emis_val if emis_val is not None else emissivity_eff_total(t_side_k))
    area, radius_eff, height = _cylinder_side_area_from_geometry(geometry_info)
    power = float(emis * SIGMA * area * (t_side_k**4 - t_env_k**4))
    return power, area, radius_eff, height, emis


def _parse_radiosity_viewfactor_diagnostics(solve_text):
    """从 MAPDL solve 文本提取 view-factor 与 radiosity 收敛诊断。"""
    text = str(solve_text or "")
    lines = text.splitlines()
    zero_row_count = len(re.findall(r"rows?\s+in\s+the\s+viewfactor\s+matrix\s+have\s+all\s+zeros", text, flags=re.IGNORECASE))
    diverging_line_indices = []
    converged_line_indices = []
    for idx, raw_line in enumerate(lines):
        if re.search(r"DIVERGING\s+RADIATION\s+PROBLEM", raw_line, flags=re.IGNORECASE):
            diverging_line_indices.append(idx)
        if re.search(r"RADIOSITY\s+FLUX\s+CONVERGED", raw_line, flags=re.IGNORECASE):
            converged_line_indices.append(idx)
    diverging_count = len(diverging_line_indices)
    converged_count = len(converged_line_indices)
    last_diverging_line = max(diverging_line_indices) if diverging_line_indices else -1
    last_converged_line = max(converged_line_indices) if converged_line_indices else -1
    unrecovered_diverging_count = int(diverging_count > 0 and last_converged_line <= last_diverging_line)
    recovered_diverging_count = int(max(0, diverging_count - unrecovered_diverging_count))
    enclosure_matches = re.findall(
        r"ENCLOSURE\s*#\s*=\s*(\d+)\s*#\s*SURFACES\s*=\s*(\d+)\s*#\s*NODES\s*=\s*(\d+)",
        text,
        flags=re.IGNORECASE,
    )
    enclosures = [
        {"id": int(enc_id), "surfaces": int(n_surfaces), "nodes": int(n_nodes)}
        for enc_id, n_surfaces, n_nodes in enclosure_matches
    ]
    return {
        "zero_row_warning_count": int(zero_row_count),
        "diverging_warning_count": int(diverging_count),
        "recovered_diverging_warning_count": int(recovered_diverging_count),
        "unrecovered_diverging_warning_count": int(unrecovered_diverging_count),
        "radiosity_converged_count": int(converged_count),
        "last_diverging_line": int(last_diverging_line),
        "last_converged_line": int(last_converged_line),
        "enclosures": enclosures,
    }


def _parse_sflist_rdsf_face_records(sflist_text):
    """解析 SFLIST 中 ELEMENT/LKEY/FACE NODES 形式的 RDSF 面记录，避免在日志中直接打印整段 SFLIST。"""
    records = []
    current = None
    for raw_line in str(sflist_text or "").splitlines():
        tokens = raw_line.split()
        if not tokens:
            continue
        if len(tokens) >= 3 and tokens[0].isdigit() and tokens[1].isdigit() and tokens[2].isdigit():
            if current is not None and len(current.get("nodes", [])) >= 3:
                records.append(current)
            current = {"elem": int(tokens[0]), "lkey": int(tokens[1]), "nodes": [int(tokens[2])]}
        elif current is not None and tokens[0].isdigit():
            current["nodes"].append(int(tokens[0]))
    if current is not None and len(current.get("nodes", [])) >= 3:
        records.append(current)
    return records


def _polygon_area_from_node_ids(face_node_ids, coord_by_node_id):
    """按扇形三角剖分估算 SFLIST 面记录面积；坐标缺失时返回 None。"""
    coords = []
    for nid in face_node_ids:
        xyz = coord_by_node_id.get(int(nid))
        if xyz is None:
            return None
        coords.append(np.asarray(xyz, dtype=float))
    if len(coords) < 3:
        return 0.0
    area = 0.0
    p0 = coords[0]
    for i in range(1, len(coords) - 1):
        area += 0.5 * float(np.linalg.norm(np.cross(coords[i] - p0, coords[i + 1] - p0)))
    return area


def _diagnose_sflist_rdsf_records(sflist_text, geometry_info, step_info=""):
    """对已施加的 RDSF 面记录做轻量汇总，用于定位 view-factor zero-row 的可能来源。"""
    records = _parse_sflist_rdsf_face_records(sflist_text)
    points = np.asarray(geometry_info.get("points", []), dtype=float)
    n_device_nodes = int(geometry_info.get("n_nodes", len(points)))
    coord_by_node_id = {}
    if points.ndim == 2 and points.shape[1] >= 3:
        for idx, xyz in enumerate(points[:, :3], start=1):
            coord_by_node_id[int(idx)] = tuple(map(float, xyz))

    env_info = geometry_info.get("radiosity_explicit_enclosure") or {}
    env_coord_by_id = env_info.get("node_coords_by_id", {}) if isinstance(env_info, dict) else {}
    for nid, xyz in env_coord_by_id.items():
        coord_by_node_id[int(nid)] = tuple(map(float, xyz))

    env_first_elem = int(env_info.get("first_elem", -1)) if isinstance(env_info, dict) else -1
    env_last_elem = int(env_info.get("last_elem", -2)) if isinstance(env_info, dict) else -2
    expected_device_faces = int(len(geometry_info.get("rdsf_triangles", geometry_info.get("radiating_triangles", []))))
    expected_env_faces = int(env_info.get("elem_count", 0)) if isinstance(env_info, dict) else 0

    area_values = []
    annotated = []
    for rec in records:
        nodes = [int(n) for n in rec.get("nodes", [])]
        duplicate_node = len(set(nodes)) != len(nodes)
        area = _polygon_area_from_node_ids(nodes, coord_by_node_id)
        if area is not None and np.isfinite(area) and area > 0.0:
            area_values.append(float(area))
        region = "env" if env_first_elem <= int(rec["elem"]) <= env_last_elem else "device"
        node_region = (
            "mixed"
            if any(n > n_device_nodes for n in nodes) and any(n <= n_device_nodes for n in nodes)
            else ("env" if nodes and all(n > n_device_nodes for n in nodes) else "device")
        )
        annotated.append({**rec, "area": area, "duplicate_node": duplicate_node, "region": region, "node_region": node_region})

    median_area = float(np.median(area_values)) if area_values else 0.0
    tiny_tol = max(1.0e-18, median_area * 1.0e-8) if median_area > 0.0 else 1.0e-18
    device_count = sum(1 for r in annotated if r["region"] == "device")
    env_count = sum(1 for r in annotated if r["region"] == "env")
    unknown_area_count = sum(1 for r in annotated if r["area"] is None)
    zero_area_count = sum(1 for r in annotated if r["area"] is not None and r["area"] <= 0.0)
    tiny_area_count = sum(1 for r in annotated if r["area"] is not None and 0.0 < r["area"] <= tiny_tol)
    duplicate_count = sum(1 for r in annotated if r["duplicate_node"])
    mixed_node_count = sum(1 for r in annotated if r["node_region"] == "mixed")
    lkey_hist = {}
    for r in annotated:
        lkey_hist[int(r["lkey"])] = lkey_hist.get(int(r["lkey"]), 0) + 1

    suspects = [
        r for r in annotated
        if r["duplicate_node"] or r["area"] is None or r["area"] <= tiny_tol or r["node_region"] == "mixed"
    ]
    suspects = suspects[:12]
    log_debug(
        f"{step_info} 【RDSF zero-row定位】SFLIST面摘要: records={len(records)}, "
        f"device_records={device_count}/{expected_device_faces}, env_records={env_count}/{expected_env_faces}, "
        f"lkey_hist={lkey_hist}, duplicate_nodes={duplicate_count}, zero_area={zero_area_count}, "
        f"tiny_area<={tiny_tol:.3e}:{tiny_area_count}, unknown_area={unknown_area_count}, mixed_device_env_nodes={mixed_node_count}",
        "WARN" if (duplicate_count or zero_area_count or tiny_area_count or unknown_area_count or mixed_node_count) else "INFO",
    )
    if suspects:
        brief = "; ".join(
            f"eid={int(r['elem'])},lkey={int(r['lkey'])},region={r['region']},nodes={r['nodes']},area={r['area']}"
            for r in suspects
        )
        log_debug(f"{step_info} 【RDSF zero-row定位】可疑RDSF面(最多12条): {brief}", "WARN")
    return {
        "record_count": int(len(records)),
        "device_record_count": int(device_count),
        "env_record_count": int(env_count),
        "expected_device_faces": int(expected_device_faces),
        "expected_env_faces": int(expected_env_faces),
        "duplicate_node_count": int(duplicate_count),
        "zero_area_count": int(zero_area_count),
        "tiny_area_count": int(tiny_area_count),
        "unknown_area_count": int(unknown_area_count),
        "mixed_node_count": int(mixed_node_count),
        "median_area": float(median_area),
    }


# ==================== 文件 / MAPDL 工具 ====================
def _cleanup_temp_files(*paths):
    for path in paths:
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except Exception:
        return int(default)


def _script_directory():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except Exception:
        return os.getcwd()


def _maybe_chdir_to_script_dir_for_final_design():
    """让直接用绝对路径运行本脚本时，也从脚本目录读取 final_design/sidecar 并写出结果。"""
    if os.environ.get("FIRSTORDER_AUTO_CHDIR_SCRIPT_DIR", "1").strip().lower() in {"0", "false", "no"}:
        return
    try:
        is_final = SDF_MATRIX is None and str(SAMPLE_GEOMETRY).strip().lower() in {
            "final_design",
            "final_design_stl",
            "external_stl",
        }
        script_dir = _script_directory()
        if is_final and script_dir and os.path.isdir(script_dir):
            cwd = os.getcwd()
            if os.path.normcase(os.path.abspath(cwd)) != os.path.normcase(os.path.abspath(script_dir)):
                os.chdir(script_dir)
                print(f"[INFO] 已切换工作目录到脚本所在目录: {script_dir}")
    except Exception as exc:
        print(f"[WARN] 自动切换脚本目录失败，继续使用当前工作目录: {exc}")


def _is_tcp_port_available(port):
    try:
        port = int(port)
    except Exception:
        return False
    if not (1000 <= port <= 60000):
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def _find_free_tcp_port(exclude=()):
    """PyMAPDL 只接受 1000-60000 端口，因此不能使用系统随机高端口。"""
    excluded = {int(p) for p in exclude if str(p).strip().isdigit()}
    min_port = max(_env_int("FIRSTORDER_MAPDL_PORT_MIN", 50060), 1000)
    max_port = min(_env_int("FIRSTORDER_MAPDL_PORT_MAX", 60000), 60000)
    if min_port > max_port:
        min_port, max_port = 50060, 60000
    base_port = min(max(_env_int("FIRSTORDER_MAPDL_PORT_BASE", min_port), min_port), max_port)
    for port in list(range(base_port, max_port + 1)) + list(range(min_port, base_port)):
        if port in excluded:
            continue
        if _is_tcp_port_available(port):
            return int(port)
    raise RuntimeError(f"未找到可用 MAPDL 端口: range={min_port}-{max_port}")


def _mapdl_candidate_ports(attempt_count):
    raw = os.environ.get("FIRSTORDER_MAPDL_PORTS", "").strip()
    ports = []
    if raw:
        for item in re.split(r"[,;\s]+", raw):
            if not item:
                continue
            try:
                port = int(item)
            except Exception:
                continue
            if 1000 <= port <= 60000 and port not in ports:
                ports.append(port)
            elif port not in ports:
                log_debug(f"忽略无效 MAPDL 端口 {port}: PyMAPDL 要求 1000-60000", "WARN")
    while len(ports) < max(int(attempt_count), 1):
        port = _find_free_tcp_port(exclude=ports)
        if port not in ports:
            ports.append(port)
    return ports[: max(int(attempt_count), 1)]


def _extract_pid_from_text(text):
    match = re.search(r"PID:\s*(\d+)", str(text or ""), re.IGNORECASE)
    if match:
        try:
            return int(match.group(1))
        except Exception:
            return None
    return None


def _kill_process_tree(pid):
    if not pid:
        return
    try:
        subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        log_debug(f"已清理本次 MAPDL 启动失败留下的进程树: PID={int(pid)}", "WARN")
    except Exception as exc:
        log_debug(f"清理 MAPDL 失败进程 PID={pid} 失败: {exc}", "WARN")


def _read_text_excerpt(path, max_chars=6000):
    try:
        if not path or not os.path.exists(path):
            return ""
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read(int(max_chars))
        return text.strip()
    except Exception:
        return ""


def _read_text_tail(path, max_chars=12000):
    try:
        if not path or not os.path.exists(path):
            return ""
        max_bytes = max(int(max_chars) * 4, 4096)
        with open(path, "rb") as f:
            try:
                size = os.path.getsize(path)
                if size > max_bytes:
                    f.seek(-max_bytes, os.SEEK_END)
                data = f.read(max_bytes)
            except Exception:
                data = f.read(max_bytes)
        for enc in ("utf-8", "gbk", "latin1"):
            try:
                text = data.decode(enc, errors="ignore")
                if text.strip():
                    return text[-int(max_chars):].strip()
            except Exception:
                continue
        return ""
    except Exception:
        return ""


def _summarize_mapdl_launch_failure(run_dir):
    pieces = []
    try:
        names = [
            "mapdl_launch.out",
            "launch.out",
            "file.err",
            "file.out",
            "fo_open_cage_01.err",
            "fo_open_cage_02.err",
            "fo_open_cage_03.err",
            "fo_open_cage_04.err",
        ]
        for name in names:
            path = os.path.join(run_dir, name)
            text = _read_text_excerpt(path, max_chars=4000)
            if text:
                pieces.append(f"--- {name} ---\n{text}")
    except Exception:
        pass
    return "\n".join(pieces).strip()


def _mapdl_runtime_log_paths(run_dir):
    paths = []
    try:
        if not run_dir or not os.path.isdir(run_dir):
            return paths
        priority_names = [
            ".__tmp__.out",
            "file.out",
            "file.err",
            "file.log",
            "mapdl_launch.out",
            "fo_open_cage_01.out",
            "fo_open_cage_01.err",
            "fo_open_cage_01.log",
            "fo_open_cage_02.out",
            "fo_open_cage_02.err",
            "fo_open_cage_02.log",
            "fo_open_cage_03.out",
            "fo_open_cage_03.err",
            "fo_open_cage_03.log",
            "fo_open_cage_04.out",
            "fo_open_cage_04.err",
            "fo_open_cage_04.log",
        ]
        seen = set()
        for name in priority_names:
            path = os.path.join(run_dir, name)
            key = os.path.normcase(os.path.abspath(path))
            if os.path.exists(path) and key not in seen:
                paths.append(path)
                seen.add(key)
        for name in sorted(os.listdir(run_dir)):
            if not name.lower().endswith((".out", ".err", ".log", ".txt")):
                continue
            path = os.path.join(run_dir, name)
            key = os.path.normcase(os.path.abspath(path))
            if os.path.isfile(path) and key not in seen:
                paths.append(path)
                seen.add(key)
    except Exception:
        pass
    return paths


def _summarize_mapdl_runtime_errors(run_dir, max_context_lines=10):
    keywords = (
        "*** ERROR",
        "*** WARNING",
        "NUMBER OF ERROR",
        "PROBLEM TERMINATED",
        "MAPDL SERVER CONNECTION TERMINATED",
        "RDSF",
        "RADIOSITY",
        "RADOPT",
        "VFOPT",
        "VIEW",
        "ENCLOS",
        "AUX12",
        "PIVOT",
        "DIVERG",
        "ZERO ROW",
        "MATRIX",
        "ELEMENT TYPE",
    )
    pieces = []
    for path in _mapdl_runtime_log_paths(run_dir):
        text = _read_text_tail(path, max_chars=50000)
        if not text:
            continue
        lines = text.splitlines()
        hit_indices = []
        for idx, line in enumerate(lines):
            up = line.upper()
            if any(key in up for key in keywords):
                hit_indices.append(idx)
        if not hit_indices:
            continue
        ranges = []
        for idx in hit_indices:
            start = max(0, idx - int(max_context_lines))
            end = min(len(lines), idx + int(max_context_lines) + 1)
            if ranges and start <= ranges[-1][1] + 2:
                ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
            else:
                ranges.append((start, end))
        snippets = []
        for start, end in ranges[:10]:
            snippets.append("\n".join(lines[start:end]))
        more = "" if len(ranges) <= 10 else f"\n... 另有 {len(ranges) - 10} 个命中片段未展开 ..."
        pieces.append(f"--- {os.path.basename(path)} ({path}) ---\n" + "\n--- context ---\n".join(snippets) + more)
    return "\n\n".join(pieces).strip()


def _mapdl_solve_with_runtime_diagnostics(mapdl, step_info, label="solve"):
    run_dir = ""
    try:
        run_dir = str(getattr(mapdl, "directory", "") or "")
    except Exception:
        run_dir = ""
    log_debug(f"{step_info} MAPDL SOLVE 开始: label={label}, run_dir={run_dir or 'unknown'}", "INFO")
    try:
        solve_output = mapdl.solve()
        return solve_output
    except Exception as exc:
        summary = _summarize_mapdl_runtime_errors(run_dir)
        if summary:
            try:
                diag_path = os.path.join(run_dir, f"firstorder_{label}_solve_failure_summary.txt")
                with open(diag_path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(summary)
                log_debug(f"{step_info} MAPDL {label} SOLVE 失败诊断已写入: {diag_path}", "WARN")
            except Exception:
                pass
            log_debug(f"{step_info} MAPDL {label} SOLVE 失败上下文:\n{summary[-12000:]}", "WARN")
        else:
            log_debug(f"{step_info} MAPDL {label} SOLVE 失败，但未在 run_dir={run_dir or 'unknown'} 中提取到 ERROR/RDSF/RADIOSITY 关键词上下文", "WARN")
        raise RuntimeError(f"MAPDL {label} SOLVE 失败: {exc}; run_dir={run_dir or 'unknown'}") from exc


def _is_mapdl_license_failure(text):
    text_l = str(text or "").lower()
    return (
        "ansys license manager error" in text_l
        or "cannot connect to license server" in text_l
        or "flexnet licensing error" in text_l
        or "license path" in text_l and "1055@localhost" in text_l
    )


def launch_mapdl_robust(nproc=1, ram=4096):
    """用独立运行目录和候选端口启动 MAPDL，避免默认 50052 端口/孤儿进程导致连接失败。"""
    attempts = max(_env_int("FIRSTORDER_MAPDL_LAUNCH_ATTEMPTS", 4), 1)
    timeout_s = max(_env_int("FIRSTORDER_MAPDL_CONNECT_TIMEOUT_SEC", 120), 30)
    start_timeout_s = max(_env_int("FIRSTORDER_MAPDL_START_TIMEOUT_SEC", 180), timeout_s)
    base_run_dir = os.path.abspath(os.environ.get("FIRSTORDER_MAPDL_RUN_LOCATION", os.path.join(os.getcwd(), "_mapdl_firstorder_runs")))
    os.makedirs(base_run_dir, exist_ok=True)
    additional_switches = os.environ.get("FIRSTORDER_MAPDL_ADDITIONAL_SWITCHES", "")
    last_exc = None
    for idx, port in enumerate(_mapdl_candidate_ports(attempts), start=1):
        run_dir = os.path.join(base_run_dir, f"try_{idx:02d}_port_{int(port)}")
        os.makedirs(run_dir, exist_ok=True)
        mapdl_output_path = os.path.join(run_dir, "mapdl_launch.out")
        try:
            log_debug(
                f"MAPDL 启动尝试 {idx}/{attempts}: port={int(port)}, run_location={run_dir}, "
                f"timeout={timeout_s}s, start_timeout={start_timeout_s}s, output={mapdl_output_path}",
                "WARN" if idx > 1 else "INFO",
            )
            return launch_mapdl(
                nproc=int(nproc),
                ram=int(ram),
                # 不传 ip：PyMAPDL 0.72 在 Windows 本机启动时传 ip=127.0.0.1 可能走异常连接路径；
                # 本机最小探针验证 port+run_location 可正常启动并连接。
                port=int(port),
                run_location=run_dir,
                jobname=f"fo_open_cage_{idx:02d}",
                override=True,
                timeout=int(timeout_s),
                start_timeout=int(start_timeout_s),
                cleanup_on_exit=True,
                remove_temp_dir_on_exit=False,
                additional_switches=additional_switches,
                mapdl_output=mapdl_output_path,
                loglevel="ERROR",
            )
        except Exception as exc:
            last_exc = exc
            text = str(exc)
            pid = _extract_pid_from_text(text)
            if pid is not None:
                _kill_process_tree(pid)
            summary = _summarize_mapdl_launch_failure(run_dir)
            if summary:
                log_debug(f"MAPDL 启动输出诊断:\n{summary}", "WARN")
            log_debug(f"MAPDL 启动尝试 {idx}/{attempts} 失败: {text}", "WARN")
            if _is_mapdl_license_failure(summary):
                raise RuntimeError(
                    "MAPDL 启动失败：ANSYS 许可证服务器不可用或许可证路径错误。"
                    "当前 MAPDL 输出指向 1055@localhost；请启动 ANSYS License Manager，或修正 ANSYS_LMD_LICENSE_FILE。"
                ) from exc
    raise RuntimeError(
        "MAPDL 启动/连接失败：已尝试独立运行目录和多个端口。"
        "已在每个 try_*_port_* 目录写出 mapdl_launch.out，可先检查许可证服务/防火墙/MAPDL 安装。"
    ) from last_exc


def _write_apdl_tet4_mesh(mesh_file, points, tetra4_cells):
    points = np.asarray(points, dtype=float)
    tetra4_cells = np.asarray(tetra4_cells, dtype=int)
    with open(mesh_file, "w", encoding="ascii", newline="\n") as f:
        f.write("/PREP7\n")
        for nid, xyz in enumerate(points, start=1):
            f.write(f"N,{nid},{xyz[0]:.16e},{xyz[1]:.16e},{xyz[2]:.16e}\n")
        for eid, conn in enumerate(tetra4_cells, start=1):
            f.write(
                "EN," + str(eid) + "," + ",".join(str(int(n)) for n in conn[:4]) + "\n"
            )
        f.write("ALLSEL,ALL\n")


def _write_apdl_tet10_mesh(mesh_file, points, tetra10_cells):
    points = np.asarray(points, dtype=float)
    tetra10_cells = np.asarray(tetra10_cells, dtype=int)
    with open(mesh_file, "w", encoding="ascii", newline="\n") as f:
        f.write("/PREP7\n")
        for nid, xyz in enumerate(points, start=1):
            f.write(f"N,{nid},{xyz[0]:.16e},{xyz[1]:.16e},{xyz[2]:.16e}\n")
        for eid, conn in enumerate(tetra10_cells, start=1):
            f.write(
                "EN," + str(eid) + "," + ",".join(str(int(n)) for n in conn[:8]) + "\n"
            )
            f.write("EMORE," + ",".join(str(int(n)) for n in conn[8:]) + "\n")
        f.write("ALLSEL,ALL\n")


def _write_mp_table(mapdl, prop, mat_id, temp_points_c, values):
    temp_points_c = list(map(float, temp_points_c))
    values = list(map(float, values))
    chunk = 6
    for i in range(0, len(temp_points_c), chunk):
        t_chunk = temp_points_c[i : i + chunk]
        v_chunk = values[i : i + chunk]
        slot = i + 1
        mapdl.mptemp(slot, *t_chunk)
        mapdl.mpdata(prop, mat_id, slot, *v_chunk)


def _get_param_float(mapdl, name, default=None):
    try:
        return float(mapdl.parameters[name])
    except Exception:
        return default


def _get_mesh_counts(mapdl):
    mapdl.run("*GET,NN_TMP,NODE,,COUNT")
    mapdl.run("*GET,NE_TMP,ELEM,,COUNT")
    n_nodes = int(_get_param_float(mapdl, "NN_TMP", 0))
    n_elems = int(_get_param_float(mapdl, "NE_TMP", 0))
    return n_nodes, n_elems


def _count_selected_nodes(mapdl):
    mapdl.run("*GET,NCOUNT,NODE,0,COUNT")
    return int(_get_param_float(mapdl, "NCOUNT", 0))


def _select_node_ids_in_mapdl(mapdl, node_ids, component_name=None):
    """按节点号批量选择 MAPDL 节点；连续号段用 NSEL range 压缩，避免十万级逐节点命令。"""
    ids = np.asarray(node_ids, dtype=int).ravel()
    ids = np.unique(ids[ids > 0])
    mapdl.nsel("NONE")
    if ids.size == 0:
        if component_name:
            mapdl.run(f"CM,{component_name},NODE")
        return 0

    start = int(ids[0])
    prev = int(ids[0])
    first = True
    for value in ids[1:]:
        value = int(value)
        if value == prev + 1:
            prev = value
            continue
        op = "S" if first else "A"
        mapdl.run(f"NSEL,{op},NODE,,{start},{prev},1")
        first = False
        start = prev = value
    op = "S" if first else "A"
    mapdl.run(f"NSEL,{op},NODE,,{start},{prev},1")
    selected_count = _count_selected_nodes(mapdl)
    if component_name:
        mapdl.run(f"CM,{component_name},NODE")
    return int(selected_count)


def _compact_mesh_nodes(points, element_cells):
    """删除不属于任何体单元的孤立节点，并将单元连接重编号，避免 MAPDL 冷钉扎未耦合节点。"""
    points = np.asarray(points, dtype=float)
    cells = np.asarray(element_cells, dtype=int)
    if points.ndim != 2 or points.shape[0] == 0 or cells.size == 0:
        return points, cells, {"removed_unused_nodes": 0, "node_count_before": int(len(points)), "node_count_after": int(len(points))}
    used = np.unique(cells.ravel())
    used = used[(used >= 1) & (used <= len(points))]
    if used.size == 0:
        raise RuntimeError("体网格单元未引用任何有效节点，无法写入 MAPDL")
    if used.size == len(points) and np.array_equal(used, np.arange(1, len(points) + 1, dtype=int)):
        return points, cells, {"removed_unused_nodes": 0, "node_count_before": int(len(points)), "node_count_after": int(len(points))}
    remap = np.zeros(len(points) + 1, dtype=int)
    remap[used] = np.arange(1, used.size + 1, dtype=int)
    if np.any(remap[cells] <= 0):
        raise RuntimeError("体网格单元包含越界/未映射节点，无法压缩节点编号")
    compact_points = points[used - 1]
    compact_cells = remap[cells]
    return compact_points, compact_cells.astype(int), {
        "removed_unused_nodes": int(len(points) - len(compact_points)),
        "node_count_before": int(len(points)),
        "node_count_after": int(len(compact_points)),
    }


def _tetra_mesh_volume(points, element_cells):
    """按体单元角点体积求和，给 open-cage sidecar 功率热源换算 HGEN。"""
    pts = np.asarray(points, dtype=float)
    cells = np.asarray(element_cells, dtype=int)
    if pts.ndim != 2 or pts.shape[1] < 3 or cells.ndim != 2 or cells.shape[0] == 0 or cells.shape[1] < 4:
        return float("nan")
    try:
        corner = cells[:, :4] - 1
        valid = np.all((corner >= 0) & (corner < len(pts)), axis=1)
        corner = corner[valid]
        if corner.size == 0:
            return float("nan")
        xyz = pts[corner]
        vols = np.abs(np.einsum("ij,ij->i", xyz[:, 1] - xyz[:, 0], np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 0]))) / 6.0
        vols = vols[np.isfinite(vols) & (vols > 0.0)]
        return float(np.sum(vols)) if vols.size else float("nan")
    except Exception:
        return float("nan")


def _validate_electrode_contact_geometry_constraints(
    points,
    top_electrode_node_ids,
    bottom_electrode_node_ids,
    height,
    electrode_radius_tol,
    step_info="几何硬约束",
):
    """验证电极/长度硬约束：两端电极为直径 5 mm 圆盘，器件端面不强制为完整圆面。"""
    pts = np.asarray(points, dtype=float)
    top_ids = np.asarray(top_electrode_node_ids, dtype=int).ravel()
    bottom_ids = np.asarray(bottom_electrode_node_ids, dtype=int).ravel()
    electrode_radius = float(ELECTRODE_RADIUS_M)
    expected_height = float(FIXED_HEIGHT_M)
    electrode_area = float(ELECTRODE_AREA_M)
    height_tol = float(GEOMETRY_HARD_CONSTRAINT_REL_TOL)
    radius_tol = max(float(electrode_radius_tol), electrode_radius * 0.01)

    issues = []
    if pts.ndim != 2 or pts.shape[1] < 3 or pts.size == 0:
        issues.append("points为空或维度非法")
    if top_ids.size == 0:
        issues.append("顶端无节点落入直径5mm电极圆盘，端部与电极无接触")
    if bottom_ids.size == 0:
        issues.append("底端无节点落入直径5mm电极圆盘，端部与电极无接触")

    height_rel_err = abs(float(height) - expected_height) / max(expected_height, 1e-30)
    if height_rel_err > height_tol:
        issues.append(f"高度={float(height):.6e}m 偏离固定15mm {height_rel_err:.2%}")

    def _contact_diag(ids, label):
        if pts.ndim != 2 or pts.shape[1] < 3 or ids.size == 0:
            return {
                "count": int(ids.size),
                "r_min": float("nan"),
                "r_p98": float("nan"),
                "r_max": float("nan"),
                "outside_count": 0,
            }
        valid_ids = ids[(ids >= 1) & (ids <= len(pts))]
        if valid_ids.size == 0:
            issues.append(f"{label}电极接触节点编号越界")
            return {
                "count": 0,
                "r_min": float("nan"),
                "r_p98": float("nan"),
                "r_max": float("nan"),
                "outside_count": 0,
            }
        r = np.hypot(pts[valid_ids - 1, 0], pts[valid_ids - 1, 1])
        outside_count = int(np.count_nonzero(r > electrode_radius + radius_tol))
        if outside_count > 0:
            issues.append(
                f"{label}电极接触节点有{outside_count}个超出5mm电极圆盘容差，"
                f"r_max={float(np.max(r)):.6e}m"
            )
        return {
            "count": int(valid_ids.size),
            "r_min": float(np.min(r)),
            "r_p98": float(np.percentile(r, 98.0)),
            "r_max": float(np.max(r)),
            "outside_count": outside_count,
        }

    top_contact = _contact_diag(top_ids, "顶端")
    bottom_contact = _contact_diag(bottom_ids, "底端")

    if issues:
        raise RuntimeError("电极接触/长度硬约束不满足: " + "; ".join(issues))

    diag = {
        "electrode_radius_m": electrode_radius,
        "electrode_diameter_m": 2.0 * electrode_radius,
        "electrode_area_m2": electrode_area,
        "expected_height_m": expected_height,
        "height_rel_err": float(height_rel_err),
        "radius_tol_m": float(radius_tol),
        "top_contact_node_count": int(top_contact["count"]),
        "top_contact_radius_min_m": float(top_contact["r_min"]),
        "top_contact_radius_p98_m": float(top_contact["r_p98"]),
        "top_contact_radius_max_m": float(top_contact["r_max"]),
        "bottom_contact_node_count": int(bottom_contact["count"]),
        "bottom_contact_radius_min_m": float(bottom_contact["r_min"]),
        "bottom_contact_radius_p98_m": float(bottom_contact["r_p98"]),
        "bottom_contact_radius_max_m": float(bottom_contact["r_max"]),
        "height_rel_tol": height_tol,
    }
    log_debug(
        f"{step_info} 电极接触/长度硬约束通过: H={float(height):.6e}m, "
        f"electrode_R={electrode_radius:.6e}m, "
        f"top_contact_nodes={top_contact['count']}, top_r={top_contact['r_min']:.6e}-{top_contact['r_max']:.6e}m, "
        f"bottom_contact_nodes={bottom_contact['count']}, bottom_r={bottom_contact['r_min']:.6e}-{bottom_contact['r_max']:.6e}m, "
        f"radius_tol={radius_tol:.3e}m",
        "INFO",
    )
    return diag


def _load_cdb_mesh(mapdl, cdb_file, element_order="tetra10", thermal_only_device=False):
    mapdl.finish()
    mapdl.clear()
    mapdl.prep7()
    mapdl.units("SI")
    mapdl.run(f"TOFFST,{ABS0}")
    mapdl.run(f"STEF,{SIGMA}")

    # 根据网格阶次选择对应的体单元类型。
    # 常规路径使用 SOLID227 热-电耦合；open-cage sidecar thermal-only 只需 HGEN+TEMP，可切为 SOLID70 避免 VOLT small-pivot。
    # 重要：SOLID70 只接受 8 节点六面体/6 节点棱柱/4 节点四面体，不能导入 tetra10 的 10 节点四面体。
    if bool(thermal_only_device):
        if str(element_order).strip().lower() != "tetra4":
            raise RuntimeError(
                f"thermal-only SOLID70 路径要求 tetra4 网格，当前 element_order={element_order!r}。"
                "请保持默认 FIRSTORDER_OPEN_CAGE_FORCE_TETRA4_FOR_THERMAL_ONLY=1，或显式设置 FIRSTORDER_MESH_ELEMENT_ORDER=tetra4 后重跑。"
            )
        mapdl.et(1, 70)
    else:
        # SOLID227: 10节点四面体，支持热-电耦合 (KEYOPT(1)=110)
        # 对于 tetra4 网格，ANSYS 会自动处理 4 节点子集；对于 tetra10 网格，完整使用 10 节点。
        mapdl.et(1, 227)
        mapdl.keyopt(1, 1, 110)
    # 显式黑体外包络改用 SOLID70 热实体薄壁，避免 SHELL131 在 Radiosity 中触发内部 node 0 pivot。
    # SOLID70 只含 TEMP DOF，所有环境节点后续固定为 T0，不参与电场耦合。
    mapdl.et(3, 70)
    # LINK33 仅作为隐式电极一维固体导热热阻，不生成电极实体几何；端面温度仍是未知量。
    mapdl.et(IMPLICIT_ELECTRODE_LINK_TYPE_ID, 33)

    mapdl.type(1)
    mapdl.mat(1)
    try:
        mapdl.real(1)
    except Exception:
        pass
    remote_name = os.path.basename(cdb_file)
    mapdl.upload(cdb_file, progress_bar=False)
    fname, ext = os.path.splitext(remote_name)
    mapdl.input(fname, ext[1:].lower())
    n_nodes, n_elems = _get_mesh_counts(mapdl)
    if n_nodes <= 0 or n_elems <= 0:
        raise RuntimeError(
            f"APDL网格导入后节点/单元为0: nodes={n_nodes}, elems={n_elems}"
        )
    mapdl.prep7()


# ==================== 3D SDF 几何生成 ====================
def _make_centered_grid(nx, ny, nz, span_x, span_y, span_z, z_center=None):
    x = np.linspace(-0.5 * span_x, 0.5 * span_x, nx)
    y = np.linspace(-0.5 * span_y, 0.5 * span_y, ny)
    if z_center is None:
        z_center = 0.5 * span_z
    z = np.linspace(z_center - 0.5 * span_z, z_center + 0.5 * span_z, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    origin = np.array([x[0], y[0], z[0]], dtype=float)
    spacing = np.array(
        [
            x[1] - x[0] if nx > 1 else span_x,
            y[1] - y[0] if ny > 1 else span_y,
            z[1] - z[0] if nz > 1 else span_z,
        ]
    )
    return X, Y, Z, origin, spacing


def create_sample_cylinder_sdf(
    nx=SDF_GRID_NX, ny=SDF_GRID_NY, nz=SDF_GRID_NZ, radius=R0, height=H0
):
    span_x = span_y = 2.4 * radius
    span_z = 1.2 * height  # 增加 z 范围，让圆柱上下都有 padding
    X, Y, Z, origin, spacing = _make_centered_grid(
        nx, ny, nz, span_x, span_y, span_z, z_center=0.5 * height
    )
    radial = np.sqrt(X**2 + Y**2)
    sdf_radial = radial - radius
    sdf_bottom = -Z
    sdf_top = Z - height
    sdf = np.maximum(sdf_radial, np.maximum(sdf_bottom, sdf_top))
    return sdf, origin, spacing


def create_hollow_cylinder_sdf(
    nx=SDF_GRID_NX,
    ny=SDF_GRID_NY,
    nz=SDF_GRID_NZ,
    outer_radius=R0,
    inner_radius=0.9e-3,
    height=H0,
):
    sdf_outer, origin, spacing = create_sample_cylinder_sdf(
        nx, ny, nz, outer_radius, height
    )
    x = origin[0] + np.arange(nx) * spacing[0]
    y = origin[1] + np.arange(ny) * spacing[1]
    z = origin[2] + np.arange(nz) * spacing[2]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    radial = np.sqrt(X**2 + Y**2)
    sdf_inner = inner_radius - radial
    sdf = np.maximum(sdf_outer, sdf_inner)
    return sdf, origin, spacing


def create_finned_cylinder_sdf(
    nx=SDF_GRID_NX, ny=SDF_GRID_NY, nz=SDF_GRID_NZ, radius=R0, height=H0
):
    span_x = span_y = 3.6 * radius
    span_z = 1.1 * height
    X, Y, Z, origin, spacing = _make_centered_grid(nx, ny, nz, span_x, span_y, span_z)

    radial = np.sqrt(X**2 + Y**2)
    sdf_core = np.maximum(radial - radius, np.maximum(-Z, Z - height))

    fin_len = 0.9e-3
    fin_thick = 0.45e-3
    z1 = 0.15 * height
    z2 = 0.85 * height

    def box_sdf(xc, yc, zc, hx, hy, hz):
        qx = np.abs(X - xc) - hx
        qy = np.abs(Y - yc) - hy
        qz = np.abs(Z - zc) - hz
        outside = np.sqrt(
            np.maximum(qx, 0.0) ** 2
            + np.maximum(qy, 0.0) ** 2
            + np.maximum(qz, 0.0) ** 2
        )
        inside = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
        return outside + inside

    hz = 0.5 * (z2 - z1)
    zc = 0.5 * (z1 + z2)
    fin_xp = box_sdf(
        radius + 0.5 * fin_len, 0.0, zc, 0.5 * fin_len, 0.5 * fin_thick, hz
    )
    fin_xn = box_sdf(
        -(radius + 0.5 * fin_len), 0.0, zc, 0.5 * fin_len, 0.5 * fin_thick, hz
    )
    fin_yp = box_sdf(
        0.0, radius + 0.5 * fin_len, zc, 0.5 * fin_thick, 0.5 * fin_len, hz
    )
    fin_yn = box_sdf(
        0.0, -(radius + 0.5 * fin_len), zc, 0.5 * fin_thick, 0.5 * fin_len, hz
    )

    sdf = np.minimum.reduce([sdf_core, fin_xp, fin_xn, fin_yp, fin_yn])
    return sdf, origin, spacing


def create_pitted_cylinder_sdf(
    nx=SDF_GRID_NX, ny=SDF_GRID_NY, nz=SDF_GRID_NZ, radius=R0, height=H0
):
    sdf_outer, origin, spacing = create_sample_cylinder_sdf(nx, ny, nz, radius, height)
    x = origin[0] + np.arange(nx) * spacing[0]
    y = origin[1] + np.arange(ny) * spacing[1]
    z = origin[2] + np.arange(nz) * spacing[2]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    pit_r = 0.6e-3
    centers = [
        (radius * 0.75, 0.0, 0.35 * height),
        (-radius * 0.70, 0.0, 0.65 * height),
        (0.0, radius * 0.72, 0.50 * height),
    ]
    pits = []
    for cx, cy, cz in centers:
        pits.append(pit_r - np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2))
    sdf = sdf_outer
    for pit in pits:
        sdf = np.maximum(sdf, pit)
    return sdf, origin, spacing


def create_ml_optimized_hollow_sdf(
    nx=SDF_GRID_NX, ny=SDF_GRID_NY, nz=SDF_GRID_NZ, height=H0
):
    """
    ML 优化的空心圆柱体，内外半径沿高度变化，并自动等体积放缩。
    数据来源：train_shape.py 机器学习输出 + ansys_dynamic_out(1).csv
    
    处理策略：
    - 保持 ML 给出的轴向半径分布趋势不变
    - 对全部半径统一乘以放缩因子 k
    - 使总体积恢复到原始实心圆柱体积 pi * R0^2 * H0
    
    【几何优化方向】v2：
    - 减少中部空心程度（r_in 从 1.88mm 降至 1.32mm）
    - 减少外表面起伏（r_out 更平缓）
    - 目标：减少散热面积，推高温度至 2950±50℃
    - 物理意义：更紧凑的结构，有效发热更集中
    """
    z_heights = np.array([
        0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
        5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5,
        10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0
    ]) * 1e-3

    r_in_base = np.array([
        0.0000, 0.1800, 0.4200, 0.7500, 1.0500, 1.2800, 1.4500, 1.5800, 1.6800, 1.7500,
        1.8100, 1.8400, 1.8600, 1.8750, 1.8800, 1.8800, 1.8800, 1.8750, 1.8600, 1.8400,
        1.8100, 1.7500, 1.6800, 1.5800, 1.4500, 1.2800, 1.0500, 0.7500, 0.4200, 0.1800, 0.0000
    ]) * 1e-3

    r_out_base = np.array([
        2.5000, 2.4850, 2.4600, 2.4200, 2.3800, 2.3300, 2.2800, 2.2200, 2.1600, 2.1100,
        2.0700, 2.0400, 2.0200, 2.0100, 2.0000, 2.0000, 2.0000, 2.0100, 2.0200, 2.0400,
        2.0700, 2.1100, 2.1600, 2.2200, 2.2800, 2.3300, 2.3800, 2.4200, 2.4600, 2.4850, 2.5000
    ]) * 1e-3

    dz = np.diff(z_heights)
    r_out_mid = 0.5 * (r_out_base[:-1] + r_out_base[1:])
    r_in_mid = 0.5 * (r_in_base[:-1] + r_in_base[1:])
    volume_base = np.sum(np.pi * (r_out_mid**2 - r_in_mid**2) * dz)
    volume_target = np.pi * (R0**2) * height
    scale_factor = (volume_target / max(volume_base, 1e-18)) ** 0.5

    r_in_scaled = r_in_base * scale_factor
    r_out_scaled = r_out_base * scale_factor

    min_thickness = float(np.min(r_out_scaled - r_in_scaled))
    log_debug(
        f"ML 构型等体积放缩: V_base={volume_base * 1e9:.2f} mm^3, "
        f"V_target={volume_target * 1e9:.2f} mm^3, "
        f"scale={scale_factor:.4f}, min_thickness={min_thickness * 1e3:.4f} mm",
        "INFO",
    )

    span_r = float(np.max(r_out_scaled))
    span_x = span_y = 3.0 * span_r
    span_z = 1.1 * height
    X, Y, Z, origin, spacing = _make_centered_grid(
        nx, ny, nz, span_x, span_y, span_z, z_center=0.5 * height
    )

    radial = np.sqrt(X**2 + Y**2)
    r_in_interp = np.interp(Z.ravel(), z_heights, r_in_scaled).reshape(Z.shape)
    r_out_interp = np.interp(Z.ravel(), z_heights, r_out_scaled).reshape(Z.shape)

    sdf_outer = radial - r_out_interp
    sdf_inner = r_in_interp - radial
    sdf_bottom = -Z
    sdf_top = Z - height
    sdf = np.maximum(sdf_outer, np.maximum(sdf_inner, np.maximum(sdf_bottom, sdf_top)))

    return sdf, origin, spacing



def _is_final_design_geometry():
    return SDF_MATRIX is None and str(SAMPLE_GEOMETRY).strip().lower() in {
        "final_design",
        "final_design_stl",
        "external_stl",
    }


def build_sdf_geometry():
    if SDF_MATRIX is not None:
        sdf_matrix, origin, spacing = SDF_MATRIX
        return (
            np.asarray(sdf_matrix, dtype=float),
            np.asarray(origin, dtype=float),
            np.asarray(spacing, dtype=float),
        )

    mode = str(SAMPLE_GEOMETRY).strip().lower()
    if mode in {"final_design", "final_design_stl", "external_stl"}:
        return None, None, None
    if mode == "solid_cylinder":
        return create_sample_cylinder_sdf()
    if mode == "hollow_cylinder":
        return create_hollow_cylinder_sdf()
    if mode == "finned_cylinder":
        return create_finned_cylinder_sdf()
    if mode == "pitted_cylinder":
        return create_pitted_cylinder_sdf()
    if mode == "ml_optimized_hollow":
        return create_ml_optimized_hollow_sdf()
    raise ValueError(f"未知 SAMPLE_GEOMETRY: {SAMPLE_GEOMETRY}")


# ==================== SDF -> Marching Cubes -> 光滑 STL -> Gmsh 体网格 ====================
def compute_local_feature_size_from_sdf(sdf_matrix, spacing):
    """从 SDF 内部计算最小局部特征尺寸（距离变换）"""
    try:
        from scipy import ndimage
    except ImportError:
        log_debug("缺少 scipy，无法计算 3D 最小特征尺寸，回退到 None", "WARN")
        return None

    sdf_matrix = np.asarray(sdf_matrix, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    interior = sdf_matrix < 0.0

    if not np.any(interior):
        log_debug("SDF 内部区域为空，无法计算最小特征尺寸", "WARN")
        return None

    try:
        dist = ndimage.distance_transform_edt(interior, sampling=spacing)
        positive = dist[dist > 0.0]
        if positive.size == 0:
            return None
        l_local_min = 2.0 * float(np.min(positive))
        log_debug(f"从 SDF 计算得到最小局部特征尺寸: {l_local_min * 1e3:.4f} mm")
        return l_local_min
    except Exception as exc:
        log_debug(f"SDF 最小特征尺寸计算失败: {exc}", "WARN")
        return None


def _reduce_surface_mesh(vertices, faces, max_surface_triangles):
    """
    表面简化策略：
    1. 如果三角面数已经 <= max_surface_triangles，直接返回
    2. 尝试用 pyvista.decimate() 降面
    3. 如果 decimate 成功且保持水密，返回简化后的网格
    4. 如果 decimate 失败或破坏水密性，直接返回原始 Marching Cubes 表面
       （宁可用更多三角面保持拓扑完整，也不要用抽样破坏拓扑）
    """
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)

    if len(faces) <= max_surface_triangles:
        return vertices, faces

    try:
        import pyvista as pv
    except ImportError:
        log_debug(
            f"缺少 pyvista，保留原始 Marching Cubes 表面: {len(faces)} 三角面",
            "WARN",
        )
        return vertices, faces

    # 尝试 decimate 降面
    try:
        poly_faces = np.column_stack(
            [np.full(len(faces), 3, dtype=np.int64), faces]
        ).ravel()
        mesh = pv.PolyData(vertices, poly_faces)
        mesh.compute_normals(inplace=True)

        reduction = 1.0 - float(max_surface_triangles) / float(len(faces))
        reduction = min(max(reduction, 0.0), 0.95)
        simplified = mesh.decimate(reduction)
        simp_faces = simplified.faces.reshape(-1, 4)[:, 1:4]
        simp_vertices = np.asarray(simplified.points, dtype=float)

        # 检查简化后的网格是否仍然水密；少量开边界用中心扇面封口，避免 open-cage union SDF 回退到 30 万面。
        simp_faces = np.asarray(simp_faces, dtype=int)
        is_watertight, n_non_manifold = _check_mesh_watertight(simp_faces)
        if not is_watertight:
            capped_vertices, capped_faces, capped_loops = _cap_open_boundary_loops(simp_vertices, simp_faces)
            capped_ok, capped_non_manifold = _check_mesh_watertight(capped_faces)
            if capped_ok:
                simp_vertices, simp_faces = capped_vertices, capped_faces
                is_watertight = True
                log_debug(
                    f"decimate 后发现 {n_non_manifold} 条开边界，已封口 {capped_loops} 个小孔以保持水密。",
                    "WARN",
                )
            else:
                n_non_manifold = capped_non_manifold
        if is_watertight:
            log_debug(f"表面简化成功: {len(faces)} -> {len(simp_faces)} 三角面")
            return simp_vertices, np.asarray(simp_faces, dtype=int)

        try:
            simplified = mesh.decimate_pro(
                reduction,
                preserve_topology=True,
                splitting=False,
                boundary_vertex_deletion=False,
            )
            pro_faces = np.asarray(simplified.faces.reshape(-1, 4)[:, 1:4], dtype=int)
            pro_vertices = np.asarray(simplified.points, dtype=float)
            is_watertight, n_non_manifold = _check_mesh_watertight(pro_faces)
            if not is_watertight:
                capped_vertices, capped_faces, capped_loops = _cap_open_boundary_loops(pro_vertices, pro_faces)
                capped_ok, capped_non_manifold = _check_mesh_watertight(capped_faces)
                if capped_ok:
                    pro_vertices, pro_faces = capped_vertices, capped_faces
                    is_watertight = True
                    log_debug(
                        f"decimate_pro 后发现 {n_non_manifold} 条开边界，已封口 {capped_loops} 个小孔以保持水密。",
                        "WARN",
                    )
                else:
                    n_non_manifold = capped_non_manifold
            if is_watertight:
                log_debug(f"表面 decimate_pro 简化成功: {len(faces)} -> {len(pro_faces)} 三角面")
                return pro_vertices, np.asarray(pro_faces, dtype=int)
        except Exception as exc:
            log_debug(f"decimate_pro 失败 ({exc})，继续回退原始表面", "WARN")

        log_debug(
            f"decimate 破坏了水密性 ({n_non_manifold} 条非流形边)，回退原始表面: {len(faces)} 三角面",
            "WARN",
        )
        return vertices, faces

    except Exception as e:
        log_debug(
            f"decimate 失败 ({e})，回退原始表面: {len(faces)} 三角面",
            "WARN",
        )
        return vertices, faces


def _repair_surface_mesh(vertices, faces):
    """尝试修复 Marching Cubes/降面后的表面：清理重复点、保留最大连通域。"""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    is_watertight, n_non_manifold = _check_mesh_watertight(faces)
    if is_watertight:
        return vertices, faces

    try:
        import pyvista as pv
    except ImportError:
        log_debug(
            f"缺少 pyvista，无法修复非闭合表面 ({n_non_manifold} 条非流形边)",
            "WARN",
        )
        return vertices, faces

    try:
        poly_faces = np.column_stack(
            [np.full(len(faces), 3, dtype=np.int64), faces]
        ).ravel()
        mesh = pv.PolyData(vertices, poly_faces)
        mesh = mesh.clean(point_merging=True)

        try:
            mesh = mesh.connectivity(extraction_mode="largest")
        except Exception:
            try:
                mesh = mesh.extract_largest()
            except Exception:
                pass

        # 注意：删除了 fill_holes，因为它在复杂表面上可能非常耗时
        # 改为直接检查修复后的闭合性

        repaired_faces = mesh.faces.reshape(-1, 4)[:, 1:4]
        repaired_vertices = np.asarray(mesh.points, dtype=float)
        ok, repaired_non_manifold = _check_mesh_watertight(repaired_faces)
        if ok:
            log_debug(
                f"表面修复成功: 非流形边 {n_non_manifold} -> 0, 三角面={len(repaired_faces)}"
            )
            return repaired_vertices, np.asarray(repaired_faces, dtype=int)

        log_debug(
            f"表面修复后仍非闭合: {repaired_non_manifold} 条非流形边，保留原始表面",
            "WARN",
        )
        return vertices, faces
    except Exception as exc:
        log_debug(f"表面修复失败，保留原始表面: {exc}", "WARN")
        return vertices, faces


def _check_mesh_watertight(faces):
    """检查三角网格是否闭合（水密）：每条边应恰好属于 2 个三角面"""
    faces = np.asarray(faces, dtype=int)
    edge_count = {}
    for tri in faces:
        edges = [
            tuple(sorted((int(tri[0]), int(tri[1])))),
            tuple(sorted((int(tri[1]), int(tri[2])))),
            tuple(sorted((int(tri[2]), int(tri[0])))),
        ]
        for edge in edges:
            edge_count[edge] = edge_count.get(edge, 0) + 1
    non_manifold = [edge for edge, count in edge_count.items() if count != 2]
    return len(non_manifold) == 0, len(non_manifold)


def _cap_open_boundary_loops(vertices, faces):
    """对少量 count=1 的开边界环做中心扇面封口；若存在真非流形边则不修改。"""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    edge_count = {}
    for tri in faces:
        edges = (
            tuple(sorted((int(tri[0]), int(tri[1])))),
            tuple(sorted((int(tri[1]), int(tri[2])))),
            tuple(sorted((int(tri[2]), int(tri[0])))),
        )
        for edge in edges:
            edge_count[edge] = edge_count.get(edge, 0) + 1

    boundary_edges = [edge for edge, count in edge_count.items() if count == 1]
    hard_edges = [edge for edge, count in edge_count.items() if count > 2]
    if not boundary_edges:
        return vertices, faces, 0
    if hard_edges:
        duplicated_faces = faces.tolist()
        new_vertices = vertices.tolist()
        fixed_hard_edges = 0
        for edge in hard_edges:
            incident = [idx for idx, tri in enumerate(faces) if int(edge[0]) in tri and int(edge[1]) in tri]
            for face_idx in incident[2:]:
                tri = [int(v) for v in faces[face_idx]]
                replace_map = {}
                for vid in edge:
                    replace_map[int(vid)] = len(new_vertices)
                    new_vertices.append([float(x) for x in vertices[int(vid)]])
                duplicated_faces[face_idx] = [replace_map.get(int(v), int(v)) for v in tri]
                fixed_hard_edges += 1
        vertices = np.asarray(new_vertices, dtype=float)
        faces = np.asarray(duplicated_faces, dtype=int)
        edge_count = {}
        for tri in faces:
            for edge in (
                tuple(sorted((int(tri[0]), int(tri[1])))),
                tuple(sorted((int(tri[1]), int(tri[2])))),
                tuple(sorted((int(tri[2]), int(tri[0])))),
            ):
                edge_count[edge] = edge_count.get(edge, 0) + 1
        boundary_edges = [edge for edge, count in edge_count.items() if count == 1]
        hard_edges = [edge for edge, count in edge_count.items() if count > 2]
        if hard_edges:
            return vertices, faces, fixed_hard_edges

    adj = {}
    for a, b in boundary_edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if any(len(neigh) != 2 for neigh in adj.values()):
        return vertices, faces, 0

    used = set()
    new_vertices = vertices.tolist()
    new_faces = faces.tolist()
    loops_capped = 0
    for edge in boundary_edges:
        edge_key = tuple(sorted(edge))
        if edge_key in used:
            continue
        start, current = edge
        loop = [int(start)]
        prev = None
        closed = False
        for _ in range(len(boundary_edges) + 2):
            next_candidates = [n for n in adj[current] if tuple(sorted((current, n))) not in used]
            if not next_candidates:
                break
            if prev is not None and len(next_candidates) > 1:
                next_candidates = [n for n in next_candidates if n != prev] or next_candidates
            nxt = int(next_candidates[0])
            used.add(tuple(sorted((current, nxt))))
            prev, current = current, nxt
            if current == start:
                closed = True
                break
            loop.append(int(current))
        if not closed or len(loop) < 3:
            return vertices, faces, 0
        center = np.mean(vertices[np.asarray(loop, dtype=int)], axis=0)
        center_idx = len(new_vertices)
        new_vertices.append([float(center[0]), float(center[1]), float(center[2])])
        for i, a in enumerate(loop):
            b = loop[(i + 1) % len(loop)]
            new_faces.append([center_idx, int(a), int(b)])
        loops_capped += 1

    return np.asarray(new_vertices, dtype=float), np.asarray(new_faces, dtype=int), loops_capped



def _surface_mesh_signed_volume(vertices, faces):
    """用闭合三角面散度公式计算表面网格有符号体积。"""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    if vertices.ndim != 2 or vertices.shape[1] < 3 or faces.ndim != 2 or faces.shape[1] < 3 or len(faces) == 0:
        return 0.0
    tri_xyz = vertices[faces[:, :3]]
    signed = np.einsum("ij,ij->i", tri_xyz[:, 0, :], np.cross(tri_xyz[:, 1, :], tri_xyz[:, 2, :])) / 6.0
    return float(np.sum(signed))


def _safe_float(value, default=float("nan")):
    try:
        out = float(value)
        return out if np.isfinite(out) else default
    except Exception:
        return default


def _find_nested_value(data, key_names):
    keys = set(str(k) for k in key_names)
    stack = [data]
    visited = 0
    while stack and visited < 20000:
        obj = stack.pop()
        visited += 1
        if isinstance(obj, dict):
            for key in keys:
                if key in obj:
                    return obj[key]
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
    return None


def _path_for_display(path):
    try:
        return os.path.relpath(path)
    except Exception:
        return str(path)


def _final_design_input_search_dirs(search_dir="."):
    """同时支持从工作目录运行、以及直接运行输出目录内脚本时查找 final_design/sidecar。"""
    candidates = []
    for item in (search_dir, os.getcwd()):
        if item:
            candidates.append(str(item))
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if script_dir:
            candidates.append(script_dir)
    except Exception:
        pass

    out = []
    seen = set()
    for item in candidates:
        try:
            abs_dir = os.path.abspath(item)
        except Exception:
            continue
        key = os.path.normcase(abs_dir)
        if key in seen:
            continue
        seen.add(key)
        out.append(abs_dir)
    return out


def _resolve_final_design_input_path(file_name, search_dir="."):
    if not file_name:
        return None
    if os.path.isabs(file_name):
        return file_name if os.path.exists(file_name) else None
    for base_dir in _final_design_input_search_dirs(search_dir):
        path = os.path.join(base_dir, file_name)
        if os.path.exists(path):
            return path
    return None


def _load_open_cage_sidecar_metadata(search_dir="."):
    """读取 RL open-cage 导出的 sidecar 指标，用于 STL 评估时的半径、体积和网格诊断。"""
    search_dirs = _final_design_input_search_dirs(search_dir)
    out = {
        "is_open_cage": False,
        "metadata_file": "",
        "centerline_file": "",
        "tube_radius_mm_solved": float("nan"),
        "tube_radius_m": float("nan"),
        "path_length_total_mm": float("nan"),
        "max_outer_diameter_mm": float("nan"),
        "analytic_volume_mm3": float("nan"),
        "analytic_volume_m3": float("nan"),
        "volume_ratio": float("nan"),
        "fixed_voltage_v": float("nan"),
        "series_resistance_ohm": float("nan"),
        "joule_power_w_at_100v": float("nan"),
        "current_a_at_100v": float("nan"),
        "temperature_max_c_proxy": float("nan"),
        "radiation_total_w_proxy": float("nan"),
        "radiosity_radiating_side_area_mm2_proxy": float("nan"),
        "radiosity_visible_side_area_mm2_proxy": float("nan"),
        "self_shadow_loss_proxy": float("nan"),
        "radiosity_ray_escape_factor_area_weighted_proxy": float("nan"),
        "radiosity_ray_blocked_fraction_area_weighted_proxy": float("nan"),
        "height_mm": float("nan"),
        "electrode_radius_mm": float("nan"),
        "electrode_pad_thickness_mm": float("nan"),
        "centerline_ray_escape_summary_file": "",
        "stl_union_note": "",
    }
    for search_base in search_dirs:
        found = False
        for name in OPEN_CAGE_SIDECAR_FILES:
            path = os.path.join(search_base, name)
            if not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception as exc:
                log_debug(f"open-cage sidecar 读取失败: {_path_for_display(path)}, error={exc}", "WARN")
                continue
            tube_radius_mm = _safe_float(_find_nested_value(payload, ("tube_radius_mm_solved", "tube_radius_mm")))
            path_length_mm = _safe_float(_find_nested_value(payload, ("path_length_total_mm",)))
            max_outer_diameter_mm = _safe_float(_find_nested_value(payload, ("max_outer_diameter_mm",)))
            analytic_volume_mm3 = _safe_float(_find_nested_value(payload, ("analytic_volume_mm3", "target_initial_volume_mm3")))
            volume_ratio = _safe_float(_find_nested_value(payload, ("volume_ratio",)))
            fixed_voltage_v = _safe_float(_find_nested_value(payload, ("fixed_voltage_v",)))
            series_resistance_ohm = _safe_float(_find_nested_value(payload, ("series_resistance_ohm",)))
            joule_power_w_at_100v = _safe_float(_find_nested_value(payload, ("joule_power_w_at_100v", "joule_power_w")))
            current_a_at_100v = _safe_float(_find_nested_value(payload, ("current_a_at_100v", "current_a")))
            temperature_max_c_proxy = _safe_float(_find_nested_value(payload, ("temperature_max_c_proxy",)))
            radiation_total_w_proxy = _safe_float(_find_nested_value(payload, ("radiation_total_w_proxy",)))
            side_area_mm2 = _safe_float(_find_nested_value(payload, ("radiosity_radiating_side_area_mm2_proxy",)))
            visible_area_mm2 = _safe_float(_find_nested_value(payload, ("radiosity_visible_side_area_mm2_proxy",)))
            shadow_loss = _safe_float(_find_nested_value(payload, ("self_shadow_loss_proxy",)))
            ray_escape = _safe_float(_find_nested_value(payload, ("radiosity_ray_escape_factor_area_weighted_proxy",)))
            ray_blocked = _safe_float(_find_nested_value(payload, ("radiosity_ray_blocked_fraction_area_weighted_proxy",)))
            centerline_ray_summary_file = ""
            centerline_ray_summary_path = os.path.join(search_base, "centerline_ray_escape_summary.json")
            if os.path.exists(centerline_ray_summary_path):
                try:
                    with open(centerline_ray_summary_path, "r", encoding="utf-8") as f_ray:
                        ray_summary = json.load(f_ray)
                    ray_tracing = ray_summary.get("ray_tracing", {}) if isinstance(ray_summary, dict) else {}
                    summary_escape = _safe_float(ray_tracing.get("area_weighted_escape_factor", float("nan")))
                    summary_blocked = _safe_float(ray_tracing.get("area_weighted_blocked_fraction", float("nan")))
                    if np.isfinite(summary_escape) and summary_escape > 0.0:
                        ray_escape = float(summary_escape)
                        ray_blocked = float(summary_blocked) if np.isfinite(summary_blocked) else float(1.0 - summary_escape)
                        centerline_ray_summary_file = _path_for_display(centerline_ray_summary_path)
                except Exception as exc:
                    log_debug(f"centerline ray escape summary 读取失败: {_path_for_display(centerline_ray_summary_path)}, error={exc}", "WARN")
            height_mm = _safe_float(_find_nested_value(payload, ("height_mm",)))
            electrode_radius_mm = _safe_float(_find_nested_value(payload, ("electrode_radius_mm", "initial_radius_mm")))
            pad_thickness_mm = _safe_float(_find_nested_value(payload, ("electrode_pad_thickness_mm",)))
            notes = payload.get("notes", {}) if isinstance(payload, dict) else {}
            stl_union_note = ""
            if isinstance(notes, dict):
                stl_union_note = str(notes.get("stl_union", ""))
            is_open = bool(np.isfinite(tube_radius_mm) and tube_radius_mm > 0.0) or "fourier_open_cage" in name.lower()
            out.update({
                "is_open_cage": bool(is_open),
                "metadata_file": _path_for_display(path),
                "tube_radius_mm_solved": float(tube_radius_mm),
                "tube_radius_m": float(tube_radius_mm * 1.0e-3) if np.isfinite(tube_radius_mm) else float("nan"),
                "path_length_total_mm": float(path_length_mm),
                "max_outer_diameter_mm": float(max_outer_diameter_mm),
                "analytic_volume_mm3": float(analytic_volume_mm3),
                "analytic_volume_m3": float(analytic_volume_mm3 * 1.0e-9) if np.isfinite(analytic_volume_mm3) else float("nan"),
                "volume_ratio": float(volume_ratio),
                "fixed_voltage_v": float(fixed_voltage_v),
                "series_resistance_ohm": float(series_resistance_ohm),
                "joule_power_w_at_100v": float(joule_power_w_at_100v),
                "current_a_at_100v": float(current_a_at_100v),
                "temperature_max_c_proxy": float(temperature_max_c_proxy),
                "radiation_total_w_proxy": float(radiation_total_w_proxy),
                "radiosity_radiating_side_area_mm2_proxy": float(side_area_mm2),
                "radiosity_visible_side_area_mm2_proxy": float(visible_area_mm2),
                "self_shadow_loss_proxy": float(shadow_loss),
                "radiosity_ray_escape_factor_area_weighted_proxy": float(ray_escape),
                "radiosity_ray_blocked_fraction_area_weighted_proxy": float(ray_blocked),
                "height_mm": float(height_mm),
                "centerline_ray_escape_summary_file": centerline_ray_summary_file,
                "electrode_radius_mm": float(electrode_radius_mm),
                "electrode_pad_thickness_mm": float(pad_thickness_mm),
                "stl_union_note": stl_union_note,
            })
            found = True
            break
        if found:
            break
    for search_base in search_dirs:
        found = False
        for name in OPEN_CAGE_CENTERLINE_FILES:
            path = os.path.join(search_base, name)
            if os.path.exists(path):
                out["centerline_file"] = _path_for_display(path)
                out["is_open_cage"] = True
                found = True
                break
        if found:
            break
    return out


def _open_cage_tube_radius_m(open_cage_metadata):
    meta = open_cage_metadata if isinstance(open_cage_metadata, dict) else {}
    radius_m = _safe_float(meta.get("tube_radius_m", float("nan")))
    if np.isfinite(radius_m) and radius_m > 0.0:
        return radius_m
    radius_mm = _safe_float(meta.get("tube_radius_mm_solved", float("nan")))
    if np.isfinite(radius_mm) and radius_mm > 0.0:
        return radius_mm * 1.0e-3
    return float("nan")


def _open_cage_sidecar_target_power_w(open_cage_metadata, requested_voltage):
    meta = open_cage_metadata if isinstance(open_cage_metadata, dict) else {}
    v_req = abs(_safe_float(requested_voltage, float("nan")))
    if not (np.isfinite(v_req) and v_req > 0.0):
        return float("nan")
    r_sidecar = _safe_float(meta.get("series_resistance_ohm", float("nan")))
    if np.isfinite(r_sidecar) and r_sidecar > 0.0:
        return float(v_req * v_req / r_sidecar)
    p_fixed = _safe_float(meta.get("joule_power_w_at_100v", float("nan")))
    v_fixed = _safe_float(meta.get("fixed_voltage_v", float("nan")))
    if not (np.isfinite(v_fixed) and v_fixed > 0.0):
        v_fixed = 100.0
    if np.isfinite(p_fixed) and p_fixed > 0.0:
        return float(p_fixed * (v_req / v_fixed) ** 2)
    return float("nan")


def _resolve_open_cage_centerline_path(open_cage_metadata=None, search_dir="."):
    meta = open_cage_metadata if isinstance(open_cage_metadata, dict) else {}
    candidates = []
    meta_path = str(meta.get("centerline_file", "") or "").strip()
    if meta_path:
        candidates.append(meta_path)
    for base_dir in _final_design_input_search_dirs(search_dir):
        for name in OPEN_CAGE_CENTERLINE_FILES:
            candidates.append(os.path.join(base_dir, name))

    seen = set()
    for item in candidates:
        try:
            path = item if os.path.isabs(item) else os.path.abspath(item)
        except Exception:
            continue
        key = os.path.normcase(path)
        if key in seen:
            continue
        seen.add(key)
        if os.path.exists(path):
            return path
    return None


def _load_open_cage_centerline_points_m(open_cage_metadata=None, search_dir="."):
    path = _resolve_open_cage_centerline_path(open_cage_metadata, search_dir=search_dir)
    if not path:
        raise FileNotFoundError("open-cage centerline CSV 不存在，无法构造可体网格化的 union SDF fallback")

    rows = []
    radii_m = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x_mm = _safe_float(row.get("x_mm", float("nan")))
            y_mm = _safe_float(row.get("y_mm", float("nan")))
            z_mm = _safe_float(row.get("z_mm", float("nan")))
            if not (np.isfinite(x_mm) and np.isfinite(y_mm) and np.isfinite(z_mm)):
                continue
            rows.append((x_mm * 1.0e-3, y_mm * 1.0e-3, z_mm * 1.0e-3))
            r_mm = _safe_float(row.get("tube_radius_mm", float("nan")))
            if np.isfinite(r_mm) and r_mm > 0.0:
                radii_m.append(r_mm * 1.0e-3)

    centerline = np.asarray(rows, dtype=float)
    if centerline.ndim != 2 or centerline.shape[0] < 2 or centerline.shape[1] != 3:
        raise RuntimeError(f"open-cage centerline CSV 点数不足: {_path_for_display(path)}")

    tube_radius_m = _open_cage_tube_radius_m(open_cage_metadata)
    if not (np.isfinite(tube_radius_m) and tube_radius_m > 0.0) and radii_m:
        tube_radius_m = float(np.median(np.asarray(radii_m, dtype=float)))
    if not (np.isfinite(tube_radius_m) and tube_radius_m > 0.0):
        raise RuntimeError("open-cage tube_radius_mm_solved 缺失，无法构造 union SDF fallback")

    return centerline, float(tube_radius_m), path


def _finite_cylinder_sdf(points, radius, z0, z1):
    pts = np.asarray(points, dtype=float)
    radius = float(radius)
    z0 = float(z0)
    z1 = float(z1)
    zc = 0.5 * (z0 + z1)
    half = 0.5 * abs(z1 - z0)
    d_rad = np.hypot(pts[:, 0], pts[:, 1]) - radius
    d_z = np.abs(pts[:, 2] - zc) - half
    outside = np.hypot(np.maximum(d_rad, 0.0), np.maximum(d_z, 0.0))
    inside = np.minimum(np.maximum(d_rad, d_z), 0.0)
    return outside + inside


def _polyline_distance_sq_to_points(points, centerline, tree, k=8):
    pts = np.asarray(points, dtype=float)
    line = np.asarray(centerline, dtype=float)
    n_seg = max(0, line.shape[0] - 1)
    if pts.size == 0 or n_seg <= 0:
        return np.full(len(pts), np.inf, dtype=float)

    k = int(max(1, min(k, line.shape[0])))
    _, nearest_idx = tree.query(pts, k=k)
    nearest_idx = np.asarray(nearest_idx, dtype=int)
    if nearest_idx.ndim == 1:
        nearest_idx = nearest_idx[:, None]

    seg_start = line[:-1]
    seg_vec = line[1:] - line[:-1]
    seg_len_sq = np.einsum("ij,ij->i", seg_vec, seg_vec)
    min_sq = np.full(len(pts), np.inf, dtype=float)
    for delta in (-2, -1, 0, 1, 2):
        seg_idx = np.clip(nearest_idx + delta, 0, n_seg - 1)
        a = seg_start[seg_idx]
        ab = seg_vec[seg_idx]
        denom = np.maximum(seg_len_sq[seg_idx], 1.0e-30)
        ap = pts[:, None, :] - a
        t = np.einsum("ijk,ijk->ij", ap, ab) / denom
        t = np.clip(t, 0.0, 1.0)
        closest = a + t[:, :, None] * ab
        diff = pts[:, None, :] - closest
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        min_sq = np.minimum(min_sq, np.min(dist_sq, axis=1))
    return min_sq


def _create_open_cage_union_sdf_surface_mesh(open_cage_metadata, max_surface_triangles=None):
    """用 centerline + tube_radius 构造管/电极 pad 的隐式并集表面，绕开重叠概念 STL 的自交体网格失败。"""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        raise ImportError("缺少 scipy，无法基于 open-cage centerline 构造 union SDF fallback")
    try:
        from skimage import measure
    except ImportError:
        raise ImportError("缺少 scikit-image，无法基于 open-cage centerline 构造 union SDF fallback")

    meta = open_cage_metadata if isinstance(open_cage_metadata, dict) else {}
    centerline, tube_radius_m, centerline_path = _load_open_cage_centerline_points_m(meta)
    height_m = _safe_float(meta.get("height_mm", float("nan"))) * 1.0e-3
    if not (np.isfinite(height_m) and height_m > 0.0):
        height_m = float(FIXED_HEIGHT_M)
    electrode_radius_m = _safe_float(meta.get("electrode_radius_mm", float("nan"))) * 1.0e-3
    if not (np.isfinite(electrode_radius_m) and electrode_radius_m > 0.0):
        electrode_radius_m = float(ELECTRODE_RADIUS_M)
    pad_thickness_m = _safe_float(meta.get("electrode_pad_thickness_mm", float("nan"))) * 1.0e-3
    if not (np.isfinite(pad_thickness_m) and pad_thickness_m > 0.0):
        z_min_line = float(np.min(centerline[:, 2]))
        z_max_line = float(np.max(centerline[:, 2]))
        inferred = min(max(z_min_line, 0.0), max(height_m - z_max_line, 0.0))
        pad_thickness_m = inferred if inferred > 0.0 else 0.12e-3
    pad_thickness_m = min(max(pad_thickness_m, 0.02e-3), 0.5 * height_m)

    pad_xy = np.array([[-electrode_radius_m, -electrode_radius_m, 0.0], [electrode_radius_m, electrode_radius_m, height_m]], dtype=float)
    tube_bounds_min = np.min(centerline, axis=0) - tube_radius_m
    tube_bounds_max = np.max(centerline, axis=0) + tube_radius_m
    bounds_min = np.minimum(tube_bounds_min, pad_xy[0])
    bounds_max = np.maximum(tube_bounds_max, pad_xy[1])

    # FirstOrder/RDSF 不是几何验收网格：这里用约 1 个管半径的 SDF 采样生成可体网格化 union 表面，
    # 避免 0.14 mm 级精细 SDF 产生 30 万+ 表面片，后续 Gmsh/RDSF 不可承受；蒸发特征尺度仍使用 sidecar 管半径。
    if OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE:
        # 粗化全侧壁 RDSF 复核不再抽样破坏水密性，而是从 SDF 采样阶段降低表面分辨率，保证所有粗化侧壁面都参与实际 RDSF。
        base_spacing = max(float(OPEN_CAGE_COARSE_FULL_RDSF_SDF_SPACING_M), 1.15 * tube_radius_m)
    else:
        base_spacing = max(0.22e-3, min(0.32e-3, 0.95 * tube_radius_m))
    margin = max(2.5 * base_spacing, 0.35 * tube_radius_m)
    bounds_min -= margin
    bounds_max += margin
    bounds_min[2] = min(bounds_min[2], -margin)
    bounds_max[2] = max(bounds_max[2], height_m + margin)

    spacing_value = float(base_spacing)
    while True:
        shape = np.ceil((bounds_max - bounds_min) / spacing_value).astype(int) + 1
        shape = np.maximum(shape, 3)
        total_points = int(np.prod(shape))
        if total_points <= int(OPEN_CAGE_UNION_SDF_MAX_GRID_POINTS):
            break
        spacing_value *= 1.15

    xs = bounds_min[0] + np.arange(shape[0], dtype=float) * spacing_value
    ys = bounds_min[1] + np.arange(shape[1], dtype=float) * spacing_value
    zs = bounds_min[2] + np.arange(shape[2], dtype=float) * spacing_value
    sdf = np.empty((len(xs), len(ys), len(zs)), dtype=np.float32)
    tree = cKDTree(centerline)
    target_chunk_points = 70000
    chunk_z = max(1, int(target_chunk_points // max(1, len(xs) * len(ys))))

    for k0 in range(0, len(zs), chunk_z):
        k1 = min(k0 + chunk_z, len(zs))
        xx, yy, zz = np.meshgrid(xs, ys, zs[k0:k1], indexing="ij")
        pts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
        tube_sdf = np.sqrt(_polyline_distance_sq_to_points(pts, centerline, tree, k=8)) - tube_radius_m
        bottom_pad = _finite_cylinder_sdf(pts, electrode_radius_m, 0.0, pad_thickness_m)
        top_pad = _finite_cylinder_sdf(pts, electrode_radius_m, height_m - pad_thickness_m, height_m)
        union_sdf = np.minimum(np.minimum(tube_sdf, bottom_pad), top_pad)
        z_slab_sdf = np.maximum(-pts[:, 2], pts[:, 2] - height_m)
        sdf[:, :, k0:k1] = np.maximum(union_sdf, z_slab_sdf).reshape(len(xs), len(ys), k1 - k0).astype(np.float32)

    if not (float(np.min(sdf)) < 0.0 and float(np.max(sdf)) > 0.0):
        raise RuntimeError("open-cage union SDF 未同时包含内/外区域，无法 Marching Cubes")

    mc_out = measure.marching_cubes(sdf, level=0.0, spacing=(spacing_value, spacing_value, spacing_value))
    vertices = np.asarray(mc_out[0], dtype=float) + np.array([xs[0], ys[0], zs[0]], dtype=float)
    faces = np.asarray(mc_out[1], dtype=int)
    vertices[:, 2] -= float(np.min(vertices[:, 2]))
    height_now = float(np.max(vertices[:, 2]) - np.min(vertices[:, 2]))
    if height_now > 0.0 and abs(height_now - height_m) / max(height_m, 1.0e-30) > 1.0e-6:
        vertices[:, 2] *= height_m / height_now

    vertices, faces = _repair_surface_mesh(vertices, faces)
    target_tris = int(max_surface_triangles or OPEN_CAGE_UNION_SDF_MAX_SURFACE_TRIANGLES)
    # 默认不直接抽稀几何表面：open-cage 管笼拓扑复杂，强行抽面容易破坏水密性并导致 Gmsh 失败。
    # 低 RDSF 验证改在体网格后只抽稀 RDSF 求解面，保留完整体网格/寿命后处理表面。
    # 粗化全侧壁 RDSF 复核则主动生成低面数水密体网格，让全部粗化侧壁面参与真实 RDSF 并加载完整功率。
    if OPEN_CAGE_LOW_RDSF_VALIDATE and (not OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE) and _env_flag_early("FIRSTORDER_OPEN_CAGE_LOW_RDSF_COARSE_SURFACE", False) and len(faces) > target_tris:
        before_faces = len(faces)
        vertices, faces = _coarse_open_cage_surface_sample(vertices, faces, target_tris)
        log_debug(
            f"open-cage low/coarse-RDSF 表面粗抽样: {before_faces} -> {len(faces)} 三角面，target={target_tris}",
            "WARN",
        )
    vertices, faces = _reduce_surface_mesh(vertices, faces, target_tris)
    vertices, faces = _repair_surface_mesh(vertices, faces)
    is_watertight, n_non_manifold = _check_mesh_watertight(faces)
    if not is_watertight:
        raise RuntimeError(f"open-cage union SDF 表面仍非闭合: non_manifold_edges={n_non_manifold}")

    diag = {
        "fallback": "open_cage_centerline_union_sdf",
        "centerline_file": _path_for_display(centerline_path),
        "centerline_points": int(len(centerline)),
        "tube_radius_m": float(tube_radius_m),
        "sdf_spacing_m": float(spacing_value),
        "sdf_shape": [int(v) for v in sdf.shape],
        "sdf_grid_points": int(np.prod(sdf.shape)),
        "surface_vertices": int(len(vertices)),
        "surface_faces": int(len(faces)),
        "electrode_radius_m": float(electrode_radius_m),
        "electrode_pad_thickness_m": float(pad_thickness_m),
    }
    _create_open_cage_union_sdf_surface_mesh.last_diag = diag
    log_debug(
        "open-cage union SDF fallback 已生成: "
        f"centerline={diag['centerline_points']} pts, tube_radius={tube_radius_m * 1e3:.4f} mm, "
        f"grid={tuple(diag['sdf_shape'])}, h={spacing_value * 1e3:.4f} mm, faces={len(faces)}",
        "WARN",
    )
    return vertices, faces, np.full(3, spacing_value, dtype=float), "open_cage_centerline_union_sdf", diag


def _sample_face_indices_by_spatial_bins(points, face_node_ids, max_unique_nodes, max_faces=None):
    """从完整侧壁面中抽样一批完整三角面，控制 RDSF 求解节点数而不破坏体网格。"""
    pts = np.asarray(points, dtype=float)
    face_nodes = np.asarray(face_node_ids, dtype=int)
    if face_nodes.ndim != 2 or face_nodes.shape[0] == 0:
        return np.array([], dtype=int)
    target_nodes = int(max_unique_nodes)
    target_faces = int(max_faces or max(300, min(len(face_nodes), target_nodes)))
    target_faces = max(1, min(target_faces, len(face_nodes)))
    corner_nodes = face_nodes[:, :3]
    tri = pts[np.maximum(corner_nodes - 1, 0)]
    centers = np.mean(tri, axis=1)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1, :] - tri[:, 0, :], tri[:, 2, :] - tri[:, 0, :]), axis=1)
    valid = np.isfinite(area) & (area > 1.0e-18) & np.all(np.isfinite(centers), axis=1)
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return np.arange(min(target_faces, len(face_nodes)), dtype=int)
    for _ in range(12):
        ncell = max(2, int(round(max(target_faces, 1) ** (1.0 / 3.0))))
        mins = np.min(centers[valid_idx], axis=0)
        spans = np.maximum(np.ptp(centers[valid_idx], axis=0), 1.0e-12)
        keys = np.floor((centers[valid_idx] - mins) / spans * ncell).astype(int)
        keys = np.clip(keys, 0, ncell - 1)
        flat_keys = keys[:, 0] + ncell * (keys[:, 1] + ncell * keys[:, 2])
        chosen = []
        for key in np.unique(flat_keys):
            bucket = np.flatnonzero(flat_keys == key)
            if bucket.size:
                best_local = bucket[int(np.argmax(area[valid_idx[bucket]]))]
                chosen.append(int(valid_idx[best_local]))
        chosen = np.asarray(chosen, dtype=int)
        if chosen.size > target_faces:
            chosen = chosen[np.argsort(area[chosen])[::-1][:target_faces]]
        unique_nodes = np.unique(face_nodes[chosen].ravel()) if chosen.size else np.array([], dtype=int)
        if unique_nodes.size <= target_nodes or target_faces <= 20:
            return np.sort(chosen)
        target_faces = max(20, int(target_faces * 0.70))
    return np.sort(chosen)


def _coarse_open_cage_surface_sample(vertices, faces, max_surface_triangles):
    """低 RDSF 探针专用：按空间网格抽样三角面，优先降低 MAPDL view-factor 面数。"""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    target = int(max_surface_triangles or 0)
    if target <= 0 or len(faces) <= target:
        return vertices, faces
    tri = vertices[faces]
    centers = np.mean(tri, axis=1)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1, :] - tri[:, 0, :], tri[:, 2, :] - tri[:, 0, :]), axis=1)
    valid = np.isfinite(area) & (area > 1.0e-18) & np.all(np.isfinite(centers), axis=1)
    if np.count_nonzero(valid) <= target:
        keep_idx = np.flatnonzero(valid)
    else:
        mins = np.min(centers[valid], axis=0)
        spans = np.maximum(np.ptp(centers[valid], axis=0), 1.0e-12)
        ncell = max(2, int(round(target ** (1.0 / 3.0))))
        keys = np.floor((centers[valid] - mins) / spans * ncell).astype(int)
        keys = np.clip(keys, 0, ncell - 1)
        flat_keys = keys[:, 0] + ncell * (keys[:, 1] + ncell * keys[:, 2])
        valid_idx = np.flatnonzero(valid)
        chosen = []
        for key in np.unique(flat_keys):
            bucket = np.flatnonzero(flat_keys == key)
            if bucket.size:
                best_local = bucket[int(np.argmax(area[valid_idx[bucket]]))]
                chosen.append(int(valid_idx[best_local]))
        keep_idx = np.asarray(chosen, dtype=int)
        if len(keep_idx) > target:
            order = np.argsort(area[keep_idx])[::-1]
            keep_idx = keep_idx[order[:target]]
        elif len(keep_idx) < target:
            remaining = np.setdiff1d(valid_idx, keep_idx, assume_unique=False)
            if remaining.size:
                fill = remaining[np.argsort(area[remaining])[::-1][: target - len(keep_idx)]]
                keep_idx = np.concatenate([keep_idx, fill])
    kept_faces = faces[np.sort(keep_idx)]
    used_vertices = np.unique(kept_faces.ravel())
    remap = np.full(len(vertices), -1, dtype=int)
    remap[used_vertices] = np.arange(len(used_vertices), dtype=int)
    return vertices[used_vertices], remap[kept_faces]


def _final_design_mesh_size_controls(spacing, open_cage_metadata=None):
    """根据 open-cage tube 半径给 Gmsh 一个不至于吞掉细管且对齐 0.1mm 规则的体网格尺寸。"""
    meta = open_cage_metadata if isinstance(open_cage_metadata, dict) else {}
    rule_min_mesh_m = 0.10e-3
    diag = {
        "mesh_size_mode": "default",
        "mesh_size_min_m": 0.50e-3,
        "mesh_size_max_m": 1.2e-3,
        "mesh_characteristic_length_factor": 1.5,
        "fallback_mesh_size_min_m": 1.0e-3,
        "fallback_mesh_size_max_m": 2.0e-3,
        "fallback_characteristic_length_factor": 2.0,
        "tube_radius_m": float("nan"),
    }
    tube_radius_m = _open_cage_tube_radius_m(meta)
    if bool(meta.get("is_open_cage", False)) and np.isfinite(tube_radius_m) and tube_radius_m > 0.0:
        if OPEN_CAGE_LOW_RDSF_VALIDATE or OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE:
            retry_pass = int(getattr(_final_design_mesh_size_controls, "low_rdsf_retry_pass", 0) or 0)
            mesh_max_limit = float(OPEN_CAGE_LOW_RDSF_RETRY_MESH_MAX_M if retry_pass else OPEN_CAGE_LOW_RDSF_MESH_MAX_M)
            mesh_min = max(rule_min_mesh_m, min(0.40e-3 if retry_pass else 0.32e-3, (1.10 if retry_pass else 0.75) * tube_radius_m))
            mesh_max = max(mesh_min * 1.8, min(mesh_max_limit, (4.0 if retry_pass else 3.0) * tube_radius_m))
            mesh_factor = 1.35
            mesh_mode = "open_cage_coarse_full_rdsf_validation" if OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE else "open_cage_low_rdsf_validation"
        else:
            mesh_min = max(rule_min_mesh_m, min(0.18e-3, 0.25 * tube_radius_m))
            mesh_max = max(0.25e-3, min(0.55e-3, 1.25 * tube_radius_m))
            mesh_factor = 1.0
            mesh_mode = "open_cage_tube_radius"
        if mesh_max <= mesh_min:
            mesh_max = max(mesh_min * 1.6, 0.25e-3)
        fallback_min = max(0.10e-3, min(0.30e-3, 0.45 * tube_radius_m))
        fallback_max = max(0.45e-3, min(0.90e-3, 2.0 * tube_radius_m))
        diag.update({
            "mesh_size_mode": mesh_mode,
            "mesh_size_min_m": float(mesh_min),
            "mesh_size_max_m": float(mesh_max),
            "mesh_characteristic_length_factor": float(mesh_factor),
            "fallback_mesh_size_min_m": float(fallback_min),
            "fallback_mesh_size_max_m": float(fallback_max),
            "fallback_characteristic_length_factor": 1.25,
            "tube_radius_m": float(tube_radius_m),
        })
    return diag


def _axisymmetric_profile_volume(z_profile, r_profile):
    """按线性母线圆台精确积分轴对称 profile 体积。"""
    z = np.asarray(z_profile, dtype=float)
    r = np.asarray(r_profile, dtype=float)
    if len(z) < 2 or len(r) != len(z):
        return 0.0
    order = np.argsort(z)
    z = z[order]
    r = np.maximum(r[order], 0.0)
    dz = np.diff(z)
    r0 = r[:-1]
    r1 = r[1:]
    valid = np.isfinite(dz) & np.isfinite(r0) & np.isfinite(r1) & (dz > 0.0)
    if not np.any(valid):
        return 0.0
    return float(np.sum(math.pi * dz[valid] * (r0[valid] ** 2 + r0[valid] * r1[valid] + r1[valid] ** 2) / 3.0))


def _match_surface_volume_by_xy_scale(vertices, faces, target_volume_m3, label="final_design"):
    """保持 z 不变，仅按统一 xy 比例修正表面体积，避免降面/多边形截面破坏等体积约束。"""
    vertices = np.asarray(vertices, dtype=float).copy()
    faces = np.asarray(faces, dtype=int)
    target_volume = float(target_volume_m3)
    current_volume = abs(_surface_mesh_signed_volume(vertices, faces))
    if not (np.isfinite(target_volume) and target_volume > 0.0 and np.isfinite(current_volume) and current_volume > 0.0):
        return vertices, {
            "volume_match_enabled": False,
            "volume_scale_xy": 1.0,
            "surface_volume_before_m3": float(current_volume),
            "surface_volume_after_m3": float(current_volume),
            "target_volume_m3": float(target_volume),
        }
    scale_xy = math.sqrt(target_volume / current_volume)
    vertices[:, :2] *= scale_xy
    matched_volume = abs(_surface_mesh_signed_volume(vertices, faces))
    rel_before = (current_volume - target_volume) / max(target_volume, 1e-30)
    rel_after = (matched_volume - target_volume) / max(target_volume, 1e-30)
    log_debug(
        f"{label} 体积匹配: V_before={current_volume:.10e} m³, V_target={target_volume:.10e} m³, "
        f"xy_scale={scale_xy:.8f}, V_after={matched_volume:.10e} m³, rel_after={rel_after:.3e}",
        "INFO" if abs(rel_before) <= FINAL_DESIGN_VOLUME_WARN_REL_TOL else "WARN",
    )
    return vertices, {
        "volume_match_enabled": True,
        "volume_scale_xy": float(scale_xy),
        "surface_volume_before_m3": float(current_volume),
        "surface_volume_after_m3": float(matched_volume),
        "target_volume_m3": float(target_volume),
        "volume_rel_err_before": float(rel_before),
        "volume_rel_err_after": float(rel_after),
    }


def _write_ascii_stl(stl_file, vertices, faces, solid_name="sdf_surface"):
    """将三角网格写入 ASCII STL 文件"""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    with open(stl_file, "w", encoding="ascii", newline="\n") as f:
        f.write(f"solid {solid_name}\n")
        for tri in faces:
            p0, p1, p2 = vertices[tri]
            normal = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(normal)
            if norm > 0.0:
                normal = normal / norm
            else:
                normal = np.zeros(3, dtype=float)
            f.write(
                f"  facet normal {normal[0]:.16e} {normal[1]:.16e} {normal[2]:.16e}\n"
            )
            f.write("    outer loop\n")
            f.write(f"      vertex {p0[0]:.16e} {p0[1]:.16e} {p0[2]:.16e}\n")
            f.write(f"      vertex {p1[0]:.16e} {p1[1]:.16e} {p1[2]:.16e}\n")
            f.write(f"      vertex {p2[0]:.16e} {p2[1]:.16e} {p2[2]:.16e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {solid_name}\n")


def _read_final_design_step_profile(step_file):
    """从 fallback STEP 注释中读取 final_design 的 z-r profile，单位由 mm 转为 m。"""
    if not step_file or not os.path.exists(step_file):
        return None
    try:
        with open(step_file, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except Exception as exc:
        log_debug(f"final_design STEP profile 读取失败: {exc}", "WARN")
        return None

    matches = re.findall(
        r"profile_point_\d+:\s*z_mm=([-+0-9.eE]+),\s*radius_mm=([-+0-9.eE]+)",
        text,
    )
    if len(matches) < 2:
        return None

    profile = np.asarray([[float(z), float(r)] for z, r in matches], dtype=float)
    z_m = profile[:, 0] * 1.0e-3
    r_m = profile[:, 1] * 1.0e-3
    order = np.argsort(z_m)
    z_m = z_m[order]
    r_m = r_m[order]
    unique_z, unique_idx = np.unique(z_m, return_index=True)
    z_m = unique_z
    r_m = r_m[unique_idx]
    if len(z_m) < 2 or not np.all(np.isfinite(r_m)) or np.max(r_m) <= 0.0:
        return None

    z_m = z_m - float(z_m[0])
    height = float(z_m[-1] - z_m[0])
    if height <= 0.0:
        return None
    if abs(height - FIXED_HEIGHT_M) / max(FIXED_HEIGHT_M, 1e-30) > 1.0e-6:
        z_m = z_m * (FIXED_HEIGHT_M / height)
    return z_m, r_m


def _create_axisymmetric_profile_surface_mesh(z_profile, r_profile, n_theta=32, n_z=16):
    """由 final_design 的轴对称半径 profile 生成规则闭合三角表面。"""
    z_profile = np.asarray(z_profile, dtype=float)
    r_profile = np.asarray(r_profile, dtype=float)
    n_theta = int(max(16, n_theta))
    n_z = int(max(4, n_z))
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    z_vals = np.linspace(0.0, FIXED_HEIGHT_M, n_z + 1)
    r_vals = np.interp(z_vals, z_profile, r_profile)
    r_vals = np.maximum(r_vals, 1.0e-9)

    vertices = []
    for z, radius in zip(z_vals, r_vals):
        for th in theta:
            vertices.append([radius * math.cos(th), radius * math.sin(th), z])
    bottom_center = len(vertices)
    vertices.append([0.0, 0.0, 0.0])
    top_center = len(vertices)
    vertices.append([0.0, 0.0, FIXED_HEIGHT_M])

    faces = []
    for j in range(n_z):
        row0 = j * n_theta
        row1 = (j + 1) * n_theta
        for i in range(n_theta):
            ip = (i + 1) % n_theta
            a = row0 + i
            b = row0 + ip
            c = row1 + ip
            d = row1 + i
            faces.append([a, b, c])
            faces.append([a, c, d])

    top_row = n_z * n_theta
    for i in range(n_theta):
        ip = (i + 1) % n_theta
        # 底面法向朝 -Z，顶面法向朝 +Z，保证 STL 闭合体积符号正确。
        faces.append([bottom_center, ip, i])
        faces.append([top_center, top_row + i, top_row + ip])

    return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int)


def _read_ascii_stl_surface_mesh(stl_file):
    """读取 ASCII STL；自动识别 mm/m，返回 SI(m) 顶点和三角面。"""
    if not stl_file or not os.path.exists(stl_file):
        raise FileNotFoundError(f"找不到外部 STL: {stl_file}")
    raw_vertices = []
    vertex_re = re.compile(r"^\s*vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)")
    with open(stl_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = vertex_re.match(line)
            if match:
                raw_vertices.append([float(match.group(i)) for i in range(1, 4)])
    if len(raw_vertices) < 3 or len(raw_vertices) % 3 != 0:
        raise RuntimeError(f"STL 顶点记录异常: vertices={len(raw_vertices)}")

    raw_vertices = np.asarray(raw_vertices, dtype=float)
    span = np.ptp(raw_vertices, axis=0)
    unit_scale = 1.0e-3 if float(np.max(span)) > 0.1 else 1.0
    raw_vertices = raw_vertices * unit_scale
    xy_center = 0.5 * (np.min(raw_vertices[:, :2], axis=0) + np.max(raw_vertices[:, :2], axis=0))
    raw_vertices[:, :2] -= xy_center
    raw_vertices[:, 2] -= float(np.min(raw_vertices[:, 2]))

    vertices = []
    vertex_map = {}
    indices = []
    for xyz in raw_vertices:
        key = tuple(round(float(v), 12) for v in xyz)
        idx = vertex_map.get(key)
        if idx is None:
            idx = len(vertices)
            vertex_map[key] = idx
            vertices.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
        indices.append(idx)

    faces = np.asarray(indices, dtype=int).reshape(-1, 3)
    vertices = np.asarray(vertices, dtype=float)
    tri_xyz = vertices[faces]
    tri_area = 0.5 * np.linalg.norm(
        np.cross(tri_xyz[:, 1, :] - tri_xyz[:, 0, :], tri_xyz[:, 2, :] - tri_xyz[:, 0, :]),
        axis=1,
    )
    keep = tri_area > 1.0e-18
    return vertices, faces[keep], unit_scale


def _axisymmetric_profile_from_surface_vertices(vertices):
    """从 final_design STL 顶点云提取每个 z 截面的最大半径 profile。"""
    pts = np.asarray(vertices, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 6:
        return None
    z = pts[:, 2]
    r = np.hypot(pts[:, 0], pts[:, 1])
    finite = np.isfinite(z) & np.isfinite(r)
    if np.count_nonzero(finite) < 6:
        return None
    z = z[finite]
    r = r[finite]
    z_key = np.round(z, 12)
    z_vals = []
    r_vals = []
    for key in np.unique(z_key):
        mask = z_key == key
        if np.any(mask):
            z_vals.append(float(np.mean(z[mask])))
            r_vals.append(float(np.max(r[mask])))
    if len(z_vals) < 2:
        return None
    z_vals = np.asarray(z_vals, dtype=float)
    r_vals = np.asarray(r_vals, dtype=float)
    order = np.argsort(z_vals)
    z_vals = z_vals[order]
    r_vals = r_vals[order]
    valid_radius = np.isfinite(r_vals) & (r_vals > max(1.0e-9, 0.05 * float(np.nanmax(r_vals))))
    z_vals = z_vals[valid_radius]
    r_vals = r_vals[valid_radius]
    if len(z_vals) < 2:
        return None
    z_vals = z_vals - float(z_vals[0])
    return z_vals, r_vals


def _load_final_design_surface_mesh():
    """加载当前 final_design 构型；优先 STL 表面，回退 STEP profile。"""
    open_cage_metadata = _load_open_cage_sidecar_metadata()
    open_cage_detected = bool(open_cage_metadata.get("is_open_cage", False))
    stl_path = _resolve_final_design_input_path(FINAL_DESIGN_STL_FILE)
    step_path = _resolve_final_design_input_path(FINAL_DESIGN_STEP_FILE)
    stl_label = _path_for_display(stl_path) if stl_path else FINAL_DESIGN_STL_FILE
    step_label = _path_for_display(step_path) if step_path else FINAL_DESIGN_STEP_FILE
    stl_error = None
    input_volume_m3 = float("nan")
    input_surface_volume_m3 = float("nan")
    input_volume_source = "unknown"
    original_surface_triangle_count = 0
    target_surface_triangles = int(MAX_SURFACE_TRIANGLES)
    if open_cage_detected:
        target_surface_triangles = max(target_surface_triangles, int(OPEN_CAGE_MAX_SURFACE_TRIANGLES))
    _load_final_design_surface_mesh.union_sdf_diag = {}

    if open_cage_detected:
        try:
            retry_pass = int(getattr(_load_final_design_surface_mesh, "low_rdsf_retry_pass", 0) or 0)
            open_cage_union_target = (
                int(OPEN_CAGE_LOW_RDSF_RETRY_SURFACE_TRIANGLES if retry_pass else OPEN_CAGE_LOW_RDSF_SURFACE_TRIANGLES)
                if (OPEN_CAGE_LOW_RDSF_VALIDATE or OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE)
                else int(OPEN_CAGE_UNION_SDF_MAX_SURFACE_TRIANGLES)
            )
            vertices, faces, spacing, source, union_diag = _create_open_cage_union_sdf_surface_mesh(
                open_cage_metadata,
                max_surface_triangles=open_cage_union_target,
            )
            original_surface_triangle_count = int(union_diag.get("surface_faces", len(faces)))
            input_surface_volume_m3 = abs(_surface_mesh_signed_volume(vertices, faces))
            sidecar_volume_m3 = _safe_float(open_cage_metadata.get("analytic_volume_m3", float("nan")))
            if np.isfinite(sidecar_volume_m3) and sidecar_volume_m3 > 0.0:
                input_volume_m3 = float(sidecar_volume_m3)
                input_volume_source = f"{open_cage_metadata.get('metadata_file', 'open_cage_sidecar')}:analytic_volume"
            else:
                input_volume_m3 = float(input_surface_volume_m3)
                input_volume_source = f"{source}:surface"
            _load_final_design_surface_mesh.union_sdf_diag = dict(union_diag)
            log_debug(
                f"open-cage 检测到重叠概念 STL；已改用 centerline union SDF 表面供 Gmsh 体网格: "
                f"surface_vertices={len(vertices)}, surface_faces={len(faces)}, source={source}, "
                f"low_rdsf_validate={OPEN_CAGE_LOW_RDSF_VALIDATE}, coarse_full_rdsf_validate={OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE}, "
                f"target_tris={open_cage_union_target}",
                "WARN",
            )
        except Exception as exc:
            stl_error = exc
            vertices = faces = None
            log_debug(f"open-cage centerline union SDF fallback 失败: {exc}", "WARN")
    elif stl_path:
        try:
            vertices, faces, unit_scale = _read_ascii_stl_surface_mesh(stl_path)
            original_surface_triangle_count = int(len(faces))
            input_surface_volume_m3 = abs(_surface_mesh_signed_volume(vertices, faces))
            sidecar_volume_m3 = _safe_float(open_cage_metadata.get("analytic_volume_m3", float("nan")))
            if open_cage_detected and np.isfinite(sidecar_volume_m3) and sidecar_volume_m3 > 0.0:
                input_volume_m3 = float(sidecar_volume_m3)
                input_volume_source = f"{open_cage_metadata.get('metadata_file', 'open_cage_sidecar')}:analytic_volume"
            else:
                input_volume_m3 = float(input_surface_volume_m3)
                input_volume_source = f"{stl_label}:surface"
            source = f"{stl_label}:ascii_stl_scale_{unit_scale:g}"
            if len(faces) > target_surface_triangles:
                vertices_reduced, faces_reduced = _reduce_surface_mesh(vertices, faces, target_surface_triangles)
                if len(faces_reduced) <= target_surface_triangles:
                    vertices, faces = vertices_reduced, faces_reduced
                    source = f"{stl_label}:ascii_stl_scale_{unit_scale:g}_decimated_to_{target_surface_triangles}"
                elif open_cage_detected:
                    source = f"{stl_label}:ascii_stl_scale_{unit_scale:g}_open_cage_raw_over_target"
                    log_debug(
                        f"open-cage STL 面数={len(faces)} 超过目标={target_surface_triangles}，但降面不可用/未达标；"
                        "禁用轴对称fallback并保留原始open-cage表面，避免破坏管笼拓扑。",
                        "WARN",
                    )
                else:
                    stl_profile = _axisymmetric_profile_from_surface_vertices(vertices)
                    if stl_profile is None:
                        raise RuntimeError(
                            f"STL 面数={len(faces)} 超过 MAX_SURFACE_TRIANGLES={MAX_SURFACE_TRIANGLES}，且无法提取轴对称profile"
                        )
                    z_profile, r_profile = stl_profile
                    vertices, faces = _create_axisymmetric_profile_surface_mesh(
                        z_profile,
                        r_profile,
                        n_theta=FINAL_DESIGN_PROFILE_N_THETA,
                        n_z=FINAL_DESIGN_PROFILE_N_Z,
                    )
                    source = f"{stl_label}:axisymmetric_profile_from_stl"
            log_debug(
                f"final_design STL 已加载: surface_vertices={len(vertices)}, surface_faces={len(faces)}, "
                f"source={source}, open_cage={open_cage_detected}, target_tris={target_surface_triangles}",
                "INFO",
            )
        except Exception as exc:
            stl_error = exc
            vertices = faces = None
    else:
        vertices = faces = None

    if vertices is None or faces is None:
        profile = _read_final_design_step_profile(step_path) if step_path else None
        if profile is None:
            if stl_error is not None:
                raise RuntimeError(f"final_design STL/STEP 均不可用，STL错误: {stl_error}")
            raise RuntimeError("final_design STL/STEP 均不可用")
        z_profile, r_profile = profile
        input_volume_m3 = _axisymmetric_profile_volume(z_profile, r_profile)
        input_surface_volume_m3 = float(input_volume_m3)
        input_volume_source = f"{step_label}:profile"
        vertices, faces = _create_axisymmetric_profile_surface_mesh(
            z_profile,
            r_profile,
            n_theta=FINAL_DESIGN_PROFILE_N_THETA,
            n_z=FINAL_DESIGN_PROFILE_N_Z,
        )
        original_surface_triangle_count = int(len(faces))
        source = f"{step_label}:profile_fallback"
        log_debug(
            f"final_design STEP profile 已加载: profile_points={len(z_profile)}, "
            f"surface_vertices={len(vertices)}, surface_faces={len(faces)}, "
            f"r_range={float(np.min(r_profile)) * 1e3:.4f}-{float(np.max(r_profile)) * 1e3:.4f} mm",
            "INFO",
        )

    height = float(np.max(vertices[:, 2]) - np.min(vertices[:, 2]))
    if height <= 0.0:
        raise RuntimeError("final_design 外部构型高度无效")
    vertices[:, 2] -= float(np.min(vertices[:, 2]))
    if abs(height - FIXED_HEIGHT_M) / max(FIXED_HEIGHT_M, 1e-30) > GEOMETRY_HARD_CONSTRAINT_REL_TOL:
        raise RuntimeError(f"final_design 高度={height:.6e}m，偏离固定15mm过大")
    if abs(height - FIXED_HEIGHT_M) / max(FIXED_HEIGHT_M, 1e-30) > 1.0e-6:
        vertices[:, 2] *= FIXED_HEIGHT_M / height

    reference_volume_m3 = float(FINAL_DESIGN_VOLUME_REFERENCE_M3)
    input_rel_err_to_reference = (
        (float(input_volume_m3) - reference_volume_m3) / max(reference_volume_m3, 1e-30)
        if np.isfinite(input_volume_m3) and input_volume_m3 > 0.0
        else float("nan")
    )
    if np.isfinite(input_rel_err_to_reference) and abs(input_rel_err_to_reference) > FINAL_DESIGN_VOLUME_WARN_REL_TOL:
        log_debug(
            f"final_design 输入体积偏离原始圆柱: source={input_volume_source}, "
            f"V_input={float(input_volume_m3):.10e} m³, V_ref={reference_volume_m3:.10e} m³, "
            f"rel_err={input_rel_err_to_reference:.3%}",
            "WARN",
        )
    target_volume_m3 = reference_volume_m3 if FINAL_DESIGN_VOLUME_MATCH_REFERENCE else float(input_volume_m3)
    if open_cage_detected and np.isfinite(open_cage_metadata.get("analytic_volume_m3", float("nan"))):
        volume_match_diag = {
            "volume_match_enabled": False,
            "volume_match_reason": "open_cage_sidecar_analytic_volume_trusted_no_xy_rescale",
            "volume_scale_xy": 1.0,
            "surface_volume_before_m3": float(input_surface_volume_m3),
            "surface_volume_after_m3": float(input_surface_volume_m3),
            "target_volume_m3": float(target_volume_m3),
            "volume_rel_err_before": float(input_rel_err_to_reference),
            "volume_rel_err_after": float(input_rel_err_to_reference),
        }
        log_debug(
            "open-cage STL 为重叠闭合管/电极壳概念模型，表面散度体积可能重复计入相交区；"
            "已信任 RL sidecar 解析等体积并跳过 xy 体积缩放。",
            "WARN",
        )
    else:
        vertices, volume_match_diag = _match_surface_volume_by_xy_scale(
            vertices,
            faces,
            target_volume_m3,
            label="final_design导入表面",
        )

    output_volume_m3 = abs(_surface_mesh_signed_volume(vertices, faces))
    _load_final_design_surface_mesh.last_diag = {
        "input_volume_m3": float(input_volume_m3),
        "input_surface_volume_m3": float(input_surface_volume_m3),
        "input_volume_source": input_volume_source,
        "reference_volume_m3": reference_volume_m3,
        "input_volume_rel_err_to_reference": float(input_rel_err_to_reference),
        "output_surface_volume_m3": float(output_volume_m3),
        "output_volume_rel_err_to_reference": float((output_volume_m3 - reference_volume_m3) / max(reference_volume_m3, 1e-30)),
        "open_cage_detected": bool(open_cage_detected),
        "open_cage_metadata": open_cage_metadata,
        "open_cage_union_sdf_diag": dict(getattr(_load_final_design_surface_mesh, "union_sdf_diag", {}) or {}),
        "original_surface_triangle_count": int(original_surface_triangle_count),
        "surface_triangle_target": int(target_surface_triangles),
        **volume_match_diag,
    }

    spacing_value = float(FINAL_DESIGN_GEOMETRY_TOL_M)
    tube_radius_m = _open_cage_tube_radius_m(open_cage_metadata)
    if open_cage_detected and np.isfinite(tube_radius_m) and tube_radius_m > 0.0:
        spacing_value = min(spacing_value, max(0.05e-3, 0.25 * tube_radius_m))
    spacing = np.full(3, spacing_value, dtype=float)
    return vertices, faces, spacing, source


def _create_regular_cylinder_surface_mesh(radius, height, n_theta=48, n_z=14):
    """为内置实心圆柱生成规则、闭合的三角表面，避免低分辨率 SDF/MC 简化带来的劣质 STL 三角面。"""
    radius = float(radius)
    height = float(height)
    n_theta = int(max(16, n_theta))
    n_z = int(max(4, n_z))
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    z_vals = np.linspace(0.0, height, n_z + 1)

    vertices = []
    for z in z_vals:
        for th in theta:
            vertices.append([radius * math.cos(th), radius * math.sin(th), z])
    bottom_center = len(vertices)
    vertices.append([0.0, 0.0, 0.0])
    top_center = len(vertices)
    vertices.append([0.0, 0.0, height])

    faces = []
    for j in range(n_z):
        row0 = j * n_theta
        row1 = (j + 1) * n_theta
        for i in range(n_theta):
            ip = (i + 1) % n_theta
            a = row0 + i
            b = row0 + ip
            c = row1 + ip
            d = row1 + i
            faces.append([a, b, c])
            faces.append([a, c, d])

    top_row = n_z * n_theta
    for i in range(n_theta):
        ip = (i + 1) % n_theta
        # 底面法向朝 -Z，顶面法向朝 +Z。
        faces.append([bottom_center, ip, i])
        faces.append([top_center, top_row + i, top_row + ip])

    return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int)



def _extract_boundary_faces_from_tetra_cells(tetra_cells):
    """返回边界面的角点三角形和用于 MAPDL RDSF 的完整面节点。"""
    cells = np.asarray(tetra_cells, dtype=int)
    if cells.ndim != 2 or cells.shape[0] == 0 or cells.shape[1] < 4:
        return np.empty((0, 3), dtype=int), np.empty((0, 3), dtype=int)

    if cells.shape[1] >= 10:
        # meshio/Gmsh tetra10 顺序: 0,1,2,3, 01,12,20,03,13,23。
        # 对二阶四面体，RDSF 施加必须包含面中点节点；只选 3 个角点会让 SOLID227 面载荷不完整。
        face_defs = (
            ((0, 1, 2), (0, 1, 2, 4, 5, 6)),
            ((0, 1, 3), (0, 1, 3, 4, 8, 7)),
            ((0, 2, 3), (0, 2, 3, 6, 9, 7)),
            ((1, 2, 3), (1, 2, 3, 5, 9, 8)),
        )
    else:
        face_defs = tuple((loc, loc) for loc in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)))

    face_count = {}
    face_data = {}
    for elem in cells:
        for corner_loc, full_loc in face_defs:
            corner = tuple(int(elem[i]) for i in corner_loc)
            key = tuple(sorted(corner))
            face_count[key] = face_count.get(key, 0) + 1
            if key not in face_data:
                face_data[key] = (
                    [int(elem[i]) for i in corner_loc],
                    [int(elem[i]) for i in full_loc],
                )

    boundary_corners = []
    boundary_full = []
    for key, count in face_count.items():
        if count == 1:
            corner, full = face_data[key]
            boundary_corners.append(corner)
            boundary_full.append(full)
    return np.asarray(boundary_corners, dtype=int), np.asarray(boundary_full, dtype=int)


def _orient_and_filter_tetra_cells(points, tetra_cells, element_order="tetra10"):
    """修正 Gmsh/meshio 四面体方向并剔除近零体积单元，避免 MAPDL CHECK 在 SOLVE 前终止。"""
    points = np.asarray(points, dtype=float)
    cells = np.asarray(tetra_cells, dtype=int).copy()
    if cells.ndim != 2 or cells.shape[0] == 0 or cells.shape[1] < 4:
        return cells, {"initial": 0, "kept": 0, "flipped": 0, "removed": 0, "vol_tol": 0.0, "min_abs_vol": 0.0, "median_abs_vol": 0.0}

    xyz = points[cells[:, :4] - 1]
    signed_vol = np.einsum(
        "ij,ij->i",
        np.cross(xyz[:, 1, :] - xyz[:, 0, :], xyz[:, 2, :] - xyz[:, 0, :]),
        xyz[:, 3, :] - xyz[:, 0, :],
    ) / 6.0
    abs_vol = np.abs(signed_vol)
    positive_abs = abs_vol[abs_vol > 0.0]
    median_abs = float(np.median(positive_abs)) if positive_abs.size else 0.0
    # 典型单元体积约为器件体积/单元数；MAPDL 对极薄 sliver 会报 Zero volume。
    # 使用相对阈值剔除数值近零体积单元，而不是只检查严格 0。
    vol_tol = max(1.0e-18, median_abs * 1.0e-6)
    keep_mask = abs_vol > vol_tol
    removed_volume = int(np.count_nonzero(~keep_mask))
    cells = cells[keep_mask]
    signed_vol = signed_vol[keep_mask]

    flip_mask = signed_vol < 0.0
    flipped = int(np.count_nonzero(flip_mask))
    if flipped > 0:
        if str(element_order).lower() == "tetra10" and cells.shape[1] >= 10:
            # meshio/Gmsh tetra10 顺序: 0,1,2,3, 01,12,20,03,13,23。
            # 交换角点 1/2 后，同步重排中点，保持 ANSYS SOLID227/SOLID187 四面体边节点拓扑一致。
            cells[flip_mask, :10] = cells[flip_mask][:, [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]
        else:
            cells[flip_mask, :4] = cells[flip_mask][:, [0, 2, 1, 3]]

    # MAPDL 在 EN 阶段会直接拒绝相邻边夹角接近 180° 的退化四面体。
    # 如果这些单元留在 geometry_info 中，后续边界面/RDSF 节点集合会包含 MAPDL 实际没有存入数据库的面，
    # 从而在 view-factor 计算阶段触发 “Check the RDSF boundary conditions”。
    removed_shape = 0
    max_corner_angle_seen = 0.0
    max_edge_ratio_seen = 0.0
    if len(cells) > 0:
        xyz = points[cells[:, :4] - 1]
        edge_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        edge_lengths = np.stack(
            [np.linalg.norm(xyz[:, j, :] - xyz[:, i, :], axis=1) for i, j in edge_pairs],
            axis=1,
        )
        min_edge = np.min(edge_lengths, axis=1)
        max_edge = np.max(edge_lengths, axis=1)
        coord_scale = max(float(np.max(np.ptp(points, axis=0))), 1.0e-12)
        edge_tol = max(coord_scale * 1.0e-12, 1.0e-15)
        edge_ratio = max_edge / np.maximum(min_edge, edge_tol)

        max_corner_angle = np.zeros(len(cells), dtype=float)
        for center in range(4):
            others = [idx for idx in range(4) if idx != center]
            vec = [xyz[:, idx, :] - xyz[:, center, :] for idx in others]
            norm = [np.linalg.norm(v, axis=1) for v in vec]
            for a in range(3):
                for b in range(a + 1, 3):
                    denom = np.maximum(norm[a] * norm[b], edge_tol * edge_tol)
                    cosang = np.einsum("ij,ij->i", vec[a], vec[b]) / denom
                    angle = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
                    max_corner_angle = np.maximum(max_corner_angle, angle)

        max_corner_angle_seen = float(np.max(max_corner_angle)) if max_corner_angle.size else 0.0
        max_edge_ratio_seen = float(np.max(edge_ratio)) if edge_ratio.size else 0.0
        is_builtin_solid_cylinder_mesh = (SDF_MATRIX is None) and (str(SAMPLE_GEOMETRY).strip().lower() == "solid_cylinder")
        if is_builtin_solid_cylinder_mesh:
            max_angle_limit = 178.0
            edge_ratio_limit = 250.0
        elif _is_final_design_geometry():
            max_angle_limit = 176.0
            edge_ratio_limit = 120.0
        else:
            max_angle_limit = 165.0
            edge_ratio_limit = 20.0
        # 旧版对所有几何统一 max_angle<165/edge_ratio<20，虽然 import_elem_diff 变小，
        # 但内置圆柱会删除约 37% 体单元，电热域变成多孔/瓶颈圆柱，端部热点和切片面积异常随之出现。
        # 规则解析圆柱 STL 已改善 sliver 来源，因此圆柱路径放宽过滤，只剔除 MAPDL 极可能拒收的极端退化单元。
        shape_keep_mask = (
            np.isfinite(max_corner_angle)
            & np.isfinite(edge_ratio)
            & (min_edge > edge_tol)
            & (max_corner_angle < max_angle_limit)
            & (edge_ratio < edge_ratio_limit)
        )
        removed_shape = int(np.count_nonzero(~shape_keep_mask))
        cells = cells[shape_keep_mask]

    removed = removed_volume + removed_shape
    stats = {
        "initial": int(len(tetra_cells)),
        "kept": int(len(cells)),
        "flipped": flipped,
        "removed": removed,
        "removed_volume": removed_volume,
        "removed_shape": removed_shape,
        "vol_tol": float(vol_tol),
        "min_abs_vol": float(np.min(abs_vol)) if abs_vol.size else 0.0,
        "median_abs_vol": float(median_abs),
        "max_corner_angle": float(max_corner_angle_seen),
        "max_edge_ratio": float(max_edge_ratio_seen),
        "max_angle_limit": float(locals().get("max_angle_limit", 0.0)),
        "edge_ratio_limit": float(locals().get("edge_ratio_limit", 0.0)),
    }
    return cells, stats


def sdf_to_ansys_mesh(
    sdf_matrix, origin, spacing, mesh_file, max_surface_triangles=2000
):
    """
    SDF -> Marching Cubes -> 光滑表面 -> Gmsh 体网格

    max_surface_triangles 用于控制 Radiosity 面片数量，避免 O(N^2) 爆炸。
    """
    try:
        import gmsh
    except ImportError:
        raise ImportError("缺少 gmsh，请安装: pip install gmsh")

    try:
        import meshio
    except ImportError:
        raise ImportError("缺少 meshio，请安装: pip install meshio")

    is_final_design_mesh = _is_final_design_geometry()
    geometry_source = str(SAMPLE_GEOMETRY)
    open_cage_metadata = {}
    if is_final_design_mesh:
        vertices, faces, spacing, geometry_source = _load_final_design_surface_mesh()
        final_design_volume_diag = dict(getattr(_load_final_design_surface_mesh, "last_diag", {}) or {})
        open_cage_metadata = dict(final_design_volume_diag.get("open_cage_metadata", {}) or {})
        origin = np.zeros(3, dtype=float)
        log_debug(
            f"final_design 外部构型网格生成: source={geometry_source}, "
            f"surface_vertices={len(vertices)}, surface_faces={len(faces)}, spacing={spacing}, "
            f"open_cage={bool(open_cage_metadata.get('is_open_cage', False))}",
            "INFO",
        )
    else:
        final_design_volume_diag = {}
        open_cage_metadata = {}
        try:
            from skimage import measure
        except ImportError:
            raise ImportError("缺少 scikit-image，请安装: pip install scikit-image")

        sdf_matrix = np.asarray(sdf_matrix, dtype=float)
        origin = np.asarray(origin, dtype=float)
        spacing = np.asarray(spacing, dtype=float)

        if sdf_matrix.ndim != 3:
            raise ValueError(f"SDF 必须是 3D 矩阵，当前维度={sdf_matrix.ndim}")
        if not (np.min(sdf_matrix) < 0.0 and np.max(sdf_matrix) > 0.0):
            raise RuntimeError("SDF 必须同时包含内部(负)与外部(正)区域，才能提取 0 等值面")

        log_debug(
            f"SDF 网格生成: 形状={sdf_matrix.shape}, origin={origin}, spacing={spacing}"
        )

        is_builtin_solid_cylinder_mesh = (SDF_MATRIX is None) and (str(SAMPLE_GEOMETRY).strip().lower() == "solid_cylinder")
        if is_builtin_solid_cylinder_mesh:
            # 对当前基准圆柱，不再用 28×28×56 SDF 的 Marching Cubes + 降面表面作为 STL。
            # 该路径已反复产生大量 sliver tetra，随后被质量过滤删除 30%+ 体单元，形成“多孔圆柱”和端部热点。
            # 使用规则解析圆柱表面仍保留 STL->Gmsh 体网格链路，但表面三角形质量更稳定。
            # 上一版 48×14 侧壁产生 1344 个侧壁面；在 VFOPT,HEMI,80 下 MAPDL 于 SOLVE 阶段直接退出。
            # 将规则圆柱降到约 576 个侧壁 RDSF 面；顶/底帽面按硬约束不参与辐射和蒸发。
            # 该规模仍处在历史可求解范围，同时比 SDF/MC 降面更规则。
            n_theta = 32
            n_z = 9
            vertices, faces = _create_regular_cylinder_surface_mesh(R0, H0, n_theta=n_theta, n_z=n_z)
            log_debug(
                f"内置 solid_cylinder 使用规则解析圆柱 STL: vertices={len(vertices)}, faces={len(faces)}, "
                f"n_theta={n_theta}, n_z={n_z}，跳过 Marching Cubes 降面",
                "INFO",
            )
        else:
            # Step 1: 用 Marching Cubes 提取光滑 0 等值面
            mc_out = measure.marching_cubes(sdf_matrix, level=0.0, spacing=spacing)
            vertices = np.asarray(mc_out[0], dtype=float) + origin
            faces = np.asarray(mc_out[1], dtype=int)
            log_debug(f"Marching Cubes 输出: {len(vertices)} 顶点, {len(faces)} 三角面")

            # Step 2: 控制表面面片数量，避免 Radiosity O(N^2) 爆炸
            vertices, faces = _reduce_surface_mesh(vertices, faces, max_surface_triangles)

            # Step 2.5: 若表面非闭合，先尝试在 STL 前修复
            vertices, faces = _repair_surface_mesh(vertices, faces)

    mesh_size_diag = _final_design_mesh_size_controls(
        spacing,
        open_cage_metadata if is_final_design_mesh else None,
    )

    # Step 3: 写入 STL，交给 Gmsh 做闭合体体网格
    stl_file = os.path.splitext(mesh_file)[0] + ".stl"
    msh_file = os.path.splitext(mesh_file)[0] + ".msh"

    # 检查表面网格是否闭合
    is_watertight, n_non_manifold = _check_mesh_watertight(faces)
    if not is_watertight:
        log_debug(
            f"警告: 表面网格非闭合，存在 {n_non_manifold} 条非流形边，Gmsh 可能无法生成体网格",
            "WARN",
        )

    _write_ascii_stl(stl_file, vertices, faces)

    log_debug(f"STL 已写出: {stl_file}, 三角面={len(faces)}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)

        # 【核心优化】：让 Gmsh 直接生成 2 阶网格，避免人工升阶的节点爆炸。
        # 但 STL/SDF 离散表面上的曲边二阶四面体容易在 MAPDL 中形成零/负 Jacobian；
        # 因此 tetra10 保留二阶节点，同时强制直边二阶单元，避免 SOLVE 前 CHECK 因 Zero volume 终止。
        if MESH_ELEMENT_ORDER == "tetra10":
            gmsh.option.setNumber("Mesh.ElementOrder", 2)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
        else:
            gmsh.option.setNumber("Mesh.ElementOrder", 1)

        # final_design/open-cage 不能沿用 0.5-1.2mm 的粗网格；否则 0.3mm 级细管截面会被吞掉。
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_diag["mesh_size_min_m"]))
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_diag["mesh_size_max_m"]))
        gmsh.option.setNumber("Mesh.CharacteristicLengthFactor", float(mesh_size_diag["mesh_characteristic_length_factor"]))
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)  # Delaunay 优先（替代 HXT 首选）
        log_debug(
            "Gmsh 网格尺寸: "
            f"mode={mesh_size_diag['mesh_size_mode']}, "
            f"hmin={mesh_size_diag['mesh_size_min_m']:.3e} m, "
            f"hmax={mesh_size_diag['mesh_size_max_m']:.3e} m, "
            f"factor={mesh_size_diag['mesh_characteristic_length_factor']:.3g}",
            "INFO",
        )

        log_debug(f"Gmsh 初始化完成，准备导入 STL...")
        gmsh.model.add("sdf_surface")
        gmsh.merge(stl_file)
        log_debug(f"STL 导入完成")

        # 【核心修复】：废弃 classifySurfaces (因为它会强行拟合CAD导致表面扭曲)。
        # 对于 STL，我们直接用最原始的离散表面拓扑建立 Volume！
        # 自动检测导入的 surface tags，而不是硬编码 [1]
        surfs = gmsh.model.getEntities(2)
        if not surfs:
            raise RuntimeError("STL 导入后未识别到任何表面")
        surface_tags = [s[1] for s in surfs]
        log_debug(f"检测到 {len(surface_tags)} 个表面，准备建立 Volume...")
        gmsh.model.geo.addSurfaceLoop(surface_tags, 1)
        gmsh.model.geo.addVolume([1], 1)
        gmsh.model.geo.synchronize()
        log_debug(f"Volume 建立完成，准备生成 3D 网格...")

        # 生成 3D 网格（阶次由 Mesh.ElementOrder 决定）
        try:
            gmsh.model.mesh.generate(3)
            log_debug(f"Delaunay 3D 网格生成完成")
        except Exception as e_delaunay_first:
            # Delaunay 算法失败，才回退到 HXT；本轮只改变算法优先级，不改尺寸/物理/求解器
            log_debug(f"Delaunay 3D 网格生成失败: {e_delaunay_first}，回退到 HXT 算法", "WARN")
            try:
                gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # HXT fallback
                gmsh.model.mesh.generate(3)
                log_debug(f"HXT 3D 网格生成成功")
            except Exception as e_delaunay:
                # Delaunay 也失败，尝试降低网格密度；open-cage 回退仍受 tube 半径约束，避免完全吞掉细管。
                log_debug(f"Delaunay 3D 网格生成也失败: {e_delaunay}，尝试降低网格密度", "WARN")
                gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_diag["fallback_mesh_size_min_m"]))
                gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_diag["fallback_mesh_size_max_m"]))
                gmsh.option.setNumber("Mesh.CharacteristicLengthFactor", float(mesh_size_diag["fallback_characteristic_length_factor"]))
                gmsh.model.mesh.generate(3)
                log_debug(f"降低密度后 3D 网格生成成功")

        elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(3)
        total_3d_elems = int(sum(len(tags) for tags in elem_tags)) if elem_tags else 0
        if total_3d_elems <= 0:
            raise RuntimeError("Gmsh 未生成任何 3D 体单元，请检查 STL 是否闭合或自交。")

        log_debug(f"准备写出 MSH 文件...")
        gmsh.write(msh_file)
        log_debug(f"Gmsh 已写出 {MESH_ELEMENT_ORDER} MSH: {msh_file}, 3D 单元数={total_3d_elems}")
    finally:
        gmsh.finalize()

    # Step 4: 读取体网格（meshio 自动处理 MSH 格式）
    try:
        mesh = meshio.read(msh_file)
    except Exception as exc:
        _cleanup_temp_files(stl_file)
        raise RuntimeError(
            f"meshio 读取 MSH 文件失败: {exc}。"
            f"请检查保留的文件 {msh_file} 是否包含 $Nodes/$Elements 段，以及 Gmsh 日志是否提示 3D 体网格生成失败。"
        )

    tetra10_blocks = [cb for cb in mesh.cells if cb.type == "tetra10"]
    tetra4_blocks = [cb for cb in mesh.cells if cb.type == "tetra"]

    if MESH_ELEMENT_ORDER == "tetra4":
        if not tetra4_blocks:
            _cleanup_temp_files(stl_file, msh_file)
            raise RuntimeError("Gmsh 未生成 tetra 体网格，无法进行 tetra4 诊断")
        tetra4_data = np.vstack([cb.data for cb in tetra4_blocks]) + 1
        points = np.asarray(mesh.points, dtype=float)
        tetra4_data, repair_stats = _orient_and_filter_tetra_cells(points, tetra4_data, "tetra4")
        points, tetra4_data, compact_stats = _compact_mesh_nodes(points, tetra4_data)
        if compact_stats["removed_unused_nodes"] > 0:
            log_debug(
                "tetra4 孤立节点清理: "
                f"nodes {compact_stats['node_count_before']} -> {compact_stats['node_count_after']}, "
                f"removed_unused_nodes={compact_stats['removed_unused_nodes']}；这些节点若保留会在 MAPDL 中停留初温形成冷钉扎",
                "WARN",
            )
        log_debug(
            "tetra4 方向/零体积修复: "
            f"initial={repair_stats['initial']}, kept={repair_stats['kept']}, "
            f"flipped={repair_stats['flipped']}, removed={repair_stats['removed']}, "
            f"vol_tol={repair_stats['vol_tol']:.3e}, min_abs_vol={repair_stats['min_abs_vol']:.3e}, "
            f"median_abs_vol={repair_stats['median_abs_vol']:.3e}",
            "INFO" if repair_stats["removed"] == 0 else "WARN",
        )
        if len(tetra4_data) <= 0:
            raise RuntimeError("tetra4 网格方向/零体积修复后无可用体单元")
        
        # 【tetra4 质量检查】验证一阶单元的体积
        bad_elements_tet4 = []
        for i, elem in enumerate(tetra4_data):
            try:
                v0, v1, v2, v3 = points[elem - 1]
                mat = np.array([v1 - v0, v2 - v0, v3 - v0])
                vol = abs(np.linalg.det(mat)) / 6.0
                if vol < 1e-18:
                    bad_elements_tet4.append((i, vol))
            except Exception:
                bad_elements_tet4.append((i, -1))
        
        if bad_elements_tet4:
            log_debug(
                f"警告: tetra4 网格中发现 {len(bad_elements_tet4)} 个低质量单元",
                "WARN"
            )
        
        _write_apdl_tet4_mesh(mesh_file, points, tetra4_data)
        element_cells = tetra4_data
        element_order = "tetra4"
    else:
        # 【tetra10 路线】：优先使用 Gmsh 直接生成的 tetra10，避免人工升阶
        if tetra10_blocks:
            # Gmsh 直接生成了 tetra10，先修正方向并剔除近零体积 sliver，再写入 MAPDL。
            element_cells = np.vstack([cb.data for cb in tetra10_blocks]) + 1
            points = np.asarray(mesh.points, dtype=float)
            element_cells, repair_stats = _orient_and_filter_tetra_cells(points, element_cells, "tetra10")
            points, element_cells, compact_stats = _compact_mesh_nodes(points, element_cells)
            if compact_stats["removed_unused_nodes"] > 0:
                log_debug(
                    "tetra10 孤立节点清理: "
                    f"nodes {compact_stats['node_count_before']} -> {compact_stats['node_count_after']}, "
                    f"removed_unused_nodes={compact_stats['removed_unused_nodes']}；这些节点若保留会在 MAPDL 中停留初温形成冷钉扎",
                    "WARN",
                )
            log_debug(
                "使用 Gmsh 直接生成的 tetra10，并完成方向/零体积/退化形状修复: "
                f"initial={repair_stats['initial']}, kept={repair_stats['kept']}, "
                f"flipped={repair_stats['flipped']}, removed={repair_stats['removed']}, "
                f"removed_volume={repair_stats.get('removed_volume', 0)}, "
                f"removed_shape={repair_stats.get('removed_shape', 0)}, "
                f"vol_tol={repair_stats['vol_tol']:.3e}, min_abs_vol={repair_stats['min_abs_vol']:.3e}, "
                f"median_abs_vol={repair_stats['median_abs_vol']:.3e}, "
                f"max_corner_angle={repair_stats.get('max_corner_angle', 0.0):.3f}, "
                f"max_edge_ratio={repair_stats.get('max_edge_ratio', 0.0):.3e}, "
                f"quality_filter=(max_angle<{repair_stats.get('max_angle_limit', 0.0):.0f}deg, "
                f"edge_ratio<{repair_stats.get('edge_ratio_limit', 0.0):.0f}), nodes={len(points)}",
                "INFO" if repair_stats["removed"] == 0 else "WARN",
            )
            if len(element_cells) <= 0:
                raise RuntimeError("tetra10 网格方向/零体积修复后无可用体单元")
        elif tetra4_blocks:
            # 【致命错误】：Gmsh 没有生成 tetra10，说明 Mesh.ElementOrder 设置失败
            # 不应该进行人工升阶，因为这会导致表面法向计算错误
            _cleanup_temp_files(stl_file, msh_file)
            raise RuntimeError(
                f"Gmsh 未生成 tetra10 网格！"
                f"当前 MESH_ELEMENT_ORDER={MESH_ELEMENT_ORDER}，但 Gmsh 只生成了 tetra4。"
                f"这表明 Mesh.ElementOrder=2 设置可能未生效。"
                f"请检查 Gmsh 版本或网格参数。"
            )
        else:
            _cleanup_temp_files(stl_file, msh_file)
            raise RuntimeError("Gmsh 未生成 tetra/tetra10 体网格")
        
        # 【单元质量检查】验证 tetra10 单元质量
        bad_elements = []
        for i, elem in enumerate(element_cells):
            try:
                # 提取 4 个顶点坐标
                v0, v1, v2, v3 = points[elem[:4] - 1]
                # 计算体积（使用行列式）
                mat = np.array([v1 - v0, v2 - v0, v3 - v0])
                vol = abs(np.linalg.det(mat)) / 6.0
                if vol < max(1e-18, repair_stats.get("median_abs_vol", 0.0) * 1e-8):  # 体积过小
                    bad_elements.append((i, vol))
            except Exception:
                bad_elements.append((i, -1))
        
        if bad_elements:
            log_debug(
                f"警告: tetra10 网格中发现 {len(bad_elements)} 个低质量单元",
                "WARN"
            )
            for elem_idx, vol in bad_elements[:5]:  # 只输出前 5 个
                log_debug(f"  单元 {elem_idx}: 体积={vol:.4e}", "WARN")

        _write_apdl_tet10_mesh(mesh_file, points, element_cells)
        element_order = "tetra10"

    # Step 5: 真实边界三角形和表面节点
    # boundary_triangles 只用于后处理面积/温度采样；boundary_face_node_ids 用于求解侧 RDSF，包含 tetra10 面中点节点。
    boundary_triangles, boundary_face_node_ids = _extract_boundary_faces_from_tetra_cells(element_cells)
    z_coords = points[:, 2]
    z_min = float(np.min(z_coords))
    z_max = float(np.max(z_coords))
    height = max(z_max - z_min, 1e-12)
    cap_tol_z = max(np.min(spacing) * 0.75, height * 0.005)
    # 端面电极是直径 5 mm 圆盘；端面几何不强制为完整圆面，只选择电极圆盘内的端部接触节点。
    electrode_tol_z = cap_tol_z

    top_node_ids = np.where(z_coords >= z_max - cap_tol_z)[0] + 1
    bottom_node_ids = np.where(z_coords <= z_min + cap_tol_z)[0] + 1
    node_r = np.hypot(points[:, 0], points[:, 1])
    electrode_radius_tol = max(float(np.min(spacing)) * 0.75, ELECTRODE_RADIUS_M * 0.01)
    electrode_radius_limit = ELECTRODE_RADIUS_M + electrode_radius_tol
    top_electrode_node_ids = top_node_ids[node_r[top_node_ids - 1] <= electrode_radius_limit]
    bottom_electrode_node_ids = bottom_node_ids[node_r[bottom_node_ids - 1] <= electrode_radius_limit]
    if OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE and bool(open_cage_metadata.get("is_open_cage", False)):
        # 粗 SDF 复核网格可能没有节点精确落在 z_min/z_max 端面切片内；
        # 电极硬约束的物理含义是两端直径 5 mm 圆盘存在接触区，因此允许在粗网格最靠近端部的薄层内选取接触节点。
        coarse_contact_tol_z = max(
            float(cap_tol_z),
            1.25 * float(OPEN_CAGE_COARSE_FULL_RDSF_SDF_SPACING_M),
            0.08 * float(height),
        )
        if top_electrode_node_ids.size == 0:
            top_candidate_ids = np.where(
                (z_coords >= z_max - coarse_contact_tol_z)
                & (node_r <= electrode_radius_limit)
            )[0] + 1
            if top_candidate_ids.size:
                top_electrode_node_ids = top_candidate_ids
                log_debug(
                    f"粗化全侧壁 RDSF: 顶端电极接触节点使用近端薄层兜底，nodes={top_electrode_node_ids.size}, "
                    f"z_tol={coarse_contact_tol_z:.3e} m",
                    "WARN",
                )
        if bottom_electrode_node_ids.size == 0:
            bottom_candidate_ids = np.where(
                (z_coords <= z_min + coarse_contact_tol_z)
                & (node_r <= electrode_radius_limit)
            )[0] + 1
            if bottom_candidate_ids.size:
                bottom_electrode_node_ids = bottom_candidate_ids
                log_debug(
                    f"粗化全侧壁 RDSF: 底端电极接触节点使用近端薄层兜底，nodes={bottom_electrode_node_ids.size}, "
                    f"z_tol={coarse_contact_tol_z:.3e} m",
                    "WARN",
                )

    tri_z = z_coords[boundary_triangles - 1]
    tri_xyz = points[boundary_triangles - 1]
    tri_centers = np.mean(tri_xyz, axis=1) if len(tri_xyz) else np.empty((0, 3), dtype=float)
    tri_r = np.sqrt(tri_xyz[:, :, 0] ** 2 + tri_xyz[:, :, 1] ** 2)
    tri_center_r = np.sqrt(tri_centers[:, 0] ** 2 + tri_centers[:, 1] ** 2) if len(tri_centers) else np.array([], dtype=float)
    tri_normals = np.cross(tri_xyz[:, 1, :] - tri_xyz[:, 0, :], tri_xyz[:, 2, :] - tri_xyz[:, 0, :]) if len(tri_xyz) else np.empty((0, 3), dtype=float)
    tri_normal_len = np.linalg.norm(tri_normals, axis=1) if len(tri_normals) else np.array([], dtype=float)
    tri_normal_z_abs = np.abs(tri_normals[:, 2]) / np.maximum(tri_normal_len, 1e-30) if len(tri_normals) else np.array([], dtype=float)
    is_builtin_solid_cylinder = (SDF_MATRIX is None) and (str(SAMPLE_GEOMETRY).strip().lower() == "solid_cylinder")
    side_radius_ref = float(R0 if is_builtin_solid_cylinder else (np.percentile(tri_r, 98.0) if tri_r.size else R0))
    # 删除低质量四面体会暴露出内部空洞面；这些面也满足“只被一个体单元使用”，但不是物理外表面。
    # 内置 solid_cylinder 仍用解析半径 + 严格径向/法向约束；多构型不能再用“接近最大半径”筛侧壁，
    # 否则肋片根部、变半径收缩段、圆环内壁、空腔/凹坑内表面都会被错误排除，蒸发和 RDSF 无法体现这些表面。
    radial_tol = max(float(np.min(spacing)) * (0.40 if is_builtin_solid_cylinder else 1.5), side_radius_ref * (0.015 if is_builtin_solid_cylinder else 0.03))
    is_top = np.all(tri_z >= z_max - cap_tol_z, axis=1)
    is_bottom = np.all(tri_z <= z_min + cap_tol_z, axis=1)
    surface_match_tol = float("nan")
    max_surface_match_dist = float("nan")
    if is_builtin_solid_cylinder:
        near_outer_radius = (tri_center_r >= side_radius_ref - radial_tol) & (np.min(tri_r, axis=1) >= side_radius_ref - 2.0 * radial_tol)
        side_like_normal = tri_normal_z_abs <= 0.65
        is_outer_side = near_outer_radius & side_like_normal & ~(is_top | is_bottom)
        physical_boundary_mask = is_top | is_bottom | is_outer_side
    else:
        # 多构型路径：用原始 STL/SDF 表面作物理边界参考，保留所有真实非端面自由表面。
        # 这样肋片侧面/端部、非等半径收缩段、圆环内外壁、空腔壁、凹坑壁都可进入 RDSF 和寿命蒸发后处理。
        if bool(open_cage_metadata.get("is_open_cage", False)):
            tube_radius_m = _open_cage_tube_radius_m(open_cage_metadata)
            if np.isfinite(tube_radius_m) and tube_radius_m > 0.0:
                surface_match_tol = max(2.0 * float(np.max(spacing)), min(0.35e-3, 0.85 * tube_radius_m))
            else:
                surface_match_tol = max(2.0 * float(np.max(spacing)), 0.25e-3)
        else:
            surface_match_tol = max(2.5 * float(np.max(spacing)), 0.35e-3)
        if len(vertices) and len(faces):
            surface_vertices = np.asarray(vertices, dtype=float)
            surface_faces = np.asarray(faces, dtype=int)
            surface_centers = np.mean(surface_vertices[surface_faces], axis=1) if surface_faces.size else np.empty((0, 3), dtype=float)
            surface_ref_points = np.vstack([surface_vertices, surface_centers]) if surface_centers.size else surface_vertices
        else:
            surface_ref_points = np.empty((0, 3), dtype=float)
        surface_near_original_stl = np.zeros(len(tri_centers), dtype=bool)
        if len(tri_centers) and len(surface_ref_points):
            nearest_sq = np.full(len(tri_centers), np.inf, dtype=float)
            chunk_size = 512
            for start in range(0, len(tri_centers), chunk_size):
                stop = min(start + chunk_size, len(tri_centers))
                diff = tri_centers[start:stop, None, :] - surface_ref_points[None, :, :]
                dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
                nearest_sq[start:stop] = np.min(dist_sq, axis=1)
            surface_dist = np.sqrt(nearest_sq)
            surface_near_original_stl = surface_dist <= surface_match_tol
            finite_dist = surface_dist[np.isfinite(surface_dist)]
            max_surface_match_dist = float(np.max(finite_dist)) if finite_dist.size else float("nan")
        is_outer_side = surface_near_original_stl
        physical_boundary_mask = is_top | is_bottom | surface_near_original_stl
    removed_internal_boundary_faces = int(np.count_nonzero(~physical_boundary_mask))
    if removed_internal_boundary_faces > 0:
        log_debug(
            f"边界面几何过滤: removed_internal_boundary_faces={removed_internal_boundary_faces}, "
            f"side_radius_ref={side_radius_ref:.6e} m, radial_tol={radial_tol:.3e} m, "
            f"solid_cylinder_strict={is_builtin_solid_cylinder}",
            "WARN",
        )
    boundary_triangles = boundary_triangles[physical_boundary_mask]
    boundary_face_node_ids = boundary_face_node_ids[physical_boundary_mask]
    is_top = is_top[physical_boundary_mask]
    is_bottom = is_bottom[physical_boundary_mask]
    is_outer_side = is_outer_side[physical_boundary_mask]
    side_face_mask = is_outer_side & ~(is_top | is_bottom)
    radiating_triangles = boundary_triangles[side_face_mask]
    radiating_face_node_ids = boundary_face_node_ids[side_face_mask]
    radiating_node_ids = (
        np.unique(radiating_triangles)
        if radiating_triangles.size
        else np.array([], dtype=int)
    )
    radiating_solve_node_ids = (
        np.unique(radiating_face_node_ids)
        if radiating_face_node_ids.size
        else np.array([], dtype=int)
    )

    # 求解侧 RDSF 与寿命后处理统一遵守硬约束：只允许侧壁参与辐射和蒸发。
    # 顶/底帽面不施加 RDSF，不进入寿命退缩层；端面几何不强制为完整 5 mm 圆面。
    if RDSF_INCLUDE_CAPS:
        raise RuntimeError("硬约束冲突：顶/底帽面不允许参与 RDSF 辐射，请保持 RDSF_INCLUDE_CAPS=False")
    rdsf_triangles = radiating_triangles
    rdsf_face_node_ids = radiating_face_node_ids
    rdsf_sample_diag = None
    if OPEN_CAGE_LOW_RDSF_VALIDATE and (not OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE) and bool(open_cage_metadata.get("is_open_cage", False)) and radiating_face_node_ids.size:
        target_nodes = int(OPEN_CAGE_LOW_RDSF_MAX_NODES)
        sampled_idx = _sample_face_indices_by_spatial_bins(
            points,
            radiating_face_node_ids,
            target_nodes,
            max_faces=max(300, target_nodes // 2),
        )
        if sampled_idx.size > 0:
            rdsf_triangles = radiating_triangles[sampled_idx]
            rdsf_face_node_ids = radiating_face_node_ids[sampled_idx]
            rdsf_sample_diag = {
                "enabled": True,
                "reason": "open_cage_low_rdsf_view_factor_probe_sampled_faces",
                "full_rdsf_triangles": int(len(radiating_triangles)),
                "sampled_rdsf_triangles": int(len(rdsf_triangles)),
                "target_nodes": int(target_nodes),
            }
    rdsf_corner_node_ids = (
        np.unique(rdsf_triangles)
        if rdsf_triangles.size
        else np.array([], dtype=int)
    )
    rdsf_solve_node_ids = (
        np.unique(rdsf_face_node_ids)
        if rdsf_face_node_ids.size
        else np.array([], dtype=int)
    )
    if isinstance(rdsf_sample_diag, dict):
        rdsf_sample_diag["sampled_rdsf_solve_nodes"] = int(len(rdsf_solve_node_ids))
        log_debug(
            f"low-RDSF 视角因子探针: rdsf_faces {rdsf_sample_diag['full_rdsf_triangles']} -> "
            f"{rdsf_sample_diag['sampled_rdsf_triangles']}, rdsf_nodes={len(rdsf_solve_node_ids)}, "
            f"target_nodes={rdsf_sample_diag['target_nodes']}；完整侧壁仍用于温度/寿命后处理，RDSF 仅作视角因子跑通验证",
            "WARN",
        )

    tri_xyz_all = points[boundary_triangles - 1]
    tri_area_all = 0.5 * np.linalg.norm(
        np.cross(
            tri_xyz_all[:, 1, :] - tri_xyz_all[:, 0, :],
            tri_xyz_all[:, 2, :] - tri_xyz_all[:, 0, :],
        ),
        axis=1,
    )
    top_area = float(np.sum(tri_area_all[is_top]))
    bottom_area = float(np.sum(tri_area_all[is_bottom]))
    solid_mesh_volume_m3 = _tetra_mesh_volume(points, element_cells)
    if bool(open_cage_metadata.get("is_open_cage", False)) and (top_area <= 1e-14 or bottom_area <= 1e-14):
        reference_area = float(ELECTRODE_AREA_M)
        log_debug(
            f"open-cage 端面面积诊断: top_area={top_area:.6e} m², bottom_area={bottom_area:.6e} m²；"
            f"union-SDF/pad 端面三角面不完整，参考导电面积改用电极圆盘面积 {reference_area:.6e} m²，避免 1e-12 兜底污染 J_avg",
            "WARN",
        )
    else:
        reference_area = max(min(top_area, bottom_area, ELECTRODE_AREA_M), 1e-12)
    electrode_contact_diag = _validate_electrode_contact_geometry_constraints(
        points,
        top_electrode_node_ids,
        bottom_electrode_node_ids,
        height,
        electrode_radius_tol,
        step_info="网格生成",
    )

    rad_tri_xyz = points[radiating_triangles - 1] if radiating_triangles.size else np.empty((0, 3, 3), dtype=float)
    rad_tri_area = 0.5 * np.linalg.norm(
        np.cross(rad_tri_xyz[:, 1, :] - rad_tri_xyz[:, 0, :], rad_tri_xyz[:, 2, :] - rad_tri_xyz[:, 0, :]),
        axis=1,
    ) if len(rad_tri_xyz) else np.array([], dtype=float)
    analytic_side_area = float(2.0 * math.pi * side_radius_ref * height)
    side_area_mesh = float(np.sum(rad_tri_area))
    side_area_ref = float(analytic_side_area if is_builtin_solid_cylinder else max(side_area_mesh, 1e-30))
    side_area_ratio = side_area_mesh / max(side_area_ref, 1e-30)
    open_cage_side_area_ref = float("nan")
    open_cage_side_area_ratio = float("nan")
    open_cage_side_area_mm2 = _safe_float(open_cage_metadata.get("radiosity_radiating_side_area_mm2_proxy", float("nan")))
    if bool(open_cage_metadata.get("is_open_cage", False)) and np.isfinite(open_cage_side_area_mm2) and open_cage_side_area_mm2 > 0.0:
        open_cage_side_area_ref = float(open_cage_side_area_mm2 * 1.0e-6)
        open_cage_side_area_ratio = float(side_area_mesh / max(open_cage_side_area_ref, 1e-30))
    if rad_tri_area.size:
        rad_center = np.mean(rad_tri_xyz, axis=1)
        rad_center_r = np.sqrt(rad_center[:, 0] ** 2 + rad_center[:, 1] ** 2)
        log_debug(
            "侧壁辐射面几何诊断: "
            f"rad_tris={len(radiating_triangles)}, A_side_mesh={side_area_mesh:.6e} m², "
            f"A_side_ref={side_area_ref:.6e} m², A_ratio={side_area_ratio:.4f}, "
            f"r_center_range={float(np.min(rad_center_r)):.6e}-{float(np.max(rad_center_r)):.6e} m, "
            f"normal_z_abs_max={float(np.max(tri_normal_z_abs[physical_boundary_mask][side_face_mask])):.3f}, "
            f"multi_geom_surface_tol={surface_match_tol:.3e} m, max_surface_dist={max_surface_match_dist:.3e} m",
            "INFO" if 0.8 <= side_area_ratio <= 1.2 else "WARN",
        )

    geometry_info = {
        "mesh_file": mesh_file,
        "geometry_source": geometry_source,
        "final_design_volume_diag": final_design_volume_diag,
        "mesh_size_diag": mesh_size_diag,
        "open_cage_metadata": open_cage_metadata,
        "open_cage_detected": bool(open_cage_metadata.get("is_open_cage", False)),
        "points": points,
        "element_cells": element_cells,
        "element_order": element_order,
        "boundary_triangles": boundary_triangles,
        "radiating_triangles": radiating_triangles,
        "radiating_face_node_ids": radiating_face_node_ids,
        "radiating_node_ids": radiating_node_ids,
        "radiating_solve_node_ids": radiating_solve_node_ids,
        "rdsf_full_side_triangle_count": int(len(radiating_triangles)),
        "rdsf_full_side_area_m2": float(side_area_mesh),
        "rdsf_triangles": rdsf_triangles,
        "rdsf_face_node_ids": rdsf_face_node_ids,
        "rdsf_corner_node_ids": rdsf_corner_node_ids,
        "rdsf_solve_node_ids": rdsf_solve_node_ids,
        "rdsf_sampling_diag": rdsf_sample_diag if isinstance(rdsf_sample_diag, dict) else {},
        "rdsf_includes_caps": bool(RDSF_INCLUDE_CAPS),
        "top_node_ids": top_node_ids,
        "bottom_node_ids": bottom_node_ids,
        "top_electrode_node_ids": top_electrode_node_ids,
        "bottom_electrode_node_ids": bottom_electrode_node_ids,
        "cap_tol_z": float(cap_tol_z),
        "electrode_tol_z": float(electrode_tol_z),
        "top_area": top_area,
        "bottom_area": bottom_area,
        "reference_area": float(reference_area),
        "solid_mesh_volume_m3": float(solid_mesh_volume_m3),
        "z_min": z_min,
        "z_max": z_max,
        "height": float(height),
        "exclude_caps": True,
        "life_proxy_exclude_caps": True,
        "n_nodes": int(len(points)),
        "n_elems": int(len(element_cells)),
        "surface_triangle_count": int(len(faces)),
        "physical_boundary_face_count": int(len(boundary_triangles)),
        "removed_internal_boundary_faces": int(removed_internal_boundary_faces),
        "side_radius_ref": float(side_radius_ref),
        "radial_tol": float(radial_tol),
        "is_builtin_solid_cylinder": bool(is_builtin_solid_cylinder),
        "radiating_side_area_mesh": float(side_area_mesh),
        "radiating_side_area_ref": float(side_area_ref),
        "radiating_side_area_ratio": float(side_area_ratio),
        "open_cage_side_area_ref_m2": float(open_cage_side_area_ref),
        "open_cage_side_area_ratio_vs_rl_proxy": float(open_cage_side_area_ratio),
        "multi_geometry_surface_match_tol_m": float(surface_match_tol),
        "multi_geometry_surface_match_max_dist_m": float(max_surface_match_dist),
        "electrode_contact_constraints": electrode_contact_diag,
        "electrode_radius_m": float(ELECTRODE_RADIUS_M),
        "electrode_area_m2": float(ELECTRODE_AREA_M),
        "electrode_radius_tol_m": float(electrode_radius_tol),
        "fixed_height_m": float(FIXED_HEIGHT_M),
    }

    log_debug(
        f"外部STL/SDF + Gmsh 网格完成: source={geometry_info.get('geometry_source', 'unknown')}, "
        f"nodes={geometry_info['n_nodes']}, elems={geometry_info['n_elems']}, "
        f"order={geometry_info['element_order']}, surface_tris={geometry_info['surface_triangle_count']}, "
        f"mesh_size_mode={mesh_size_diag.get('mesh_size_mode', 'unknown')}, "
        f"side_life_tris={len(radiating_triangles)}, side_life_nodes={len(radiating_node_ids)}, "
        f"rdsf_tris={len(rdsf_triangles)}, rdsf_face_nodes={len(rdsf_solve_node_ids)}, "
        f"rdsf_includes_caps={RDSF_INCLUDE_CAPS}, "
        f"electrode_nodes(bottom/top)={len(bottom_electrode_node_ids)}/{len(top_electrode_node_ids)}, "
        f"electrode_tol={electrode_tol_z:.3e} m, cap_tol={cap_tol_z:.3e} m"
    )

    if (
        OPEN_CAGE_LOW_RDSF_VALIDATE
        and OPEN_CAGE_LOW_RDSF_AUTO_RETRY
        and not isinstance(rdsf_sample_diag, dict)
        and bool(open_cage_metadata.get("is_open_cage", False))
        and int(len(rdsf_solve_node_ids)) > int(OPEN_CAGE_LOW_RDSF_RETRY_MAX_NODES)
        and int(getattr(sdf_to_ansys_mesh, "low_rdsf_retry_pass", 0) or 0) <= 0
    ):
        log_debug(
            f"low-RDSF 初次网格仍过大: rdsf_nodes={len(rdsf_solve_node_ids)} > {OPEN_CAGE_LOW_RDSF_RETRY_MAX_NODES}；"
            f"自动重试更粗表面/网格 target_tris={OPEN_CAGE_LOW_RDSF_RETRY_SURFACE_TRIANGLES}",
            "WARN",
        )
        _cleanup_temp_files(stl_file, msh_file)
        sdf_to_ansys_mesh.low_rdsf_retry_pass = 1
        _load_final_design_surface_mesh.low_rdsf_retry_pass = 1
        _final_design_mesh_size_controls.low_rdsf_retry_pass = 1
        try:
            return sdf_to_ansys_mesh(sdf_matrix, origin, spacing, mesh_file, max_surface_triangles=max_surface_triangles)
        finally:
            sdf_to_ansys_mesh.low_rdsf_retry_pass = 0
            _load_final_design_surface_mesh.low_rdsf_retry_pass = 0
            _final_design_mesh_size_controls.low_rdsf_retry_pass = 0

    _cleanup_temp_files(stl_file, msh_file)
    return geometry_info


# ==================== 结果后处理 ====================
def _lookup_values_by_node_ids(node_ids, values, query_ids):
    node_ids = np.asarray(node_ids, dtype=int)
    values = np.asarray(values)
    query_ids = np.asarray(query_ids, dtype=int)
    order = np.argsort(node_ids)
    sorted_ids = node_ids[order]
    sorted_values = values[order]
    pos = np.searchsorted(sorted_ids, query_ids)
    if np.any(pos >= len(sorted_ids)) or np.any(sorted_ids[pos] != query_ids):
        raise KeyError("查询节点编号在结果数组中不存在")
    return sorted_values[pos]


def _triangle_areas_from_node_ids(node_ids, coords, triangles):
    tri_xyz = _lookup_values_by_node_ids(
        node_ids, coords, triangles.reshape(-1)
    ).reshape(-1, 3, 3)
    v1 = tri_xyz[:, 1, :] - tri_xyz[:, 0, :]
    v2 = tri_xyz[:, 2, :] - tri_xyz[:, 0, :]
    return 0.5 * np.linalg.norm(np.cross(v1, v2), axis=1)


def _classify_geometry_type(tri_coords, tri_radii, points=None):
    """
    【新增】多构型自动分类函数 - 精确识别实心/空心/薄壁/肋片
    
    返回值：
    {
        "type": "solid_cylinder" | "hollow_cylinder" | "finned" | "pitted" | "complex",
        "confidence": 0.0-1.0,
        "radii_std_ratio": std/mean,
        "has_inner_surface": bool,
        "thickness_estimate": float,
        "diagnostics": dict
    }
    
    分类逻辑：
    1. 实心轴对称（solid_cylinder）
       - tri_radii 离散度很小（std < 0.1*mean）
       - 没有检测到内表面
       - 置信度高
    
    2. 空心轴对称（hollow_cylinder）
       - tri_radii 有两个明显的聚类（外壁+内壁）
       - 两个聚类间距明显（> 0.5mm）
       - 置信度高
    
    3. 肋片结构（finned）
       - tri_radii 有多个聚类（主体+肋片）
       - 肋片厚度明显小于主体
       - 置信度中等
    
    4. 凹坑结构（pitted）
       - tri_radii 有局部最小值区域
       - 最小值与平均值差异 > 20%
       - 置信度中等
    
    5. 复杂结构（complex）
       - 不符合上述任何模式
       - 置信度低
    """
    
    try:
        tri_radii = np.asarray(tri_radii, dtype=float)
        
        if len(tri_radii) < 10:
            return {
                "type": "unknown",
                "confidence": 0.0,
                "radii_std_ratio": 0.0,
                "has_inner_surface": False,
                "thickness_estimate": np.mean(tri_radii),
                "diagnostics": {"reason": "too_few_triangles"}
            }
        
        # 基础统计
        radii_mean = float(np.mean(tri_radii))
        radii_std = float(np.std(tri_radii))
        radii_std_ratio = radii_std / max(radii_mean, 1e-12)
        radii_min = float(np.min(tri_radii))
        radii_max = float(np.max(tri_radii))
        radii_range = radii_max - radii_min
        
        diagnostics = {
            "radii_mean": radii_mean,
            "radii_std": radii_std,
            "radii_min": radii_min,
            "radii_max": radii_max,
            "radii_range": radii_range,
        }
        
        # 【判别 1】空心轴对称几何（圆环/薄壁筒）
        # 必须放在实心判别之前：薄壁圆环的内外半径很接近时，整体 std/mean 也可能很小。
        try:
            sorted_radii = np.sort(tri_radii)
            n = len(sorted_radii)
            if n >= 10:
                gaps = np.diff(sorted_radii)
                if gaps.size:
                    best_split = int(np.argmax(gaps))
                    max_gap = float(gaps[best_split])
                    cluster_0 = sorted_radii[:best_split + 1]
                    cluster_1 = sorted_radii[best_split + 1:]
                    if cluster_0.size and cluster_1.size:
                        cluster_0_std = float(np.std(cluster_0))
                        cluster_1_std = float(np.std(cluster_1))
                        cluster_0_mean = float(np.mean(cluster_0))
                        cluster_1_mean = float(np.mean(cluster_1))
                        wall_thickness = float(cluster_1_mean - cluster_0_mean)
                        min_cluster_fraction = min(len(cluster_0), len(cluster_1)) / max(n, 1)
                        gap_threshold = max(0.015 * radii_mean, 0.03e-3)
                        compact_0 = cluster_0_std <= max(0.08 * cluster_0_mean, 0.25 * max(wall_thickness, 1e-12))
                        compact_1 = cluster_1_std <= max(0.08 * cluster_1_mean, 0.25 * max(wall_thickness, 1e-12))
                        if (
                            max_gap >= gap_threshold
                            and wall_thickness > max(0.02e-3, 0.003 * radii_mean)
                            and min_cluster_fraction >= 0.08
                            and compact_0
                            and compact_1
                        ):
                            return {
                                "type": "hollow_cylinder",
                                "confidence": 0.92,
                                "radii_std_ratio": radii_std_ratio,
                                "has_inner_surface": True,
                                "thickness_estimate": wall_thickness,
                                "diagnostics": {
                                    **diagnostics,
                                    "reason": "two_distinct_radius_clusters",
                                    "outer_radius": cluster_1_mean,
                                    "inner_radius": cluster_0_mean,
                                    "wall_thickness": wall_thickness,
                                    "cluster_gap": max_gap,
                                    "min_cluster_fraction": min_cluster_fraction,
                                    "gap_threshold": gap_threshold,
                                }
                            }
        except Exception as e:
            diagnostics["clustering_error"] = str(e)

        # 【判别 2】实心轴对称/近轴对称几何
        # 不要求半径完全常数：非等半径实心圆柱/轻微锥形也应使用局部半径作为失效尺度；
        # 真正薄壁/空心结构已在上面的双聚类判别中优先截获。
        if radii_std_ratio < 0.08:
            confidence = 0.95 if radii_range <= max(0.12e-3, 0.06 * radii_mean) else 0.88
            return {
                "type": "solid_cylinder",
                "confidence": confidence,
                "radii_std_ratio": radii_std_ratio,
                "has_inner_surface": False,
                "thickness_estimate": radii_mean,
                "diagnostics": {
                    **diagnostics,
                    "reason": "solid_or_smooth_axisymmetric_distribution",
                    "solid_confidence_reason": "two_cluster_check_failed_before_solid",
                }
            }
        
        # 【判别 3】平滑非等半径实心轴对称几何
        # 例如锥形/鼓形/收缩段圆柱：半径随 z 变化，但同一 z 截面周向半径离散度很小。
        # 这类仍是实心构型，失效尺度应取局部半径，而不是 surface-ray 的邻近面距离。
        try:
            centers = np.mean(np.asarray(tri_coords, dtype=float), axis=1)
            zc = centers[:, 2]
            finite = np.isfinite(zc) & np.isfinite(tri_radii)
            if np.count_nonzero(finite) >= 24 and float(np.ptp(zc[finite])) > 1e-9:
                zf = zc[finite]
                rf = tri_radii[finite]
                n_bins = min(12, max(4, int(math.sqrt(len(rf)))))
                z_edges = np.linspace(float(np.min(zf)), float(np.max(zf)), n_bins + 1)
                layer_means = []
                within_ratios = []
                for ib in range(n_bins):
                    if ib == n_bins - 1:
                        mask = (zf >= z_edges[ib]) & (zf <= z_edges[ib + 1])
                    else:
                        mask = (zf >= z_edges[ib]) & (zf < z_edges[ib + 1])
                    if np.count_nonzero(mask) >= 3:
                        r_layer = rf[mask]
                        r_mean_layer = float(np.mean(r_layer))
                        layer_means.append(r_mean_layer)
                        within_ratios.append(float(np.std(r_layer) / max(r_mean_layer, 1e-12)))
                if len(layer_means) >= 4:
                    layer_means_arr = np.asarray(layer_means, dtype=float)
                    within_arr = np.asarray(within_ratios, dtype=float)
                    layer_range = float(np.ptp(layer_means_arr))
                    layer_diffs = np.abs(np.diff(layer_means_arr))
                    smooth_jump = float(np.percentile(layer_diffs, 90.0)) if layer_diffs.size else 0.0
                    smooth_limit = max(0.25 * max(layer_range, 1e-12), 0.10e-3)
                    median_within = float(np.median(within_arr)) if within_arr.size else float("inf")
                    if (
                        median_within < 0.05
                        and layer_range > max(0.08 * radii_mean, 0.10e-3)
                        and smooth_jump <= smooth_limit
                    ):
                        return {
                            "type": "solid_cylinder",
                            "confidence": 0.86,
                            "radii_std_ratio": radii_std_ratio,
                            "has_inner_surface": False,
                            "thickness_estimate": radii_mean,
                            "diagnostics": {
                                **diagnostics,
                                "reason": "smooth_axisymmetric_variable_radius_solid",
                                "median_within_layer_radii_std_ratio": median_within,
                                "layer_radius_range": layer_range,
                                "layer_radius_smooth_jump_p90": smooth_jump,
                                "smooth_jump_limit": smooth_limit,
                            }
                        }
        except Exception as e:
            diagnostics["axisymmetric_variable_check_error"] = str(e)
        
        # 【判别 4】肋片结构
        # 特征：tri_radii 有多个聚类，其中一个明显更小
        if radii_std_ratio > 0.20:
            # 用纯 NumPy 检测多个聚类（避免 sklearn 依赖）
            try:
                sorted_radii = np.sort(tri_radii)
                n = len(sorted_radii)
                
                # 找到最大的间隙（可能是肋片和主体的分界）
                gaps = np.diff(sorted_radii)
                gap_indices = np.argsort(gaps)[-3:]  # 找最大的 3 个间隙
                
                # 检查是否有一个明显更小的聚类
                for gap_idx in gap_indices:
                    split_point = gap_idx + 1
                    
                    small_cluster = sorted_radii[:split_point]
                    large_cluster = sorted_radii[split_point:]
                    
                    if len(small_cluster) < 0.4 * n and len(small_cluster) > 0.05 * n:
                        small_mean = float(np.mean(small_cluster))
                        large_mean = float(np.mean(large_cluster))
                        small_ratio = small_mean / max(large_mean, 1e-12)
                        
                        if small_ratio < 0.7:
                            # 检测到肋片结构
                            return {
                                "type": "finned",
                                "confidence": 0.75,
                                "radii_std_ratio": radii_std_ratio,
                                "has_inner_surface": False,
                                "thickness_estimate": small_mean,
                                "diagnostics": {
                                    **diagnostics,
                                    "reason": "finned_structure_detected",
                                    "fin_radius": small_mean,
                                    "main_radius": large_mean,
                                    "fin_ratio": small_ratio,
                                    "fin_coverage": len(small_cluster) / n
                                }
                            }
            except Exception as e:
                diagnostics["clustering_error"] = str(e)
        
        # 【判别 5】凹坑结构
        # 特征：有局部最小值区域，但不是两个分离的聚类
        if radii_std_ratio > 0.10:
            min_ratio = radii_min / max(radii_mean, 1e-12)
            
            if min_ratio < 0.8:
                # 有明显的局部最小值
                return {
                    "type": "pitted",
                    "confidence": 0.70,
                    "radii_std_ratio": radii_std_ratio,
                    "has_inner_surface": False,
                    "thickness_estimate": radii_min,
                    "diagnostics": {
                        **diagnostics,
                        "reason": "local_minimum_detected",
                        "min_ratio": min_ratio
                    }
                }
        
        # 【默认】复杂结构
        return {
            "type": "complex",
            "confidence": 0.50,
            "radii_std_ratio": radii_std_ratio,
            "has_inner_surface": False,
            "thickness_estimate": radii_mean,
            "diagnostics": {**diagnostics, "reason": "unclassified"}
        }
    
    except Exception as e:
        log_debug(f"几何分类失败: {e}", "WARN")
        return {
            "type": "unknown",
            "confidence": 0.0,
            "radii_std_ratio": 0.0,
            "has_inner_surface": False,
            "thickness_estimate": np.mean(tri_radii) if len(tri_radii) > 0 else 0.0,
            "diagnostics": {"error": str(e)}
        }


def _compute_local_thickness_from_triangles_v7(tri_coords, tri_radii, points=None, radiating_triangles=None, geom_type_info=None, geometry_info=None):
    """
    【改进 v8】基于真实蒸发表面三角面的局部特征尺寸估计。

    目标不是把所有构型强行归约成等半径圆柱，而是让圆环/空腔/肋片/凹坑等非端面自由表面
    都能通过局部表面距离或局部半径进入寿命失效尺度。
    """

    if points is None or radiating_triangles is None:
        return np.asarray(tri_radii, dtype=float).copy()

    try:
        tri_coords = np.asarray(tri_coords, dtype=float)
        tri_radii = np.asarray(tri_radii, dtype=float)
        if tri_coords.ndim != 3 or tri_coords.shape[0] == 0 or tri_coords.shape[0] != len(tri_radii):
            return tri_radii.copy()

        if geom_type_info is None:
            geom_type_info = _classify_geometry_type(tri_coords, tri_radii, points)

        geom_type = geom_type_info.get("type", "unknown")
        confidence = float(geom_type_info.get("confidence", 0.0) or 0.0)
        diag = geom_type_info.get("diagnostics", {}) if isinstance(geom_type_info, dict) else {}

        log_debug(
            f"【几何分类】类型={geom_type}, 置信度={confidence:.2f}, "
            f"诊断={diag}",
            "INFO"
        )

        centers = np.mean(tri_coords, axis=1)
        edge01 = tri_coords[:, 1, :] - tri_coords[:, 0, :]
        edge12 = tri_coords[:, 2, :] - tri_coords[:, 1, :]
        edge20 = tri_coords[:, 0, :] - tri_coords[:, 2, :]
        normals = np.cross(edge01, tri_coords[:, 2, :] - tri_coords[:, 0, :])
        normal_len = np.linalg.norm(normals, axis=1)
        valid_normals = normal_len > 1e-14
        normals_unit = np.zeros_like(normals)
        normals_unit[valid_normals] = normals[valid_normals] / normal_len[valid_normals, None]

        edge_lengths = np.concatenate([
            np.linalg.norm(edge01, axis=1),
            np.linalg.norm(edge12, axis=1),
            np.linalg.norm(edge20, axis=1),
        ])
        edge_lengths = edge_lengths[np.isfinite(edge_lengths) & (edge_lengths > 1e-12)]
        avg_surface_spacing = float(np.median(edge_lengths)) if edge_lengths.size else 1.0e-4
        coord_span = float(np.max(np.ptp(np.asarray(points, dtype=float), axis=0))) if len(points) else float(np.max(np.ptp(centers, axis=0)))
        coord_span = max(coord_span, 1.0e-6)

        open_cage_metadata = {}
        if isinstance(geometry_info, dict):
            open_cage_metadata = geometry_info.get("open_cage_metadata", {}) if isinstance(geometry_info.get("open_cage_metadata", {}), dict) else {}
        open_cage_tube_radius_m = _open_cage_tube_radius_m(open_cage_metadata)
        open_cage_detected = bool(open_cage_metadata.get("is_open_cage", False)) and np.isfinite(open_cage_tube_radius_m) and open_cage_tube_radius_m > 0.0
        if open_cage_detected:
            tri_thickness = np.full_like(tri_radii, float(open_cage_tube_radius_m), dtype=float)
            _compute_local_thickness_from_triangles_v7.last_diag = {
                "geometry_type": "open_cage_tube",
                "geometry_confidence": 0.98,
                "thickness_source": "open_cage_sidecar_tube_radius",
                "ray_valid_count": 0,
                "ray_total_count": int(len(tri_thickness)),
                "ray_valid_fraction": 0.0,
                "tube_radius_m": float(open_cage_tube_radius_m),
                "metadata_file": str(open_cage_metadata.get("metadata_file", "")),
                "thickness_min_m": float(np.min(tri_thickness)),
                "thickness_p5_m": float(np.percentile(tri_thickness, 5.0)),
                "thickness_median_m": float(np.median(tri_thickness)),
                "thickness_p95_m": float(np.percentile(tri_thickness, 95.0)),
                "thickness_max_m": float(np.max(tri_thickness)),
            }
            log_debug(
                "【局部厚度】open-cage: 使用 RL sidecar tube_radius_mm_solved 作为蒸发失效特征尺度，"
                f"tube_radius={open_cage_tube_radius_m * 1e3:.4f} mm；跳过 surface-ray 以避免命中相邻管。",
                "INFO",
            )
            return tri_thickness

        # 默认仍用局部半径；这样实心非等半径圆柱/轻微锥形不会被对向表面距离误判成直径。
        fallback_thickness = tri_radii.copy()
        if geom_type == "hollow_cylinder" and confidence > 0.70:
            wall_thickness = float(diag.get("wall_thickness", np.nan))
            if np.isfinite(wall_thickness) and wall_thickness > 0.0:
                fallback_thickness = np.full_like(tri_radii, wall_thickness)

        ray_thickness = np.full_like(tri_radii, np.nan, dtype=float)
        self_exclude_dist = max(1.5 * avg_surface_spacing, 0.05e-3)
        proj_min = max(0.75 * avg_surface_spacing, 0.02e-3)
        lateral_tol_base = max(2.5 * avg_surface_spacing, 0.12e-3)
        fallback_median = float(np.nanmedian(fallback_thickness)) if np.any(np.isfinite(fallback_thickness)) else coord_span
        fallback_median = max(fallback_median, 1e-12)
        min_valid = min(max(0.20 * avg_surface_spacing, 0.02e-3), max(0.50 * fallback_median, 0.02e-3))
        max_valid = max(coord_span, float(np.nanmax(tri_radii)) if tri_radii.size else coord_span)

        if geom_type == "solid_cylinder" and confidence >= 0.85:
            # 高置信实心圆柱没有真实对向薄壁面；surface-ray 可能把曲面相邻面误作对向面，
            # 从而把失效尺度压低。基准实心/近似实心轴对称构型应使用局部半径；
            # 空心、肋片、凹坑、复杂构型仍继续走下方 wall-thickness/surface-ray 路径。
            tri_thickness = np.where(
                np.isfinite(fallback_thickness) & (fallback_thickness > 0.0),
                np.maximum(fallback_thickness, min_valid),
                np.maximum(tri_radii, min_valid),
            )
            _compute_local_thickness_from_triangles_v7.last_diag = {
                "geometry_type": geom_type,
                "geometry_confidence": confidence,
                "thickness_source": "solid_radius",
                "ray_valid_count": 0,
                "ray_total_count": int(len(tri_thickness)),
                "ray_valid_fraction": 0.0,
                "thickness_min_m": float(np.min(tri_thickness)),
                "thickness_p5_m": float(np.percentile(tri_thickness, 5.0)),
                "thickness_median_m": float(np.median(tri_thickness)),
                "thickness_p95_m": float(np.percentile(tri_thickness, 95.0)),
                "thickness_max_m": float(np.max(tri_thickness)),
            }
            log_debug(
                "【局部厚度】高置信实心圆柱: 使用局部半径作为失效尺度，跳过surface-ray，"
                f"thickness_range={float(np.min(tri_thickness)):.6e}-{float(np.max(tri_thickness)):.6e} m",
                "INFO",
            )
            return tri_thickness

        for i, center in enumerate(centers):
            if not valid_normals[i] or not np.all(np.isfinite(center)):
                continue

            vecs = centers - center[None, :]
            dists = np.linalg.norm(vecs, axis=1)
            far_mask = dists > self_exclude_dist
            if not np.any(far_mask):
                continue

            vecs_far = vecs[far_mask]
            dists_far = dists[far_mask]
            best = float("inf")
            # 面法向方向不可靠时同时检查 ±normal；可覆盖外壁、内壁、肋片薄壁和凹坑壁。
            for direction in (normals_unit[i], -normals_unit[i]):
                proj = vecs_far @ direction
                front_mask = proj > proj_min
                if not np.any(front_mask):
                    continue
                proj_front = proj[front_mask]
                dists_front = dists_far[front_mask]
                lateral = np.sqrt(np.maximum(dists_front**2 - proj_front**2, 0.0))
                lateral_tol = max(lateral_tol_base, 0.20 * max(float(fallback_thickness[i]), avg_surface_spacing))
                ray_mask = lateral <= lateral_tol
                if np.any(ray_mask):
                    best = min(best, float(np.min(proj_front[ray_mask])))

            if np.isfinite(best) and min_valid <= best <= max_valid:
                ray_thickness[i] = best

        tri_thickness = fallback_thickness.copy()
        ray_valid = np.isfinite(ray_thickness) & (ray_thickness > 0.0)
        if np.any(ray_valid):
            # 对圆环/空腔/肋片，法向对向表面距离能给出壁厚/肋厚；
            # 对实心或变半径圆柱，min(..., local_radius) 可避免把直径误作失效尺度。
            tri_thickness[ray_valid] = np.minimum(fallback_thickness[ray_valid], ray_thickness[ray_valid])

        tri_thickness = np.where(
            np.isfinite(tri_thickness) & (tri_thickness > 0.0),
            np.maximum(tri_thickness, min_valid),
            np.maximum(tri_radii, min_valid),
        )
        ray_valid_count = int(np.count_nonzero(ray_valid))
        if geom_type == "hollow_cylinder" and confidence > 0.70:
            thickness_source = "hollow_wall"
        elif ray_valid_count > 0:
            thickness_source = "surface_ray"
        else:
            thickness_source = "fallback_radius"
        _compute_local_thickness_from_triangles_v7.last_diag = {
            "geometry_type": geom_type,
            "geometry_confidence": confidence,
            "thickness_source": thickness_source,
            "ray_valid_count": ray_valid_count,
            "ray_total_count": int(len(tri_thickness)),
            "ray_valid_fraction": float(ray_valid_count / max(len(tri_thickness), 1)),
            "thickness_min_m": float(np.min(tri_thickness)),
            "thickness_p5_m": float(np.percentile(tri_thickness, 5.0)),
            "thickness_median_m": float(np.median(tri_thickness)),
            "thickness_p95_m": float(np.percentile(tri_thickness, 95.0)),
            "thickness_max_m": float(np.max(tri_thickness)),
        }
        log_debug(
            "【局部厚度】surface-ray特征尺寸: "
            f"ray_valid={ray_valid_count}/{len(tri_thickness)}, "
            f"thickness_source={thickness_source}, "
            f"thickness_range={float(np.min(tri_thickness)):.6e}-{float(np.max(tri_thickness)):.6e} m, "
            f"fallback_geom={geom_type}",
            "INFO",
        )
        return tri_thickness

    except Exception as e:
        log_debug(f"自适应厚度计算失败: {e}，降级到径向距离", "WARN")
        return np.asarray(tri_radii, dtype=float).copy()


def _extract_stratified_surface_layers_v2(points, temps, radiating_triangles, z_min, z_max, height, area_scale=1.0, geometry_info=None):
    """
    【方案 B v4】分层失效判定：用局部厚度代替平均半径
    
    核心改进：
    1. 按 z 方向分层
    2. 每层提取表面温度分位值（鲁棒性强）
    3. 每层计算局部厚度代理（而非平均半径）
    4. 对每层独立计算蒸发速率，用 Langmuir 公式
    5. 判定失效：当任意层的厚度缩小超过阈值时失效
    
    优点：
    - 适应多构型（圆柱、圆环、空腔、肋片、凹坑等）
    - 用厚度而非半径作为失效尺度，物理意义更清晰
    - 不依赖硬阈值（如 T > 2000℃）
    - 基于物理蒸发模型，而非温度阈值
    - 能自动处理不同特征尺寸
    """
    if radiating_triangles.size == 0:
        return {
            "z_layers": np.array([]),
            "layer_temps": np.array([]),
            "layer_areas": np.array([]),
            "layer_radii": np.array([]),
            "layer_thickness": np.array([]),
            "status": "no_radiating_surface"
        }
    
    # 提取三角形顶点坐标和温度
    tri_node_ids = radiating_triangles.reshape(-1)
    tri_coords = points[tri_node_ids - 1]
    tri_temps = temps[tri_node_ids - 1]
    
    # 重新组织成三角形格式
    tri_coords = tri_coords.reshape(-1, 3, 3)  # (n_tri, 3_nodes, 3_xyz)
    tri_temps = tri_temps.reshape(-1, 3)  # (n_tri, 3_nodes)
    
    # 计算每个三角形的中心 z 坐标和平均温度
    tri_z_center = np.mean(tri_coords[:, :, 2], axis=1)
    tri_temp_mean = np.mean(tri_temps, axis=1)
    
    # 计算三角形面积。对内置实心圆柱，调用方可传入面积归一化系数，避免退化四面体删除后残留的
    # 重叠/空洞边界面把分层面积与自由辐射诊断放大。
    v1 = tri_coords[:, 1, :] - tri_coords[:, 0, :]
    v2 = tri_coords[:, 2, :] - tri_coords[:, 0, :]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1, v2), axis=1)
    area_scale = float(area_scale) if np.isfinite(area_scale) and area_scale > 0.0 else 1.0
    tri_areas = tri_areas * area_scale
    
    # 计算三角形到 z 轴的距离（径向距离）
    tri_radii = np.sqrt(
        np.mean(tri_coords[:, :, 0]**2 + tri_coords[:, :, 1]**2, axis=1)
    )
    
    # 【新增】计算三角形的局部厚度代理（自动从网格分析，支持多构型）
    # 先做几何分类
    geom_type_info = _classify_geometry_type(tri_coords, tri_radii, points)
    
    # 再用自适应厚度计算
    tri_thickness = _compute_local_thickness_from_triangles_v7(
        tri_coords, tri_radii,
        points=points,
        radiating_triangles=radiating_triangles,
        geom_type_info=geom_type_info,
        geometry_info=geometry_info,
    )
    thickness_diag = dict(getattr(_compute_local_thickness_from_triangles_v7, "last_diag", {}) or {})
    
    # 分层：按 z 方向均匀分层。
    # 当前固定 60 层，避免 15 mm 圆柱仅 15 层时把局部表面温度峰值过度摊平。
    n_layers = max(10, int(STRATIFIED_FAILURE_N_LAYERS))
    z_layers = np.linspace(z_min, z_max, n_layers)
    dz = z_layers[1] - z_layers[0] if len(z_layers) > 1 else height
    z_tol = max(dz * 0.65, 2.0e-4)
    
    layer_temps = np.full(n_layers, np.nan, dtype=float)
    layer_areas = np.zeros(n_layers, dtype=float)
    layer_radii = np.full(n_layers, np.nan, dtype=float)
    layer_thickness = np.full(n_layers, np.nan, dtype=float)
    valid_layer_mask = np.zeros(n_layers, dtype=bool)
    
    for i, z0 in enumerate(z_layers):
        # 找到该层的三角形
        band_mask = np.abs(tri_z_center - z0) <= z_tol
        if not np.any(band_mask):
            continue
        
        band_temps = tri_temp_mean[band_mask]
        band_areas = tri_areas[band_mask]
        band_radii = tri_radii[band_mask]
        band_thickness = tri_thickness[band_mask]
        
        # 用 80 分位温度，降低单个异常三角面温度对分层寿命的影响。
        layer_temps[i] = float(np.percentile(band_temps, 80.0))
        layer_areas[i] = float(np.sum(band_areas))
        layer_radii[i] = float(np.mean(band_radii))
        # 【改进 v6】用 20 分位厚度而非最小厚度，避免单个异常三角形主导失效
        # 对实心圆柱，这会接近半径；对空心/肋片，会反映较薄区域但不过分敏感
        layer_thickness[i] = float(np.percentile(band_thickness, 20.0)) if len(band_thickness) > 0 else layer_radii[i]
        valid_layer_mask[i] = True
    
    # 60 层后局部层可能没有三角面中心落入带宽；用相邻有效层插值，避免空层保留室温并污染平滑/寿命。
    if np.any(valid_layer_mask):
        valid_z = z_layers[valid_layer_mask]
        layer_temps = np.interp(z_layers, valid_z, layer_temps[valid_layer_mask])
        layer_radii = np.interp(z_layers, valid_z, layer_radii[valid_layer_mask])
        layer_thickness = np.interp(z_layers, valid_z, layer_thickness[valid_layer_mask])
    else:
        layer_temps[:] = T0
        layer_radii[:] = 0.0
        layer_thickness[:] = 0.0
    
    # 平滑处理，降低分层离散噪声。
    layer_temps = _smooth_profile(layer_temps, passes=2)
    layer_thickness = _smooth_profile(layer_thickness, passes=2)

    finite_layer_temps = layer_temps[np.isfinite(layer_temps)]
    if finite_layer_temps.size:
        layer_temp_mean = float(np.mean(finite_layer_temps))
        layer_temp_range = float(np.max(finite_layer_temps) - np.min(finite_layer_temps))
    else:
        layer_temp_mean = float("nan")
        layer_temp_range = float("nan")
    layer_uniform_tol = _temperature_uniform_tolerance(layer_temp_mean)
    layer_temp_near_uniform = bool(np.isfinite(layer_temp_range) and layer_temp_range <= layer_uniform_tol)

    finite_thickness = layer_thickness[np.isfinite(layer_thickness) & (layer_thickness > 0.0)]
    if finite_thickness.size:
        thickness_mean = float(np.mean(finite_thickness))
        thickness_rel_range = float((np.max(finite_thickness) - np.min(finite_thickness)) / max(thickness_mean, 1e-30))
    else:
        thickness_mean = float("nan")
        thickness_rel_range = float("nan")
    thickness_near_uniform = bool(
        np.isfinite(thickness_rel_range) and thickness_rel_range <= SIDE_FAILURE_THICKNESS_UNIFORM_REL_TOL
    )

    return {
        "z_layers": z_layers,
        "layer_temps": layer_temps,
        "layer_areas": layer_areas,
        "layer_radii": layer_radii,
        "layer_thickness": layer_thickness,
        "tri_thickness": tri_thickness,
        "geometry_type": str(thickness_diag.get("geometry_type", geom_type_info.get("type", "unknown"))),
        "geometry_confidence": float(thickness_diag.get("geometry_confidence", geom_type_info.get("confidence", float("nan")))),
        "thickness_source": str(thickness_diag.get("thickness_source", "unknown")),
        "thickness_ray_valid_fraction": float(thickness_diag.get("ray_valid_fraction", float("nan"))),
        "thickness_diag": thickness_diag,
        "valid_layer_mask": valid_layer_mask,
        "configured_n_layers": int(n_layers),
        "layer_temp_mean_c": layer_temp_mean,
        "layer_temp_range_c": layer_temp_range,
        "layer_temp_uniform_tol_c": float(layer_uniform_tol),
        "layer_temp_near_uniform": layer_temp_near_uniform,
        "layer_thickness_mean_m": thickness_mean,
        "layer_thickness_rel_range": thickness_rel_range,
        "layer_thickness_near_uniform": thickness_near_uniform,
        "status": "success"
    }


def _smooth_profile(profile, passes=2):
    """简单的分层剖面平滑滤波。"""
    profile = np.asarray(profile, dtype=float)
    for _ in range(passes):
        smoothed = profile.copy()
        for i in range(1, len(profile) - 1):
            smoothed[i] = 0.25 * profile[i-1] + 0.5 * profile[i] + 0.25 * profile[i+1]
        profile = smoothed
    return profile


def _compute_stratified_failure_criterion(
    layer_temps, layer_areas, layer_radii, 
    reference_radius=2.5e-3, 
    failure_shrink_ratio=0.20,
    local_feature_sizes=None
):
    """
    【方案 B 改进 v2】分层失效判定 - 基于局部特征尺寸而非固定全局半径
    
    核心改进：
    - 不再依赖固定的 reference_radius（全局圆柱半径）
    - 优先使用 local_feature_sizes（各层的局部特征尺寸）
    - 对每层独立计算失效尺度，适配多构型（圆柱、空腔、肋片、凹坑等）
    
    参数：
    - layer_temps: 各层温度 (℃)
    - layer_areas: 各层表面积 (m²)
    - layer_radii: 各层特征半径 (m)，用作几何代理
    - reference_radius: 参考半径，仅作为 local_feature_sizes 缺失时的默认值 (m)
    - failure_shrink_ratio: 失效时的缩小比例（默认 20%）
    - local_feature_sizes: 各层的局部特征尺寸 (m)，优先使用此参数
    
    返回：
    - is_failed: 是否失效
    - failure_layer: 失效的层编号（-1 表示未失效）
    - failure_reason: 失效原因
    - predicted_life_hours: 预测寿命 (h)
    - used_local_feature_sizes: 实际使用的各层特征尺寸
    - failure_feature_size: 失效层的特征尺寸
    """
    
    layer_temps = np.asarray(layer_temps, dtype=float)
    layer_areas = np.asarray(layer_areas, dtype=float)
    layer_radii = np.asarray(layer_radii, dtype=float)
    
    # 【改进 v2】构建实际使用的局部特征尺寸
    # 优先级：local_feature_sizes > 几何代理 (layer_radii) > reference_radius
    if local_feature_sizes is not None:
        local_feature_sizes = np.asarray(local_feature_sizes, dtype=float)
        if len(local_feature_sizes) == len(layer_temps):
            # 长度匹配，直接使用
            used_local_feature_sizes = local_feature_sizes.copy()
        else:
            # 长度不匹配，降级到几何代理（半径）
            used_local_feature_sizes = layer_radii.copy()
    else:
        # 没有提供 local_feature_sizes，用几何代理（半径）
        used_local_feature_sizes = layer_radii.copy()
    
    # 确保所有特征尺寸都是正数，但不能再用 reference_radius * 0.1 强行抬高。
    # open-cage 的真实管半径约 0.3 mm；若 final_design 没有 SDF 特征尺度，旧逻辑会用 height=15 mm 的 10%
    # 把失效尺度抬到 1.5 mm，严重高估寿命。
    positive_features = used_local_feature_sizes[np.isfinite(used_local_feature_sizes) & (used_local_feature_sizes > 0.0)]
    if positive_features.size:
        feature_floor = max(1.0e-9, 0.02 * float(np.median(positive_features)))
        fallback_feature = float(np.median(positive_features))
    else:
        feature_floor = max(1.0e-9, 0.02e-3)
        fallback_feature = float(reference_radius) if np.isfinite(reference_radius) and reference_radius > 0.0 else feature_floor
    used_local_feature_sizes = np.where(
        np.isfinite(used_local_feature_sizes) & (used_local_feature_sizes > 0.0),
        np.maximum(used_local_feature_sizes, feature_floor),
        max(fallback_feature, feature_floor),
    )
    
    # 计算每层的蒸发速率（Langmuir 公式）
    layer_m_dots = np.zeros_like(layer_temps)
    for i, t_c in enumerate(layer_temps):
        if t_c <= 1500.0:  # 低温下蒸发率近似忽略
            layer_m_dots[i] = 0.0
        else:
            t_k = t_c + ABS0
            layer_m_dots[i] = A_LANG * np.exp(-B_LANG / t_k)  # kg/(m²·s)
    
    # 计算每层的法向退缩速度
    layer_v_recessions = layer_m_dots / RHO_W  # m/s
    
    evaporating_mask = layer_v_recessions > 0.0
    if not np.any(evaporating_mask):
        # 没有蒸发
        max_v_idx = int(np.argmax(layer_v_recessions)) if layer_v_recessions.size else -1
        return {
            "is_failed": False,
            "failure_layer": -1,
            "failure_reason": "no_evaporation",
            "predicted_life_hours": float("inf"),
            "max_v_recession": 0.0,
            "layer_m_dots": layer_m_dots,
            "layer_v_recessions": layer_v_recessions,
            "layer_time_to_failure_s": np.full_like(layer_v_recessions, np.inf, dtype=float),
            "failure_feature_size": used_local_feature_sizes[max_v_idx] if max_v_idx >= 0 else reference_radius,
            "used_local_feature_sizes": used_local_feature_sizes,
        }

    # 失效由“最短失效时间”控制，而不是只由最高温/最快蒸发层控制。
    # 当侧壁温度几乎均匀时，旧逻辑会把失败位置锁定到任意一个微小数值噪声层；
    # 这里同时考虑每层局部特征尺寸，避免均温场下的位置误判。
    layer_time_to_failure_s = np.full_like(layer_v_recessions, np.inf, dtype=float)
    layer_time_to_failure_s[evaporating_mask] = (
        failure_shrink_ratio * used_local_feature_sizes[evaporating_mask]
        / np.maximum(layer_v_recessions[evaporating_mask], 1e-30)
    )
    failure_idx = int(np.argmin(layer_time_to_failure_s))
    failure_feature_size = float(used_local_feature_sizes[failure_idx])
    max_v_recession = float(np.max(layer_v_recessions))
    life_hours = float(layer_time_to_failure_s[failure_idx] / 3600.0)

    # 判定失效阈值（可选：如果寿命太短，判定为失效）
    is_failed = life_hours < 1.0  # 寿命小于 1 小时判定为失效

    return {
        "is_failed": is_failed,
        "failure_layer": failure_idx,
        "failure_reason": "excessive_evaporation" if is_failed else "normal",
        "predicted_life_hours": life_hours,
        "max_v_recession": max_v_recession,
        "layer_m_dots": layer_m_dots,
        "layer_v_recessions": layer_v_recessions,
        "layer_time_to_failure_s": layer_time_to_failure_s,
        "failure_feature_size": failure_feature_size,
        "used_local_feature_sizes": used_local_feature_sizes,
    }


def evaluate_surface_metrics(result, geometry_info):
    """
    【关键修复】后处理表面指标计算
    
    问题：当前后处理计算的辐射功率使用"自由向环境净辐射"模型，
    但实际求解使用 radiosity 完整腔体模型，两者物理不一致。
    
    修复方案：
    1. 在 radiosity 模式下，不再用后处理公式计算 P_rad
    2. 改为从能量平衡推导：P_rad = P_joule - P_boundary
    3. 其中 P_boundary 是通过 SPCNODE/SPCTEMP 的热流
    4. 这样保证能量守恒
    """
    node_ids = result["node_ids"]
    coords = result["coords"]
    temps = result["temps"]
    radiating_triangles = geometry_info["radiating_triangles"]
    radiating_node_ids = geometry_info["radiating_node_ids"]
    height = geometry_info["height"]
    z_min = geometry_info["z_min"]
    z_max = geometry_info["z_max"]
    points = geometry_info["points"]

    if radiating_triangles.size == 0 or radiating_node_ids.size == 0:
        return {
            "surface_temp_values": np.array([], dtype=float),
            "sigma_t": 0.0,
            "grad_t_proxy": 0.0,
            "rad_total": 0.0,
            "rad_0_3um": 0.0,
            "side_temps_layers": np.array([], dtype=float),
            "side_areas_layers": np.array([], dtype=float),
        }

    tri_temps = _lookup_values_by_node_ids(
        node_ids, temps, radiating_triangles.reshape(-1)
    ).reshape(-1, 3)
    tri_temp_mean_c = np.mean(tri_temps, axis=1)
    tri_areas_raw = np.asarray(_triangle_areas_from_node_ids(node_ids, coords, radiating_triangles), dtype=np.float64)

    t_env_k = T0 + ABS0

    # 圆柱解析一致性诊断：用侧壁等效面积 + 侧壁平均温度估算 Stefan-Boltzmann 功率。
    # 对内置 solid_cylinder，体网格质量过滤会删除部分退化四面体并暴露内部空洞面；即使几何过滤后，
    # radiating_triangles 面积仍可能偏离解析圆柱面积。后处理自由辐射功率/分层面积必须按解析侧面积归一化，
    # 但温度采样仍来自真实求解节点。
    raw_area = float(np.sum(tri_areas_raw))
    t_side_area_weighted_c = float(np.sum(tri_temp_mean_c * tri_areas_raw) / max(raw_area, 1e-30))
    emis_side = emissivity_eff_total(t_side_area_weighted_c + ABS0)
    p_sb_cylinder, a_sb_cylinder, r_sb_cylinder, h_sb_cylinder, emis_sb = stefan_boltzmann_cylinder_side_power(
        t_side_area_weighted_c,
        geometry_info,
        emis_val=emis_side,
        t_env_c=T0,
    )
    raw_area_ratio = raw_area / max(a_sb_cylinder, 1e-30)
    is_builtin_solid_cylinder = bool(geometry_info.get("is_builtin_solid_cylinder", False))
    area_scale = 1.0
    if is_builtin_solid_cylinder and raw_area > 0.0:
        area_scale = a_sb_cylinder / max(raw_area, 1e-30)
    tri_areas = tri_areas_raw * area_scale
    tri_side_area = float(np.sum(tri_areas))
    area_ratio = tri_side_area / max(a_sb_cylinder, 1e-30)

    tri_temp_mean_k = np.asarray(tri_temp_mean_c + ABS0, dtype=np.float64)
    tri_areas = np.asarray(tri_areas, dtype=np.float64)
    linearized_fallback = geometry_info.get("radiosity_linearized_fallback", {}) if isinstance(geometry_info.get("radiosity_linearized_fallback", {}), dict) else {}

    # Radiosity 模式：后处理公式只用于诊断，不作为能量平衡的依据
    # 当前稳定路径通过 SPCTEMP 环境温度闭合；这里计算的是"自由圆柱侧壁对大环境"理论值。
    flux_dual = net_radiation_flux_dual_band(tri_temp_mean_k, t_env_k)
    flux_0_3um = net_radiation_flux_0_3um(t_hot_k=tri_temp_mean_k, t_env_k=t_env_k)
    
    flux_dual = np.asarray(flux_dual, dtype=np.float64)
    flux_0_3um = np.asarray(flux_0_3um, dtype=np.float64)
    
    # 这只是理论值，实际热交换由求解器通过 radiosity 计算；solid_cylinder 下使用面积归一化后的诊断值。
    rad_total_theoretical = float(np.sum(flux_dual * tri_areas))
    rad_0_3um_theoretical = float(np.sum(flux_0_3um * tri_areas))
    p_sb_ratio = rad_total_theoretical / max(abs(p_sb_cylinder), 1e-30)
    
    # 【能量守恒】实际辐射功率应该满足：P_rad ≈ P_joule
    # 因为在稳态下，焦耳热全部通过辐射散失
    # 这里暂时用理论值，但标记为"诊断用"
    rad_total = rad_total_theoretical
    rad_0_3um = rad_0_3um_theoretical
    rad_balance_total = rad_total_theoretical
    rad_balance_source = "自由空间侧壁辐射后处理诊断值_非MAPDL_radiosity净热流"
    rad_linearized_balance = float("nan")
    if bool(linearized_fallback.get("enabled", False)):
        h_lin = _safe_float(linearized_fallback.get("h_rad_w_m2k", float("nan")))
        if np.isfinite(h_lin) and h_lin > 0.0:
            rad_linearized_balance = float(h_lin * tri_side_area * max(t_side_area_weighted_c - T0, 0.0))
            rad_balance_total = rad_linearized_balance
            rad_balance_source = "线性化辐射CONV后处理闭合估算_hA(Tavg-T0)"
    
    log_debug(
        f"【Radiosity 诊断】后处理理论辐射功率: "
        f"P_rad_theory={rad_total_theoretical:.4f} W (仅供参考，实际由求解器计算)",
        "INFO"
    )
    log_debug(
        "【Radiosity物理一致性】圆柱 Stefan-Boltzmann 对比: "
        f"T_side_area_avg={t_side_area_weighted_c:.2f}℃, emis_eff={emis_sb:.4f}, "
        f"A_tri_raw={raw_area:.6e} m², A_tri={tri_side_area:.6e} m², A_cyl={a_sb_cylinder:.6e} m², "
        f"A_ratio_raw={raw_area_ratio:.4f}, A_ratio={area_ratio:.4f}, area_scale={area_scale:.4f}, "
        f"R_eff={r_sb_cylinder:.6e} m, H_eff={h_sb_cylinder:.6e} m, "
        f"P_tri_free={rad_total_theoretical:.4f} W, P_cyl_SB={p_sb_cylinder:.4f} W, P_ratio={p_sb_ratio:.4f}",
        "INFO" if 0.7 <= area_ratio <= 1.3 and 0.5 <= p_sb_ratio <= 1.5 else "WARN",
    )

    surface_temps = _lookup_values_by_node_ids(node_ids, temps, radiating_node_ids)
    sigma_t = float(np.std(surface_temps)) if surface_temps.size else 0.0
    if surface_temps.size:
        side_temp_min = float(np.min(surface_temps))
        side_temp_max = float(np.max(surface_temps))
        side_temp_mean = float(np.mean(surface_temps))
        side_temp_range = side_temp_max - side_temp_min
    else:
        side_temp_min = side_temp_max = side_temp_mean = side_temp_range = float("nan")
    side_uniform_tol = _temperature_uniform_tolerance(side_temp_mean)
    side_temp_near_uniform = bool(np.isfinite(side_temp_range) and side_temp_range <= side_uniform_tol)
    grad_t_proxy = (
        float(side_temp_range) / max(height, 1e-12)
        if np.isfinite(side_temp_range)
        else 0.0
    )

    # 【方案 B v4】提取分层表面温度分布和局部厚度（用于改进寿命计算）
    stratified_data = _extract_stratified_surface_layers_v2(
        points, temps, radiating_triangles, z_min, z_max, height, area_scale=area_scale, geometry_info=geometry_info
    )
    
    # 保留旧接口兼容性
    side_temps_layers = stratified_data["layer_temps"]
    side_areas_layers = stratified_data["layer_areas"]
    side_radii_layers = stratified_data["layer_radii"]
    side_thickness_layers = stratified_data.get("layer_thickness", side_radii_layers)  # 新增

    return {
        "surface_temp_values": surface_temps,
        "sigma_t": sigma_t,
        "grad_t_proxy": grad_t_proxy,
        "side_temp_min_c": side_temp_min,
        "side_temp_max_c": side_temp_max,
        "side_temp_mean_c": side_temp_mean,
        "side_temp_range_c": side_temp_range,
        "side_temp_uniform_tol_c": float(side_uniform_tol),
        "side_temp_near_uniform": side_temp_near_uniform,
        "rad_total": rad_total,
        "rad_0_3um": rad_0_3um,
        "rad_balance_total": rad_balance_total,
        "rad_balance_source": rad_balance_source,
        "rad_linearized_balance": rad_linearized_balance,
        "rad_sb_cylinder": p_sb_cylinder,
        "rad_sb_area_ratio": area_ratio,
        "rad_sb_power_ratio": p_sb_ratio,
        "rad_side_area_tri": tri_side_area,
        "rad_side_area_cylinder": a_sb_cylinder,
        "side_temps_layers": side_temps_layers,
        "side_areas_layers": side_areas_layers,
        "side_radii_layers": side_radii_layers,
        "side_thickness_layers": side_thickness_layers,  # 新增
        "stratified_data": stratified_data,
    }


def diagnose_steady_power_balance(result, surface_metrics, step_info="", vf_diag=None):
    """用电功率与当前求解采用的散热口径做稳态能量闭合检查。"""
    steady_history_diag = result.get("steady_history_diag", {}) if isinstance(result, dict) else {}
    steady_platform_diag = result.get("steady_platform_diag", {}) if isinstance(result, dict) else {}
    p_elec = float(result.get("power", float("nan")))
    p_elec_source = str(result.get("current_method", "unknown"))
    p_rad_source = str(surface_metrics.get("rad_balance_source", "自由空间侧壁辐射后处理诊断值_非MAPDL_radiosity净热流"))
    p_electrode = float(result.get("implicit_electrode_heat_loss_w", 0.0) or 0.0)
    p_rad = float(surface_metrics.get("rad_balance_total", surface_metrics.get("rad_total", float("nan"))))
    p_loss = p_rad + p_electrode
    if not (np.isfinite(p_elec) and np.isfinite(p_loss)):
        status = "unknown"
        residual = float("nan")
        ratio = float("nan")
    else:
        residual = p_elec - p_loss
        ratio = abs(residual) / max(abs(p_elec), abs(p_loss), 1e-30)
        if ratio <= STEADY_POWER_BALANCE_WARN_RATIO:
            status = "passed"
        elif ratio <= STEADY_POWER_BALANCE_FAIL_RATIO:
            status = "warn"
        else:
            status = "failed"

    if isinstance(steady_history_diag, dict) and steady_history_diag.get("times_s"):
        steady_platform_diag = _evaluate_steady_platform(steady_history_diag, power_balance_status=status)
        if isinstance(result, dict):
            result["steady_platform_diag"] = steady_platform_diag
    elif not isinstance(steady_platform_diag, dict):
        steady_platform_diag = {}
    steady_platform_status = str(steady_platform_diag.get("status", "history_unavailable"))

    vf_diag = vf_diag or {}
    vf_zero_rows = int(vf_diag.get("zero_row_warning_count", 0) or 0)
    vf_diverging = int(vf_diag.get("diverging_warning_count", 0) or 0)
    vf_recovered_diverging = int(vf_diag.get("recovered_diverging_warning_count", 0) or 0)
    vf_unrecovered_diverging = int(vf_diag.get("unrecovered_diverging_warning_count", vf_diverging) or 0)
    temp_status_side = _temperature_limit_status(float(result.get("side_t_max", float("nan"))))
    temp_status_global = _temperature_limit_status(float(result.get("t_max", float("nan"))))
    formal_block_reasons = []
    if status != "passed":
        formal_block_reasons.append(f"稳态能量闭合{status}")
    if vf_zero_rows > 0:
        formal_block_reasons.append("view-factor存在zero-row警告")
    if vf_unrecovered_diverging > 0:
        formal_block_reasons.append("radiosity存在未恢复diverging警告")
    if temp_status_global == "over_limit":
        formal_block_reasons.append(f"全局温度超过{TEMPERATURE_FORMAL_LIMIT_C:.0f}℃硬上限")
    elif temp_status_global == "unknown":
        formal_block_reasons.append("全局温度状态未知")
    if temp_status_side == "over_limit":
        formal_block_reasons.append(f"侧壁温度超过{TEMPERATURE_FORMAL_LIMIT_C:.0f}℃硬上限")
    elif temp_status_side == "unknown":
        formal_block_reasons.append("侧壁温度状态未知")
    if steady_platform_status == "not_steady":
        formal_block_reasons.append("瞬态hold段未形成稳态平台")
    if bool(result.get("open_cage_sidecar_power_override_enabled", False)):
        formal_block_reasons.append("open-cage使用sidecar功率/线性化辐射校准，不能作为独立FE正式值")
    life_proxy_formal_valid = len(formal_block_reasons) == 0

    diag = {
        "status": status,
        "p_elec_w": p_elec,
        "p_elec_est_w": p_elec,
        "p_elec_source": p_elec_source,
        "p_rad_free_w": p_rad,
        "p_rad_source": p_rad_source,
        "radiosity_net_heat_flow_available": False,
        "p_electrode_cond_w": p_electrode,
        "p_total_loss_w": p_loss,
        "power_residual_w": residual,
        "power_imbalance_ratio": ratio,
        "warn_ratio": float(STEADY_POWER_BALANCE_WARN_RATIO),
        "fail_ratio": float(STEADY_POWER_BALANCE_FAIL_RATIO),
        "temperature_limit_status": temp_status_side,
        "temperature_limit_status_side": temp_status_side,
        "temperature_limit_status_global": temp_status_global,
        "view_factor_zero_row_warnings": vf_zero_rows,
        "radiosity_diverging_warnings": vf_diverging,
        "radiosity_recovered_diverging_warnings": vf_recovered_diverging,
        "radiosity_unrecovered_diverging_warnings": vf_unrecovered_diverging,
        "steady_platform_status": steady_platform_status,
        "steady_platform_diag": steady_platform_diag if isinstance(steady_platform_diag, dict) else {},
        "formal_block_reasons": formal_block_reasons,
        "life_proxy_formal_valid": life_proxy_formal_valid,
    }
    log_level = "INFO" if life_proxy_formal_valid else "WARN"
    reason_text = "无" if not formal_block_reasons else "；".join(formal_block_reasons)
    log_debug(
        f"{step_info} 稳态/可信度诊断: status={status}, temp_status_side={temp_status_side}, "
        f"temp_status_global={temp_status_global}, steady_platform={steady_platform_status}, "
        f"P_elec={p_elec:.4f} W({p_elec_source}), "
        f"P_rad_free_diag={p_rad:.4f} W({p_rad_source}), "
        f"P_electrode_cond={p_electrode:.4f} W, P_loss_total={p_loss:.4f} W, "
        f"residual={residual:.4f} W, imbalance_ratio={ratio:.2%}, "
        f"zero_rows={vf_zero_rows}, diverging_raw={vf_diverging}, "
        f"diverging_recovered={vf_recovered_diverging}, diverging_unrecovered={vf_unrecovered_diverging}, "
        f"internal_valid={life_proxy_formal_valid}; 内部可信值阻断原因={reason_text}",
        log_level,
    )
    return diag


# ==================== 施加辐射 / 求解 ====================
def apply_radiosity_surface(
    mapdl, emis_val, z_min, z_max, tol_z, step_info="", exclude_caps=True, geometry_info=None
):
    """
    Radiosity 边界：器件侧壁实体表面 SF,RDSF + 可选显式固定温黑体外包络。

    当前策略：
    1. 只对侧壁求解面使用已验证能被 SFLIST 存储的实体节点 SF,RDSF；
    2. 顶/底帽面不向外辐射，不施加 RDSF；端面几何不强制为完整 5 mm 圆面；
    3. 寿命/蒸发后处理也只统计侧壁层，顶/底帽面不退缩；
    4. 若启用 RADIOSITY_EXPLICIT_BLACKBODY_ENCLOSURE，则额外创建固定 T0 的黑体盒面并加入同一 enclosure；
    5. 不再使用 SPCNODE，避免 radiosity 内部 node 0 small pivot。
    """
    if geometry_info is None:
        raise RuntimeError(f"{step_info} 致命错误: geometry_info 为 None")
    
    points = np.asarray(geometry_info.get("points"), dtype=float)
    if points.size == 0:
        raise RuntimeError(f"{step_info} 致命错误: geometry_info.points 为空")
    
    # 寿命/蒸发后处理和 RDSF 求解均只使用侧壁 radiating_*。
    if RDSF_INCLUDE_CAPS:
        raise RuntimeError("硬约束冲突：顶/底帽面不允许参与 RDSF 辐射，请保持 RDSF_INCLUDE_CAPS=False")
    radiating_node_ids = geometry_info.get("radiating_node_ids", [])
    radiating_solve_node_ids = geometry_info.get("radiating_solve_node_ids", radiating_node_ids)
    rdsf_node_ids = geometry_info.get("rdsf_corner_node_ids", radiating_node_ids)
    rdsf_solve_node_ids = geometry_info.get("rdsf_solve_node_ids", radiating_solve_node_ids)
    rdsf_scope = "侧壁外表面(排除顶/底帽面，硬约束)"
    if len(radiating_node_ids) == 0:
        raise RuntimeError(f"{step_info} 致命错误: radiating_node_ids 为空")
    if len(rdsf_solve_node_ids) == 0:
        raise RuntimeError(f"{step_info} 致命错误: rdsf_solve_node_ids 为空")
    
    mapdl.prep7()
    
    # ===== 第一步：禁用 SPCNODE，保留实体节点 SF,RDSF 稳定路径 =====
    # SPCNODE 即使约束普通节点 TEMP/VOLT 后仍触发 radiosity 内部 node 0 small pivot。
    # 显式 enclosure 版本通过固定温黑体盒面闭合辐射空间，不再依赖 SPCNODE。
    env_node_id = None
    log_debug(
        f"{step_info} 【Radiosity显式enclosure】SPCNODE disabled，RDSF求解范围={rdsf_scope}，使用实体节点 SF,RDSF",
        "INFO",
    )
    
    # ===== 第二步：器件侧壁施加实体节点 SF,RDSF =====
    # SURF252/SFE 路径已被历史诊断证明当前版本不能稳定存储 RDSF；因此仍使用 SFLIST 可核验的节点 SF。
    # 顶/底帽面不允许进入本选择集。
    try:
        mapdl.allsel()
        mapdl.run("SFDELE,ALL,RDSF")
    except Exception as exc:
        log_debug(f"{step_info} SFDELE,ALL,RDSF 清理失败，继续施加新 RDSF: {exc}", "WARN")

    mapdl.allsel()
    mapdl.esel("S", "TYPE", "", 1)
    try:
        mapdl.nsle("S", "EXT")
    except Exception:
        mapdl.nsle("S")
    ext_all_count = _count_selected_nodes(mapdl)

    if bool(geometry_info.get("open_cage_detected", False)) and len(rdsf_solve_node_ids) > int(OPEN_CAGE_MAPDL_RDSF_MAX_NODES):
        meta = geometry_info.get("open_cage_metadata", {}) if isinstance(geometry_info.get("open_cage_metadata", {}), dict) else {}
        side_area_mm2 = _safe_float(meta.get("radiosity_radiating_side_area_mm2_proxy", float("nan")))
        visible_area_mm2 = _safe_float(meta.get("radiosity_visible_side_area_mm2_proxy", float("nan")))
        shadow_loss = _safe_float(meta.get("self_shadow_loss_proxy", float("nan")))
        ray_escape = _safe_float(meta.get("radiosity_ray_escape_factor_area_weighted_proxy", float("nan")))
        if np.isfinite(side_area_mm2) and side_area_mm2 > 0.0 and np.isfinite(visible_area_mm2) and visible_area_mm2 > 0.0:
            sidecar_escape_factor = visible_area_mm2 / side_area_mm2
        elif np.isfinite(shadow_loss):
            sidecar_escape_factor = 1.0 - shadow_loss
        else:
            sidecar_escape_factor = 0.90
        sidecar_escape_factor = float(np.clip(sidecar_escape_factor, 0.05, 1.0))
        if np.isfinite(ray_escape) and ray_escape > 0.0:
            escape_factor = float(np.clip(min(sidecar_escape_factor, ray_escape), 0.03, 1.0))
            escape_source = "min(sidecar_visible_area_escape, conservative_centerline_ray_escape)"
        else:
            escape_factor = float(np.clip(min(sidecar_escape_factor, 0.50), 0.03, 1.0))
            escape_source = "sidecar_escape_capped_by_conservative_default_0.50_no_ray_metric"
        t_ref_c = float(geometry_info.get("radiation_reference_temp_c", T0))
        t_ref_k = max(t_ref_c + ABS0, T0 + ABS0)
        requested_v_for_step = _safe_float(geometry_info.get("requested_voltage_for_step", FIXED_VOLTAGE), FIXED_VOLTAGE)
        target_power_w = _open_cage_sidecar_target_power_w(meta, requested_v_for_step)
        target_temp_c = _safe_float(meta.get("temperature_max_c_proxy", float("nan")))
        if not (np.isfinite(target_temp_c) and target_temp_c > T0 + 100.0):
            target_temp_c = t_ref_c
        area_for_h = _safe_float(geometry_info.get("radiating_side_area_mesh", float("nan")))
        if not (np.isfinite(area_for_h) and area_for_h > 0.0) and np.isfinite(side_area_mm2) and side_area_mm2 > 0.0:
            area_for_h = float(side_area_mm2 * 1.0e-6)
        if np.isfinite(target_power_w) and target_power_w > 0.0 and np.isfinite(area_for_h) and area_for_h > 0.0 and target_temp_c > T0:
            # open-cage 降压扫描必须保持同一个辐射线性化参考斜率；否则 h_rad 随 V² 同步下降，
            # 会把平衡温度人为钉在 sidecar 的参考温度附近，导致“降压温度不降”的假象。
            fixed_v_for_h = _safe_float(meta.get("fixed_voltage_v", float("nan")))
            if not (np.isfinite(fixed_v_for_h) and fixed_v_for_h > 0.0):
                fixed_v_for_h = 100.0
            target_power_for_h_w = _open_cage_sidecar_target_power_w(meta, fixed_v_for_h)
            if not (np.isfinite(target_power_for_h_w) and target_power_for_h_w > 0.0):
                target_power_for_h_w = target_power_w
            h_base = float(target_power_for_h_w / (area_for_h * max(target_temp_c - T0, 1.0)))
            escape_scale = escape_factor / max(sidecar_escape_factor, 1.0e-12)
            h_rad = float(max(1.0e-6, h_base * escape_scale))
            h_rad_method = f"sidecar_power_secant_fixed_{fixed_v_for_h:.4g}V_scaled_by_conservative_escape"
        else:
            # 兜底用割线而不是切线，避免在低温段被 3000℃ 切线 h 过度冷却到几百摄氏度。
            h_rad = float(max(1.0e-6, float(emis_val) * SIGMA * escape_factor * (t_ref_k ** 4 - (T0 + ABS0) ** 4) / max(t_ref_c - T0, 1.0)))
            h_rad_method = "secant_stefan_boltzmann_fallback"
        try:
            mapdl.allsel()
            mapdl.run("SFDELE,ALL,CONV")
        except Exception as exc:
            log_debug(f"{step_info} SFDELE,ALL,CONV 清理失败，继续施加线性化辐射: {exc}", "WARN")

        rad_node_ids_arr = np.asarray(rdsf_solve_node_ids, dtype=int).ravel()
        rad_node_ids_arr = np.unique(rad_node_ids_arr[rad_node_ids_arr > 0])
        geom_selected_count = _select_node_ids_in_mapdl(mapdl, rad_node_ids_arr, component_name="RDSF_LINEARIZED_GEOM_NODESET")
        mapdl.allsel()
        mapdl.esel("S", "TYPE", "", 1)
        try:
            mapdl.nsle("S", "EXT")
        except Exception:
            mapdl.nsle("S")
        mapdl.run("CM,RDSF_LINEARIZED_MAPDL_EXT_NODESET,NODE")
        mapdl.run("CMSEL,S,RDSF_LINEARIZED_GEOM_NODESET,NODE")
        mapdl.run("CMSEL,R,RDSF_LINEARIZED_MAPDL_EXT_NODESET,NODE")
        linearized_count = _count_selected_nodes(mapdl)
        if linearized_count <= 0:
            mapdl.allsel()
            raise RuntimeError(f"{step_info} open-cage 线性化辐射节点选择为空")
        if linearized_count != geom_selected_count:
            log_debug(
                f"{step_info} open-cage 线性化辐射节点经 MAPDL 外表面交集过滤: "
                f"selected={linearized_count}, geom_selected={geom_selected_count}, geom_face_nodes={len(rad_node_ids_arr)}, "
                f"mapdl_ext_nodes={ext_all_count}, scope={rdsf_scope}",
                "WARN",
            )
        mapdl.run(f"SF,ALL,CONV,{h_rad:.10g},{float(T0):.10g}")
        geometry_info["radiosity_linearized_fallback"] = {
            "enabled": True,
            "reason": "open_cage_rdsf_node_count_too_large_for_mapdl_view_factor",
            "rdsf_solve_node_count": int(len(rdsf_solve_node_ids)),
            "threshold": int(OPEN_CAGE_MAPDL_RDSF_MAX_NODES),
            "applied_nodes": int(linearized_count),
            "geom_selected_nodes": int(geom_selected_count),
            "mapdl_ext_nodes": int(ext_all_count),
            "selection_scope": "rdsf_solve_node_ids_intersect_mapdl_external_surface",
            "escape_factor": float(escape_factor),
            "sidecar_escape_factor": float(sidecar_escape_factor),
            "ray_escape_factor": float(ray_escape),
            "escape_factor_source": escape_source,
            "h_rad_w_m2k": float(h_rad),
            "h_rad_base_w_m2k": float(locals().get("h_base", h_rad)),
            "h_rad_escape_scale": float(locals().get("escape_scale", 1.0)),
            "h_rad_method": h_rad_method,
            "h_rad_area_m2": float(area_for_h),
            "target_power_w": float(target_power_w),
            "target_temp_c": float(target_temp_c),
            "t_ref_c": float(t_ref_c),
            "emis_eff": float(emis_val),
        }
        log_debug(
            f"{step_info} open-cage RDSF 节点数={len(rdsf_solve_node_ids)} 超过阈值 {OPEN_CAGE_MAPDL_RDSF_MAX_NODES}，"
            f"跳过 MAPDL 视因子/RDSF，改用保守遮挡口径的 sidecar 校准线性化辐射 CONV: "
            f"escape={escape_factor:.4f}({escape_source}, sidecar={sidecar_escape_factor:.4f}, ray={ray_escape:.4f}), "
            f"h_rad={h_rad:.4g} W/(m²·K), method={h_rad_method}, A={area_for_h:.6e} m², "
            f"P_target={target_power_w:.4f} W, T_target={target_temp_c:.1f}℃, applied_nodes={linearized_count}, "
            f"geom_selected={geom_selected_count}, mapdl_ext={ext_all_count}, Tref={t_ref_c:.1f}℃",
            "WARN",
        )
        mapdl.allsel()
        return int(linearized_count)

    # 复测结论：仅选择角点 radiating_node_ids 会让 MAPDL 只识别 216 个 enclosure 面，设备侧 RDSF 面未进入 view-factor enclosure，
    # 导致温度场出现非物理尖峰/负温。恢复 tetra10 侧壁边界面的角点+中点节点集合，并继续与 MAPDL 实际外表面节点取交集。
    # 对 SOLID227 二阶四面体，节点 SF,RDSF 需要覆盖完整侧壁 face node set，才能让 MAPDL 从实体侧壁重建有效 radiosity 面。
    # 顶/底帽面按硬约束不参与 RDSF；enclosure 内表面节点和法向修正保持不变。
    rad_node_ids_arr = np.asarray(rdsf_solve_node_ids, dtype=int).ravel()
    rad_node_ids_arr = rad_node_ids_arr[np.isfinite(rad_node_ids_arr)] if rad_node_ids_arr.size else rad_node_ids_arr
    rad_node_ids_arr = np.unique(rad_node_ids_arr.astype(int))
    mapdl.allsel()
    mapdl.nsel("NONE")
    for nid in rad_node_ids_arr:
        mapdl.run(f"NSEL,A,NODE,,{int(nid)}")
    geom_selected_count = _count_selected_nodes(mapdl)
    mapdl.run("CM,RDSF_GEOM_NODESET,NODE")

    mapdl.allsel()
    mapdl.esel("S", "TYPE", "", 1)
    try:
        mapdl.nsle("S", "EXT")
    except Exception:
        mapdl.nsle("S")
    mapdl.run("CM,RDSF_MAPDL_EXT_NODESET,NODE")

    mapdl.run("CMSEL,S,RDSF_GEOM_NODESET,NODE")
    mapdl.run("CMSEL,R,RDSF_MAPDL_EXT_NODESET,NODE")
    rad_side_count = _count_selected_nodes(mapdl)
    if rad_side_count <= 0:
        mapdl.allsel()
        raise RuntimeError(f"{step_info} 致命错误: 同源 rdsf_solve_node_ids 与 MAPDL 外表面节点交集为空")
    if rad_side_count != len(rad_node_ids_arr):
        log_debug(
            f"{step_info} 【Radiosity同源面节点】RDSF 节点经 MAPDL 外表面交集过滤: "
            f"selected={rad_side_count}, geom_selected={geom_selected_count}, geom_face_nodes={len(rad_node_ids_arr)}, "
            f"rdsf_corner_nodes={len(rdsf_node_ids)}, side_life_corner_nodes={len(radiating_node_ids)}, scope={rdsf_scope}",
            "WARN",
        )

    try:
        sf_apply_text = mapdl.run(f"SF,ALL,RDSF,{emis_val:.10g},1")
        sf_apply_lines = str(sf_apply_text or "").splitlines()
        log_debug(
            f"{step_info} SF,ALL,RDSF,{emis_val:.10g},1 返回文本: lines={len(sf_apply_lines)}，前80行:\n"
            + "\n".join(sf_apply_lines[:80]),
            "INFO",
        )
        log_debug(
            f"{step_info} 实体节点 SF,RDSF 已施加(同源 rdsf_solve_node_ids ∩ MAPDL_NSLE_EXT): ext_all_nodes={ext_all_count}, "
            f"applied_rdsf_nodes={rad_side_count}, rdsf_corner_nodes={len(rdsf_node_ids)}, "
            f"rdsf_face_nodes_available={len(rdsf_solve_node_ids)}, side_life_corner_nodes={len(radiating_node_ids)}, "
            f"scope={rdsf_scope}, emis={emis_val:.4f}, enclosure=1, spcnode=disabled",
            "INFO",
        )
    except Exception as exc:
        log_debug(f"{step_info} SF,RDSF 施加失败: {exc}", "WARN")
        raise

    ext_nodes_count = rad_side_count

    if RADIOSITY_EXPLICIT_BLACKBODY_ENCLOSURE:
        env_info = _create_explicit_blackbody_enclosure(
            mapdl,
            geometry_info,
            enclosure_id=1,
            t_env_c=T0,
            step_info=step_info,
        )
        geometry_info["radiosity_explicit_enclosure"] = env_info
        log_debug(
            f"{step_info} 【Radiosity显式enclosure】黑体外包络已加入 enclosure=1: "
            f"env_nodes={env_info['node_count']}, env_elems={env_info['elem_count']}, "
            f"bounds_min={env_info['bounds_min']}, bounds_max={env_info['bounds_max']}, "
            f"T_env={T0:.2f}℃, emis_env=1.0",
            "INFO",
        )
    else:
        geometry_info["radiosity_explicit_enclosure"] = None
        log_debug(f"{step_info} 【Radiosity显式enclosure】未启用，仍使用 SPCTEMP open-enclosure 路径", "WARN")

    # SOLVE 前模型合法性诊断：不再打印完整 SFLIST/ELIST；只输出 RDSF 面摘要和可疑面，避免日志噪声。
    try:
        # 必须限定 LAB=RDSF；SFLIST,ALL 会混入顶/底面 HFLUX=0 记录，导致 zero-row 诊断误把非辐射面计入。
        sf_list = mapdl.run("SFLIST,ALL,RDSF")
        rdsf_diag = _diagnose_sflist_rdsf_records(sf_list, geometry_info, step_info=step_info)
        geometry_info["radiosity_rdsf_sflist_diag"] = rdsf_diag
    except Exception as exc:
        log_debug(f"{step_info} SFLIST/RDSF 摘要诊断失败: {exc}", "WARN")

    try:
        mapdl.allsel()
        mapdl.esel("S", "TYPE", "", 1)
        mapdl.run("*GET,RDSF_DEV_ECNT,ELEM,0,COUNT")
        dev_elem_count = int(_get_param_float(mapdl, "RDSF_DEV_ECNT", 0))
        env_elem_count = 0
        if RADIOSITY_EXPLICIT_BLACKBODY_ENCLOSURE:
            mapdl.allsel()
            mapdl.run("CMSEL,S,RDSF_ENV_ELEMS,ELEM")
            mapdl.run("*GET,RDSF_ENV_ECNT,ELEM,0,COUNT")
            env_elem_count = int(_get_param_float(mapdl, "RDSF_ENV_ECNT", 0))
        mapdl.allsel()
        log_debug(
            f"{step_info} ELIST 摘要: device_SOLID227_elems={dev_elem_count}, "
            f"env_SOLID70_elems={env_elem_count}；完整 ELIST 已关闭，避免无用节点表刷屏",
            "INFO",
        )
    except Exception as exc:
        log_debug(f"{step_info} ELIST 摘要诊断失败: {exc}", "WARN")

    try:
        jobname = getattr(mapdl, "jobname", None)
        directory = getattr(mapdl, "directory", None)
        log_debug(f"{step_info} MAPDL 运行目录诊断: jobname={jobname}, directory={directory}", "INFO")
    except Exception as exc:
        log_debug(f"{step_info} MAPDL 运行目录诊断失败: {exc}", "WARN")

    mapdl.allsel()
    return ext_nodes_count



def _create_explicit_blackbody_enclosure(mapdl, geometry_info, enclosure_id=1, t_env_c=T0, step_info=""):
    """创建固定环境温度的黑体盒面，作为 RDSF 显式吸收外包络。"""
    points = np.asarray(geometry_info.get("points", []), dtype=float)
    if points.ndim != 2 or points.shape[1] < 3 or points.size == 0:
        raise RuntimeError(f"{step_info} 显式黑体外包络失败: geometry_info.points 无效")

    pts_min = np.min(points[:, :3], axis=0)
    pts_max = np.max(points[:, :3], axis=0)
    span = np.maximum(pts_max - pts_min, 1e-12)
    max_span = float(np.max(span))
    pad = max(float(RADIOSITY_ENCLOSURE_MARGIN_MIN), float(RADIOSITY_ENCLOSURE_FACTOR) * max_span)
    bounds_min = pts_min - pad
    bounds_max = pts_max + pad
    ndiv = max(1, int(RADIOSITY_ENCLOSURE_ELEMENT_DIVISIONS))

    mapdl.prep7()
    mapdl.run("SHPP,OFF")
    # 使用 SOLID70 热实体薄壁作为固定温黑体外包络。
    # 之前 SHELL131 已反复触发 MAPDL 内部 node 0 small pivot；SOLID70 不需要 section，数值上更稳。
    # 为避免这些固定温环境单元的极薄厚度触发大量 shape/aspect warning 并干扰非线性求解，
    # 环境盒厚度改为与面板尺寸同量级的薄实体，只在内表面施加 RDSF。
    mapdl.et(3, 70)
    mapdl.mp("KXX", 3, 1.0)
    mapdl.mp("KYY", 3, 1.0)
    mapdl.mp("KZZ", 3, 1.0)
    mapdl.mp("DENS", 3, 1.0)
    mapdl.mp("C", 3, 1.0)
    wall_thickness = max(1.0e-4, max_span / max(4.0 * ndiv, 1.0))
    mapdl.type(3)
    mapdl.mat(3)

    # 进入本函数时当前选择集仍可能停留在器件 RDSF 节点上；若直接 *GET,NODE,0,NUM,MAX，
    # MAPDL 可能只返回“当前选中节点”的最大号，导致新建环境节点覆盖未选中的器件高号节点。
    # 最新崩溃日志中 mixed_device_env_nodes=1 且可疑面含 node=2012（器件最大节点号），正是该重号问题。
    mapdl.allsel()
    mapdl.run("*GET,NMAX_ENC,NODE,0,NUM,MAX")
    mapdl.run("*GET,EMAX_ENC,ELEM,0,NUM,MAX")
    device_node_max = int(geometry_info.get("n_nodes", len(points)))
    device_elem_max = int(geometry_info.get("n_elems", 0))
    next_node = max(int(_get_param_float(mapdl, "NMAX_ENC", 0)), device_node_max) + 1
    next_elem = max(int(_get_param_float(mapdl, "EMAX_ENC", 0)), device_elem_max) + 1
    first_node = next_node
    first_elem = next_elem
    log_debug(
        f"{step_info} 【Radiosity显式enclosure】环境编号起点: "
        f"device_node_max={device_node_max}, first_env_node={first_node}, "
        f"device_elem_max={device_elem_max}, first_env_elem={first_elem}",
        "INFO",
    )

    x0, y0, z0 = map(float, bounds_min)
    x1, y1, z1 = map(float, bounds_max)
    xs = np.linspace(x0, x1, ndiv + 1)
    ys = np.linspace(y0, y1, ndiv + 1)
    zs = np.linspace(z0, z1, ndiv + 1)

    env_node_ids = []
    env_inner_node_ids = []
    env_node_coords_by_id = {}

    def add_node(x, y, z):
        nonlocal next_node
        nid = next_node
        next_node += 1
        env_node_ids.append(nid)
        env_node_coords_by_id[int(nid)] = (float(x), float(y), float(z))
        mapdl.run(f"N,{nid},{float(x):.16e},{float(y):.16e},{float(z):.16e}")
        return nid

    def add_elem(conn):
        nonlocal next_elem
        eid = next_elem
        next_elem += 1
        mapdl.run("EN," + str(eid) + "," + ",".join(str(int(n)) for n in conn))
        return eid

    def add_hex_panel(p00, p10, p11, p01, outward):
        p00 = np.asarray(p00, dtype=float)
        p10 = np.asarray(p10, dtype=float)
        p11 = np.asarray(p11, dtype=float)
        p01 = np.asarray(p01, dtype=float)
        outward = np.asarray(outward, dtype=float)
        outward = outward / max(np.linalg.norm(outward), 1e-30)
        # RDSF 只施加在黑体盒内表面；内表面法向必须指向腔体/器件，即 -outward。
        # 旧排序让内表面几何法向沿 outward，MAPDL hemicube 会把该面视为背向器件，导致 view-factor 全零行。
        if np.dot(np.cross(p10 - p00, p01 - p00), outward) > 0.0:
            p10, p01 = p01, p10
            p11 = p10 + p01 - p00
        q00 = p00 + wall_thickness * outward
        q10 = p10 + wall_thickness * outward
        q11 = p11 + wall_thickness * outward
        q01 = p01 + wall_thickness * outward
        inner_conn = [add_node(*p00), add_node(*p10), add_node(*p11), add_node(*p01)]
        outer_conn = [add_node(*q00), add_node(*q10), add_node(*q11), add_node(*q01)]
        env_inner_node_ids.extend(inner_conn)
        conn = inner_conn + outer_conn
        return add_elem(conn)

    def add_face_panels(coord_func, outward):
        for j in range(ndiv):
            for i in range(ndiv):
                add_hex_panel(
                    coord_func(i, j),
                    coord_func(i + 1, j),
                    coord_func(i + 1, j + 1),
                    coord_func(i, j + 1),
                    outward,
                )

    # 六个固定温实体薄壁面。outward 是从腔体向外的挤出方向；内表面面向器件。
    add_face_panels(lambda i, j: (xs[i], ys[j], z0), (0.0, 0.0, -1.0))  # z-min wall
    add_face_panels(lambda i, j: (xs[i], ys[j], z1), (0.0, 0.0, 1.0))   # z-max wall
    add_face_panels(lambda i, j: (x0, ys[i], zs[j]), (-1.0, 0.0, 0.0))  # x-min wall
    add_face_panels(lambda i, j: (x1, ys[i], zs[j]), (1.0, 0.0, 0.0))   # x-max wall
    add_face_panels(lambda i, j: (xs[i], y0, zs[j]), (0.0, -1.0, 0.0))  # y-min wall
    add_face_panels(lambda i, j: (xs[i], y1, zs[j]), (0.0, 1.0, 0.0))   # y-max wall

    last_node = next_node - 1
    last_elem = next_elem - 1
    node_count = max(0, last_node - first_node + 1)
    elem_count = max(0, last_elem - first_elem + 1)
    if node_count <= 0 or elem_count <= 0:
        raise RuntimeError(f"{step_info} 显式黑体外包络失败: 未生成环境节点/单元")

    mapdl.allsel()
    mapdl.run(f"NSEL,S,NODE,,{first_node},{last_node}")
    mapdl.run("*GET,NCOUNT_ENV,NODE,0,COUNT")
    selected_env_nodes = int(_get_param_float(mapdl, "NCOUNT_ENV", 0))
    if selected_env_nodes != node_count:
        log_debug(
            f"{step_info} 【Radiosity显式enclosure】环境节点选择数异常: selected={selected_env_nodes}, expected={node_count}",
            "WARN",
        )

    # 不再依赖 D,ALL,TEMP 的当前选择状态；逐节点固定 TEMP，避免环境 SHELL131 游离热自由度导致 node 0 small pivot。
    for nid in range(first_node, last_node + 1):
        mapdl.run(f"D,{int(nid)},TEMP,{float(t_env_c):.10f}")
    try:
        mapdl.run(f"NSEL,S,NODE,,{first_node},{last_node}")
        mapdl.run("*GET,NCOUNT_ENV_D,NODE,0,COUNT")
        constrained_env_nodes = int(_get_param_float(mapdl, "NCOUNT_ENV_D", 0))
        log_debug(
            f"{step_info} 【Radiosity显式enclosure】环境节点 TEMP 约束摘要: "
            f"constrained_nodes={constrained_env_nodes}/{node_count}, T_env={float(t_env_c):.2f}℃；完整 DLIST 已关闭",
            "INFO" if constrained_env_nodes == node_count else "WARN",
        )
    except Exception as exc:
        log_debug(f"{step_info} 【Radiosity显式enclosure】环境节点 TEMP 约束摘要失败: {exc}", "WARN")

    # 只在黑体盒“朝向器件的内表面”施加 RDSF。
    # 旧做法选择 SOLID70 薄壁全部 8 节点，会把外表面/厚度侧面也加入 enclosure；这些面背向器件，容易形成 view-factor 全零行。
    env_inner_node_ids_arr = np.unique(np.asarray(env_inner_node_ids, dtype=int))
    mapdl.allsel()
    mapdl.nsel("NONE")
    for nid in env_inner_node_ids_arr:
        mapdl.run(f"NSEL,A,NODE,,{int(nid)}")
    mapdl.run("*GET,NCOUNT_ENV_RDSF,NODE,0,COUNT")
    selected_env_rdsf_nodes = int(_get_param_float(mapdl, "NCOUNT_ENV_RDSF", 0))
    if selected_env_rdsf_nodes != len(env_inner_node_ids_arr):
        log_debug(
            f"{step_info} 【Radiosity显式enclosure】环境内表面 RDSF 节点选择数异常: "
            f"selected={selected_env_rdsf_nodes}, expected={len(env_inner_node_ids_arr)}",
            "WARN",
        )
    sf_env_text = mapdl.run(f"SF,ALL,RDSF,1.0,{int(enclosure_id)}")
    mapdl.run("CM,RDSF_ENV_NODES,NODE")
    mapdl.allsel()
    mapdl.run(f"ESEL,S,ELEM,,{first_elem},{last_elem}")
    mapdl.run("CM,RDSF_ENV_ELEMS,ELEM")
    mapdl.allsel()

    sf_env_lines = str(sf_env_text or "").splitlines()
    log_debug(
        f"{step_info} 【Radiosity显式enclosure】环境内表面 SF,RDSF,1.0,{int(enclosure_id)} 返回文本: "
        f"rdsf_nodes={selected_env_rdsf_nodes}/{node_count}, lines={len(sf_env_lines)}，前40行:\n" + "\n".join(sf_env_lines[:40]),
        "INFO",
    )

    return {
        "node_count": int(node_count),
        "elem_count": int(elem_count),
        "first_node": int(first_node),
        "last_node": int(last_node),
        "first_elem": int(first_elem),
        "last_elem": int(last_elem),
        "node_ids": [int(v) for v in env_node_ids],
        "inner_node_ids": [int(v) for v in env_inner_node_ids_arr],
        "node_coords_by_id": env_node_coords_by_id,
        "bounds_min": [float(v) for v in bounds_min],
        "bounds_max": [float(v) for v in bounds_max],
        "pad": float(pad),
        "ndiv": int(ndiv),
        "wall_thickness": float(wall_thickness),
        "rdsf_node_count": int(selected_env_rdsf_nodes),
        "element_type": "SOLID70",
    }



def interpolate_temperature_field(src_coords, src_temps, dst_coords, default_temp=T0):
    src_coords = np.asarray(src_coords, dtype=float)
    src_temps = np.asarray(src_temps, dtype=float)
    dst_coords = np.asarray(dst_coords, dtype=float)
    if (
        src_coords.size == 0
        or src_temps.size == 0
        or dst_coords.size == 0
        or len(src_coords) != len(src_temps)
    ):
        return np.full(len(dst_coords), float(default_temp), dtype=float)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(src_coords[:, :3])
        _, idx = tree.query(dst_coords[:, :3], k=1)
        return src_temps[idx]
    except Exception:
        out = np.empty(len(dst_coords), dtype=float)
        block = 512
        src_xyz = src_coords[:, :3]
        dst_xyz = dst_coords[:, :3]
        for i in range(0, len(dst_xyz), block):
            chunk = dst_xyz[i : i + block]
            dist2 = np.sum((chunk[:, None, :] - src_xyz[None, :, :]) ** 2, axis=2)
            out[i : i + block] = src_temps[np.argmin(dist2, axis=1)]
        return out


def write_initial_temperature_file(file_path, node_ids, node_temps):
    with open(file_path, "w", encoding="ascii", newline="\n") as f:
        f.write("/SOLU\n")
        for nid, temp in zip(node_ids, node_temps):
            f.write(f"IC,{int(nid)},TEMP,{float(temp):.10f}\n")


def _estimate_axial_resistance_from_temperature_slices(geometry_info, node_ids, temps, n_slices=80):
    """基于温度场估算轴向温度相关电阻，避免残余多孔体网格切片面积直接污染 P_elec_est。"""
    try:
        points = np.asarray(geometry_info.get("points", np.array([])), dtype=float)
        cells = np.asarray(geometry_info.get("element_cells", np.array([])), dtype=int)
        node_ids = np.asarray(node_ids, dtype=int)
        temps = np.asarray(temps, dtype=float)
        if node_ids.size == 0 or temps.size == 0:
            return None
        if points.ndim != 2 or points.shape[1] < 3:
            return None

        is_builtin_solid_cylinder = bool(geometry_info.get("is_builtin_solid_cylinder", False))
        if is_builtin_solid_cylinder:
            valid_node = (node_ids >= 1) & (node_ids <= len(points))
            if np.any(valid_node):
                z_min_geom = float(geometry_info.get("z_min", 0.0))
                z_max_geom = float(geometry_info.get("z_max", H0))
                height_geom = max(float(geometry_info.get("height", z_max_geom - z_min_geom)), 1e-12)
                radius_geom = float(geometry_info.get("side_radius_ref", R0))
                area_geom = math.pi * radius_geom * radius_geom
                n_slices_geom = int(max(10, min(240, n_slices)))
                dz_geom = height_geom / n_slices_geom
                centers = z_min_geom + (np.arange(n_slices_geom, dtype=float) + 0.5) * dz_geom
                z_node = points[node_ids[valid_node] - 1, 2]
                temp_node = temps[valid_node]
                slice_idx_node = np.floor((z_node - z_min_geom) / max(dz_geom, 1e-30)).astype(int)
                slice_idx_node = np.clip(slice_idx_node, 0, n_slices_geom - 1)
                count_by_slice = np.bincount(slice_idx_node, minlength=n_slices_geom).astype(float)
                temp_sum_by_slice = np.bincount(slice_idx_node, weights=temp_node, minlength=n_slices_geom).astype(float)
                valid_slice = count_by_slice > 0.0
                if np.any(valid_slice):
                    temp_mean_by_slice = np.interp(
                        centers,
                        centers[valid_slice],
                        temp_sum_by_slice[valid_slice] / np.maximum(count_by_slice[valid_slice], 1.0),
                    )
                    rho_by_slice = np.asarray([rho_e(t) for t in temp_mean_by_slice], dtype=float)
                    r_slice = rho_by_slice * dz_geom / max(area_geom, 1e-30)
                    resistance = float(np.sum(r_slice))
                    if np.isfinite(resistance) and resistance > 0.0:
                        return {
                            "resistance": resistance,
                            "n_slices": int(n_slices_geom),
                            "area_min": float(area_geom),
                            "area_max": float(area_geom),
                            "temp_min": float(np.min(temp_mean_by_slice)),
                            "temp_max": float(np.max(temp_mean_by_slice)),
                            "temp_avg": float(np.mean(temp_mean_by_slice)),
                            "used_element_count": int(len(cells)) if cells.ndim == 2 else 0,
                            "method_detail": "analytic_cylinder_area_node_z_slices",
                        }

        if cells.ndim != 2 or cells.shape[0] == 0 or cells.shape[1] < 4:
            return None

        corner_idx = cells[:, :4] - 1
        valid_elem = np.all((corner_idx >= 0) & (corner_idx < len(points)), axis=1)
        if not np.any(valid_elem):
            return None
        cells = cells[valid_elem]
        corner_idx = corner_idx[valid_elem]
        xyz = points[corner_idx]
        volumes = np.abs(
            np.einsum(
                "ij,ij->i",
                np.cross(xyz[:, 1, :] - xyz[:, 0, :], xyz[:, 2, :] - xyz[:, 0, :]),
                xyz[:, 3, :] - xyz[:, 0, :],
            )
        ) / 6.0
        valid_vol = np.isfinite(volumes) & (volumes > 0.0)
        if not np.any(valid_vol):
            return None
        cells = cells[valid_vol]
        xyz = xyz[valid_vol]
        volumes = volumes[valid_vol]

        elem_node_count = min(cells.shape[1], 10)
        elem_temps = _lookup_values_by_node_ids(
            node_ids,
            temps,
            cells[:, :elem_node_count].reshape(-1),
        ).reshape(-1, elem_node_count)
        elem_temp_mean = np.mean(elem_temps, axis=1)
        elem_rho = np.asarray([rho_e(t) for t in elem_temp_mean], dtype=float)
        valid_rho = np.isfinite(elem_rho) & (elem_rho > 0.0)
        if not np.any(valid_rho):
            return None
        xyz = xyz[valid_rho]
        volumes = volumes[valid_rho]
        elem_temp_mean = elem_temp_mean[valid_rho]
        elem_rho = elem_rho[valid_rho]

        z_min = float(geometry_info.get("z_min", np.min(points[:, 2])))
        z_max = float(geometry_info.get("z_max", np.max(points[:, 2])))
        height = max(float(geometry_info.get("height", z_max - z_min)), 1e-12)
        n_slices = int(max(10, min(240, n_slices)))
        dz = height / n_slices
        centroids = np.mean(xyz, axis=1)
        slice_idx = np.floor((centroids[:, 2] - z_min) / max(dz, 1e-30)).astype(int)
        slice_idx = np.clip(slice_idx, 0, n_slices - 1)

        vol_by_slice = np.bincount(slice_idx, weights=volumes, minlength=n_slices).astype(float)
        conductance_geom_by_slice = np.bincount(
            slice_idx,
            weights=volumes / np.maximum(elem_rho, 1e-30),
            minlength=n_slices,
        ).astype(float)
        temp_vol_by_slice = np.bincount(
            slice_idx,
            weights=elem_temp_mean * volumes,
            minlength=n_slices,
        ).astype(float)

        valid_slice = (vol_by_slice > 0.0) & (conductance_geom_by_slice > 0.0)
        if not np.any(valid_slice):
            return None
        centers = z_min + (np.arange(n_slices, dtype=float) + 0.5) * dz
        if not np.all(valid_slice):
            valid_centers = centers[valid_slice]
            vol_by_slice = np.interp(centers, valid_centers, vol_by_slice[valid_slice])
            conductance_geom_by_slice = np.interp(centers, valid_centers, conductance_geom_by_slice[valid_slice])
            temp_mean_by_slice = np.interp(
                centers,
                valid_centers,
                (temp_vol_by_slice[valid_slice] / np.maximum(vol_by_slice[valid_slice], 1e-30)),
            )
        else:
            temp_mean_by_slice = temp_vol_by_slice / np.maximum(vol_by_slice, 1e-30)

        # 每个轴向薄片内各体单元视为并联导电：G_slice = sum(dV / rho) / dz^2。
        # 因此 R_slice = dz^2 / sum(dV / rho)，再沿 z 串联求和。
        r_slice = (dz * dz) / np.maximum(conductance_geom_by_slice, 1e-30)
        resistance = float(np.sum(r_slice))
        area_by_slice = vol_by_slice / max(dz, 1e-30)
        if not np.isfinite(resistance) or resistance <= 0.0:
            return None
        return {
            "resistance": resistance,
            "n_slices": int(n_slices),
            "area_min": float(np.min(area_by_slice)),
            "area_max": float(np.max(area_by_slice)),
            "temp_min": float(np.min(temp_mean_by_slice)),
            "temp_max": float(np.max(temp_mean_by_slice)),
            "temp_avg": float(np.average(temp_mean_by_slice, weights=np.maximum(vol_by_slice, 1e-30))),
            "used_element_count": int(len(volumes)),
            "method_detail": "tetra_volume_slices",
        }
    except Exception as exc:
        log_debug(f"温度相关轴向电阻估算失败: {exc}", "WARN")
        return None


def _try_extract_nodal_voltage(mapdl, expected_count=None, step_info=""):
    """轻量读取节点 VOLT 自由度；失败时返回 None，不进入重型电流密度后处理。"""
    try:
        try:
            mapdl.allsel()
        except Exception:
            pass
        candidates = []
        try:
            candidates.append(np.asarray(mapdl.post_processing.nodal_values("VOLT"), dtype=float))
        except Exception as exc:
            log_debug(f"{step_info} nodal_values('VOLT') 读取失败: {exc}", "WARN")
        try:
            if hasattr(mapdl.post_processing, "nodal_voltage"):
                candidates.append(np.asarray(mapdl.post_processing.nodal_voltage(), dtype=float))
        except Exception as exc:
            log_debug(f"{step_info} nodal_voltage() 读取失败: {exc}", "WARN")
        for vals in candidates:
            vals = np.asarray(vals, dtype=float).ravel()
            if vals.size == 0:
                continue
            if expected_count is not None and vals.size < int(expected_count):
                continue
            check_vals = vals[:int(expected_count)] if expected_count is not None else vals
            finite_ratio = float(np.mean(np.isfinite(check_vals)))
            if finite_ratio <= 0.95:
                continue
            log_debug(
                f"{step_info} 节点电压场读取成功: n={vals.size}, checked_n={len(check_vals)}, "
                f"finite_ratio={finite_ratio:.2%}, V_range={float(np.nanmin(check_vals)):.6e}-{float(np.nanmax(check_vals)):.6e}",
                "INFO",
            )
            return vals
    except Exception as exc:
        log_debug(f"{step_info} 节点电压场读取异常: {exc}", "WARN")
    return None


def _reconstruct_electrical_metrics_from_voltage_field(
    geometry_info, node_ids, temps, voltages, applied_voltage
):
    """用节点电压场在 Python 中重构单元电场/Joule 功率/Jmax，避免 MAPDL J 后处理卡顿。"""
    try:
        points = np.asarray(geometry_info.get("points", np.array([])), dtype=float)
        cells = np.asarray(geometry_info.get("element_cells", np.array([])), dtype=int)
        node_ids = np.asarray(node_ids, dtype=int)
        temps = np.asarray(temps, dtype=float)
        voltages = np.asarray(voltages, dtype=float)
        if points.ndim != 2 or points.shape[1] < 3 or cells.ndim != 2 or cells.shape[0] == 0 or cells.shape[1] < 4:
            return None
        if node_ids.size == 0 or temps.size == 0 or voltages.size == 0:
            return None

        corner_nodes = cells[:, :4]
        corner_idx = corner_nodes - 1
        valid_elem = np.all((corner_idx >= 0) & (corner_idx < len(points)), axis=1)
        if not np.any(valid_elem):
            return None
        corner_nodes = corner_nodes[valid_elem]
        corner_idx = corner_idx[valid_elem]
        xyz = points[corner_idx]
        elem_volumes = np.abs(
            np.einsum(
                "ij,ij->i",
                np.cross(xyz[:, 1, :] - xyz[:, 0, :], xyz[:, 2, :] - xyz[:, 0, :]),
                xyz[:, 3, :] - xyz[:, 0, :],
            )
        ) / 6.0
        valid_vol = np.isfinite(elem_volumes) & (elem_volumes > 0.0)
        if not np.any(valid_vol):
            return None
        corner_nodes = corner_nodes[valid_vol]
        xyz = xyz[valid_vol]
        elem_volumes = elem_volumes[valid_vol]

        v_elem = _lookup_values_by_node_ids(node_ids, voltages, corner_nodes.reshape(-1)).reshape(-1, 4)
        t_elem = _lookup_values_by_node_ids(node_ids, temps, corner_nodes.reshape(-1)).reshape(-1, 4)
        elem_temp_mean = np.mean(t_elem, axis=1)
        elem_rho = np.asarray([rho_e(t) for t in elem_temp_mean], dtype=float)
        valid = np.all(np.isfinite(v_elem), axis=1) & np.isfinite(elem_rho) & (elem_rho > 0.0)
        if not np.any(valid):
            return None
        xyz = xyz[valid]
        v_elem = v_elem[valid]
        elem_temp_mean = elem_temp_mean[valid]
        elem_rho = elem_rho[valid]
        elem_volumes = elem_volumes[valid]

        j_mag = []
        p_elem = []
        for xe, ve, rho, vol in zip(xyz, v_elem, elem_rho, elem_volumes):
            dxyz = xe[1:4, :] - xe[0, :]
            dv = ve[1:4] - ve[0]
            try:
                grad_v = np.linalg.solve(dxyz, dv)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(grad_v)):
                continue
            j = float(np.linalg.norm(grad_v) / max(float(rho), 1e-30))
            if not np.isfinite(j):
                continue
            j_mag.append(j)
            p_elem.append(float((np.dot(grad_v, grad_v) / max(float(rho), 1e-30)) * float(vol)))

        if not j_mag:
            return None
        j_mag = np.asarray(j_mag, dtype=float)
        p_elem = np.asarray(p_elem, dtype=float)
        power_field = float(np.sum(p_elem))
        voltage_span = max(abs(float(applied_voltage)), float(np.nanmax(voltages) - np.nanmin(voltages)), 1e-30)
        current_field = power_field / voltage_span if power_field > 0.0 else float("nan")
        resistance_field = voltage_span / current_field if np.isfinite(current_field) and abs(current_field) > 1e-30 else float("nan")
        return {
            "method": "Python节点电压场重构",
            "used_element_count": int(len(j_mag)),
            "j_max_a_m2": float(np.max(j_mag)),
            "j_p95_a_m2": float(np.percentile(j_mag, 95.0)),
            "j_volume_rms_a_m2": float(math.sqrt(np.mean(j_mag * j_mag))),
            "joule_power_w": power_field,
            "current_a": float(current_field),
            "resistance_ohm": float(resistance_field),
            "voltage_span_v": float(voltage_span),
            "elem_temp_min_c": float(np.min(elem_temp_mean)),
            "elem_temp_max_c": float(np.max(elem_temp_mean)),
        }
    except Exception as exc:
        log_debug(f"电压场重构电流密度失败: {exc}", "WARN")
        return None


def _summarize_thickness_diagnostics(stratified_data):
    """汇总局部厚度识别路径，便于判断多构型寿命尺度是否可信。"""
    data = stratified_data if isinstance(stratified_data, dict) else {}
    layer_thickness = np.asarray(data.get("layer_thickness", np.array([])), dtype=float)
    tri_thickness = np.asarray(data.get("tri_thickness", np.array([])), dtype=float)
    base = tri_thickness[np.isfinite(tri_thickness) & (tri_thickness > 0.0)]
    if base.size == 0:
        base = layer_thickness[np.isfinite(layer_thickness) & (layer_thickness > 0.0)]
    if base.size:
        stats = {
            "min_m": float(np.min(base)),
            "p5_m": float(np.percentile(base, 5.0)),
            "median_m": float(np.median(base)),
            "p95_m": float(np.percentile(base, 95.0)),
            "max_m": float(np.max(base)),
        }
    else:
        stats = {key: float("nan") for key in ("min_m", "p5_m", "median_m", "p95_m", "max_m")}
    return {
        "geometry_type": str(data.get("geometry_type", "unknown")),
        "geometry_confidence": float(data.get("geometry_confidence", float("nan"))),
        "thickness_source": str(data.get("thickness_source", "unknown")),
        "ray_valid_fraction": float(data.get("thickness_ray_valid_fraction", float("nan"))),
        "stats": stats,
    }


def _evaluate_steady_platform(history_diag, power_balance_status="unknown"):
    """用 hold 段少量温度历史判断瞬态末段是否出现近稳态平台。"""
    hist = history_diag if isinstance(history_diag, dict) else {}
    times = np.asarray(hist.get("times_s", []), dtype=float)
    tmax = np.asarray(hist.get("tmax_c", []), dtype=float)
    tavg = np.asarray(hist.get("tavg_c", []), dtype=float)
    side_tmax = np.asarray(hist.get("side_tmax_c", []), dtype=float)
    n = min(len(times), len(tmax), len(tavg), len(side_tmax))
    out = {
        "status": "history_unavailable",
        "sample_count": int(n),
        "reason": "没有可用的hold段温度历史；当前只能依据最终功率闭合判断准稳态",
        "window_start_s": float("nan"),
        "window_end_s": float("nan"),
        "tmax_delta_c": float("nan"),
        "tavg_delta_c": float("nan"),
        "side_tmax_delta_c": float("nan"),
        "tmax_slope_c_per_s": float("nan"),
        "tavg_slope_c_per_s": float("nan"),
        "side_tmax_slope_c_per_s": float("nan"),
        "confirmed_slope_threshold_c_per_s": float(STEADY_PLATFORM_CONFIRMED_SLOPE_C_PER_S),
        "quasi_slope_threshold_c_per_s": float(STEADY_PLATFORM_QUASI_SLOPE_C_PER_S),
    }
    if n < int(STEADY_PLATFORM_MIN_SAMPLES):
        return out
    times = times[-n:]
    tmax = tmax[-n:]
    tavg = tavg[-n:]
    side_tmax = side_tmax[-n:]
    finite = np.isfinite(times) & np.isfinite(tmax) & np.isfinite(tavg) & np.isfinite(side_tmax)
    if np.count_nonzero(finite) < int(STEADY_PLATFORM_MIN_SAMPLES):
        out["reason"] = "hold段历史点存在过多NaN/Inf"
        out["sample_count"] = int(np.count_nonzero(finite))
        return out
    times = times[finite]
    tmax = tmax[finite]
    tavg = tavg[finite]
    side_tmax = side_tmax[finite]
    order = np.argsort(times)
    times = times[order]
    tmax = tmax[order]
    tavg = tavg[order]
    side_tmax = side_tmax[order]
    dt = float(times[-1] - times[0])
    if dt <= 0.0:
        out["reason"] = "hold段历史时间窗无效"
        return out
    tmax_delta = float(tmax[-1] - tmax[0])
    tavg_delta = float(tavg[-1] - tavg[0])
    side_delta = float(side_tmax[-1] - side_tmax[0])
    tmax_slope = abs(tmax_delta) / dt
    tavg_slope = abs(tavg_delta) / dt
    side_slope = abs(side_delta) / dt
    max_slope = max(tmax_slope, tavg_slope, side_slope)
    power_status = str(power_balance_status)
    if max_slope <= float(STEADY_PLATFORM_CONFIRMED_SLOPE_C_PER_S):
        if power_status == "passed":
            status = "steady_confirmed"
            reason = "hold末段温度变化率低且功率闭合通过"
        else:
            status = "quasi_steady"
            reason = f"hold末段温度变化率已低于确认阈值；功率闭合状态={power_status}，由稳态能量闭合项单独判定"
    elif max_slope <= float(STEADY_PLATFORM_QUASI_SLOPE_C_PER_S):
        status = "quasi_steady"
        reason = "hold末段温度变化率较低，可视为准稳态"
    else:
        status = "not_steady"
        reason = "hold末段温度变化率偏大，建议增加hold时间或检查非线性收敛"
    out.update({
        "status": status,
        "sample_count": int(len(times)),
        "reason": reason,
        "window_start_s": float(times[0]),
        "window_end_s": float(times[-1]),
        "tmax_delta_c": tmax_delta,
        "tavg_delta_c": tavg_delta,
        "side_tmax_delta_c": side_delta,
        "tmax_slope_c_per_s": float(tmax_slope),
        "tavg_slope_c_per_s": float(tavg_slope),
        "side_tmax_slope_c_per_s": float(side_slope),
    })
    return out


def _extract_steady_platform_history(mapdl, geometry_info, step_info="", reference_temps=None):
    """读取 hold 段节点温度历史，用于判断瞬态末段平台；优先走结果文件读取器，避免反复 SET 干扰主后处理。"""
    diag = {
        "available": False,
        "times_s": [],
        "tmax_c": [],
        "tavg_c": [],
        "side_tmax_c": [],
        "error": "",
        "reader_nsets": 0,
        "temperature_reader_method": "none",
        "failed_rnum_count": 0,
        "invalid_temperature_column_count": 0,
        "time_source": "result_time_values",
        "side_tmax_fallback_used": False,
    }

    def _labels_to_list(labels_obj):
        try:
            raw = np.asarray(labels_obj).reshape(-1).tolist()
        except Exception:
            raw = labels_obj if isinstance(labels_obj, (list, tuple)) else []
        labels = []
        for item in raw:
            if isinstance(item, bytes):
                labels.append(item.decode("ascii", "ignore").strip().upper())
            else:
                labels.append(str(item).strip().upper())
        return labels

    ref_vals = np.asarray(reference_temps if reference_temps is not None else [], dtype=float).reshape(-1)
    ref_vals = ref_vals[np.isfinite(ref_vals)]
    ref_p95 = float(np.percentile(ref_vals, 95.0)) if ref_vals.size else float("nan")
    ref_mean = float(np.mean(ref_vals)) if ref_vals.size else float("nan")

    def _temperature_column_score(col):
        finite = np.asarray(col, dtype=float).reshape(-1)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return -float("inf")
        p01 = float(np.percentile(finite, 1.0))
        p50 = float(np.percentile(finite, 50.0))
        p95 = float(np.percentile(finite, 95.0))
        p99 = float(np.percentile(finite, 99.0))
        if p99 > 10000.0 or p01 < TEMP_FIELD_MIN_ALLOWED_C - 100.0:
            return -float("inf")
        if p95 < 100.0 and (not np.isfinite(ref_p95) or ref_p95 > 500.0):
            return -float("inf")
        score = 0.0
        score += min(max(p95, 0.0), 5000.0) / 5000.0
        if np.isfinite(ref_p95):
            score -= abs(p95 - ref_p95) / max(abs(ref_p95), 100.0)
        if np.isfinite(ref_mean):
            score -= 0.25 * abs(p50 - ref_mean) / max(abs(ref_mean), 100.0)
        return float(score)

    def _select_temperature_vector(data_obj, labels_obj=None, expected_count=None):
        arr = np.asarray(data_obj, dtype=float)
        if arr.size == 0:
            return np.array([], dtype=float)
        if arr.ndim == 1:
            col = arr.reshape(-1)
            return col if _temperature_column_score(col) > -float("inf") else np.array([], dtype=float)
        if arr.ndim != 2:
            col = arr.reshape(-1)
            return col if _temperature_column_score(col) > -float("inf") else np.array([], dtype=float)
        expected = int(expected_count or 0)
        if expected > 0 and arr.shape[0] != expected and arr.shape[1] == expected:
            arr = arr.T
        labels = _labels_to_list(labels_obj)
        if labels:
            for key in ("TEMP", "TEMPERATURE"):
                for idx, label in enumerate(labels):
                    if key in label and idx < arr.shape[1]:
                        col = np.asarray(arr[:, idx], dtype=float).reshape(-1)
                        if _temperature_column_score(col) > -float("inf"):
                            return col
        best_idx = -1
        best_score = -float("inf")
        for idx in range(arr.shape[1]):
            col = np.asarray(arr[:, idx], dtype=float).reshape(-1)
            score = _temperature_column_score(col)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0 or best_score == -float("inf"):
            diag["invalid_temperature_column_count"] += int(arr.shape[1])
            return np.array([], dtype=float)
        return np.asarray(arr[:, best_idx], dtype=float).reshape(-1)

    def _parse_result_output(out_obj, expected_count=None):
        labels_obj = None
        if isinstance(out_obj, tuple):
            if len(out_obj) >= 3:
                labels_obj = out_obj[2]
            if len(out_obj) >= 2:
                try:
                    node_ids_local = np.asarray(out_obj[0], dtype=int).reshape(-1)
                except Exception:
                    node_ids_local = np.array([], dtype=int)
                vals_local = _select_temperature_vector(out_obj[1], labels_obj=labels_obj, expected_count=len(node_ids_local))
                if node_ids_local.size != vals_local.size:
                    node_ids_local = np.arange(1, vals_local.size + 1, dtype=int)
                return node_ids_local, vals_local
        vals_local = _select_temperature_vector(out_obj, labels_obj=None, expected_count=expected_count)
        node_ids_local = np.arange(1, vals_local.size + 1, dtype=int)
        return node_ids_local, vals_local

    try:
        n_device_nodes = int(geometry_info.get("n_nodes", 0) or 0)
        side_node_ids = np.asarray(geometry_info.get("radiating_node_ids", []), dtype=int)
        result_reader = getattr(mapdl, "result", None)
        if result_reader is None:
            diag["error"] = "未获得MAPDL结果文件读取器，跳过历史平台诊断"
            return diag

        try:
            time_values = np.asarray(getattr(result_reader, "time_values", []), dtype=float).reshape(-1)
        except Exception:
            time_values = np.array([], dtype=float)
        nsets_attr = getattr(result_reader, "nsets", None)
        try:
            nsets = int(nsets_attr() if callable(nsets_attr) else nsets_attr)
        except Exception:
            nsets = int(len(time_values))
        if nsets <= 1 and len(time_values) > 1:
            nsets = int(len(time_values))
        diag["reader_nsets"] = int(max(nsets, 0))
        if nsets <= 1:
            diag["error"] = f"结果集中可读取时间点不足: nsets={nsets}, time_values={len(time_values)}"
            return diag

        read_methods = []
        nodal_temp_reader = getattr(result_reader, "nodal_temperature", None)
        if callable(nodal_temp_reader):
            read_methods.append(("nodal_temperature", nodal_temp_reader))
        nodal_solution_reader = getattr(result_reader, "nodal_solution", None)
        if callable(nodal_solution_reader):
            read_methods.append(("nodal_solution", nodal_solution_reader))
        if not read_methods:
            diag["error"] = "结果读取器不支持 nodal_temperature/nodal_solution"
            return diag

        start_rnum = max(0, nsets - int(STEADY_PLATFORM_HISTORY_POINTS))
        failed_messages = []
        for rnum in range(start_rnum, nsets):
            node_ids_all = np.array([], dtype=int)
            vals_all = np.array([], dtype=float)
            used_method = "none"
            for method_name, method_func in read_methods:
                try:
                    raw_out = method_func(int(rnum))
                    node_ids_all, vals_all = _parse_result_output(raw_out, expected_count=n_device_nodes)
                    if vals_all.size and np.any(np.isfinite(vals_all)):
                        used_method = method_name
                        break
                except Exception as exc:
                    if len(failed_messages) < 3:
                        failed_messages.append(f"rnum={rnum}, method={method_name}, err={str(exc)[:120]}")
                    continue
            if vals_all.size == 0 or not np.any(np.isfinite(vals_all)):
                diag["failed_rnum_count"] += 1
                continue
            if n_device_nodes > 0 and vals_all.size >= n_device_nodes:
                vals = vals_all[:n_device_nodes]
                node_ids = node_ids_all[:n_device_nodes] if node_ids_all.size >= n_device_nodes else np.arange(1, n_device_nodes + 1, dtype=int)
            else:
                vals = vals_all
                node_ids = node_ids_all if node_ids_all.size == vals_all.size else np.arange(1, vals_all.size + 1, dtype=int)
            finite_vals = vals[np.isfinite(vals)]
            if finite_vals.size == 0:
                diag["failed_rnum_count"] += 1
                continue
            time_s = float(time_values[rnum]) if 0 <= rnum < len(time_values) and np.isfinite(time_values[rnum]) else float("nan")
            side_tmax = float("nan")
            if side_node_ids.size:
                try:
                    side_vals = _lookup_values_by_node_ids(node_ids, vals, side_node_ids)
                    side_vals = side_vals[np.isfinite(side_vals)]
                    if side_vals.size:
                        side_tmax = float(np.max(side_vals))
                except Exception:
                    side_tmax = float("nan")
            if not np.isfinite(side_tmax):
                side_tmax = float(np.nanmax(vals))
                diag["side_tmax_fallback_used"] = True
            diag["temperature_reader_method"] = used_method
            diag["times_s"].append(time_s)
            diag["tmax_c"].append(float(np.nanmax(vals)))
            diag["tavg_c"].append(float(np.nanmean(vals)))
            diag["side_tmax_c"].append(side_tmax)

        if diag["times_s"] and not np.all(np.isfinite(np.asarray(diag["times_s"], dtype=float))):
            n_hist = len(diag["times_s"])
            t0_hist = float(RDSF_TRANS_RAMP_TIME_S)
            t1_hist = float(RDSF_TRANS_RAMP_TIME_S + RDSF_TRANS_HOLD_TIME_S)
            diag["times_s"] = np.linspace(t0_hist, t1_hist, n_hist).astype(float).tolist()
            diag["time_source"] = "estimated_hold_window"

        diag["available"] = len(diag["times_s"]) >= int(STEADY_PLATFORM_MIN_SAMPLES)
        if not diag["available"] and not diag["error"]:
            suffix = ("; " + "; ".join(failed_messages)) if failed_messages else ""
            diag["error"] = f"有效历史点不足: {len(diag['times_s'])}, failed_rnums={diag['failed_rnum_count']}{suffix}"
        log_debug(
            f"{step_info} 稳态平台历史读取: available={diag['available']}, samples={len(diag['times_s'])}, "
            f"nsets={diag['reader_nsets']}, method={diag['temperature_reader_method']}, time_source={diag['time_source']}, "
            f"failed_rnums={diag['failed_rnum_count']}, invalid_cols={diag['invalid_temperature_column_count']}, "
            f"side_fallback={diag['side_tmax_fallback_used']}, "
            f"time_range={diag['times_s'][0] if diag['times_s'] else float('nan'):.3g}-"
            f"{diag['times_s'][-1] if diag['times_s'] else float('nan'):.3g}s",
            "INFO",
        )
    except Exception as exc:
        diag["available"] = False
        diag["error"] = str(exc)
        log_debug(f"{step_info} 稳态平台历史读取失败: {exc}", "WARN")
    return diag


def solve_step(
    mapdl,
    cdb_file,
    geometry_info,
    voltage,
    step_info="",
    initial_temp=None,
    initial_field=None,
    radiation_ref_temp=None,
    radiation_mode=None,
    allow_overtemp=False,
):
    init_temp = float(initial_temp if initial_temp is not None else T0)
    requested_voltage = float(voltage)
    open_cage_meta = geometry_info.get("open_cage_metadata", {}) if isinstance(geometry_info.get("open_cage_metadata", {}), dict) else {}
    sidecar_power_override_w = float("nan")
    sidecar_power_override_enabled = False
    if bool(OPEN_CAGE_SIDECAR_POWER_THERMAL_OVERRIDE) and bool(geometry_info.get("open_cage_detected", False)):
        sidecar_power_override_w = _open_cage_sidecar_target_power_w(open_cage_meta, requested_voltage)
        sidecar_power_override_enabled = bool(np.isfinite(sidecar_power_override_w) and sidecar_power_override_w > 0.0)
    electrical_bc_voltage = 0.0 if sidecar_power_override_enabled else requested_voltage
    height = float(geometry_info["height"])
    reference_area = float(geometry_info["reference_area"])
    z_min = float(geometry_info["z_min"])
    z_max = float(geometry_info["z_max"])
    tol_z = max(
        1e-9,
        0.25
        * float(np.min(np.diff(np.unique(np.asarray(geometry_info["points"])[:, 2]))))
        if geometry_info["points"].shape[0] > 1
        else 1e-6,
    )
    tol_z = min(tol_z, max(height * 0.02, 1e-6))

    log_debug(
        f"{step_info} 开始电热耦合求解，目标电压={requested_voltage:.4f}V, FE边界电压={electrical_bc_voltage:.4f}V, "
        f"sidecar_power_override={sidecar_power_override_enabled}, 初温={init_temp:.2f}℃"
    )
    element_order = geometry_info.get("element_order", "tetra10")
    thermal_only_device = bool(sidecar_power_override_enabled and OPEN_CAGE_SIDECAR_THERMAL_ONLY_DEVICE)
    rdsf_sampling_diag = geometry_info.get("rdsf_sampling_diag", {}) if isinstance(geometry_info.get("rdsf_sampling_diag", {}), dict) else {}
    rdsf_validation_sampled_faces = bool(OPEN_CAGE_LOW_RDSF_VALIDATE and rdsf_sampling_diag.get("enabled", False))
    _load_cdb_mesh(mapdl, cdb_file, element_order=element_order, thermal_only_device=thermal_only_device)
    if thermal_only_device:
        log_debug(
            f"{step_info} open-cage sidecar 低RDSF热-only求解: device ET(1)=SOLID70，跳过VOLT自由度，"
            "只保留 HGEN + TEMP/RDSF；用于排除 SOLID227 全零电压场 small-pivot 对视角因子验证的干扰",
            "WARN",
        )

    mapdl.mp("DENS", 1, RHO_W)
    mapdl.shpp("WARN")

    k_vals = [k_w(t) for t in TEMP_POINTS_C]
    rho_vals = [rho_e(t) for t in TEMP_POINTS_C]
    cp_vals = [cp_w(t) for t in TEMP_POINTS_C]
    for label in ("KXX", "KYY", "KZZ"):
        _write_mp_table(mapdl, label, 1, TEMP_POINTS_C, k_vals)
    for label in ("RSVX", "RSVY", "RSVZ"):
        _write_mp_table(mapdl, label, 1, TEMP_POINTS_C, rho_vals)
    _write_mp_table(mapdl, "C", 1, TEMP_POINTS_C, cp_vals)

    # APDL 网格写入前已在 _load_cdb_mesh() 中设置 TYPE/MAT/REAL；
    # 对大规模 tetra10 导入网格再次 EMODIF,ALL 可能触发 MAPDL 进程崩溃，故跳过冗余全局改型。
    device_et_name = "SOLID70" if thermal_only_device else "SOLID227"
    log_debug(f"{step_info} 跳过冗余 EMODIF,ALL,TYPE/MAT/REAL；沿用导入网格时的 {device_et_name} 属性", "INFO")

    n_nodes, n_elems = _get_mesh_counts(mapdl)
    expected_elems = int(geometry_info.get("n_elems", n_elems))
    elem_diff = expected_elems - int(n_elems)
    elem_diff_ratio = abs(elem_diff) / max(expected_elems, 1)
    log_debug(
        f"{step_info} 网格: {n_nodes} 节点, {n_elems} 单元；geometry_info_elems={expected_elems}, "
        f"import_elem_diff={elem_diff} ({elem_diff_ratio:.2%})",
        "WARN" if elem_diff != 0 else "INFO",
    )

    # 【网格质量检查】仅输出 SHPP 汇总；此时尚未求解，不能进入 POST1/SET,LAST
    try:
        mapdl.shpp("SUMM")
        log_debug(f"{step_info} 网格质量汇总已输出", "INFO")
    except Exception as exc:
        log_debug(f"{step_info} 网格质量检查异常: {exc}", "WARN")

    # 从几何信息中获取更严格的帽面阈值
    z_min = float(geometry_info["z_min"])
    z_max = float(geometry_info["z_max"])
    height = float(geometry_info["height"])
    z_coords = np.asarray(geometry_info["points"])[:, 2]
    z_spacing = float(np.ptp(z_coords) / max(len(z_coords) - 1, 1))
    cap_tol_z = float(geometry_info.get("cap_tol_z", max(z_spacing * 0.75, height * 0.005, 1e-6)))
    electrode_tol_z = float(geometry_info.get("electrode_tol_z", cap_tol_z))
    bottom_electrode_node_ids = np.asarray(geometry_info.get("bottom_electrode_node_ids", []), dtype=int)
    top_electrode_node_ids = np.asarray(geometry_info.get("top_electrode_node_ids", []), dtype=int)
    radiating_solve_node_ids_arr = np.asarray(geometry_info.get("radiating_solve_node_ids", []), dtype=int)
    rdsf_solve_node_ids_arr = np.asarray(geometry_info.get("rdsf_solve_node_ids", radiating_solve_node_ids_arr), dtype=int)
    bottom_side_overlap = int(len(np.intersect1d(bottom_electrode_node_ids, radiating_solve_node_ids_arr)))
    top_side_overlap = int(len(np.intersect1d(top_electrode_node_ids, radiating_solve_node_ids_arr)))
    bottom_rdsf_overlap = int(len(np.intersect1d(bottom_electrode_node_ids, rdsf_solve_node_ids_arr)))
    top_rdsf_overlap = int(len(np.intersect1d(top_electrode_node_ids, rdsf_solve_node_ids_arr)))
    log_debug(
        f"{step_info} 电极/RDSF分区诊断: electrode_tol={electrode_tol_z:.3e} m, cap_tol={cap_tol_z:.3e} m, "
        f"bottom_electrode_nodes={len(bottom_electrode_node_ids)}, top_electrode_nodes={len(top_electrode_node_ids)}, "
        f"side_life_overlap(bottom/top)={bottom_side_overlap}/{top_side_overlap}, "
        f"rdsf_overlap(bottom/top)={bottom_rdsf_overlap}/{top_rdsf_overlap}, RDSF_INCLUDE_CAPS={RDSF_INCLUDE_CAPS}；"
        f"仅对直径5mm电极圆盘内的端部接触节点施加电压；顶/底帽面不施加RDSF，只有端面-侧壁交线节点可能与侧壁RDSF重叠",
        "INFO",
    )

    # 施加底部/顶部电极：热-only sidecar 验证不含 VOLT 自由度，只保留接触节点数量校验。
    mapdl.allsel()
    mapdl.nsel("NONE")
    for nid in bottom_electrode_node_ids:
        mapdl.run(f"NSEL,A,NODE,,{int(nid)}")
    n_bottom = _count_selected_nodes(mapdl)
    if n_bottom <= 0:
        raise RuntimeError("底部电极节点选择失败")
    if not thermal_only_device:
        mapdl.d("ALL", "VOLT", 0.0)
    log_debug(
        f"{step_info} 底部电极已校验: nodes={n_bottom}, "
        + ("thermal-only sidecar路径不施加VOLT" if thermal_only_device else "VOLT = 0.0V")
        + "（直径5mm电极接触区；顶/底帽面不施加HFLUX/RDSF）",
        "INFO",
    )

    mapdl.allsel()
    mapdl.nsel("NONE")
    for nid in top_electrode_node_ids:
        mapdl.run(f"NSEL,A,NODE,,{int(nid)}")
    n_top = _count_selected_nodes(mapdl)
    if n_top <= 0:
        raise RuntimeError("顶部电极节点选择失败")
    if not thermal_only_device:
        mapdl.d("ALL", "VOLT", electrical_bc_voltage)
    log_debug(
        f"{step_info} 顶部电极已校验: nodes={n_top}, "
        + ("thermal-only sidecar路径不施加VOLT" if thermal_only_device else f"VOLT = {electrical_bc_voltage:.4f}V（目标电压={requested_voltage:.4f}V）")
        + "（直径5mm电极接触区；顶/底帽面不施加HFLUX/RDSF）",
        "INFO",
    )

    def _create_implicit_electrode_conduction_link(electrode_node_ids, label, outward_sign, real_id):
        ids = np.unique(np.asarray(electrode_node_ids, dtype=int).ravel())
        ids = ids[ids > 0]
        if ids.size == 0:
            raise RuntimeError(f"{label} 隐式电极导热热阻创建失败: 接触节点为空")
        points_arr = np.asarray(geometry_info.get("points", []), dtype=float)
        valid_ids = ids[(ids >= 1) & (ids <= len(points_arr))]
        if valid_ids.size == 0:
            raise RuntimeError(f"{label} 隐式电极导热热阻创建失败: 接触节点编号越界")

        # CP,NEXT,TEMP,ALL 通常以最小节点号作为主自由度；导热杆接到最小接触节点，避免连到被消元的从节点产生歧义。
        rep_nid = int(np.min(valid_ids))
        rep_xyz = np.asarray(points_arr[rep_nid - 1], dtype=float)
        link_length = float(IMPLICIT_ELECTRODE_EQUIV_LENGTH_M)
        link_k = float(IMPLICIT_ELECTRODE_EQUIV_K_W_MK)
        link_area = float(reference_area) * float(IMPLICIT_ELECTRODE_EQUIV_AREA_SCALE)
        if bool(IMPLICIT_ELECTRODE_USE_DIRECT_CONDUCTANCE):
            conductance = float(IMPLICIT_ELECTRODE_CONDUCTANCE_W_PER_K)
            if not (np.isfinite(conductance) and conductance > 0.0 and np.isfinite(link_length) and link_length > 0.0):
                raise RuntimeError(
                    f"{label} 隐式电极导热热阻参数非法: G={conductance:.6e}, L={link_length:.6e}"
                )
            link_area = 1.0
            link_k = conductance * link_length
        else:
            if not (np.isfinite(link_length) and link_length > 0.0 and np.isfinite(link_k) and link_k > 0.0 and np.isfinite(link_area) and link_area > 0.0):
                raise RuntimeError(
                    f"{label} 隐式电极导热热阻参数非法: "
                    f"k={link_k:.6e}, A={link_area:.6e}, L={link_length:.6e}"
                )
            conductance = link_k * link_area / link_length

        anchor_xyz = rep_xyz.copy()
        anchor_xyz[2] += float(outward_sign) * link_length
        mapdl.allsel()
        mapdl.prep7()
        mapdl.mp("KXX", int(IMPLICIT_ELECTRODE_LINK_MAT_ID), link_k)
        mapdl.run(f"R,{int(real_id)},{link_area:.16e}")
        mapdl.run("*GET,NMAX_ELECTRODE_LINK,NODE,0,NUM,MAX")
        mapdl.run("*GET,EMAX_ELECTRODE_LINK,ELEM,0,NUM,MAX")
        anchor_nid = int(_get_param_float(mapdl, "NMAX_ELECTRODE_LINK", n_nodes)) + 1
        elem_id = int(_get_param_float(mapdl, "EMAX_ELECTRODE_LINK", n_elems)) + 1
        mapdl.run(f"N,{anchor_nid},{anchor_xyz[0]:.16e},{anchor_xyz[1]:.16e},{anchor_xyz[2]:.16e}")
        mapdl.run(f"D,{anchor_nid},TEMP,{float(IMPLICIT_ELECTRODE_ANCHOR_TEMP_C):.10f}")
        mapdl.type(int(IMPLICIT_ELECTRODE_LINK_TYPE_ID))
        mapdl.mat(int(IMPLICIT_ELECTRODE_LINK_MAT_ID))
        mapdl.real(int(real_id))
        mapdl.run(f"EN,{elem_id},{rep_nid},{anchor_nid}")
        mapdl.type(1)
        mapdl.mat(1)
        mapdl.real(1)
        log_debug(
            f"{step_info} 隐式一维固体导热电极: {label} rep_node={rep_nid}, anchor_node={anchor_nid}, "
            f"link_elem={elem_id}, k={link_k:.4g} W/(m·K), A={link_area:.6e} m², "
            f"L={link_length:.6e} m, G={conductance:.6e} W/K, T_anchor={IMPLICIT_ELECTRODE_ANCHOR_TEMP_C:.2f}℃；"
            "端面TEMP不固定，热锚节点固定，非对流式边界，电极实体不进入优化几何",
            "INFO",
        )
        return {
            "label": label,
            "representative_node_id": rep_nid,
            "anchor_node_id": int(anchor_nid),
            "link_element_id": int(elem_id),
            "real_id": int(real_id),
            "k_w_mk": float(link_k),
            "area_m2": float(link_area),
            "length_m": float(link_length),
            "conductance_w_per_k": float(conductance),
            "anchor_temp_c": float(IMPLICIT_ELECTRODE_ANCHOR_TEMP_C),
            "contact_node_count": int(valid_ids.size),
        }

    def _couple_temp_for_implicit_electrode(electrode_node_ids, label):
        ids = np.unique(np.asarray(electrode_node_ids, dtype=int).ravel())
        ids = ids[ids > 0]
        if ids.size <= 1:
            log_debug(f"{step_info} 隐式电极热耦合跳过: {label} 节点数={ids.size}", "WARN")
            return 0
        mapdl.allsel()
        mapdl.nsel("NONE")
        for nid_local in ids:
            mapdl.run(f"NSEL,A,NODE,,{int(nid_local)}")
        selected_count = _count_selected_nodes(mapdl)
        mapdl.run("CP,NEXT,TEMP,ALL")
        log_debug(
            f"{step_info} 隐式无接触热阻电极导热: {label} 接触区 TEMP 已耦合为浮动等温自由度，"
            f"selected_nodes={selected_count}, fixed_temperature=False, explicit_electrode=False",
            "INFO" if selected_count == len(ids) else "WARN",
        )
        return int(selected_count)

    thermal_coupled_bottom = 0
    thermal_coupled_top = 0
    electrode_link_infos = []
    if IMPLICIT_ELECTRODE_THERMAL_COUPLING:
        if IMPLICIT_ELECTRODE_COMMON_TEMPERATURE:
            combined_electrode_ids = np.unique(np.concatenate([bottom_electrode_node_ids, top_electrode_node_ids]).astype(int))
            coupled_count = _couple_temp_for_implicit_electrode(combined_electrode_ids, "顶/底公共电极")
            thermal_coupled_bottom = int(len(np.intersect1d(combined_electrode_ids, bottom_electrode_node_ids)))
            thermal_coupled_top = int(len(np.intersect1d(combined_electrode_ids, top_electrode_node_ids)))
            log_debug(
                f"{step_info} 隐式电极热耦合模式: 顶/底共享同一浮动等温自由度，total_coupled={coupled_count}",
                "WARN",
            )
        else:
            thermal_coupled_bottom = _couple_temp_for_implicit_electrode(bottom_electrode_node_ids, "底部电极")
            thermal_coupled_top = _couple_temp_for_implicit_electrode(top_electrode_node_ids, "顶部电极")
            log_debug(
                f"{step_info} 隐式电极热耦合模式: 顶/底电极分别为浮动等温面，"
                f"bottom_coupled={thermal_coupled_bottom}, top_coupled={thermal_coupled_top}",
                "INFO",
            )
        if IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK:
            electrode_link_infos.append(
                _create_implicit_electrode_conduction_link(
                    bottom_electrode_node_ids,
                    "底部电极",
                    outward_sign=-1.0,
                    real_id=int(IMPLICIT_ELECTRODE_LINK_REAL_BASE),
                )
            )
            electrode_link_infos.append(
                _create_implicit_electrode_conduction_link(
                    top_electrode_node_ids,
                    "顶部电极",
                    outward_sign=1.0,
                    real_id=int(IMPLICIT_ELECTRODE_LINK_REAL_BASE) + 1,
                )
            )
            geometry_info["implicit_electrode_conduction_links"] = electrode_link_infos
        else:
            log_debug(f"{step_info} 隐式电极导热热阻关闭: 仅端面等温，不向远端热锚导热", "WARN")
    else:
        log_debug(f"{step_info} 隐式电极热耦合关闭: 顶/底电极只施加 VOLT，不耦合 TEMP", "WARN")
    mapdl.allsel()

    # 提取当前温度的有效发射率并按诊断模式施加辐射边界
    # 【关键修复】按参考温度用公式计算发射率；参考温度可由外层迭代更新
    mode = (radiation_mode or RADIATION_MODE).lower()
    t_ref_c = float(radiation_ref_temp if radiation_ref_temp is not None else init_temp)
    t_ref_k = t_ref_c + ABS0
    emis_eff = emissivity_eff_total(t_ref_k)
    log_debug(
        f"{step_info} 【辐射诊断】mode={mode}, Tref={t_ref_c:.2f}℃ ({t_ref_k:.2f}K), emis_eff={emis_eff:.4f}, allow_overtemp={allow_overtemp}",
        "INFO"
    )

    geometry_info["radiation_reference_temp_c"] = float(t_ref_c)
    geometry_info["requested_voltage_for_step"] = float(requested_voltage)
    if mode == "none":
        ext_all_count = 0
        log_debug(f"{step_info} 【辐射诊断】none 模式：不施加任何侧壁辐射边界", "WARN")
    elif mode == "surf152":
        raise ValueError("SURF152 辐射路径已禁用：本项目后续肋片/复杂几何必须统一使用 radiosity/RDSF。")
    elif mode == "radiosity":
        ext_all_count = apply_radiosity_surface(
            mapdl,
            emis_eff,
            z_min,
            z_max,
            cap_tol_z,
            step_info=step_info,
            exclude_caps=True,
            geometry_info=geometry_info,
        )
    else:
        raise ValueError(f"未知 RADIATION_MODE: {mode}")
    if bool(geometry_info.get("radiosity_linearized_fallback", {}).get("enabled", False)):
        mode = "linearized_radiosity"

    geom_rad_nodes = len(geometry_info.get("radiating_node_ids", []))
    geom_side_rdsf_nodes = len(geometry_info.get("radiating_solve_node_ids", geometry_info.get("radiating_node_ids", [])))
    geom_rdsf_nodes = len(geometry_info.get("rdsf_solve_node_ids", geometry_info.get("radiating_solve_node_ids", geometry_info.get("radiating_node_ids", []))))
    geom_rad_tris = len(geometry_info.get("radiating_triangles", []))
    geom_rdsf_tris = len(geometry_info.get("rdsf_triangles", geometry_info.get("radiating_triangles", [])))
    total_electrode_g = float(sum(item.get("conductance_w_per_k", 0.0) for item in electrode_link_infos))
    log_debug(
        f"{step_info} 边界已施加: mode={mode}, top_nodes={n_top}, bottom_nodes={n_bottom}, "
        f"implicit_electrode_temp_coupling={IMPLICIT_ELECTRODE_THERMAL_COUPLING}, "
        f"electrode_common_temp={IMPLICIT_ELECTRODE_COMMON_TEMPERATURE}, "
        f"electrode_conductive_sink={IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK}, "
        f"electrode_link_count={len(electrode_link_infos)}, electrode_G_total={total_electrode_g:.6e} W/K, "
        f"electrode_anchor_T={IMPLICIT_ELECTRODE_ANCHOR_TEMP_C:.2f}℃, "
        f"top_temp_coupled={thermal_coupled_top}, bottom_temp_coupled={thermal_coupled_bottom}, "
        f"side_life_nodes={geom_rad_nodes}, side_life_face_nodes={geom_side_rdsf_nodes}, side_life_tris={geom_rad_tris}, "
        f"rdsf_nodes={geom_rdsf_nodes}, rdsf_tris={geom_rdsf_tris}, rdsf_includes_caps={RDSF_INCLUDE_CAPS}, "
        f"applied_rdsf_nodes={ext_all_count}, V_target={requested_voltage:.4f}V, V_FE={electrical_bc_voltage:.4f}V"
    )
    
    if mode == "radiosity":
        # 【诊断日志】Radiosity 模式下的关键参数汇总
        log_debug(
            f"{step_info} 【Radiosity 诊断汇总】"
            f"explicit_blackbody_enclosure={RADIOSITY_EXPLICIT_BLACKBODY_ENCLOSURE}, "
            f"RDSF_INCLUDE_CAPS={RDSF_INCLUDE_CAPS}, "
            f"腔体距离={RADIOSITY_ENCLOSURE_FACTOR}x max_span, "
            f"env_face_divisions={RADIOSITY_ENCLOSURE_ELEMENT_DIVISIONS}, "
            f"SPACE_NODE_FACTOR={RADIOSITY_SPACE_NODE_FACTOR}, "
            f"一致性检查={RADIOSITY_CONSISTENCY_CHECK}",
            "INFO"
        )


    # ===== 进入求解层 =====
    mapdl.slashsolu()
    
    if mode == "radiosity":
        # 保留 RDSF 视角因子辐射，但改用瞬态缓爬升提高非线性收敛稳定性。
        # 当前网格/RDSF 面已清理干净，剩余问题主要是 T^4 辐射强非线性；热容项可作为数值阻尼。
        mapdl.antype("TRANS")
        mapdl.trnopt("FULL")
        mapdl.nlgeom("OFF")
        log_debug(f"{step_info} Radiosity/RDSF：使用瞬态缓爬升路径，禁止回退 SURF152", "INFO")
    elif mode == "linearized_radiosity":
        if sidecar_power_override_enabled:
            mapdl.antype("STATIC")
            mapdl.nlgeom("OFF")
            log_debug(f"{step_info} open-cage 使用 sidecar HGEN + 线性化辐射，改用静态热平衡求解，避免无意义 70s 瞬态耗时", "WARN")
        else:
            mapdl.antype("TRANS")
            mapdl.trnopt("FULL")
            mapdl.nlgeom("OFF")
            log_debug(f"{step_info} open-cage 已使用线性化侧壁辐射冷却，跳过 MAPDL RDSF 视因子求解配置", "WARN")
    else:
        # 非 Radiosity 路径保留瞬态逼近稳态策略。
        mapdl.antype("TRANS")
        mapdl.trnopt("FULL")
        mapdl.nlgeom("OFF")

    if mode == "radiosity":
        # 配置 Radiosity 求解器。默认使用轻量配置，避免 HEMI=80 + 50 次辐射迭代导致 SOLVE 长时间无输出。
        mapdl.run(
            f"RADOPT,{RADIOSITY_RADOPT_RELAX:.6g},{RADIOSITY_RADOPT_TOL:.6g},0,{int(RADIOSITY_RADOPT_MAX_ITER)}"
        )
        mapdl.run(f"VFOPT,HEMI,{int(RADIOSITY_SPACE_NODE_FACTOR)}")
        if RADIOSITY_EXPLICIT_BLACKBODY_ENCLOSURE:
            # MAPDL 仍会把只施加侧壁 RDSF 的 enclosure 判定为 open enclosure；
            # 即使显式黑体盒面存在，也必须给 SPCTEMP 作为开口/漏视线的合法参考温度，否则 SOLVE 直接报错退出。
            # 物理上显式黑体盒面承担主要远场吸收，SPCTEMP 只作为剩余 open-enclosure 漏项兜底。
            mapdl.run(f"SPCTEMP, 1, {T0 + ABS0}")
            log_debug(
                f"{step_info} Radiosity 已配置: RADOPT({RADIOSITY_RADOPT_RELAX}, {RADIOSITY_RADOPT_TOL}, 0, {RADIOSITY_RADOPT_MAX_ITER}), "
                f"VFOPT(HEMI, {int(RADIOSITY_SPACE_NODE_FACTOR)}), explicit blackbody enclosure + SPCTEMP(1, {T0 + ABS0}K) fallback, "
                "SPCNODE disabled, SHPP=OFF for fixed-temperature enclosure solids",
                "INFO",
            )
        else:
            # Open-enclosure fallback：TOFFST 已有，SPCTEMP 使用绝对温度 K，与当前历史稳定路径保持一致。
            mapdl.run(f"SPCTEMP, 1, {T0 + ABS0}")
            log_debug(
                f"{step_info} Radiosity 已配置: RADOPT({RADIOSITY_RADOPT_RELAX}, {RADIOSITY_RADOPT_TOL}, 0, {RADIOSITY_RADOPT_MAX_ITER}), "
                f"VFOPT(HEMI, {int(RADIOSITY_SPACE_NODE_FACTOR)}), SPCTEMP(1, {T0 + ABS0}K), SPCNODE disabled",
                "INFO",
            )
    else:
        log_debug(f"{step_info} 非 Radiosity 模式({mode})：跳过 RADOPT/VFOPT/SPCTEMP 求解配置", "INFO")


    mapdl.kbc(0)  # 坡道加载（线性爬升）
    mapdl.eqslv("SPARSE")

    # 强耦合电热必然是非对称矩阵；thermal-only sidecar 路径无 VOLT 自由度，只设置温度收敛准则。
    mapdl.nropt("FULL" if thermal_only_device else "UNSYM")

    mapdl.cnvtol("TEMP", "", 1e-2)  # 相对容差 1%
    if not thermal_only_device:
        mapdl.cnvtol("VOLT", "", 1e-3)  # 电压容差 0.1%
    mapdl.autots("ON")
    mapdl.lnsrch("ON")

    use_static_sidecar_thermal = bool(sidecar_power_override_enabled and mode == "linearized_radiosity")
    if use_static_sidecar_thermal:
        mapdl.outres("ALL", "LAST")
        mapdl.neqit(80)
        mapdl.nsubst(20, 80, 5)
        mapdl.pred("OFF")
        log_debug(
            f"{step_info} STATIC/open-cage 控制: OUTRES=ALL,LAST, NEQIT=80, NSUBST=(20,80,5), PRED=OFF；"
            "sidecar HGEN 与线性化 CONV 均为稳态边界，不再做 ramp+hold 瞬态。",
            "WARN",
        )
    elif mode in ("radiosity", "linearized_radiosity"):
        # Radiosity/RDSF 只输出最终场，避免后处理读取全部子步导致卡顿。
        # 上一版 TIME=100s、DELTIM=5e-4、HEMI=80 会让 MAPDL 在 SOLVE 内长时间无输出。
        # HEMI=30 已能快速返回；当前默认使用“爬升 + 恒压保持”两载荷步，避免 10s 快速探针欠稳态。
        mapdl.outres("ALL", "LAST")
        mapdl.neqit(int(RDSF_TRANS_NEQIT))
        mapdl.nsubst(*[int(v) for v in RDSF_TRANS_RAMP_NSUBST])
        mapdl.time(float(RDSF_TRANS_RAMP_TIME_S))
        mapdl.deltim(*[float(v) for v in RDSF_TRANS_RAMP_DELTIM])
        mapdl.pred("OFF")
        log_debug(
            f"{step_info} TRANS/RDSF 爬升控制: OUTRES=ALL,LAST, NEQIT={int(RDSF_TRANS_NEQIT)}, "
            f"NSUBST={tuple(int(v) for v in RDSF_TRANS_RAMP_NSUBST)}, TIME={float(RDSF_TRANS_RAMP_TIME_S):.3g}s, "
            f"DELTIM={tuple(float(v) for v in RDSF_TRANS_RAMP_DELTIM)}, PRED=OFF；"
            f"随后恒压保持 {float(RDSF_TRANS_HOLD_TIME_S):.3g}s 以检查稳态能量闭合。",
            "INFO",
        )
    else:
        mapdl.outres("ALL", "LAST")  # 只输出最后一步（稳态）
        mapdl.neqit(50)
        mapdl.pred("OFF")  # 关闭预测器，避免非线性超调
        # 瞬态路径时间步控制
        mapdl.time(100.0)
        mapdl.deltim(0.001, 0.0001, 2.0)
    
    mapdl.run("NCNV, 1")  # 遇到不收敛快速返回，避免长时间卡在 SOLVE

    # 赋初值
    # 【关键修复】支持温度场续接：如果有前一步的温度场，则用插值方式施加
    if initial_field is not None and len(initial_field) == 2:
        src_coords, src_temps = initial_field
        src_coords = np.asarray(src_coords, dtype=float)
        src_temps = np.asarray(src_temps, dtype=float)

        if src_coords.size > 0 and src_temps.size > 0:
            mapdl.allsel()
            dst_coords = np.asarray(mapdl.mesh.nodes, dtype=float)
            try:
                dst_node_ids = np.asarray(mapdl.mesh.nnum, dtype=int)
            except Exception:
                dst_node_ids = np.arange(1, len(dst_coords) + 1, dtype=int)

            interp_temps = interpolate_temperature_field(
                src_coords, src_temps, dst_coords, default_temp=init_temp
            )

            temp_ic_file = os.path.abspath("temp_ic_field.txt")
            write_initial_temperature_file(temp_ic_file, dst_node_ids, interp_temps)

            mapdl.tunif(float(np.mean(interp_temps)))
            mapdl.input(os.path.splitext(temp_ic_file)[0], os.path.splitext(temp_ic_file)[1].lstrip("."))

            t_avg_ic = float(np.mean(interp_temps))
            log_debug(
                f"{step_info} 初值: 温度场续接 (Tavg_ic={t_avg_ic:.0f}℃, 源节点数={len(src_temps)}, "
                f"目标节点数={len(interp_temps)})",
                "INFO"
            )
        else:
            mapdl.tunif(init_temp)
            mapdl.ic("ALL", "TEMP", init_temp)
            log_debug(f"{step_info} 初值: 均匀温度 {init_temp:.0f}℃ (续接数据为空)")
    else:
        mapdl.tunif(init_temp)
        mapdl.ic("ALL", "TEMP", init_temp)
        log_debug(f"{step_info} 初值: 均匀温度 {init_temp:.0f}℃ (无续接场)")

    if sidecar_power_override_enabled:
        if rdsf_validation_sampled_faces:
            full_side_faces = int(rdsf_sampling_diag.get("full_rdsf_triangles", geometry_info.get("rdsf_full_side_triangle_count", 0)) or 0)
            sampled_side_faces = int(rdsf_sampling_diag.get("sampled_rdsf_triangles", len(geometry_info.get("rdsf_triangles", []))) or 0)
            if full_side_faces > 0 and sampled_side_faces > 0 and sampled_side_faces < full_side_faces:
                # 低 RDSF 只抽样部分侧壁面参与真实 view-factor；若仍加载完整 sidecar 功率，会把“部分散热面积”当成全器件散热而严重过热。
                # 这里按抽样面数缩放 HGEN，只验证 view-factor/RDSF 能否跑通及单位面积冷却量，不把该温度当作正式全功率 FO 结果。
                sample_power_scale = float(np.clip(sampled_side_faces / max(full_side_faces, 1), 1.0e-4, 1.0))
                sidecar_power_override_w *= sample_power_scale
                log_debug(
                    f"{step_info} low-RDSF 抽样面功率缩放: full_faces={full_side_faces}, sampled_faces={sampled_side_faces}, "
                    f"power_scale={sample_power_scale:.6f}, scaled_P_target={sidecar_power_override_w:.6f} W；"
                    "该运行仅验证抽样 view-factor/RDSF 冷却口径，不能作为全功率温度/寿命结果",
                    "WARN",
                )
        hgen_volume_m3 = _safe_float(geometry_info.get("solid_mesh_volume_m3", float("nan")))
        if OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE:
            analytic_volume_m3 = _safe_float(open_cage_meta.get("analytic_volume_m3", float("nan")))
            if np.isfinite(analytic_volume_m3) and analytic_volume_m3 > 0.0:
                if np.isfinite(hgen_volume_m3) and hgen_volume_m3 > 0.0:
                    log_debug(
                        f"{step_info} 粗化全侧壁 RDSF: HGEN 体积改用 sidecar 解析体积 {analytic_volume_m3:.6e} m³，"
                        f"避免粗 SDF 实体体积 {hgen_volume_m3:.6e} m³ 偏小导致全功率热源虚高",
                        "WARN",
                    )
                hgen_volume_m3 = analytic_volume_m3
        if not (np.isfinite(hgen_volume_m3) and hgen_volume_m3 > 0.0):
            hgen_volume_m3 = _safe_float(open_cage_meta.get("analytic_volume_m3", float("nan")))
        if not (np.isfinite(hgen_volume_m3) and hgen_volume_m3 > 0.0):
            raise RuntimeError("open-cage sidecar 功率热源启用，但体网格/sidecar 体积无效，无法换算 HGEN")
        hgen_w_m3 = float(sidecar_power_override_w / hgen_volume_m3)
        mapdl.allsel()
        mapdl.esel("S", "TYPE", "", 1)
        try:
            mapdl.run("BFEDELE,ALL,HGEN")
        except Exception:
            pass
        mapdl.run(f"BFE,ALL,HGEN,,{hgen_w_m3:.16e}")
        mapdl.allsel()
        log_debug(
            f"{step_info} open-cage 电学短路保护: union-SDF FE电场已关闭(V_FE=0)，"
            f"改用 sidecar 串联电阻/100V功率作均匀体热源: P_target={sidecar_power_override_w:.6f} W, "
            f"HGEN={hgen_w_m3:.6e} W/m³, volume={hgen_volume_m3:.6e} m³；"
            "原因是实体并集会熔并近邻管段，直接100V会形成非物理低电阻捷径并把温度推到数万℃",
            "WARN",
        )


    log_debug(
        f"{step_info} 电热耦合求解中... 当前 RDSF/线性化辐射两阶段配置: HEMI={RADIOSITY_SPACE_NODE_FACTOR}, "
        f"RADOPT_MAX_ITER={RADIOSITY_RADOPT_MAX_ITER}, ramp={RDSF_TRANS_RAMP_TIME_S}s/{RDSF_TRANS_RAMP_DELTIM}, "
        f"hold={RDSF_TRANS_HOLD_TIME_S}s/{RDSF_TRANS_HOLD_DELTIM}"
        if mode in ("radiosity", "linearized_radiosity")
        else f"{step_info} 电热耦合求解中..."
    )
    
    # 单变量诊断：上一轮 MAPDL 不是无提示崩溃，而是 small pivot 警告刷爆 10000 条后自行终止。
    # 本轮只提高 /NERR 上限，验证求解是否能继续推进；不改变物理模型和求解器参数。
    if mode == "radiosity":
        mapdl.run("/NERR,20000,20000,OFF")
        log_debug(f"{step_info} Radiosity 诊断：已设置 /NERR,20000,20000,OFF，避免警告数量上限提前终止", "INFO")
    
    solve_outputs = []
    solve_output = _mapdl_solve_with_runtime_diagnostics(mapdl, step_info, "ramp")
    solve_outputs.append(str(solve_output or ""))
    if (not use_static_sidecar_thermal) and mode in ("radiosity", "linearized_radiosity") and float(RDSF_TRANS_HOLD_TIME_S) > 0.0:
        log_debug(
            f"{step_info} RDSF 爬升载荷步完成，开始恒压保持: hold_time={float(RDSF_TRANS_HOLD_TIME_S):.3g}s",
            "INFO",
        )
        mapdl.kbc(1)
        mapdl.outres("ALL", "LAST")
        hold_history_freq = max(
            1,
            int(math.ceil(float(max(int(RDSF_TRANS_HOLD_NSUBST[0]), 1)) / max(int(STEADY_PLATFORM_HISTORY_POINTS) - 1, 1))),
        )
        if int(STEADY_PLATFORM_HISTORY_POINTS) >= int(STEADY_PLATFORM_MIN_SAMPLES):
            # hold 段只额外保存节点解历史，不保存全部单元结果；节点量规模小，可稳定读取末段温度平台。
            mapdl.run("OUTRES,NSOL,ALL")
        mapdl.neqit(int(RDSF_TRANS_NEQIT))
        mapdl.nsubst(*[int(v) for v in RDSF_TRANS_HOLD_NSUBST])
        mapdl.time(float(RDSF_TRANS_RAMP_TIME_S + RDSF_TRANS_HOLD_TIME_S))
        mapdl.deltim(*[float(v) for v in RDSF_TRANS_HOLD_DELTIM])
        mapdl.pred("OFF")
        log_debug(
            f"{step_info} TRANS/RDSF 恒压保持控制: KBC=1, NEQIT={int(RDSF_TRANS_NEQIT)}, "
            f"NSUBST={tuple(int(v) for v in RDSF_TRANS_HOLD_NSUBST)}, "
            f"TIME={float(RDSF_TRANS_RAMP_TIME_S + RDSF_TRANS_HOLD_TIME_S):.3g}s, "
            f"DELTIM={tuple(float(v) for v in RDSF_TRANS_HOLD_DELTIM)}, "
            f"steady_history_points≈{int(STEADY_PLATFORM_HISTORY_POINTS)}, OUTRES_NSOL=ALL, target_every={hold_history_freq}",
            "INFO",
        )
        if rdsf_validation_sampled_faces:
            # 低 RDSF 抽样面只用于验证 view-factor/RDSF 能否进入求解并给出合理冷却量级；
            # ramp 已覆盖完整 RDSF 矩阵构建与瞬态求解。继续 60s hold 会显著耗时，且不应把抽样面结果当正式稳态温度/寿命。
            geometry_info["rdsf_validation_hold_skipped"] = True
            geometry_info["rdsf_validation_hold_skip_reason"] = "sampled_rdsf_probe_ramp_only"
            log_debug(
                f"{step_info} low-RDSF 抽样验证已完成 ramp SOLVE，跳过 hold；"
                "本次结果只用于确认 MAPDL view-factor/RDSF 路径可运行，不作为全功率稳态寿命值",
                "WARN",
            )
            solve_output = "\n".join(solve_outputs)
        else:
            solve_hold_output = _mapdl_solve_with_runtime_diagnostics(mapdl, step_info, "hold")
            solve_outputs.append(str(solve_hold_output or ""))
            solve_output = "\n".join(solve_outputs)
    if mode == "radiosity":
        try:
            solve_text = str(solve_output or "")
            keywords = ("RAD", "RDSF", "VIEW", "ENCLOS", "SPACE", "HEMI", "SPCTEMP", "AUX12", "WARNING", "ERROR")
            interesting_lines = []
            for raw_line in solve_text.splitlines():
                line_upper = raw_line.upper()
                if any(key in line_upper for key in keywords):
                    interesting_lines.append(raw_line.rstrip())
            if interesting_lines:
                log_debug(
                    f"{step_info} 【Radiosity求解输出诊断】命中 {len(interesting_lines)} 行关键输出，前80行:\n"
                    + "\n".join(interesting_lines[:80]),
                    "INFO",
                )
            else:
                log_debug(
                    f"{step_info} 【Radiosity求解输出诊断】mapdl.solve() 返回文本中未检索到 RAD/RDSF/VIEW/ENCLOS/SPACE 等关键词，"
                    "需要警惕 RDSF 虽已施加但未进入实际辐射矩阵/视角因子求解。",
                    "WARN",
                )
            vf_diag = _parse_radiosity_viewfactor_diagnostics(solve_text)
            geometry_info["radiosity_vf_diag"] = vf_diag
            enc_desc = ", ".join(
                f"enc={item['id']}:surfaces={item['surfaces']},nodes={item['nodes']}"
                for item in vf_diag.get("enclosures", [])
            ) or "none"
            vf_level = "WARN" if (
                vf_diag["zero_row_warning_count"] > 0 or vf_diag.get("unrecovered_diverging_warning_count", 0) > 0
            ) else "INFO"
            log_debug(
                f"{step_info} 【Radiosity物理一致性】view-factor诊断: "
                f"zero_row_warnings={vf_diag['zero_row_warning_count']}, "
                f"diverging_raw={vf_diag['diverging_warning_count']}, "
                f"diverging_recovered={vf_diag.get('recovered_diverging_warning_count', 0)}, "
                f"diverging_unrecovered={vf_diag.get('unrecovered_diverging_warning_count', 0)}, "
                f"flux_converged_count={vf_diag['radiosity_converged_count']}, {enc_desc}",
                vf_level,
            )
        except Exception as exc:
            log_debug(f"{step_info} 【Radiosity求解输出诊断】解析 solve 输出失败: {exc}", "WARN")
    log_debug(f"{step_info} 求解完成")

    # 单变量诊断：OUTRES=ALL,LAST 后仍在 SOLVE 返回后卡住，说明卡点位于后处理读取链路。
    # 本轮只追加细粒度卡点日志，不改变求解物理、网格、Radiosity 或后处理数据提取逻辑。
    log_debug(f"{step_info} 后处理卡点诊断: 准备 FINISH", "INFO")
    mapdl.finish()
    log_debug(f"{step_info} 后处理卡点诊断: FINISH 完成，准备 POST1", "INFO")
    mapdl.post1()
    steady_history_diag = {
        "available": False,
        "times_s": [],
        "tmax_c": [],
        "tavg_c": [],
        "side_tmax_c": [],
        "error": "历史读取延后到最终场提取之后，避免多次SET干扰主后处理",
    }
    log_debug(f"{step_info} 后处理卡点诊断: POST1 完成，准备 SET,LAST", "INFO")
    mapdl.set("LAST")
    log_debug(f"{step_info} 后处理卡点诊断: SET,LAST 完成，准备读取 nodal_temperature", "INFO")

    # ANSYS nodal_temperature() 返回摄氏度
    temps_all = np.asarray(mapdl.post_processing.nodal_temperature(), dtype=float)
    log_debug(f"{step_info} 后处理卡点诊断: nodal_temperature 读取完成，n={len(temps_all)}，准备读取节点电压场", "INFO")
    voltage_expected_count = int(geometry_info.get("n_nodes", len(temps_all)))
    voltages_all = _try_extract_nodal_voltage(mapdl, expected_count=voltage_expected_count, step_info=step_info)
    log_debug(f"{step_info} 后处理卡点诊断: 节点电压场读取完成，available={voltages_all is not None}，准备清理 mesh cache", "INFO")
    if hasattr(mapdl.mesh, "_clear_cache"):
        mapdl.mesh._clear_cache()
    log_debug(f"{step_info} 后处理卡点诊断: mesh cache 清理完成，准备读取 mesh.nodes", "INFO")
    coords_all = np.asarray(mapdl.mesh.nodes, dtype=float)
    log_debug(f"{step_info} 后处理卡点诊断: mesh.nodes 读取完成，n={len(coords_all)}，准备读取 mesh.nnum", "INFO")
    try:
        node_ids_all = np.asarray(mapdl.mesh.nnum, dtype=int)
        log_debug(f"{step_info} 后处理卡点诊断: mesh.nnum 读取完成，n={len(node_ids_all)}", "INFO")
    except Exception:
        node_ids_all = np.arange(1, len(coords_all) + 1, dtype=int)
        log_debug(f"{step_info} 后处理卡点诊断: mesh.nnum 读取失败，已使用连续节点号兜底", "WARN")

    # 【关键修复】过滤掉 SPCNODE 环境参考节点，只保留器件实体节点
    # 原始器件节点数来自 geometry_info['n_nodes']
    n_device_nodes = geometry_info.get("n_nodes", len(coords_all))
    log_debug(
        f"{step_info} 后处理卡点诊断: 准备节点过滤，total_nodes={len(temps_all)}, device_nodes={n_device_nodes}",
        "INFO",
    )
    
    # 只保留前 n_device_nodes 个节点（环境节点是后加的）
    device_voltages = None
    if len(temps_all) > n_device_nodes:
        temps = temps_all[:n_device_nodes]
        coords = coords_all[:n_device_nodes]
        node_ids = node_ids_all[:n_device_nodes]
        if voltages_all is not None and len(voltages_all) >= n_device_nodes:
            device_voltages = np.asarray(voltages_all[:n_device_nodes], dtype=float)
        log_debug(
            f"{step_info} 节点过滤: 总节点={len(temps_all)}, 器件节点={n_device_nodes}, "
            f"已删除={len(temps_all) - n_device_nodes}个环境参考节点, voltage_available={device_voltages is not None}",
            "INFO"
        )
    else:
        temps = temps_all
        coords = coords_all
        node_ids = node_ids_all
        if voltages_all is not None and len(voltages_all) >= len(temps):
            device_voltages = np.asarray(voltages_all[:len(temps)], dtype=float)
        log_debug(f"{step_info} 节点过滤: 无环境参考节点需要删除, voltage_available={device_voltages is not None}", "INFO")

    log_debug(f"{step_info} 后处理卡点诊断: 准备计算温度统计", "INFO")
    t_max = float(np.max(temps)) if temps.size else T0
    t_min = float(np.min(temps)) if temps.size else T0
    t_avg = float(np.mean(temps)) if temps.size else T0
    t_max_physical_status = "unknown"
    top_axis_temp_c = float("nan")
    bottom_axis_temp_c = float("nan")
    top_axis_node_id = -1
    bottom_axis_node_id = -1
    top_bottom_axis_delta_c = float("nan")
    axis_tie_tol_c = float("nan")
    if temps.size and coords.shape[0] == temps.size:
        t_max_idx = int(np.argmax(temps))
        t_max_node_id = int(node_ids[t_max_idx]) if len(node_ids) > t_max_idx else int(t_max_idx + 1)
        t_max_coord = np.asarray(coords[t_max_idx], dtype=float)
        t_max_radius = float(np.hypot(t_max_coord[0], t_max_coord[1]))
        t_max_z_relative = float(t_max_coord[2] - z_min)
        t_max_z_fraction = float(t_max_z_relative / max(height, 1e-12))
        top_electrode_set = set(int(v) for v in np.asarray(top_electrode_node_ids, dtype=int).ravel())
        bottom_electrode_set = set(int(v) for v in np.asarray(bottom_electrode_node_ids, dtype=int).ravel())
        if int(t_max_node_id) in top_electrode_set:
            t_max_region = "top_electrode"
        elif int(t_max_node_id) in bottom_electrode_set:
            t_max_region = "bottom_electrode"
        elif t_max_coord[2] >= z_max - electrode_tol_z:
            t_max_region = "top_cap_non_evap"
        elif t_max_coord[2] <= z_min + electrode_tol_z:
            t_max_region = "bottom_cap_non_evap"
        else:
            t_max_region = "device_interior_or_side"
        global_max_is_non_evap_cap = t_max_region in {
            "top_electrode",
            "bottom_electrode",
            "top_cap_non_evap",
            "bottom_cap_non_evap",
        }
        def _nearest_axis_electrode_temp(electrode_ids):
            ids = np.asarray(electrode_ids, dtype=int).ravel()
            if ids.size == 0:
                return -1, float("nan"), float("nan")
            vals = _lookup_values_by_node_ids(node_ids, temps, ids)
            xyzs = _lookup_values_by_node_ids(node_ids, coords, ids)
            valid = np.isfinite(vals) & np.all(np.isfinite(xyzs), axis=1)
            if not np.any(valid):
                return -1, float("nan"), float("nan")
            ids_valid = ids[valid]
            vals_valid = vals[valid]
            xyzs_valid = xyzs[valid]
            radii = np.hypot(xyzs_valid[:, 0], xyzs_valid[:, 1])
            idx_axis = int(np.argmin(radii))
            return int(ids_valid[idx_axis]), float(vals_valid[idx_axis]), float(radii[idx_axis])

        bottom_axis_node_id, bottom_axis_temp_c, bottom_axis_radius = _nearest_axis_electrode_temp(bottom_electrode_node_ids)
        top_axis_node_id, top_axis_temp_c, top_axis_radius = _nearest_axis_electrode_temp(top_electrode_node_ids)
        top_bottom_axis_delta_c = abs(top_axis_temp_c - bottom_axis_temp_c) if (
            np.isfinite(top_axis_temp_c) and np.isfinite(bottom_axis_temp_c)
        ) else float("nan")
        axis_tie_tol_c = max(0.5, 1.0e-4 * max(abs(t_max), 1.0))
        top_axis_near_max = np.isfinite(top_axis_temp_c) and abs(t_max - top_axis_temp_c) <= axis_tie_tol_c
        bottom_axis_near_max = np.isfinite(bottom_axis_temp_c) and abs(t_max - bottom_axis_temp_c) <= axis_tie_tol_c
        if global_max_is_non_evap_cap and top_axis_near_max and bottom_axis_near_max and top_bottom_axis_delta_c <= axis_tie_tol_c:
            t_max_physical_status = "axisymmetric_centerline_tie_break"
            physical_note = (
                "顶/底轴心温度在容差内同为全局最高，raw节点最高温选到顶部只是数值tie-break；"
                "电压边界只固定VOLT不固定TEMP，不能解读为顶部热源/热点"
            )
            log_level_global = "INFO"
        else:
            t_max_physical_status = "raw_node_location"
            physical_note = "raw节点最高温位置可作为全局温度上限诊断，但不直接作为侧壁蒸发热点"
            log_level_global = "WARN" if global_max_is_non_evap_cap else "INFO"
        log_debug(
            f"{step_info} 全局最高温位置: node={t_max_node_id}, "
            f"xyz=({t_max_coord[0]:.6e},{t_max_coord[1]:.6e},{t_max_coord[2]:.6e}) m, "
            f"r={t_max_radius:.6e} m, z/H={t_max_z_fraction:.4f}, region={t_max_region}, "
            f"physical_status={t_max_physical_status}; "
            f"bottom_axis(node={bottom_axis_node_id}, r={bottom_axis_radius:.3e}m, T={bottom_axis_temp_c:.4f}℃), "
            f"top_axis(node={top_axis_node_id}, r={top_axis_radius:.3e}m, T={top_axis_temp_c:.4f}℃), "
            f"ΔT_axis_ends={top_bottom_axis_delta_c:.6f}℃, tie_tol={axis_tie_tol_c:.4f}℃；"
            f"{physical_note}；顶/底端面不作为蒸发热点",
            log_level_global,
        )
    else:
        t_max_node_id = -1
        t_max_coord = np.array([np.nan, np.nan, np.nan], dtype=float)
        t_max_radius = float("nan")
        t_max_z_fraction = float("nan")
        t_max_region = "unknown"
        global_max_is_non_evap_cap = False
        t_max_physical_status = "unknown"

    hot_zone_z_fraction_mean = float("nan")
    hot_zone_z_fraction_min = float("nan")
    hot_zone_z_fraction_max = float("nan")
    side_t_max = float("nan")
    side_t_max_node_id = -1
    side_t_max_z_fraction = float("nan")
    side_hot_zone_z_fraction_mean = float("nan")
    side_hot_zone_z_fraction_min = float("nan")
    side_hot_zone_z_fraction_max = float("nan")
    side_temp_min = float("nan")
    side_temp_mean = float("nan")
    side_temp_range = float("nan")
    side_temp_uniform_tol = float("nan")
    side_temp_near_uniform = False
    side_hotspot_location_status = "unknown"
    try:
        finite_mask = np.isfinite(temps)
        if temps.size and coords.shape[0] == temps.size and np.count_nonzero(finite_mask) >= 20:
            finite_temps = temps[finite_mask]
            finite_coords = coords[finite_mask]
            hot_cut = float(np.percentile(finite_temps, 99.0))
            hot_mask = finite_temps >= hot_cut
            hot_z_fraction = (finite_coords[hot_mask, 2] - z_min) / max(height, 1e-12)
            if hot_z_fraction.size:
                hot_zone_z_fraction_mean = float(np.mean(hot_z_fraction))
                hot_zone_z_fraction_min = float(np.min(hot_z_fraction))
                hot_zone_z_fraction_max = float(np.max(hot_z_fraction))
                center_offset = abs(hot_zone_z_fraction_mean - 0.5)
                log_debug(
                    f"{step_info} 最高温热区诊断: top1%阈值={hot_cut:.2f}℃, "
                    f"hot_zone_z/H_mean={hot_zone_z_fraction_mean:.4f}, "
                    f"range={hot_zone_z_fraction_min:.4f}-{hot_zone_z_fraction_max:.4f}, "
                    f"center_offset={center_offset:.4f}, RDSF_INCLUDE_CAPS={RDSF_INCLUDE_CAPS}",
                    "INFO" if center_offset <= 0.20 else "WARN",
                )
    except Exception as exc:
        log_debug(f"{step_info} 最高温热区诊断失败: {exc}", "WARN")

    try:
        side_node_ids = np.asarray(geometry_info.get("radiating_node_ids", []), dtype=int)
        if side_node_ids.size and temps.size and coords.shape[0] == temps.size:
            side_temps = _lookup_values_by_node_ids(node_ids, temps, side_node_ids)
            side_coords = _lookup_values_by_node_ids(node_ids, coords, side_node_ids)
            side_finite = np.isfinite(side_temps)
            side_temps = side_temps[side_finite]
            side_coords = side_coords[side_finite]
            side_ids_valid = side_node_ids[side_finite]
            if side_temps.size:
                side_idx = int(np.argmax(side_temps))
                side_t_max = float(side_temps[side_idx])
                side_temp_min = float(np.min(side_temps))
                side_temp_mean = float(np.mean(side_temps))
                side_temp_range = float(side_t_max - side_temp_min)
                side_temp_uniform_tol = _temperature_uniform_tolerance(side_temp_mean)
                side_temp_near_uniform = bool(side_temp_range <= side_temp_uniform_tol)
                side_t_max_node_id = int(side_ids_valid[side_idx])
                raw_side_t_max_z_fraction = float((side_coords[side_idx, 2] - z_min) / max(height, 1e-12))
                side_hot_cut = float(np.percentile(side_temps, 99.0))
                side_hot_mask = side_temps >= side_hot_cut
                side_hot_z = (side_coords[side_hot_mask, 2] - z_min) / max(height, 1e-12)
                raw_side_hot_zone_z_fraction_mean = float(np.mean(side_hot_z))
                raw_side_hot_zone_z_fraction_min = float(np.min(side_hot_z))
                raw_side_hot_zone_z_fraction_max = float(np.max(side_hot_z))
                near_end_fraction = float(np.mean((side_hot_z <= 0.05) | (side_hot_z >= 0.95)))
                side_center_offset = abs(raw_side_hot_zone_z_fraction_mean - 0.5)
                if side_temp_near_uniform:
                    side_hotspot_location_status = "near_uniform_indeterminate"
                    side_t_max_z_fraction = float("nan")
                    side_hot_zone_z_fraction_mean = float("nan")
                    side_hot_zone_z_fraction_min = float("nan")
                    side_hot_zone_z_fraction_max = float("nan")
                    log_level = "WARN"
                    location_note = (
                        f"侧壁温差={side_temp_range:.4f}℃ <= 判定阈值{side_temp_uniform_tol:.4f}℃，"
                        "侧壁热点位置/失效层位置不可物理解读"
                    )
                else:
                    side_hotspot_location_status = "resolved"
                    side_t_max_z_fraction = raw_side_t_max_z_fraction
                    side_hot_zone_z_fraction_mean = raw_side_hot_zone_z_fraction_mean
                    side_hot_zone_z_fraction_min = raw_side_hot_zone_z_fraction_min
                    side_hot_zone_z_fraction_max = raw_side_hot_zone_z_fraction_max
                    log_level = "INFO" if side_center_offset <= 0.20 and near_end_fraction < 0.50 else "WARN"
                    location_note = "侧壁温差足够大，热点位置可作为诊断参考"
                log_debug(
                    f"{step_info} 侧壁热点诊断: side_Tmax={side_t_max:.2f}℃ @ node={side_t_max_node_id}, "
                    f"raw_z/H={raw_side_t_max_z_fraction:.4f}; side_Tmin={side_temp_min:.2f}℃, "
                    f"side_Tmean={side_temp_mean:.2f}℃, side_range={side_temp_range:.4f}℃, "
                    f"uniform_tol={side_temp_uniform_tol:.4f}℃, location_status={side_hotspot_location_status}; "
                    f"top1%阈值={side_hot_cut:.2f}℃, raw_hot_zone_z/H_mean={raw_side_hot_zone_z_fraction_mean:.4f}, "
                    f"raw_range={raw_side_hot_zone_z_fraction_min:.4f}-{raw_side_hot_zone_z_fraction_max:.4f}, "
                    f"near_end_fraction={near_end_fraction:.2f}, center_offset={side_center_offset:.4f}; "
                    f"{location_note}；顶/底端面按硬约束不参与辐射和蒸发",
                    log_level,
                )
    except Exception as exc:
        log_debug(f"{step_info} 侧壁鲁棒热点诊断失败: {exc}", "WARN")

    # 温度场有效性检查：负温或大量室温钉扎节点通常说明 RDSF/约束/单元结果存在异常，不能继续作为寿命代理。
    if not np.all(np.isfinite(temps)):
        raise RuntimeError(f"温度场无效: 存在 NaN/Inf，无法作为寿命代理输入。Tmax={t_max:.2f}℃, Tmin={t_min:.2f}℃")
    cold_pin_count = int(np.count_nonzero(np.abs(temps - T0) <= TEMP_FIELD_COLD_PIN_TOL_C)) if temps.size else 0
    cold_pin_ratio = cold_pin_count / max(int(temps.size), 1)
    if t_min < TEMP_FIELD_MIN_ALLOWED_C:
        raise RuntimeError(
            f"温度场无效: Tmin={t_min:.2f}℃ 低于允许下限 {TEMP_FIELD_MIN_ALLOWED_C:.2f}℃。"
            "这通常表示求解未形成可信热场或存在未参与耦合/约束异常节点；需先修复侧壁RDSF/网格/求解收敛。"
        )
    if t_max > T0 + 100.0 and cold_pin_count > max(3, int(0.001 * temps.size)):
        raise RuntimeError(
            f"温度场无效: 在 Tmax={t_max:.2f}℃ 时仍有 {cold_pin_count}/{temps.size} "
            f"({cold_pin_ratio:.2%}) 个节点精确停留在初始室温 {T0:.2f}℃。"
            "这属于冷钉扎/未耦合节点特征，不能用于寿命代理。"
        )

    temp_status_global = _temperature_limit_status(t_max)
    temp_status_side = _temperature_limit_status(side_t_max)
    if temp_status_global != "within_limit" or temp_status_side != "within_limit":
        log_debug(
            f"{step_info} 温度硬上限诊断: global_status={temp_status_global}, side_status={temp_status_side}, "
            f"Tmax_global={t_max:.2f}℃, Tmax_side={side_t_max:.2f}℃, "
            f"硬上限={TEMPERATURE_FORMAL_LIMIT_C:.0f}℃",
            "WARN",
        )

    # 物理合理性检查：正式模式超过 5000℃ 判定发散；基线对比允许继续后处理以便对比。
    if t_max > 5000.0:
        log_debug(
            f"{step_info} 求解温度发散诊断: Tmax={t_max:.2f}℃, Tmin={t_min:.2f}℃, Tavg={t_avg:.2f}℃",
            "WARN",
        )
        if not allow_overtemp:
            raise RuntimeError(
                f"求解温度发散: Tmax={t_max:.2f}℃，超过物理合理上限 5000℃。"
                f"请检查辐射边界条件是否正确施加。"
            )
        log_debug(f"{step_info} 基线对比允许过温：继续提取诊断结果", "WARN")

    electrical_field_diag = None
    if (not sidecar_power_override_enabled) and device_voltages is not None:
        electrical_field_diag = _reconstruct_electrical_metrics_from_voltage_field(
            geometry_info,
            node_ids,
            temps,
            device_voltages,
            requested_voltage,
        )

    if sidecar_power_override_enabled:
        power = float(sidecar_power_override_w)
        current_sidecar = _safe_float(open_cage_meta.get("current_a_at_100v", float("nan")))
        fixed_v_sidecar = _safe_float(open_cage_meta.get("fixed_voltage_v", 100.0))
        if np.isfinite(current_sidecar) and current_sidecar > 0.0 and np.isfinite(fixed_v_sidecar) and fixed_v_sidecar > 0.0:
            current = float(current_sidecar * requested_voltage / fixed_v_sidecar)
        else:
            current = float(power / requested_voltage) if abs(requested_voltage) > 1e-16 else 0.0
        resistance = float(requested_voltage / current) if abs(current) > 1e-16 else _safe_float(open_cage_meta.get("series_resistance_ohm", float("nan")))
        resistance_est = resistance
        resistance_diag = None
        current_method = "open-cage sidecar串联功率热源"
        log_debug(
            f"{step_info} 电流/功率诊断（{current_method}）: "
            f"P_sidecar={power:.6f} W, I_sidecar={current:.6e} A, R_sidecar={resistance:.6e} Ω, "
            f"V_target={requested_voltage:.4f} V；FE电压场被禁用以规避 union-SDF 导电捷径",
            "WARN",
        )
    elif electrical_field_diag is not None:
        current = float(electrical_field_diag["current_a"])
        resistance = float(electrical_field_diag["resistance_ohm"])
        power = float(electrical_field_diag["joule_power_w"])
        current_method = "节点电压场重构"
        resistance_est = resistance
        resistance_diag = None
        log_debug(
            f"{step_info} 电流/功率诊断（{current_method}）: "
            f"elems={electrical_field_diag['used_element_count']}, "
            f"P_field={power:.6f} W, I=P/V={current:.6e} A, R={resistance:.6e} Ω, "
            f"Jmax={electrical_field_diag['j_max_a_m2']:.6e} A/m², "
            f"Jp95={electrical_field_diag['j_p95_a_m2']:.6e} A/m²",
            "INFO",
        )
        r_sidecar = _safe_float(open_cage_meta.get("series_resistance_ohm", float("nan")))
        p_sidecar = _open_cage_sidecar_target_power_w(open_cage_meta, requested_voltage)
        if bool(geometry_info.get("open_cage_detected", False)) and np.isfinite(r_sidecar) and r_sidecar > 0.0:
            r_ratio = resistance / r_sidecar if np.isfinite(resistance) else float("nan")
            p_ratio = power / p_sidecar if np.isfinite(p_sidecar) and p_sidecar > 0.0 else float("nan")
            if (np.isfinite(r_ratio) and r_ratio < OPEN_CAGE_FE_SHORTCUT_RESISTANCE_RATIO_WARN) or (np.isfinite(p_ratio) and p_ratio > OPEN_CAGE_FE_SHORTCUT_POWER_RATIO_WARN):
                log_debug(
                    f"{step_info} open-cage FE电学拓扑异常: R_FE={resistance:.6e} Ω, R_sidecar={r_sidecar:.6e} Ω, "
                    f"R_ratio={r_ratio:.4f}, P_FE={power:.6f} W, P_sidecar={p_sidecar:.6f} W, P_ratio={p_ratio:.4f}；"
                    "union-SDF 体模型存在导电捷径，本次结果不能作为100V正式电学结果，应启用 sidecar 功率热源保护",
                    "WARN",
                )
    else:
        try:
            # 兜底：用已收敛温度场和体网格做温度相关轴向电阻估算。
            current = None
            current_method = "未知"
            resistance_diag = _estimate_axial_resistance_from_temperature_slices(
                geometry_info,
                node_ids,
                temps,
                n_slices=80,
            )
            if resistance_diag is not None:
                resistance_est = float(resistance_diag["resistance"])
                current = voltage / resistance_est if resistance_est > 0.0 else 0.0
                current_method = "温度场切片电阻估算"
                log_debug(
                    f"{step_info} 电流/功率诊断（{current_method}）: "
                    f"method_detail={resistance_diag.get('method_detail', 'tetra_volume_slices')}, "
                    f"slices={resistance_diag['n_slices']}, elems={resistance_diag['used_element_count']}, "
                    f"T_slice_range={resistance_diag['temp_min']:.1f}-{resistance_diag['temp_max']:.1f}℃, "
                    f"A_slice_range={resistance_diag['area_min']:.4e}-{resistance_diag['area_max']:.4e} m², "
                    f"R_est={resistance_est:.6e} Ω, I={current:.6e} A",
                    "INFO",
                )
            else:
                rho_at_temp = rho_e(t_avg)
                resistance_est = rho_at_temp * height / max(reference_area, 1e-12)
                current = voltage / resistance_est if resistance_est > 0.0 else 0.0
                current_method = "欧姆定律Tavg兜底估算"
                log_debug(
                    f"{step_info} 电流/功率诊断降级（{current_method}）: "
                    f"rho(Tavg)={rho_at_temp:.6e} Ω·m, R_est={resistance_est:.6e} Ω, I={current:.6e} A",
                    "WARN",
                )
            mapdl.allsel()
        except Exception as exc:
            log_debug(f"{step_info} 电流/功率诊断异常: {exc}", "WARN")
            rho_at_temp = rho_e(t_avg)
            resistance_est = rho_at_temp * height / max(reference_area, 1e-12)
            current = voltage / resistance_est if resistance_est > 0.0 else 0.0
            current_method = "异常后Tavg兜底估算"
        resistance = float(voltage / current) if abs(current) > 1e-16 else float(resistance_est)
        power = float(voltage * current)

    electrode_conduction_links = []
    electrode_heat_loss_w = 0.0
    for link_info in geometry_info.get("implicit_electrode_conduction_links", []):
        link_copy = dict(link_info)
        rep_nid = int(link_copy.get("representative_node_id", -1))
        rep_temp = float(_lookup_values_by_node_ids(node_ids, temps, [rep_nid])[0]) if rep_nid > 0 else float("nan")
        g_link = float(link_copy.get("conductance_w_per_k", 0.0))
        anchor_temp = float(link_copy.get("anchor_temp_c", IMPLICIT_ELECTRODE_ANCHOR_TEMP_C))
        q_link = g_link * (rep_temp - anchor_temp) if np.isfinite(rep_temp) and np.isfinite(g_link) else float("nan")
        link_copy["representative_temp_c"] = float(rep_temp)
        link_copy["heat_loss_w"] = float(q_link)
        electrode_conduction_links.append(link_copy)
        if np.isfinite(q_link):
            electrode_heat_loss_w += float(q_link)
    electrode_g_total = float(sum(item.get("conductance_w_per_k", 0.0) for item in electrode_conduction_links))
    if electrode_conduction_links:
        log_debug(
            f"{step_info} 隐式电极导热功率诊断: Q_electrode={electrode_heat_loss_w:.6f} W, "
            f"G_total={electrode_g_total:.6e} W/K, links={len(electrode_conduction_links)}；"
            "正值表示热量经隐式固体电极热阻流向远端热锚",
            "INFO",
        )

    log_debug(f"{step_info} 后处理卡点诊断: 准备提取最大温度梯度", "INFO")
    tg_max = extract_max_temperature_gradient(mapdl, step_info=step_info)
    log_debug(f"{step_info} 后处理卡点诊断: 最大温度梯度提取完成，准备提取最大电流密度", "INFO")
    if electrical_field_diag is not None:
        j_max = float(electrical_field_diag["j_max_a_m2"])
        log_debug(
            f"{step_info} 最大电流密度由节点电压场重构得到，跳过MAPDL J后处理避免卡顿: "
            f"Jmax={j_max:.6e} A/m²",
            "INFO",
        )
    elif mode == "radiosity":
        j_max = None
        log_debug(f"{step_info} 后处理卡点诊断: Radiosity 路径未获得节点电压场，j_max=None，后续仅输出 J_avg 估算", "WARN")
    else:
        j_max = extract_max_current_density(mapdl, step_info=step_info)
    steady_history_diag = _extract_steady_platform_history(mapdl, geometry_info, step_info=step_info, reference_temps=temps)
    steady_platform_diag = _evaluate_steady_platform(steady_history_diag, power_balance_status="thermal_only")
    log_debug(
        f"{step_info} 瞬态稳态平台诊断: status={steady_platform_diag.get('status', 'unknown')}, "
        f"samples={steady_platform_diag.get('sample_count', 0)}, "
        f"window={steady_platform_diag.get('window_start_s', float('nan')):.3g}-"
        f"{steady_platform_diag.get('window_end_s', float('nan')):.3g}s, "
        f"Tmax_slope={steady_platform_diag.get('tmax_slope_c_per_s', float('nan')):.4g} ℃/s, "
        f"Tavg_slope={steady_platform_diag.get('tavg_slope_c_per_s', float('nan')):.4g} ℃/s, "
        f"side_Tmax_slope={steady_platform_diag.get('side_tmax_slope_c_per_s', float('nan')):.4g} ℃/s; "
        f"{steady_platform_diag.get('reason', '')}",
        "INFO" if steady_platform_diag.get("status") in {"steady_confirmed", "quasi_steady"} else "WARN",
    )

    log_debug(f"{step_info} 后处理卡点诊断: 最大电流密度提取完成，准备最终 FINISH", "INFO")
    try:
        mapdl.finish()
        log_debug(f"{step_info} 后处理卡点诊断: 最终 FINISH 完成", "INFO")
    except Exception as exc:
        log_debug(f"{step_info} 最终 FINISH 跳过: MAPDL 已不可用或已退出 ({exc})", "WARN")

    # 【诊断日志】本步求解结果汇总
    p_elec_log_name = "P_elec" if electrical_field_diag is not None else "P_elec_est"
    log_debug(
        f"{step_info} 求解结果汇总: Tmax={t_max:.2f}℃, Tavg={t_avg:.2f}℃, "
        f"V_target={requested_voltage:.4f}V, V_FE={electrical_bc_voltage:.4f}V, I={current:.6e}A, R={resistance:.6e}Ω, "
        f"{p_elec_log_name}={power:.6f}W, Q_electrode={electrode_heat_loss_w:.6f}W ({current_method})",
        "INFO"
    )

    return {
        "node_ids": node_ids,
        "coords": coords,
        "temps": temps,
        "t_max": t_max,
        "t_min": t_min,
        "t_avg": t_avg,
        "t_max_node_id": t_max_node_id,
        "t_max_coord": t_max_coord,
        "t_max_radius": t_max_radius,
        "t_max_z_fraction": t_max_z_fraction,
        "t_max_region": t_max_region,
        "t_max_physical_status": t_max_physical_status,
        "top_axis_temp_c": top_axis_temp_c,
        "bottom_axis_temp_c": bottom_axis_temp_c,
        "top_axis_node_id": int(top_axis_node_id),
        "bottom_axis_node_id": int(bottom_axis_node_id),
        "top_bottom_axis_delta_c": top_bottom_axis_delta_c,
        "axis_tie_tol_c": axis_tie_tol_c,
        "global_max_is_non_evap_cap": bool(global_max_is_non_evap_cap),
        "temperature_limit_status_global": temp_status_global,
        "hot_zone_z_fraction_mean": hot_zone_z_fraction_mean,
        "hot_zone_z_fraction_min": hot_zone_z_fraction_min,
        "hot_zone_z_fraction_max": hot_zone_z_fraction_max,
        "side_t_max": side_t_max,
        "side_t_max_node_id": side_t_max_node_id,
        "side_t_max_z_fraction": side_t_max_z_fraction,
        "side_hot_zone_z_fraction_mean": side_hot_zone_z_fraction_mean,
        "side_hot_zone_z_fraction_min": side_hot_zone_z_fraction_min,
        "side_hot_zone_z_fraction_max": side_hot_zone_z_fraction_max,
        "side_temp_min": side_temp_min,
        "side_temp_mean": side_temp_mean,
        "side_temp_range": side_temp_range,
        "side_temp_uniform_tol": side_temp_uniform_tol,
        "side_temp_near_uniform": bool(side_temp_near_uniform),
        "side_hotspot_location_status": side_hotspot_location_status,
        "temperature_limit_status_side": temp_status_side,
        "cold_pin_count": cold_pin_count,
        "cold_pin_ratio": cold_pin_ratio,
        "current": float(current),
        "current_method": current_method,
        "requested_voltage": float(requested_voltage),
        "electrical_boundary_voltage": float(electrical_bc_voltage),
        "thermal_only_device": bool(thermal_only_device),
        "rdsf_validation_sampled_faces": bool(rdsf_validation_sampled_faces),
        "rdsf_validation_hold_skipped": bool(geometry_info.get("rdsf_validation_hold_skipped", False)),
        "rdsf_validation_hold_skip_reason": str(geometry_info.get("rdsf_validation_hold_skip_reason", "")),
        "open_cage_sidecar_power_override_enabled": bool(sidecar_power_override_enabled),
        "open_cage_sidecar_power_target_w": float(sidecar_power_override_w),
        "power": power,
        "power_source": current_method,
        "power_is_reconstructed": bool(electrical_field_diag is not None),
        "resistance": resistance,
        "electrical_field_diag": electrical_field_diag or {},
        "electrical_field_available": bool(electrical_field_diag is not None),
        "radiosity_net_heat_flow_available": False,
        "steady_history_diag": steady_history_diag,
        "steady_platform_diag": steady_platform_diag,
        "implicit_electrode_conduction_enabled": bool(IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK),
        "implicit_electrode_conduction_links": electrode_conduction_links,
        "implicit_electrode_conductance_total_w_per_k": electrode_g_total,
        "implicit_electrode_anchor_temp_c": float(IMPLICIT_ELECTRODE_ANCHOR_TEMP_C),
        "implicit_electrode_heat_loss_w": float(electrode_heat_loss_w),
        "tg_max": tg_max,
        "j_max": j_max,
    }


# ==================== 真实极值提取 ====================
def extract_max_temperature_gradient(mapdl, step_info=""):
    """
    提取最大温度梯度。
    直接从节点温度场计算局部梯度代理。
    说明：POST1 下 NSORT,TG 在当前单元/结果类型组合中不稳定，故不用。
    """
    try:
        mapdl.finish()
        mapdl.post1()
        mapdl.set("LAST")

        mapdl.allsel()
        temps = np.asarray(mapdl.post_processing.nodal_temperature(), dtype=float)
        coords = np.asarray(mapdl.mesh.nodes, dtype=float)

        if temps.size > 0 and coords.shape[0] == temps.size:
            from scipy.spatial import cKDTree

            tree = cKDTree(coords)
            _, indices = tree.query(coords, k=min(6, len(coords)))

            max_grad = 0.0
            for i in range(len(coords)):
                neighbors = np.atleast_1d(indices[i])[1:]
                for j in neighbors:
                    dist = np.linalg.norm(coords[i] - coords[j])
                    if dist > 1e-12:
                        grad = abs(temps[i] - temps[j]) / dist
                        max_grad = max(max_grad, grad)

            if max_grad > 0:
                log_debug(f"{step_info} 从节点温度计算得到最大温度梯度 TG_max≈{max_grad:.4e} K/m")
                return max_grad

    except Exception as exc:
        log_debug(f"{step_info} 真实最大温度梯度提取失败: {exc}", "WARN")
    finally:
        try:
            mapdl.allsel()
        except Exception:
            pass
    return None


def extract_max_current_density(mapdl, step_info=""):
    """
    提取最大电流密度。
    直接从节点电流密度计算，或回退到平均值。
    说明：POST1 下 NSORT,J 和 ETABLE,JVAL 在当前单元/结果类型组合中不稳定，故不用。
    """
    try:
        mapdl.finish()
        mapdl.post1()
        mapdl.set("LAST")

        mapdl.allsel()
        try:
            # 尝试从 POST1 提取节点电流密度
            j_vals = mapdl.post_processing.nodal_values("J")
            if j_vals is not None and len(j_vals) > 0:
                max_j = float(np.max(np.abs(j_vals)))
                if np.isfinite(max_j) and max_j > 0:
                    log_debug(f"{step_info} 从节点电流密度计算得到最大电流密度 J_max≈{max_j:.4e} A/m²")
                    return max_j
        except Exception as e1:
            log_debug(f"{step_info} 节点电流密度提取失败: {e1}", "WARN")

    except Exception as exc:
        log_debug(f"{step_info} 真实最大电流密度提取失败: {exc}", "WARN")
    finally:
        try:
            mapdl.allsel()
        except Exception:
            pass
    return None


# ==================== 一阶代理汇总 ====================
def compute_first_order_proxy(
    result, geometry_info, surface_metrics, local_feature_size_m=None
):
    """
    【修正1】改进的一阶寿命代理：基于真实侧表面温度分布积分蒸发。
    
    原始方法（已弃用）：
    - 用 T_max 代表全表面蒸发速率
    - 整个表面都按最高温蒸发
    - 导致寿命严重低估（5.74h vs 59.70h）
    
    改进方法（当前）：
    - 从 surface_metrics 提取侧表面分层温度
    - 对每层按本层温度计算蒸发质量流率
    - 对所有层积分得到总蒸发速率
    - 只统计侧壁蒸发，不计顶底面
    
    【修正2】蒸发率计算必须使用侧壁分层最高温，而不是全局最高温
    - 全局 T_max 可能包含固定顶/底端面或端部数值热点，不代表侧壁真实蒸发
    - 顶/底端面按硬约束不参与辐射和蒸发
    - 分层最高温更准确反映侧壁蒸发强度
    """
    # 【关键修改】先检查是否有分层数据
    stratified_data = surface_metrics.get("stratified_data", {})
    side_temps_layers = stratified_data.get("layer_temps", np.array([]))
    side_areas_layers = stratified_data.get("layer_areas", np.array([]))
    side_radii_layers = stratified_data.get("layer_radii", np.array([]))
    side_thickness_layers = stratified_data.get("layer_thickness", np.array([]))
    failure_layer = -1
    failure_layer_temp = float("nan")
    failure_layer_z = float("nan")
    failure_layer_z_fraction = float("nan")
    failure_feature_size_m = float("nan")
    sdf_feature_size_m = float(local_feature_size_m) if local_feature_size_m is not None else float("nan")
    
    # 【改进】用分层最高温计算蒸发率，而不是全局最高温
    if side_temps_layers.size > 0:
        t_max_for_evap_c = float(np.max(side_temps_layers))  # 侧壁最高温
        log_debug(
            f"【寿命计算】使用分层最高温: T_max_side={t_max_for_evap_c:.2f}℃ "
            f"(全局T_max={result['t_max']:.2f}℃)",
            "INFO"
        )
    else:
        raise RuntimeError(
            "寿命代理硬约束失败：未提取到侧壁分层温度，禁止降级使用全局最高温。"
            "顶/底端面不蒸发，必须先修复侧壁 radiating_triangles / RDSF / 温度场后再计算寿命。"
        )
    
    t_max_for_evap_k = t_max_for_evap_c + ABS0
    y_e_max = float(A_LANG * np.exp(-B_LANG / t_max_for_evap_k))
    v_loss = float(y_e_max / RHO_W)
    
    # 【保留全局 T_max 用于输出显示】
    t_max_c = float(result["t_max"])
    t_max_k = t_max_c + ABS0

    if local_feature_size_m is None:
        l_local_min = float(max(geometry_info["height"], 1e-12))
    else:
        l_local_min = float(local_feature_size_m)

    # 圆柱几何参数
    R0 = 2.5e-3  # 半径 (m)
    H0 = 15e-3   # 高度 (m)
    
    # 【方案 B v4】使用分层失效判定（基于自动计算的局部厚度）
    if side_temps_layers.size > 0 and side_areas_layers.size > 0 and side_thickness_layers.size > 0:
        # 方案 B v4：分层失效判定（基于自动计算的局部厚度）
        # 【改进 v4】层级失效尺度基于自动计算的局部厚度，而非固定的半径
        # 说明：
        # - 从网格自动分析每层的局部厚度（圆环/肋片/凹坑等）
        # - 最薄处最先失效（物理正确）
        # - 完全自动适配 RL 训练结果，无需人工调参
        
        # 【关键】使用自动计算的局部厚度作为失效尺度
        local_feature_sizes_per_layer = side_thickness_layers
        
        failure_result = _compute_stratified_failure_criterion(
            side_temps_layers,
            side_areas_layers,
            side_radii_layers,
            reference_radius=l_local_min,
            failure_shrink_ratio=0.20,
            local_feature_sizes=local_feature_sizes_per_layer,
        )
        
        life_hours_predicted = failure_result["predicted_life_hours"]
        z_layers = np.asarray(stratified_data.get("z_layers", np.array([])), dtype=float)
        failure_layer = int(failure_result.get("failure_layer", -1))
        layer_temp_near_uniform = bool(stratified_data.get("layer_temp_near_uniform", False))
        layer_thickness_near_uniform = bool(stratified_data.get("layer_thickness_near_uniform", False))
        failure_location_status = "resolved"
        if layer_temp_near_uniform and layer_thickness_near_uniform:
            failure_location_status = "near_uniform_indeterminate"
        if 0 <= failure_layer < len(side_temps_layers):
            failure_layer_temp = float(side_temps_layers[failure_layer])
            failure_layer_z = float(z_layers[failure_layer]) if failure_layer < len(z_layers) else float("nan")
            if np.isfinite(failure_layer_z):
                failure_layer_z_fraction = float(
                    (failure_layer_z - geometry_info.get("z_min", 0.0))
                    / max(geometry_info.get("height", 1e-12), 1e-12)
                )
        failure_feature_size_m = float(failure_result.get("failure_feature_size", float("nan")))
        if failure_location_status == "near_uniform_indeterminate":
            failure_layer = -1
            failure_layer_z_fraction = float("nan")
        
        log_debug(
            f"【方案 B v4】分层失效判定（自动厚度分析）: "
            f"n_layers={len(side_temps_layers)}, "
            f"Tmax_side={np.max(side_temps_layers):.2f}℃, "
            f"failure_layer={failure_layer}, location_status={failure_location_status}, "
            f"layer_temp_range={stratified_data.get('layer_temp_range_c', float('nan')):.4f}℃, "
            f"failure_layer_T={failure_layer_temp:.2f}℃, "
            f"failure_layer_z/H={failure_layer_z_fraction:.4f}, "
            f"failure_thickness={failure_result['failure_feature_size']:.4e} m, "
            f"max_v_recession={failure_result['max_v_recession']:.4e} m/s, "
            f"预测寿命={life_hours_predicted:.2f} h"
        )
    else:
        # 降级：无分层数据时，用原来的方法
        side_temps_layers = np.array([])
        side_areas_layers = np.array([])
        life_hours_predicted = None

    # 【降级处理】如果方案 B 没有得到结果，用原来的最热区方法
    if life_hours_predicted is None:
        # 表面积（仅侧面，不计顶底面）
        A_surface = 2 * np.pi * R0 * H0
        
        # 蒸发质量速率 (kg/s)
        dm_dt = y_e_max * A_surface
        
        # 初始质量 (kg)
        V_initial = np.pi * R0**2 * H0
        m_initial = V_initial * RHO_W
        
        # 失效时质量损失（特征尺寸减小 20%）
        dm_failure = 0.20 * m_initial
        
        # 寿命 (秒)
        life_seconds_predicted = (
            dm_failure / dm_dt if dm_dt > 0 else float("inf")
        )
        life_hours_predicted = float(life_seconds_predicted / 3600.0)
        
        log_debug(
            f"【降级】无分层数据，使用侧面积分: "
            f"A_side={A_surface:.4e} m², "
            f"dm_dt={dm_dt:.4e} kg/s, "
            f"预测寿命={life_hours_predicted:.2f} h"
        )

    tg_max = result.get("tg_max")
    j_max = result.get("j_max")
    current_method = result.get("current_method", "未知")
    use_real_tg = tg_max is not None and np.isfinite(tg_max)
    use_real_j = j_max is not None and np.isfinite(j_max)

    j_reference_area = float(geometry_info.get("reference_area", 1e-12))
    if bool(geometry_info.get("open_cage_detected", False)):
        tube_radius_m = _open_cage_tube_radius_m(geometry_info.get("open_cage_metadata", {}))
        if np.isfinite(tube_radius_m) and tube_radius_m > 0.0:
            j_reference_area = float(math.pi * tube_radius_m * tube_radius_m)
    j_avg = float(result["current"] / max(j_reference_area, 1e-12))

    return {
        "t_max_c": t_max_c,
        "t_max_k": t_max_k,
        "t_max_node_id": int(result.get("t_max_node_id", -1)),
        "t_max_coord": np.asarray(result.get("t_max_coord", [np.nan, np.nan, np.nan]), dtype=float),
        "t_max_radius": float(result.get("t_max_radius", np.nan)),
        "t_max_z_fraction": float(result.get("t_max_z_fraction", np.nan)),
        "t_max_region": str(result.get("t_max_region", "unknown")),
        "t_max_physical_status": str(result.get("t_max_physical_status", "unknown")),
        "top_axis_temp_c": float(result.get("top_axis_temp_c", np.nan)),
        "bottom_axis_temp_c": float(result.get("bottom_axis_temp_c", np.nan)),
        "top_bottom_axis_delta_c": float(result.get("top_bottom_axis_delta_c", np.nan)),
        "global_max_is_non_evap_cap": bool(result.get("global_max_is_non_evap_cap", False)),
        "side_temp_near_uniform": bool(surface_metrics.get("side_temp_near_uniform", False)),
        "side_temp_range_c": float(surface_metrics.get("side_temp_range_c", np.nan)),
        "side_temp_uniform_tol_c": float(surface_metrics.get("side_temp_uniform_tol_c", np.nan)),
        "failure_location_status": failure_location_status if 'failure_location_status' in locals() else "unknown",
        "y_e_max": y_e_max,
        "v_loss": v_loss,
        "l_local_min_m": l_local_min,
        "sdf_feature_size_m": sdf_feature_size_m,
        "failure_feature_size_m": failure_feature_size_m,
        "life_hours_predicted": life_hours_predicted,
        "failure_layer": failure_layer,
        "failure_layer_temp_c": failure_layer_temp,
        "failure_layer_z_m": failure_layer_z,
        "failure_layer_z_fraction": failure_layer_z_fraction,
        "joule_power": float(result["power"]),
        "current": float(result.get("current", float("nan"))),
        "current_method": current_method,
        "power_source": str(result.get("power_source", current_method)),
        "power_is_reconstructed": bool(result.get("power_is_reconstructed", False)),
        "rad_total": float(surface_metrics["rad_total"]),
        "rad_0_3um": float(surface_metrics["rad_0_3um"]),
        "radiosity_net_heat_flow_available": False,
        "sigma_t": float(surface_metrics["sigma_t"]),
        "surface_sigma_t_c": float(surface_metrics["sigma_t"]),
        "grad_t_proxy": float(surface_metrics["grad_t_proxy"]),
        "tg_max": float(tg_max) if use_real_tg else None,
        "grad_metric_name": "TG_max_real" if use_real_tg else "grad_t_proxy",
        "grad_metric_value": float(tg_max)
        if use_real_tg
        else float(surface_metrics["grad_t_proxy"]),
        "j_avg": j_avg,
        "j_avg_reference_area_m2": float(j_reference_area),
        "j_max": float(j_max) if use_real_j else None,
        "j_metric_name": "J_max_reconstructed" if (use_real_j and bool(result.get("electrical_field_available", False))) else ("J_max_real" if use_real_j else "J_avg"),
        "j_metric_value": float(j_max) if use_real_j else j_avg,
        "resistance": float(result["resistance"]),
        "electrical_field_available": bool(result.get("electrical_field_available", False)),
        "electrical_field_diag": dict(result.get("electrical_field_diag", {}) or {}),
    }


# ==================== 主程序 ====================
def main():
    import time
    
    _maybe_chdir_to_script_dir_for_final_design()
    print("=" * 80)
    geometry_label = "final_design外部构型" if _is_final_design_geometry() else "统一3D SDF"
    print(f"FirstOrderLifeProxy: {'多步爬升续接' if MULTI_STEP_MODE else '单次瞬态逼近稳态'} + 一阶寿命代理 ({geometry_label} / {MESH_ELEMENT_ORDER} 体网格)")
    print("=" * 80)
    if MULTI_STEP_MODE:
        print(f"爬升目标电压: {VOLTAGE_STEPS[-1]:.4f}V")
        print(f"爬升终点温度: {TEMP_STEPS[-1]:.2f}℃")
        print(f"爬升步数: {len(VOLTAGE_STEPS)}")
    else:
        print(f"目标电压: {DIAGNOSTIC_VOLTAGE if DIAGNOSTIC_MODE else FIXED_VOLTAGE:.4f}V")
        print(
            f"初始温度: {DIAGNOSTIC_INIT_TEMP if DIAGNOSTIC_MODE else INITIAL_SOLVE_TEMP:.2f}℃"
        )
    print(f"辐射模式: {RADIATION_MODE}")
    if DIAGNOSTIC_MODE:
        print("【诊断模式已启用】")

    mesh_file = "proxy_step0.inp"
    mapdl = None
    
    # 性能计时
    t_start = time.time()
    t_mesh_start = None
    t_mesh_end = None 
    t_solve_start = None
    t_solve_end = None

    try:
        sdf_matrix, origin, spacing = build_sdf_geometry()
        local_feature_size = LOCAL_FEATURE_SIZE_M
        if local_feature_size is None and not _is_final_design_geometry():
            local_feature_size = compute_local_feature_size_from_sdf(
                sdf_matrix, spacing
            )

        mesh_stage_title = "【生成 final_design.stl/step 外部构型体网格】" if _is_final_design_geometry() else "【生成 3D SDF Marching Cubes 光滑表面网格】"
        print(f"\n{mesh_stage_title}")
        t_mesh_start = time.time()
        geometry_info = sdf_to_ansys_mesh(
            sdf_matrix,
            origin,
            spacing,
            mesh_file,
            max_surface_triangles=MAX_SURFACE_TRIANGLES,
        )
        t_mesh_end = time.time()
        print(
            f"网格生成成功: {geometry_info['n_nodes']} 节点, {geometry_info['n_elems']} 单元, "
            f"高度={geometry_info['height'] * 1e3:.3f} mm, 表面三角面={geometry_info['surface_triangle_count']}"
        )
        mesh_size_diag = geometry_info.get("mesh_size_diag", {}) if isinstance(geometry_info, dict) else {}
        if mesh_size_diag:
            print(
                f"  网格尺寸: mode={mesh_size_diag.get('mesh_size_mode', 'unknown')}, "
                f"hmin={float(mesh_size_diag.get('mesh_size_min_m', float('nan'))) * 1e3:.4f} mm, "
                f"hmax={float(mesh_size_diag.get('mesh_size_max_m', float('nan'))) * 1e3:.4f} mm"
            )
        if local_feature_size is None and bool(geometry_info.get("open_cage_detected", False)):
            tube_radius_m = _open_cage_tube_radius_m(geometry_info.get("open_cage_metadata", {}))
            if np.isfinite(tube_radius_m) and tube_radius_m > 0.0:
                local_feature_size = float(tube_radius_m)
                print(f"  open-cage 特征尺度: 使用 sidecar 管半径 {local_feature_size * 1e3:.4f} mm")
        print(f"  网格生成耗时: {t_mesh_end - t_mesh_start:.2f} 秒")

        print("\n【启动 ANSYS】")
        mapdl = launch_mapdl_robust(nproc=1, ram=4096)
        print(f"成功，工作目录: {getattr(mapdl, 'directory', 'N/A')}")

        print("\n【执行求解】")
        
        # 多步爬升模式
        if MULTI_STEP_MODE:
            print("【多步爬升续接模式已启用】")
            print(f"爬升序列: {len(VOLTAGE_STEPS)} 步")
            print(f"  电压: {VOLTAGE_STEPS}")
            print(f"  初温: {TEMP_STEPS}")
            
            result = None
            initial_field = None
            step_results = []
            
            for step_idx, (voltage, init_temp) in enumerate(zip(VOLTAGE_STEPS, TEMP_STEPS)):
                step_num = step_idx + 1
                print(f"\n【第 {step_num}/{len(VOLTAGE_STEPS)} 步】电压={voltage:.2f}V, 初温={init_temp:.0f}℃")
                
                t_solve_start = time.time()
                try:
                    result = solve_step(
                        mapdl,
                        mesh_file,
                        geometry_info,
                        voltage,
                        step_info=f"Proxy-Step{step_num}",
                        initial_temp=init_temp,
                        initial_field=None,  # 瞬态模式下每步都从冷启动，不续接前一步
                    )
                    t_solve_end = time.time()
                    
                    # 【修复】正确提取结果字典中的键名
                    # solve_step() 返回的字典键是: "temps", "coords", "t_max" 等
                    t_max = float(result.get("t_max", init_temp))
                    print(f"  ✓ 收敛 (耗时 {t_solve_end - t_solve_start:.1f}s, Tmax={t_max:.0f}℃)")
                    
                    # 【修复】不再续接温度场（瞬态每步冷启动）
                    # 但保存本步结果用于后续分析
                    coords = np.asarray(result.get("coords", []))
                    temps = np.asarray(result.get("temps", []))
                    
                    step_results.append({
                        "step": step_num,
                        "voltage": voltage,
                        "init_temp": init_temp,
                        "t_max": t_max,
                        "status": "converged"
                    })
                    
                except Exception as e:
                    t_solve_end = time.time()
                    error_msg = str(e)[:100]
                    print(f"  ✗ 发散 (耗时 {t_solve_end - t_solve_start:.1f}s)")
                    print(f"    错误: {error_msg}")
                    
                    step_results.append({
                        "step": step_num,
                        "voltage": voltage,
                        "init_temp": init_temp,
                        "t_max": None,
                        "status": "diverged"
                    })
                    
                    # 发散后停止爬升
                    print(f"\n【爬升停止】在第 {step_num} 步发散，无法继续")
                    break
            
            # 爬升汇总
            print("\n" + "=" * 80)
            print("多步爬升汇总")
            print("=" * 80)
            print(f"{'步数':<6} {'电压(V)':<12} {'初温(℃)':<12} {'Tmax(℃)':<12} {'状态':<12}")
            print("-" * 80)
            for sr in step_results:
                t_max_str = f"{sr['t_max']:.0f}" if sr['t_max'] is not None else "N/A"
                print(f"{sr['step']:<6} {sr['voltage']:<12.2f} {sr['init_temp']:<12.0f} {t_max_str:<12} {sr['status']:<12}")
            
            # 用最后一个收敛的结果作为最终结果
            if result is None:
                raise RuntimeError("所有步骤都发散，无法获得有效结果")
        
        else:
            # 单次瞬态逼近稳态模式（纯净冷启动，直接验证 0.474V）
            # 默认使用 RDSF 快速瞬态配置，先拿到可诊断温度场；若可信但欠稳态，再单变量加长时间或加密步长。
            print("【单次瞬态逼近稳态模式】（纯净冷启动，RDSF 快速瞬态配置）")
            voltage = DIAGNOSTIC_VOLTAGE if DIAGNOSTIC_MODE else FIXED_VOLTAGE
            baseline_results = []

            if RUN_RADIATION_BASELINE_COMPARISON:
                print("【辐射路径基线对比】none / Radiosity-RDSF")
                result = None
                t_solve_start = time.time()
                for mode in RADIATION_BASELINE_MODES:
                    print(f"  基线求解: mode={mode}, V={voltage:.4f}V, radiation_ref_temp={BASELINE_RADIATION_REF_TEMP:.1f}℃ ...")
                    t_mode_start = time.time()
                    try:
                        mode_result = solve_step(
                            mapdl,
                            mesh_file,
                            geometry_info,
                            voltage,
                            step_info=f"Baseline-{mode}",
                            initial_temp=T0,
                            initial_field=None,
                            radiation_ref_temp=BASELINE_RADIATION_REF_TEMP,
                            radiation_mode=mode,
                            allow_overtemp=ALLOW_OVERTEMP_FOR_BASELINE,
                        )
                        t_mode_end = time.time()
                        baseline_results.append({
                            "mode": mode,
                            "status": "ok",
                            "t_max": float(mode_result.get("t_max", np.nan)),
                            "t_min": float(mode_result.get("t_min", np.nan)),
                            "t_avg": float(mode_result.get("t_avg", np.nan)),
                            "elapsed": t_mode_end - t_mode_start,
                        })
                        print(
                            f"    ✓ mode={mode}: Tmax={mode_result.get('t_max', np.nan):.2f}℃, "
                            f"Tavg={mode_result.get('t_avg', np.nan):.2f}℃, 耗时={t_mode_end - t_mode_start:.1f}s"
                        )
                        result = mode_result
                    except Exception as exc:
                        t_mode_end = time.time()
                        baseline_results.append({
                            "mode": mode,
                            "status": "failed",
                            "error": str(exc)[:200],
                            "elapsed": t_mode_end - t_mode_start,
                        })
                        print(f"    ✗ mode={mode}: 失败，耗时={t_mode_end - t_mode_start:.1f}s，错误={str(exc)[:160]}")
                t_solve_end = time.time()

                print("\n" + "=" * 80)
                print("辐射路径基线对比汇总")
                print("=" * 80)
                print(f"{'mode':<12} {'status':<10} {'Tmax(℃)':<14} {'Tavg(℃)':<14} {'耗时(s)':<10}")
                print("-" * 80)
                for item in baseline_results:
                    if item["status"] == "ok":
                        print(f"{item['mode']:<12} {item['status']:<10} {item['t_max']:<14.2f} {item['t_avg']:<14.2f} {item['elapsed']:<10.1f}")
                    else:
                        print(f"{item['mode']:<12} {item['status']:<10} {'N/A':<14} {'N/A':<14} {item['elapsed']:<10.1f}")

                if result is None:
                    raise RuntimeError("三条辐射路径基线全部失败，无法生成后续代理输出")
            else:
                print(
                    f"  直接求解: mode={RADIATION_MODE}, V={voltage:.4f}V "
                    f"(从 27℃ 纯净冷启动；HEMI={RADIOSITY_SPACE_NODE_FACTOR}, "
                    f"ramp={RDSF_TRANS_RAMP_TIME_S:g}s + hold={RDSF_TRANS_HOLD_TIME_S:g}s)..."
                )
                t_solve_start = time.time()
                result = solve_step(
                    mapdl,
                    mesh_file,
                    geometry_info,
                    voltage,
                    step_info="Proxy-Step1-Direct",
                    initial_temp=T0,
                    initial_field=None,
                    radiation_ref_temp=BASELINE_RADIATION_REF_TEMP,
                    radiation_mode=RADIATION_MODE,
                    allow_overtemp=ALLOW_OVERTEMP_FOR_BASELINE,
                )
                t_solve_end = time.time()
                print(f"  求解耗时: {t_solve_end - t_solve_start:.2f} 秒")

        surface_metrics = evaluate_surface_metrics(result, geometry_info)
        thickness_summary = _summarize_thickness_diagnostics(surface_metrics.get("stratified_data", {}))
        surface_metrics["thickness_summary"] = thickness_summary
        result["thickness_summary"] = thickness_summary
        geometry_info["thickness_summary"] = thickness_summary
        vf_diag = geometry_info.get("radiosity_vf_diag", {}) if isinstance(geometry_info, dict) else {}
        steady_diag = diagnose_steady_power_balance(result, surface_metrics, step_info="主流程", vf_diag=vf_diag)
        result["steady_power_balance_diag"] = steady_diag
        geometry_info["steady_power_balance_diag"] = steady_diag
        proxy = compute_first_order_proxy(
            result,
            geometry_info,
            surface_metrics,
            local_feature_size_m=local_feature_size,
        )
        vf_zero_rows = int(vf_diag.get("zero_row_warning_count", 0) or 0)
        vf_diverging = int(vf_diag.get("diverging_warning_count", 0) or 0)
        vf_recovered_diverging = int(vf_diag.get("recovered_diverging_warning_count", 0) or 0)
        vf_unrecovered_diverging = int(vf_diag.get("unrecovered_diverging_warning_count", vf_diverging) or 0)
        steady_status = str(steady_diag.get("status", "unknown"))
        steady_platform_diag = steady_diag.get("steady_platform_diag", result.get("steady_platform_diag", {}))
        steady_platform_status = str(steady_diag.get("steady_platform_status", steady_platform_diag.get("status", "history_unavailable")))
        thickness_stats = thickness_summary.get("stats", {}) if isinstance(thickness_summary, dict) else {}
        steady_not_passed = steady_status != "passed"
        formal_valid = bool(steady_diag.get("life_proxy_formal_valid", False))
        formal_block_reasons = list(steady_diag.get("formal_block_reasons", []))
        radiation_conditionally_trusted = (RADIATION_MODE == "radiosity") and (not formal_valid)

        print("\n" + "=" * 80)
        print("一阶解析寿命预测法参数")
        print("=" * 80)
        
        # 【改进】显示分层失效模型的关键参数，而不是全局 Tmax
        stratified_data = surface_metrics.get("stratified_data", {})
        side_temps_layers = stratified_data.get("layer_temps", np.array([]))
        
        if side_temps_layers.size > 0:
            # 分层模型已激活
            tmax_side = float(np.max(side_temps_layers))
            print(f"【分层失效模型】")
            print(f"  侧壁最高温度 T_max_side:  {tmax_side:.2f} ℃")
            print(f"  全局最高温度 T_max_global:{proxy['t_max_c']:.2f} ℃")
            print(
                f"  全局最高温位置:           node={proxy['t_max_node_id']}, "
                f"r={proxy['t_max_radius'] * 1e3:.4f} mm, z/H={proxy['t_max_z_fraction']:.4f}, "
                f"region={proxy.get('t_max_region', 'unknown')}, "
                f"physical_status={proxy.get('t_max_physical_status', 'unknown')}"
            )
            print(
                f"  轴心端部温度对称诊断:     bottom={proxy.get('bottom_axis_temp_c', float('nan')):.4f} ℃, "
                f"top={proxy.get('top_axis_temp_c', float('nan')):.4f} ℃, "
                f"ΔT={proxy.get('top_bottom_axis_delta_c', float('nan')):.6f} ℃"
            )
            print(
                f"  侧壁热点位置状态:         {result.get('side_hotspot_location_status', 'unknown')} "
                f"(side_range={float(result.get('side_temp_range', np.nan)):.4f}℃, "
                f"uniform_tol={float(result.get('side_temp_uniform_tol', np.nan)):.4f}℃)"
            )
            print(
                f"  侧壁最高温诊断节点:       node={int(result.get('side_t_max_node_id', -1))}, "
                f"z/H={float(result.get('side_t_max_z_fraction', np.nan)):.4f}, "
                f"top1%热区均值z/H={float(result.get('side_hot_zone_z_fraction_mean', np.nan)):.4f}"
            )
            print("  端部/电极硬约束:          两端电极直径5mm；端面不强制完整圆面；长度15mm；顶底不参与辐射/蒸发")
            print(f"  分层数量:                 {len(side_temps_layers)}")
            print(
                f"  失效控制层:               layer={proxy['failure_layer']}, "
                f"T={proxy['failure_layer_temp_c']:.2f} ℃, z/H={proxy['failure_layer_z_fraction']:.4f}, "
                f"位置状态={proxy.get('failure_location_status', 'unknown')}"
            )
        else:
            # 降级到全局模型
            print(f"【全局模型】")
            print(f"  最高温度 T_max:           {proxy['t_max_c']:.2f} ℃ ({proxy['t_max_k']:.2f} K)")
        
        print(f"\n极限蒸发率 Y_e,max:       {proxy['y_e_max']:.4e} kg/(m^2·s)")
        print(f"几何衰减速度 v_loss:      {proxy['v_loss']:.4e} m/s")
        print(f"SDF估计最小特征尺寸:      {proxy['sdf_feature_size_m'] * 1e3:.4f} mm")
        print(f"失效控制局部厚度:         {proxy['failure_feature_size_m'] * 1e3:.4f} mm")
        print(
            f"局部厚度识别:             source={thickness_summary.get('thickness_source', 'unknown')}, "
            f"median={float(thickness_stats.get('median_m', float('nan'))) * 1e3:.4f} mm, "
            f"geometry={thickness_summary.get('geometry_type', 'unknown')}, "
            f"confidence={float(thickness_summary.get('geometry_confidence', float('nan'))):.3f}"
        )
        print(
            f"瞬态稳态平台:             {steady_platform_status} "
            f"(samples={int(steady_platform_diag.get('sample_count', 0) or 0)}, "
            f"Tmax_slope={float(steady_platform_diag.get('tmax_slope_c_per_s', float('nan'))):.4g} ℃/s, "
            f"side_Tmax_slope={float(steady_platform_diag.get('side_tmax_slope_c_per_s', float('nan'))):.4g} ℃/s)"
        )
        print(
            f"稳态能量闭合:             {steady_status} "
            f"(P_elec={steady_diag.get('p_elec_w', steady_diag.get('p_elec_est_w', float('nan'))):.2f} W, "
            f"source={steady_diag.get('p_elec_source', 'unknown')}, "
            f"P_rad_free_diag={steady_diag.get('p_rad_free_w', float('nan')):.2f} W, "
            f"P_electrode={steady_diag.get('p_electrode_cond_w', float('nan')):.2f} W, "
            f"imbalance={steady_diag.get('power_imbalance_ratio', float('nan')):.1%})"
        )
        life_label = "当前边界内部可信值" if formal_valid else "诊断值_未通过内部可信判据"
        print(f"\n预测寿命 (分层失效法):    {proxy['life_hours_predicted']:.2f} h [{life_label}]")
        print("\n功率诊断参数:")
        sidecar_power_calibrated = bool(result.get("open_cage_sidecar_power_override_enabled", False))
        if sidecar_power_calibrated:
            power_label = "电功率校准 P_elec_sidecar"
        else:
            power_label = "电功率 P_elec" if proxy.get("power_is_reconstructed", False) else "电功率估算 P_elec_est"
        print(f"  {power_label}:    {proxy['joule_power']:.4f} W")
        print(f"  电流 I:                    {proxy.get('current', float('nan')):.6e} A")
        print(f"  电阻 R:                    {proxy.get('resistance', float('nan')):.6e} Ω")
        print(f"  电流/电阻/功率方法:        {proxy.get('current_method', '未知')}")
        print(f"  自由辐射对比 P_rad_free:  {proxy['rad_total']:.4f} W")
        print(f"  隐式电极导热 Q_electrode: {float(result.get('implicit_electrode_heat_loss_w', 0.0)):.4f} W")
        print(f"  0-3um自由辐射对比:        {proxy['rad_0_3um']:.4f} W")
        print("\n初始状态物理参数:")
        print(f"  侧壁/辐射表面温度标准差 σ_T_surface: {proxy['surface_sigma_t_c']:.2f} ℃")
        if proxy["tg_max"] is not None:
            print(f"  真实最大温度梯度 TG_max:  {proxy['tg_max']:.4e} K/m")
        else:
            print(f"  温度梯度代理 grad_T:          {proxy['grad_t_proxy']:.4e} K/m")
        
        print(f"  平均电流密度参考面积:     {proxy.get('j_avg_reference_area_m2', float('nan')):.4e} m²")
        print(f"  平均电流密度 J_avg:       {proxy['j_avg']:.4e} A/m²")
        if proxy["j_max"] is not None:
            j_label = "重构最大电流密度 J_max" if proxy.get("electrical_field_available", False) else "真实最大电流密度 J_max"
            print(f"  {j_label}:   {proxy['j_max']:.4e} A/m²")
            if proxy.get("electrical_field_available", False):
                e_diag = proxy.get("electrical_field_diag", {})
                print(f"  重构95分位电流密度 J95:  {float(e_diag.get('j_p95_a_m2', float('nan'))):.4e} A/m²")
                print(f"  重构RMS电流密度 Jrms:    {float(e_diag.get('j_volume_rms_a_m2', float('nan'))):.4e} A/m²")
        else:
            print("  最大电流密度 J_max:       未提取（节点电压场/J后处理均不可用）")
        
        print("\n【重要说明】")
        if radiation_conditionally_trusted:
            print("  Radiosity/温度场可信度状态：诊断可信，未达到正式寿命排序条件")
            print(f"    - view-factor zero-row warnings:      {vf_zero_rows}")
            print(f"    - radiosity diverging warnings(raw):  {vf_diverging}")
            print(f"    - radiosity diverging recovered:      {vf_recovered_diverging}")
            print(f"    - radiosity diverging unrecovered:    {vf_unrecovered_diverging}")
            print(f"    - steady power balance status:        {steady_status}")
            print(f"    - temperature limit status:      {steady_diag.get('temperature_limit_status', 'unknown')}")
            for reason in formal_block_reasons:
                print(f"    - 内部可信值阻断: {reason}")
        else:
            print("  当前边界条件下可信的物理参数：")
            print("    - 温度场（Tmax, Tavg, TG_max）")
            print("    - 侧壁温度分布；若侧壁近均匀，则热点位置标记为不可判定")
            print("    - 寿命预测（仅基于侧壁分层温度，顶/底不蒸发）")
        print()
        print("  仍需谨慎使用的参数（诊断/估算口径）：")
        print("    - 当前寿命标签表示当前边界内部可信，不等同于赛题100V正式工况值")
        if sidecar_power_calibrated:
            print("    - P_elec / I / R：来自 open-cage sidecar 串联电阻/功率校准；FE实际电压边界为0，不能作为独立电热FE验证")
            print("    - J_avg：按 sidecar 管截面积 πr² 计算平均量；J_max未提取时不代表局部交汇/弯曲处峰值")
        elif proxy.get("electrical_field_available", False):
            print("    - P_elec / I / R / J_max：由求解后的节点VOLT场在Python重构，避免MAPDL J后处理卡顿；比温度切片估算更可信")
        else:
            print("    - P_elec_est / I / R：由温度场切片电阻估算，非MAPDL端面反力直接积分")
            print("    - J_max：未提取，仅有J_avg截面平均量")
        print("    - P_rad_free：自由空间辐射后处理对比，不等同于radiosity腔体净热流")
        
        # 性能统计
        t_total = time.time() - t_start
        print("\n" + "=" * 80)
        print("性能统计")
        print("=" * 80)
        print(f"总耗时:                   {t_total:.2f} 秒")
        if t_mesh_start and t_mesh_end:
            print(f"  - 网格生成:               {t_mesh_end - t_mesh_start:.2f} 秒")
        if t_solve_start and t_solve_end:
            print(f"  - 电热求解:               {t_solve_end - t_solve_start:.2f} 秒")
        print(f"网格规模:                 {geometry_info['n_nodes']} 节点, {geometry_info['n_elems']} 单元")
        print(f"表面三角面:               {geometry_info['surface_triangle_count']} 个")

        with open("first_order_life_proxy.txt", "w", encoding="utf-8") as f:
            f.write("# FirstOrderLifeProxy 单次瞬态逼近稳态一阶寿命代理输出\n")
            f.write("# 模式: final_design外部构型/3D SDF -> STL表面 -> Gmsh 体网格 -> 瞬态求解\n")
            f.write(
                f"# 几何: {geometry_info.get('geometry_source', SAMPLE_GEOMETRY if SDF_MATRIX is None else 'external_sdf')}\n"
            )
            f.write(f"# 表面三角面数: {geometry_info['surface_triangle_count']}\n")
            f.write("# 格式: 参数名,数值\n\n")
            f.write("【几何信息】\n")
            f.write(f"构型来源,{geometry_info.get('geometry_source', 'unknown')}\n")
            volume_diag = geometry_info.get('final_design_volume_diag', {}) if isinstance(geometry_info, dict) else {}
            if volume_diag:
                f.write(f"输入构型体积_m3,{float(volume_diag.get('input_volume_m3', float('nan'))):.10e}\n")
                f.write(f"输入构型体积来源,{volume_diag.get('input_volume_source', 'unknown')}\n")
                f.write(f"原始圆柱参考体积_m3,{float(volume_diag.get('reference_volume_m3', float('nan'))):.10e}\n")
                f.write(f"输入体积相对原始圆柱误差,{float(volume_diag.get('input_volume_rel_err_to_reference', float('nan'))):.10e}\n")
                f.write(f"导入表面体积匹配xy缩放,{float(volume_diag.get('volume_scale_xy', 1.0)):.10e}\n")
                f.write(f"导入表面体积_m3,{float(volume_diag.get('output_surface_volume_m3', float('nan'))):.10e}\n")
                f.write(f"导入表面体积相对原始圆柱误差,{float(volume_diag.get('output_volume_rel_err_to_reference', float('nan'))):.10e}\n")
            f.write(f"节点数,{geometry_info['n_nodes']}\n")
            f.write(f"单元数,{geometry_info['n_elems']}\n")
            f.write(f"表面三角面数,{geometry_info['surface_triangle_count']}\n")
            f.write(f"高度_m,{geometry_info['height']:.10e}\n")
            f.write(f"顶面面积_m2,{geometry_info['top_area']:.10e}\n")
            f.write(f"底面面积_m2,{geometry_info['bottom_area']:.10e}\n")
            f.write(f"参考导电面积_m2,{geometry_info['reference_area']:.10e}\n")
            f.write(f"体网格实体体积_m3,{geometry_info.get('solid_mesh_volume_m3', float('nan')):.10e}\n")
            f.write(f"端面电极半径_m,{geometry_info.get('electrode_radius_m', ELECTRODE_RADIUS_M):.10e}\n")
            f.write(f"端面电极面积上限_m2,{geometry_info.get('electrode_area_m2', ELECTRODE_AREA_M):.10e}\n")
            f.write(f"固定高度_m,{geometry_info.get('fixed_height_m', FIXED_HEIGHT_M):.10e}\n")
            f.write(f"RDSF求解面包含顶底帽面,{int(bool(geometry_info.get('rdsf_includes_caps', False)))}\n")
            f.write(f"RDSF求解三角面数,{len(geometry_info.get('rdsf_triangles', []))}\n")
            f.write(f"侧壁寿命三角面数,{len(geometry_info.get('radiating_triangles', []))}\n")
            f.write("端部/电极硬约束,两端电极为直径5mm圆盘；器件端面不强制完整圆面；顶底不参与辐射/蒸发\n")
            f.write(f"隐式电极等温耦合,{int(bool(IMPLICIT_ELECTRODE_THERMAL_COUPLING))}\n")
            f.write(f"隐式电极导热热阻启用,{int(bool(IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK))}\n")
            active_single_g = float(IMPLICIT_ELECTRODE_CONDUCTANCE_W_PER_K) if bool(IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK) else 0.0
            active_anchor_temp = float(result.get('implicit_electrode_anchor_temp_c', IMPLICIT_ELECTRODE_ANCHOR_TEMP_C)) if bool(IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK) else float('nan')
            f.write(f"隐式电极单端等效热导_W_per_K,{active_single_g:.10e}\n")
            f.write(f"隐式电极总等效热导_W_per_K,{float(result.get('implicit_electrode_conductance_total_w_per_k', 0.0)):.10e}\n")
            f.write(f"隐式电极远端热锚温度_C,{active_anchor_temp:.10f}\n")
            f.write(f"隐式电极导热功率_W,{float(result.get('implicit_electrode_heat_loss_w', 0.0)):.10f}\n")
            f.write("端部热边界报告表述,严格两端无热学作用：电极不作为优化几何显式建模；两端只施加VOLT电压边界；不耦合端面TEMP、不设置端面固定温度、不建立一维等效导热热阻，顶底端面也不参与辐射/蒸发，因此端面热学上按绝热处理。\n")
            f.write("\n【初始稳态极值参数】\n")
            f.write(f"最高温度T_max_C,{proxy['t_max_c']:.6f}\n")
            f.write(f"最高温度T_max_K,{proxy['t_max_k']:.6f}\n")
            f.write(f"最高温节点ID,{proxy['t_max_node_id']}\n")
            f.write(f"最高温半径_m,{proxy['t_max_radius']:.10e}\n")
            f.write(f"最高温高度比例z_over_H,{proxy['t_max_z_fraction']:.10f}\n")
            f.write(f"最高温所在区域,{proxy.get('t_max_region', 'unknown')}\n")
            f.write(f"最高温物理解读状态,{proxy.get('t_max_physical_status', 'unknown')}\n")
            f.write(f"顶部轴心温度_C,{proxy.get('top_axis_temp_c', float('nan')):.10f}\n")
            f.write(f"底部轴心温度_C,{proxy.get('bottom_axis_temp_c', float('nan')):.10f}\n")
            f.write(f"顶底轴心温差_C,{proxy.get('top_bottom_axis_delta_c', float('nan')):.10f}\n")
            f.write(f"最高温是否位于非蒸发端面,{int(bool(proxy.get('global_max_is_non_evap_cap', False)))}\n")
            f.write(f"全局温度硬上限状态,{result.get('temperature_limit_status_global', 'unknown')}\n")
            f.write(f"侧壁温度硬上限状态,{result.get('temperature_limit_status_side', 'unknown')}\n")
            f.write(f"最高温top1pct热区平均高度比例z_over_H,{float(result.get('hot_zone_z_fraction_mean', float('nan'))):.10f}\n")
            f.write(f"最高温top1pct热区最小高度比例z_over_H,{float(result.get('hot_zone_z_fraction_min', float('nan'))):.10f}\n")
            f.write(f"最高温top1pct热区最大高度比例z_over_H,{float(result.get('hot_zone_z_fraction_max', float('nan'))):.10f}\n")
            f.write(f"侧壁最高温_C,{float(result.get('side_t_max', float('nan'))):.6f}\n")
            f.write(f"侧壁最低温_C,{float(result.get('side_temp_min', float('nan'))):.6f}\n")
            f.write(f"侧壁平均温度_C,{float(result.get('side_temp_mean', float('nan'))):.6f}\n")
            f.write(f"侧壁温差_C,{float(result.get('side_temp_range', float('nan'))):.10f}\n")
            f.write(f"侧壁近均匀判定阈值_C,{float(result.get('side_temp_uniform_tol', float('nan'))):.10f}\n")
            f.write(f"侧壁温度近均匀,{int(bool(result.get('side_temp_near_uniform', False)))}\n")
            f.write(f"侧壁热点位置状态,{result.get('side_hotspot_location_status', 'unknown')}\n")
            f.write(f"侧壁最高温节点ID,{int(result.get('side_t_max_node_id', -1))}\n")
            f.write(f"侧壁最高温高度比例z_over_H,{float(result.get('side_t_max_z_fraction', float('nan'))):.10f}\n")
            f.write(f"侧壁top1pct热区平均高度比例z_over_H,{float(result.get('side_hot_zone_z_fraction_mean', float('nan'))):.10f}\n")
            f.write(f"侧壁top1pct热区最小高度比例z_over_H,{float(result.get('side_hot_zone_z_fraction_min', float('nan'))):.10f}\n")
            f.write(f"侧壁top1pct热区最大高度比例z_over_H,{float(result.get('side_hot_zone_z_fraction_max', float('nan'))):.10f}\n")
            f.write(f"冷钉扎节点数,{int(result.get('cold_pin_count', 0))}\n")
            f.write(f"冷钉扎节点比例,{float(result.get('cold_pin_ratio', 0.0)):.10f}\n")
            f.write(f"侧壁分层数量,{len(side_temps_layers) if side_temps_layers.size > 0 else 0}\n")
            f.write(f"侧壁分层温差_C,{float(stratified_data.get('layer_temp_range_c', float('nan'))):.10f}\n")
            f.write(f"侧壁分层温度近均匀,{int(bool(stratified_data.get('layer_temp_near_uniform', False)))}\n")
            f.write(f"失效位置状态,{proxy.get('failure_location_status', 'unknown')}\n")
            f.write(f"失效控制层,{proxy['failure_layer']}\n")
            f.write(f"失效控制层温度_C,{proxy['failure_layer_temp_c']:.6f}\n")
            f.write(f"失效控制层高度比例z_over_H,{proxy['failure_layer_z_fraction']:.10f}\n")
            f.write(f"极限蒸发率Y_e_max_kg_m2_s,{proxy['y_e_max']:.10e}\n")
            f.write(f"几何衰减速度v_loss_m_s,{proxy['v_loss']:.10e}\n")
            f.write(f"SDF估计最小特征尺寸_m,{proxy['sdf_feature_size_m']:.10e}\n")
            f.write(f"失效控制局部厚度_m,{proxy['failure_feature_size_m']:.10e}\n")
            f.write("\n【局部厚度诊断】\n")
            f.write(f"几何类型,{thickness_summary.get('geometry_type', 'unknown')}\n")
            f.write(f"几何分类置信度,{float(thickness_summary.get('geometry_confidence', float('nan'))):.10f}\n")
            f.write(f"局部厚度来源,{thickness_summary.get('thickness_source', 'unknown')}\n")
            f.write(f"surface_ray有效比例,{float(thickness_summary.get('ray_valid_fraction', float('nan'))):.10f}\n")
            f.write(f"局部厚度min_m,{float(thickness_stats.get('min_m', float('nan'))):.10e}\n")
            f.write(f"局部厚度p5_m,{float(thickness_stats.get('p5_m', float('nan'))):.10e}\n")
            f.write(f"局部厚度median_m,{float(thickness_stats.get('median_m', float('nan'))):.10e}\n")
            f.write(f"局部厚度p95_m,{float(thickness_stats.get('p95_m', float('nan'))):.10e}\n")
            f.write(f"局部厚度max_m,{float(thickness_stats.get('max_m', float('nan'))):.10e}\n")
            f.write("\n【一阶寿命预测】\n")
            f.write(f"一阶预测寿命h,{proxy['life_hours_predicted']:.10f}\n")
            f.write(f"一阶预测寿命可信状态,{life_label}\n")
            f.write("\n【瞬态稳态平台诊断】\n")
            f.write(f"稳态平台状态,{steady_platform_status}\n")
            f.write(f"稳态平台样本数,{int(steady_platform_diag.get('sample_count', 0) or 0)}\n")
            f.write(f"稳态平台窗口起点_s,{float(steady_platform_diag.get('window_start_s', float('nan'))):.10f}\n")
            f.write(f"稳态平台窗口终点_s,{float(steady_platform_diag.get('window_end_s', float('nan'))):.10f}\n")
            f.write(f"稳态平台Tmax_delta_C,{float(steady_platform_diag.get('tmax_delta_c', float('nan'))):.10f}\n")
            f.write(f"稳态平台Tavg_delta_C,{float(steady_platform_diag.get('tavg_delta_c', float('nan'))):.10f}\n")
            f.write(f"稳态平台side_Tmax_delta_C,{float(steady_platform_diag.get('side_tmax_delta_c', float('nan'))):.10f}\n")
            f.write(f"稳态平台Tmax_slope_C_per_s,{float(steady_platform_diag.get('tmax_slope_c_per_s', float('nan'))):.10e}\n")
            f.write(f"稳态平台Tavg_slope_C_per_s,{float(steady_platform_diag.get('tavg_slope_c_per_s', float('nan'))):.10e}\n")
            f.write(f"稳态平台side_Tmax_slope_C_per_s,{float(steady_platform_diag.get('side_tmax_slope_c_per_s', float('nan'))):.10e}\n")
            f.write(f"稳态平台confirmed阈值_C_per_s,{float(steady_platform_diag.get('confirmed_slope_threshold_c_per_s', float('nan'))):.10e}\n")
            f.write(f"稳态平台quasi阈值_C_per_s,{float(steady_platform_diag.get('quasi_slope_threshold_c_per_s', float('nan'))):.10e}\n")
            f.write(f"稳态平台判定说明,{steady_platform_diag.get('reason', 'unknown')}\n")
            f.write("\n【Radiosity可信度诊断】\n")
            if RADIATION_MODE == "radiosity":
                if radiation_conditionally_trusted:
                    trust_text = '诊断可信_未达内部可信判据'
                elif vf_recovered_diverging > 0:
                    trust_text = '当前边界内部可信_首子步diverging已恢复'
                else:
                    trust_text = '当前边界内部可信_无radiosity警告且稳态/温度判据通过'
                f.write(f"可信度状态,{trust_text}\n")
                f.write(f"view_factor_zero_row_warnings,{vf_zero_rows}\n")
                f.write(f"radiosity_diverging_warnings_raw,{vf_diverging}\n")
                f.write(f"radiosity_diverging_warnings_recovered,{vf_recovered_diverging}\n")
                f.write(f"radiosity_diverging_warnings_unrecovered,{vf_unrecovered_diverging}\n")
                f.write(f"稳态能量闭合状态,{steady_status}\n")
                f.write(f"稳态能量闭合_P_elec_W,{steady_diag.get('p_elec_w', steady_diag.get('p_elec_est_w', float('nan'))):.10f}\n")
                f.write(f"稳态能量闭合_P_elec来源,{steady_diag.get('p_elec_source', 'unknown')}\n")
                f.write(f"稳态能量闭合_P_rad_free_diag_W,{steady_diag.get('p_rad_free_w', float('nan')):.10f}\n")
                f.write(f"稳态能量闭合_P_rad来源,{steady_diag.get('p_rad_source', 'unknown')}\n")
                f.write(f"radiosity净热流直接提取可用,{int(bool(steady_diag.get('radiosity_net_heat_flow_available', False)))}\n")
                f.write(f"稳态能量闭合_P_electrode_cond_W,{steady_diag.get('p_electrode_cond_w', float('nan')):.10f}\n")
                f.write(f"稳态能量闭合_P_total_loss_W,{steady_diag.get('p_total_loss_w', float('nan')):.10f}\n")
                f.write(f"稳态能量闭合_功率残差_W,{steady_diag.get('power_residual_w', float('nan')):.10f}\n")
                f.write(f"稳态能量闭合_不闭合比例,{steady_diag.get('power_imbalance_ratio', float('nan')):.10f}\n")
                f.write(f"稳态能量闭合_warn阈值,{steady_diag.get('warn_ratio', float('nan')):.10f}\n")
                f.write(f"稳态能量闭合_fail阈值,{steady_diag.get('fail_ratio', float('nan')):.10f}\n")
                f.write(f"寿命代理当前边界内部可信,{int(bool(steady_diag.get('life_proxy_formal_valid', False)))}\n")
                f.write(f"内部可信值阻断原因,{'；'.join(formal_block_reasons) if formal_block_reasons else '无'}\n")
                if radiation_conditionally_trusted:
                    f.write("报告标注,radiosity或温度/稳态判据未完全通过；温度场可作诊断，寿命不能作为正式排序结果\n")
            else:
                f.write("可信度状态,非radiosity路径\n")
            f.write("\n【功率诊断参数】\n")
            f.write(f"电功率报告口径,{'sidecar校准功率_P_elec_sidecar' if sidecar_power_calibrated else ('节点电压场重构_P_elec' if proxy.get('power_is_reconstructed', False) else '温度切片估算_P_elec_est')}\n")
            f.write(f"电功率P_elec_W,{proxy['joule_power']:.10f}\n")
            f.write(f"目标电压V_target_V,{float(result.get('requested_voltage', float('nan'))):.10f}\n")
            f.write(f"FE实际电压边界V_FE_V,{float(result.get('electrical_boundary_voltage', float('nan'))):.10f}\n")
            f.write(f"open_cage_sidecar功率热源启用,{int(bool(result.get('open_cage_sidecar_power_override_enabled', False)))}\n")
            f.write(f"open_cage_sidecar目标功率_W,{float(result.get('open_cage_sidecar_power_target_w', float('nan'))):.10f}\n")
            f.write(f"低RDSF抽样面验证,{int(bool(result.get('rdsf_validation_sampled_faces', False)))}\n")
            f.write(f"低RDSF验证hold跳过,{int(bool(result.get('rdsf_validation_hold_skipped', False)))}\n")
            f.write(f"低RDSF验证hold跳过原因,{result.get('rdsf_validation_hold_skip_reason', '')}\n")
            f.write(f"电功率来源,{proxy.get('power_source', proxy.get('current_method', '未知'))}\n")
            f.write(f"电流I_A,{proxy.get('current', float('nan')):.10e}\n")
            f.write(f"电阻R_ohm,{proxy.get('resistance', float('nan')):.10e}\n")
            f.write(f"电流电阻方法,{proxy.get('current_method', '未知')}\n")
            f.write(f"节点电压场重构可用,{int(bool(proxy.get('electrical_field_available', False)))}\n")
            if proxy.get("electrical_field_available", False):
                e_diag = proxy.get("electrical_field_diag", {})
                f.write(f"电压场重构单元数,{int(e_diag.get('used_element_count', 0))}\n")
                f.write(f"电压场重构P_elec_W,{float(e_diag.get('joule_power_w', float('nan'))):.10f}\n")
                f.write(f"电压场重构I_A,{float(e_diag.get('current_a', float('nan'))):.10e}\n")
                f.write(f"电压场重构R_ohm,{float(e_diag.get('resistance_ohm', float('nan'))):.10e}\n")
                f.write(f"电压场重构Vspan_V,{float(e_diag.get('voltage_span_v', float('nan'))):.10e}\n")
                f.write(f"电压场重构Jmax_A_m2,{float(e_diag.get('j_max_a_m2', float('nan'))):.10e}\n")
                f.write(f"电压场重构J95_A_m2,{float(e_diag.get('j_p95_a_m2', float('nan'))):.10e}\n")
                f.write(f"电压场重构Jrms_A_m2,{float(e_diag.get('j_volume_rms_a_m2', float('nan'))):.10e}\n")
                f.write(f"电压场重构单元温度最小_C,{float(e_diag.get('elem_temp_min_c', float('nan'))):.10f}\n")
                f.write(f"电压场重构单元温度最大_C,{float(e_diag.get('elem_temp_max_c', float('nan'))):.10f}\n")
            f.write(f"自由辐射对比功率P_rad_free_diag_W,{proxy['rad_total']:.10f}\n")
            f.write("自由辐射对比说明,该值为侧壁自由空间辐射后处理诊断，不等同于MAPDL radiosity腔体净热流\n")
            f.write(f"隐式电极导热功率Q_electrode_W,{float(result.get('implicit_electrode_heat_loss_w', 0.0)):.10f}\n")
            f.write(f"0_3um自由辐射对比功率W,{proxy['rad_0_3um']:.10f}\n")
            f.write("\n【初始状态物理参数】\n")
            f.write(f"侧壁辐射表面温度标准差sigma_T_surface_C,{proxy['surface_sigma_t_c']:.10f}\n")
            if proxy["tg_max"] is not None:
                f.write(f"真实最大温度梯度TG_max_K_m,{proxy['tg_max']:.10e}\n")
            else:
                f.write(f"温度梯度代理grad_t_proxy_K_m,{proxy['grad_t_proxy']:.10e}\n")
            f.write(f"平均电流密度参考面积_m2,{proxy.get('j_avg_reference_area_m2', float('nan')):.10e}\n")
            f.write(f"平均电流密度J_avg_A_m2,{proxy['j_avg']:.10e}\n")
            if proxy["j_max"] is not None:
                label = "重构最大电流密度J_max_A_m2" if proxy.get("electrical_field_available", False) else "真实最大电流密度J_max_A_m2"
                f.write(f"{label},{proxy['j_max']:.10e}\n")
            else:
                f.write("真实最大电流密度J_max_A_m2,未提取_节点电压场与MAPDL_J后处理均不可用\n")
            f.write(f"初始电阻Ohm,{proxy['resistance']:.10f}\n")
            f.write("\n【性能统计】\n")
            f.write(f"总耗时_秒,{t_total:.2f}\n")
            if t_mesh_start and t_mesh_end:
                f.write(f"网格生成耗时_秒,{t_mesh_end - t_mesh_start:.2f}\n")
            if t_solve_start and t_solve_end:
                f.write(f"电热求解耗时_秒,{t_solve_end - t_solve_start:.2f}\n")
        print("\n结果已保存到 first_order_life_proxy.txt")
        
        # 【新增】导出完整温度分布
        try:
            # 导出节点坐标和温度
            temp_dist_file = "temperature_distribution.csv"
            with open(temp_dist_file, "w", encoding="utf-8") as f:
                f.write("node_id,x_m,y_m,z_m,temperature_C\n")
                for i, (node_id, coord, temp) in enumerate(zip(result["node_ids"], result["coords"], result["temps"])):
                    f.write(f"{node_id},{coord[0]:.10e},{coord[1]:.10e},{coord[2]:.10e},{temp:.6f}\n")
            print(f"温度分布已导出到 {temp_dist_file} ({len(result['temps'])} 个节点)")
            
            # 导出温度统计信息
            temp_stats_file = "temperature_statistics.txt"
            with open(temp_stats_file, "w", encoding="utf-8") as f:
                f.write("# 温度分布统计\n")
                f.write(f"总节点数,{len(result['temps'])}\n")
                f.write(f"最高温度_C,{result['t_max']:.6f}\n")
                f.write(f"最低温度_C,{result['t_min']:.6f}\n")
                f.write(f"平均温度_C,{result['t_avg']:.6f}\n")
                f.write(f"温度标准差_C,{np.std(result['temps']):.6f}\n")
                f.write(f"温度中位数_C,{np.median(result['temps']):.6f}\n")
                f.write(f"温度四分位数_C,{np.percentile(result['temps'], 25):.6f}\n")
                f.write(f"温度75分位数_C,{np.percentile(result['temps'], 75):.6f}\n")
                f.write(f"温度90分位数_C,{np.percentile(result['temps'], 90):.6f}\n")
                f.write(f"温度95分位数_C,{np.percentile(result['temps'], 95):.6f}\n")
                f.write(f"稳态能量闭合状态,{steady_status}\n")
                f.write(f"稳态能量闭合不闭合比例,{steady_diag.get('power_imbalance_ratio', float('nan')):.10f}\n")
                f.write(f"稳态平台状态,{steady_platform_status}\n")
                f.write(f"稳态平台Tmax_slope_C_per_s,{float(steady_platform_diag.get('tmax_slope_c_per_s', float('nan'))):.10e}\n")
                f.write(f"稳态平台Tavg_slope_C_per_s,{float(steady_platform_diag.get('tavg_slope_c_per_s', float('nan'))):.10e}\n")
                f.write(f"稳态平台side_Tmax_slope_C_per_s,{float(steady_platform_diag.get('side_tmax_slope_c_per_s', float('nan'))):.10e}\n")
                f.write(f"局部厚度来源,{thickness_summary.get('thickness_source', 'unknown')}\n")
                f.write(f"局部厚度median_m,{float(thickness_stats.get('median_m', float('nan'))):.10e}\n")
                f.write(f"全局温度硬上限状态,{result.get('temperature_limit_status_global', 'unknown')}\n")
                f.write(f"侧壁温度硬上限状态,{result.get('temperature_limit_status_side', 'unknown')}\n")
                f.write(f"侧壁温差_C,{float(result.get('side_temp_range', float('nan'))):.10f}\n")
                f.write(f"侧壁热点位置状态,{result.get('side_hotspot_location_status', 'unknown')}\n")
            print(f"温度统计已导出到 {temp_stats_file}")
        except Exception as exc:
            print(f"[警告] 温度分布导出失败: {exc}")

    except Exception as exc:
        print(f"\n[错误: {exc}]")
        import traceback

        traceback.print_exc()
    finally:
        _cleanup_temp_files(mesh_file)
        if mapdl is not None:
            try:
                mapdl.exit()
            except Exception:
                pass

  
if __name__ == "__main__":
    main()
