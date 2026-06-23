#!/usr/bin/env python3
"""
================================================================================
钨发热体电热耦合+蒸发烧蚀仿真（赛题优化版本）
================================================================================

版本说明 / 演进摘要：
1. 初版采用单步重建网格 + MAPDL 电热耦合求解，但曾遇到：
   - meshio/ANSYS CDB 导出兼容问题
   - tetra10 二阶四面体导入失败
   - 冷启动高电压时掉入非物理解分支
   - 过粗网格导致假热点 / 假超温
2. 当前版本改为：
   - Gmsh 生成 tetra10，使用自写 ASCII APDL .inp 网格输入
   - 保持 SOLID227 + 二阶四面体，不再降阶到 tetra4
   - 采用固定电压策略：不做动态控压，直接以预估安全上限电压进行全程退化模拟
   - 固定电压按前序动态控压结果估算，目标是让全过程最高温度尽量逼近 2950~3000℃，并尽量避免超过 3000℃
3. 设计动机：
   - 动态搜压在高温区存在坏分支，容易导致数值跳变和大量重复试探
   - 固定电压策略更稳，更适合先做一条可解释的全程退化基线
   - 后续可用该固定电压结果与解析寿命法做趋势映射比较
4. 当前已解决的问题：
   - mesh 导入失败 / tetra10 不兼容
   - 粗网格过粗导致的数值假解
   - 冷启动直接高电压导致的坏分支
5. 当前仍需关注的问题：
   - 固定电压是基于已有动态结果估计的保守值，若后期几何缩颈导致局部温升加快，仍需观察是否接近或超过 3000℃

要点：
1. 几何：直径5mm、高度15mm 圆柱钨发热体
2. 真空环境：仅辐射散热，不考虑对流
3. 电热耦合：SOLID227, TEMP + VOLT
4. 蒸发：仅侧面蒸发，顶/底端面不蒸发且端面半径保持 2.5mm
5. 退化：采用轴向分层半径 r_profile(z)，允许中部高温区更快蒸发形成“沙漏形缩颈”
6. 网格：使用外部 Gmsh 二阶四面体网格，每步重建几何和网格
"""

import json
import math
import os
import sys
import warnings
from datetime import datetime

import gmsh
import numpy as np
from ansys.mapdl.core import launch_mapdl

import FirstOrderLifeProxy as proxy

try:
    import meshio
except ImportError:
    meshio = None

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ==================== 物理常数 ====================
RHO_W = 19350.0
SIGMA = 5.67e-8
EMIS_0_3UM = 0.35
EMIS_GT_3UM = 0.15
LAMBDA_CUT = 3.0e-6  # m
ABS0 = 273.15

A_LANG = 3.9e9  # kg/(m²·s)
B_LANG = 1.023e5  # K, 使用 exp(-B/T)
MOLAR_MASS_W = 183.85
PLANCK_H = 6.62607015e-34
PLANCK_C = 2.99792458e8
PLANCK_K = 1.380649e-23
_BB_FRACTION_CACHE = {}

# ==================== 几何与控制参数 ====================
R0 = 2.5e-3
H0 = 15e-3

T_TARGET = 3000.0
T_LOW = 2900.0
T_CTRL = 2950.0
T0 = 27.0
FIXED_VOLTAGE = 0.61

# 固定电压较高，冷态直接施加可能掉入数值假解。
# 预热只用于提供稳定的 continuation 路径，不推进蒸发、不写入结果。
ENABLE_INITIAL_WARM_START = True
INITIAL_WARM_START_TEMP = 2000.0
WARM_START_VOLTAGES = (
    0.35,
    0.45,
    0.50,
    0.53,
    0.55,
    0.57,
    0.59,
    0.61,
)
# SDF/RDSF 全真退化路径中，每一次外层 Warm 都会重新进入完整 RDSF 视角因子/辐射求解。
# 最新实测 Warm1 单次约 7 分钟，因此默认关闭外层多次 Warm；正式解内部仍保留 TRANS 缓爬升。
FULL_SIM_ENABLE_INITIAL_WARM_START = False
FULL_SIM_INITIAL_SOLVE_TEMP = INITIAL_WARM_START_TEMP
FULL_SIM_WARM_START_VOLTAGES = ()
MIN_REASONABLE_TMAX_FOR_FIXED_VOLTAGE = 2200.0
ENERGY_BALANCE_TOL = 0.35
# balanced-final 默认口径：每步最多 10µm 退缩。
# 5µm 精度更高但完整寿命过慢；20µm 更快但偏扫描用途。10µm 适合作为后续最终版前的主跑配置。
MAX_LOCAL_SHRINK_PER_STEP = 10.0e-6  # m, 每步最大局部缩径上限 10µm

DT_HOURS_MIN = 0.25
DT_HOURS_MAX = 4.0
DT_HOURS_DEFAULT = 1.0
MAX_ITER = 500

# 固定电压版本不做控压搜索，每个几何步只做一次严格电热耦合求解。
CONFIRM_NEQIT = 100
CONFIRM_NSUBST = (20, 80, 10)

MESH_SIZE_MIN = 0.25e-3
MESH_SIZE_MAX = 0.60e-3

# 轴向分层参数
N_PROFILE = 31
TEMP_POINTS_C = np.array([27.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0])

# ==================== 全真模拟几何/辐射引擎配置 ====================
# outer_helix_fixed_verified 目录内默认跑“当前 open-cage 构型的 MAPDL/FirstOrder 锚点 + 准稳态蒸发退化”。
# 这会先启动 ANSYS/MAPDL 复算当前 final_design/open-cage 热场，再用该热场锚点推进退化曲线。
# 如只需快速无 MAPDL 曲线，可设置 CV_FULL_SIM_ENGINE=open_cage_sidecar_decay；旧 SDF/RDSF 圆柱链路为 sdf_rdsf。
FULL_SIM_ENGINE = os.environ.get("CV_FULL_SIM_ENGINE", "open_cage_mapdl_anchor_decay")
FULL_SIM_SAMPLE_GEOMETRY = os.environ.get("CV_FULL_SIM_SAMPLE_GEOMETRY", "final_design")
# 可选: solid_cylinder / hollow_cylinder / finned_cylinder / pitted_cylinder / ml_optimized_hollow
# 也可以直接把外部 SDF 放到 FULL_SIM_SDF_MATRIX/FULL_SIM_SDF_ORIGIN/FULL_SIM_SDF_SPACING。
FULL_SIM_SDF_MATRIX = None
FULL_SIM_SDF_ORIGIN = None
FULL_SIM_SDF_SPACING = None
# 全真退化需要比一阶代理更细的 SDF，否则每步微米级退缩很难反映到几何表面。
FULL_SIM_SDF_GRID_NX = 40
FULL_SIM_SDF_GRID_NY = 40
FULL_SIM_SDF_GRID_NZ = 80
FULL_SIM_MAX_SURFACE_TRIANGLES = 600
FULL_SIM_RESULTS_FILE = "constant_voltage_results.txt"
FULL_SIM_SURFACE_HISTORY_PREFIX = "constant_voltage_surface_step"
FULL_SIM_SAVE_SURFACE_PARTITIONS = True
FULL_SIM_SAVE_SURFACE_PARTITIONS_EVERY_N = 10
# 精简控制台输出：只保留步骤、结果、终止/错误；完整诊断仍通过结果文件和 CSV 保留。
FULL_SIM_COMPACT_LOG = True
# 当前 ConstantVoltage 全真脚本默认沿用“端面热学绝热，只施加电压”的边界；若以后恢复电极带热，可改为 "proxy_current"。
FULL_SIM_ELECTRODE_THERMAL_MODE = "adiabatic"  # adiabatic / proxy_current
# 初始规则圆柱不要走高分辨率 Marching Cubes，否则会产生大量退化四面体和过多 RDSF 面，首步极慢。
FULL_SIM_USE_PROXY_REGULAR_CYLINDER_FOR_INITIAL_SOLID = True
# balanced-final 默认口径：比快速扫描更稳，比 240 面/30s hold 明显更快。
# 规则圆柱侧壁面约 200 个；若最终单点复核，可把 HEMI/HOLD/面片数再上调。
FULL_SIM_REGULAR_CYLINDER_N_THETA = 20
FULL_SIM_REGULAR_CYLINDER_N_Z = 5
FULL_SIM_RADIOSITY_HEMI = 14
FULL_SIM_RADOPT_MAX_ITER = 10
FULL_SIM_RAMP_TIME_S = 6.0
FULL_SIM_RAMP_NSUBST = (14, 80, 6)
FULL_SIM_HOLD_TIME_S = 20.0
FULL_SIM_HOLD_NSUBST = (10, 60, 6)
FULL_SIM_WARM_HOLD_TIME_S = 0.0
FULL_SIM_RADIATION_REF_TEMP_C = 3000.0
FULL_SIM_RADIATION_REF_MODE = "previous_side_or_fixed"  # fixed / previous_side_or_fixed
SDF_EROSION_RELAXATION = 1.0
SDF_EROSION_CAP_GUARD_MULT = 2.0
SDF_EROSION_NARROW_BAND_MIN_M = 0.20e-3
SDF_EROSION_NARROW_BAND_SPACING_MULT = 4.0
SDF_EROSION_NARROW_BAND_DR_MULT = 8.0
SDF_EROSION_REINITIALIZE_SIGNED_DISTANCE = True
# 当前基准 solid_cylinder 的每步退缩只有微米级，远小于 40×40×80 SDF 网格间距；
# 不能直接在粗 SDF 窄带上改值后 Marching Cubes，否则容易造出假内壁/假空腔。
# 因此 solid_cylinder 默认走解析半径更新；复杂构型仍走分区 SDF 退化。
FULL_SIM_SOLID_CYLINDER_ANALYTIC_UPDATE = True
FULL_SIM_MIN_SOLID_RADIUS_M = 0.20e-3
MIN_EVAP_TEMP_K = 1500.0

# ==================== open-cage sidecar 准稳态退化配置 ====================
OPEN_CAGE_DECAY_SIDECAR = os.environ.get(
    "CV_OPEN_CAGE_SIDECAR",
    "outer_helix_final_23_margin_metrics.json",
)
OPEN_CAGE_DECAY_RESULTS_FILE = os.environ.get(
    "CV_OPEN_CAGE_DECAY_RESULTS_FILE", "constant_voltage_open_cage_decay.csv"
)
OPEN_CAGE_MAPDL_ANCHOR_RESULTS_FILE = os.environ.get(
    "CV_OPEN_CAGE_MAPDL_ANCHOR_RESULTS_FILE", "constant_voltage_mapdl_anchor_decay.csv"
)
OPEN_CAGE_DECAY_DT_HOURS = float(os.environ.get("CV_OPEN_CAGE_DECAY_DT_HOURS", DT_HOURS_DEFAULT))
OPEN_CAGE_DECAY_FAILURE_SHRINK_RATIO = 0.20
# 不直接指定寿命，也不读取 FO 寿命结论；退化温度来自本次 MAPDL 锚点表面温度分布。
# 默认使用面积加权高分位温度，代表持续控制退化的热斑带，避免单节点 Tmax 噪声和全表面均温偏乐观。
OPEN_CAGE_DECAY_CONTROL_TEMP_PERCENTILE = float(os.environ.get("CV_OPEN_CAGE_DECAY_CONTROL_TEMP_PERCENTILE", 95.0))
OPEN_CAGE_MAPDL_ANCHOR_MESH_FILE = "cv_open_cage_mapdl_anchor.inp"


# ==================== 调试日志 ====================
def log_debug(msg, level="INFO"):
    level_text = str(level).upper()
    msg_text = str(msg)
    if globals().get("FULL_SIM_COMPACT_LOG", False):
        if level_text not in ("ERROR", "FATAL"):
            return
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{timestamp}] [{level}] {msg_text}")


# ==================== 材料属性 ====================
def k_w(t_celsius):
    t = max(27.0, min(3000.0, float(t_celsius)))
    if t <= 100:
        return 173 - 0.13 * (t - 25)
    if t <= 1000:
        return 160 - 0.055 * (t - 100)
    if t <= 2000:
        return 110 - 0.03 * (t - 1000)
    return max(50.0, 80 - 0.03 * (t - 2000))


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


def _trapz_compat(y, x):
    """手动梯形积分，兼容所有 NumPy 版本。"""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.size < 2 or x.size < 2 or y.size != x.size:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))


def _bb_spectral_exitance_lambda(lam_m, t_k):
    """黑体谱出射度 E_lambda^b，单位 W/(m^3)。"""
    lam = np.asarray(lam_m, dtype=float)
    expo = PLANCK_H * PLANCK_C / (lam * PLANCK_K * t_k)
    expo = np.clip(expo, 1e-12, 700.0)
    denom = np.expm1(expo)
    return (2.0 * math.pi * PLANCK_H * PLANCK_C**2) / (lam**5 * denom)


def blackbody_fraction_0_3um(t_k):
    """黑体在 0-3μm 波段内的能量占比 F_{0-3}(T)。"""
    t_k = float(max(1.0, t_k))
    key = round(t_k, 3)
    cached = _BB_FRACTION_CACHE.get(key)
    if cached is not None:
        return cached

    lam_min = 1.0e-9
    lam_max = 1.0e-4
    n = 2000
    lam_all = np.geomspace(lam_min, lam_max, n)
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
    """按赛题双波段发射率得到总热边界等效发射率。"""
    f03 = blackbody_fraction_0_3um(t_k)
    return EMIS_0_3UM * f03 + EMIS_GT_3UM * (1.0 - f03)


def net_radiation_flux_dual_band(t_hot_k, t_env_k):
    """按赛题双波段发射率计算净辐射热流密度。"""
    f_hot = blackbody_fraction_0_3um(t_hot_k)
    f_env = blackbody_fraction_0_3um(t_env_k)
    q_03 = EMIS_0_3UM * SIGMA * (f_hot * t_hot_k**4 - f_env * t_env_k**4)
    q_gt = (
        EMIS_GT_3UM * SIGMA * ((1.0 - f_hot) * t_hot_k**4 - (1.0 - f_env) * t_env_k**4)
    )
    return q_03 + q_gt


def net_radiation_flux_0_3um(t_hot_k, t_env_k):
    """0-3μm 波段净辐射热流密度，用于赛题评价。"""
    f_hot = blackbody_fraction_0_3um(t_hot_k)
    f_env = blackbody_fraction_0_3um(t_env_k)
    return EMIS_0_3UM * SIGMA * (f_hot * t_hot_k**4 - f_env * t_env_k**4)


# ==================== 工具函数 ====================
def _cleanup_temp_files(*paths):
    for path in paths:
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass


def _write_apdl_tet_mesh(mesh_file, points, tetra10_cells):
    """写出纯ASCII APDL网格输入文件，只包含节点和单元。"""
    points = np.asarray(points, dtype=float)
    tetra10_cells = np.asarray(tetra10_cells, dtype=int)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("节点坐标数组格式错误")
    if tetra10_cells.ndim != 2 or tetra10_cells.shape[1] != 10:
        raise ValueError("SOLID227需要10节点四面体tetra10单元")

    with open(mesh_file, "w", encoding="ascii", newline="\n") as f:
        f.write("/PREP7\n")
        f.write("! ASCII APDL mesh generated from Gmsh tetra10\n")
        f.write("! Units: SI (m)\n")
        f.write("! Nodes\n")
        for i, xyz in enumerate(points, start=1):
            f.write(f"N,{i},{xyz[0]:.16e},{xyz[1]:.16e},{xyz[2]:.16e}\n")
        f.write("! Elements (10-node tetra via EN + EMORE)\n")
        for eid, conn in enumerate(tetra10_cells, start=1):
            node_ids = [int(n) + 1 for n in conn]
            f.write(
                "EN," + str(eid) + "," + ",".join(str(n) for n in node_ids[:8]) + "\n"
            )
            f.write("EMORE," + ",".join(str(n) for n in node_ids[8:]) + "\n")
        f.write("ALLSEL,ALL\n")


def _write_mp_table(mapdl, prop, mat_id, temp_points_c, values):
    temp_points_c = list(map(float, temp_points_c))
    values = list(map(float, values))
    if len(temp_points_c) != len(values):
        raise ValueError(f"{prop} 温度点与数值长度不一致")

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


def _get_z_bounds(mapdl):
    mapdl.run("*GET,ZMIN_VAL,NODE,0,MNLOC,Z")
    mapdl.run("*GET,ZMAX_VAL,NODE,0,MXLOC,Z")
    zmin = _get_param_float(mapdl, "ZMIN_VAL")
    zmax = _get_param_float(mapdl, "ZMAX_VAL")
    if zmin is None or zmax is None:
        raise RuntimeError("无法从ANSYS获取Z方向边界")
    return zmin, zmax


def _count_selected_nodes(mapdl):
    mapdl.run("*GET,NCOUNT,NODE,0,COUNT")
    return int(_get_param_float(mapdl, "NCOUNT", 0))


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

    src_xyz = src_coords[:, : min(3, src_coords.shape[1])]
    dst_xyz = dst_coords[:, : min(3, dst_coords.shape[1])]

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(src_xyz)
        _, idx = tree.query(dst_xyz, k=1)
        return src_temps[idx]
    except Exception:
        # 无 scipy 时使用分块最近邻，避免一次性构造超大距离矩阵。
        out = np.empty(len(dst_coords), dtype=float)
        block = 512
        for i in range(0, len(dst_xyz), block):
            chunk = dst_xyz[i : i + block]
            dist2 = np.sum((chunk[:, None, :] - src_xyz[None, :, :]) ** 2, axis=2)
            out[i : i + block] = src_temps[np.argmin(dist2, axis=1)]
        return out


def write_initial_temperature_file(file_path, node_ids, node_temps):
    node_ids = np.asarray(node_ids, dtype=int)
    node_temps = np.asarray(node_temps, dtype=float)
    if len(node_ids) != len(node_temps):
        raise ValueError(
            f"节点编号与温度数量不一致: {len(node_ids)} vs {len(node_temps)}"
        )
    with open(file_path, "w", encoding="ascii", newline="\n") as f:
        f.write("/SOLU\n")
        for nid, temp in zip(node_ids, node_temps):
            f.write(f"IC,{int(nid)},TEMP,{float(temp):.10f}\n")
    if not os.path.exists(file_path):
        raise RuntimeError(f"温度初值文件写入失败: {file_path}")


def _load_cdb_mesh(mapdl, cdb_file):
    mapdl.finish()
    mapdl.clear()
    mapdl.prep7()
    mapdl.units("SI")
    mapdl.run(f"TOFFST,{ABS0}")
    mapdl.run(f"STEF,{SIGMA}")

    # 在导入单元前先定义目标单元类型，避免EN/EMORE无法生成二次四面体单元
    mapdl.et(1, 227)
    mapdl.keyopt(1, 1, 110)
    mapdl.type(1)
    mapdl.mat(1)
    try:
        mapdl.real(1)
    except Exception:
        pass

    remote_name = os.path.basename(cdb_file)
    mapdl.upload(cdb_file, progress_bar=False)
    fname, ext = os.path.splitext(remote_name)
    ext = ext[1:].lower()

    log_debug(f"上传网格文件到MAPDL: {remote_name}")
    if ext not in ("inp", "mac", "txt", "dat", "cdb"):
        log_debug(f"网格文件扩展名为 .{ext}，仍尝试按APDL输入文件处理", "WARN")

    try:
        mapdl.input(fname, ext)
    except Exception as exc:
        raise RuntimeError(f"APDL网格输入失败: {exc}")

    n_nodes, n_elems = _get_mesh_counts(mapdl)
    log_debug(f"INPUT导入后计数: nodes={n_nodes}, elems={n_elems}")
    if n_nodes <= 0 or n_elems <= 0:
        raise RuntimeError(
            f"APDL网格导入后节点/单元为0: nodes={n_nodes}, elems={n_elems}"
        )

    mapdl.prep7()


def build_initial_profile(n_profile=N_PROFILE):
    z_profile = np.linspace(0.0, H0, n_profile)
    r_profile = np.full(n_profile, R0, dtype=float)
    return z_profile, r_profile


def apply_side_radiation_sur152(mapdl, z_min, z_max, tol_z, t_ref_c=None, step_info=""):
    """用 SURF152 在侧壁生成精确 T^4 辐射单元，对环境温度节点散热。
    按赛题双波段发射率，用参考温度对应的等效总发射率施加热边界。
    """
    mapdl.allsel()

    # 1. 定义 SURF152 及其关键选项
    mapdl.et(2, 152)
    mapdl.keyopt(2, 4, 0)  # 匹配实体单元中间节点
    mapdl.keyopt(2, 5, 1)  # 激活额外节点(太空节点)
    mapdl.keyopt(2, 9, 1)  # 激活精确 T^4 辐射方程

    t_ref_k = float((t_ref_c if t_ref_c is not None else T0) + ABS0)
    emis_eff = emissivity_eff_total(t_ref_k)

    # 必须定义 SURF152 的发射率和实常数(形态因子)
    mapdl.mp("EMIS", 2, emis_eff)
    mapdl.r(2, 1.0, SIGMA)  # 实常数: FORM=1.0, 辐射常数

    # 2. 动态创建“环境节点”
    mapdl.run("*GET,NMAX_SURF,NODE,0,NUM,MAX")
    space_node = int(_get_param_float(mapdl, "NMAX_SURF", 0)) + 1
    z_mid = 0.5 * (z_min + z_max)
    mapdl.n(space_node, 0.0, 0.0, z_mid)
    mapdl.d(space_node, "TEMP", T0 + ABS0)

    # 3. 选中实体单元外表面
    mapdl.esel("S", "TYPE", "", 1)
    mapdl.nsle("S", "EXT")
    ext_all_count = _count_selected_nodes(mapdl)

    # 4. 生成 SURF152 表面单元
    mapdl.type(2)
    mapdl.mat(2)
    mapdl.real(2)
    mapdl.esurf(space_node)

    # 5. 删除顶面和底面的 SURF152，只保留侧壁
    mapdl.allsel()
    mapdl.esel("S", "TYPE", "", 2)
    mapdl.nsle("S")
    mapdl.nsel("R", "LOC", "Z", z_max - tol_z, z_max + tol_z)
    mapdl.esln("R", 1)
    mapdl.run("*GET,TOP_SURF_CNT,ELEM,0,COUNT")
    if int(_get_param_float(mapdl, "TOP_SURF_CNT", 0)) > 0:
        mapdl.edele("ALL")

    mapdl.allsel()
    mapdl.esel("S", "TYPE", "", 2)
    mapdl.nsle("S")
    mapdl.nsel("R", "LOC", "Z", z_min - tol_z, z_min + tol_z)
    mapdl.esln("R", 1)
    mapdl.run("*GET,BOT_SURF_CNT,ELEM,0,COUNT")
    if int(_get_param_float(mapdl, "BOT_SURF_CNT", 0)) > 0:
        mapdl.edele("ALL")

    # 不施加 SFE,RDSF / 不调用 SPCTEMP，避免混入旧 Radiosity 路径。
    mapdl.allsel()
    log_debug(
        f"{step_info} SURF152 已生成，环境节点={space_node}, ext_nodes={ext_all_count}, emis_eff={emis_eff:.4f} @ Tref={t_ref_k:.2f}K"
    )
    return ext_all_count


def clamp_profile(r_profile):
    r_profile = np.asarray(r_profile, dtype=float).copy()
    r_profile[0] = R0
    r_profile[-1] = R0
    r_profile[1:-1] = np.clip(r_profile[1:-1], 0.1e-3, R0)
    return r_profile


def smooth_profile(values, passes=3):
    """轻微平滑，抑制局部数值噪声，但保留整体缩颈趋势。"""
    arr = np.asarray(values, dtype=float).copy()
    if arr.size < 3:
        return arr
    for _ in range(max(1, int(passes))):
        tmp = arr.copy()
        tmp[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
        arr = tmp
    return arr


def limit_profile_gradient(r_profile, max_dr=2.0e-6):
    """限制相邻层半径梯度，降低重网格时生成劣质 tetra10 的概率。"""
    arr = np.asarray(r_profile, dtype=float).copy()
    if arr.size < 3:
        return arr
    for _ in range(2):
        for i in range(1, len(arr)):
            if arr[i] - arr[i - 1] > max_dr:
                arr[i] = arr[i - 1] + max_dr
            elif arr[i - 1] - arr[i] > max_dr:
                arr[i] = arr[i - 1] - max_dr
        for i in range(len(arr) - 2, -1, -1):
            if arr[i] - arr[i + 1] > max_dr:
                arr[i] = arr[i + 1] + max_dr
            elif arr[i + 1] - arr[i] > max_dr:
                arr[i] = arr[i + 1] - max_dr
    return arr


def regularize_profile(r_profile, smooth_passes=0, max_dr=5.0e-5):
    """重网格前做轻度几何规整：默认只做梯度限制，按需再加轻度平滑。"""
    arr = clamp_profile(r_profile)
    if smooth_passes > 0:
        arr = smooth_profile(arr, passes=smooth_passes)
    arr = limit_profile_gradient(arr, max_dr=max_dr)
    if smooth_passes > 0:
        arr = smooth_profile(arr, passes=1)
    arr = clamp_profile(arr)
    return arr


# ==================== 外部网格：支持沙漏形轮廓 ====================
def generate_mesh_from_profile(
    r_profile,
    z_profile,
    cdb_file,
    mesh_size_min=MESH_SIZE_MIN,
    mesh_size_max=MESH_SIZE_MAX,
):
    """基于轴向半径轮廓生成旋转体并划分网格。"""
    if meshio is None:
        raise ImportError("缺少 meshio 依赖，请先安装: pip install meshio")

    r_profile = regularize_profile(r_profile)
    z_profile = np.asarray(z_profile, dtype=float)
    log_debug(
        f"开始外部网格生成: r_min={np.min(r_profile) * 1e3:.4f}mm, r_max={np.max(r_profile) * 1e3:.4f}mm, h={H0 * 1e3:.4f}mm"
    )

    msh_file = os.path.splitext(cdb_file)[0] + ".msh"
    apdl_file = os.path.splitext(cdb_file)[0] + ".inp"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size_max)

        gmsh.model.add("tungsten_profile")

        point_tags = []
        for r, z in zip(r_profile, z_profile):
            point_tags.append(gmsh.model.occ.addPoint(float(r), 0.0, float(z)))

        spline = gmsh.model.occ.addSpline(point_tags)
        axis_p1 = gmsh.model.occ.addPoint(0.0, 0.0, 0.0)
        axis_p2 = gmsh.model.occ.addPoint(0.0, 0.0, H0)
        line_axis = gmsh.model.occ.addLine(axis_p1, axis_p2)
        line_bottom = gmsh.model.occ.addLine(axis_p1, point_tags[0])
        line_top = gmsh.model.occ.addLine(point_tags[-1], axis_p2)
        loop = gmsh.model.occ.addCurveLoop([line_bottom, spline, line_top, -line_axis])
        surf = gmsh.model.occ.addPlaneSurface([loop])

        revolved = gmsh.model.occ.revolve(
            [(2, surf)], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2 * math.pi
        )
        gmsh.model.occ.synchronize()

        volumes = [tag for dim, tag in revolved if dim == 3]
        if not volumes:
            volumes = [tag for dim, tag in gmsh.model.getEntities(3)]
        if not volumes:
            raise RuntimeError("旋转生成体积失败")

        gmsh.model.addPhysicalGroup(3, volumes, 1)
        gmsh.model.mesh.generate(3)
        gmsh.write(msh_file)

        node_tags, _, _ = gmsh.model.mesh.getNodes()
        log_debug(f"Gmsh节点数: {len(node_tags)}")
        elem_types, elem_tags, _ = gmsh.model.mesh.getElements(3)
        for etype, etags in zip(elem_types, elem_tags):
            log_debug(f"Gmsh单元类型 {etype}: {len(etags)} 个")
    finally:
        gmsh.finalize()

    if os.path.exists(msh_file):
        file_size_kb = os.path.getsize(msh_file) / 1024
        log_debug(f"MSH文件大小: {file_size_kb:.1f} KB")

    mesh = meshio.read(msh_file)
    log_debug(f"Meshio读取到的单元类型: {[cell.type for cell in mesh.cells]}")

    tetra10_blocks = [
        cell_block for cell_block in mesh.cells if cell_block.type == "tetra10"
    ]
    if not tetra10_blocks:
        _cleanup_temp_files(msh_file, apdl_file)
        raise RuntimeError(
            f"Gmsh未生成有效的tetra10体网格。实际单元类型: {[cell.type for cell in mesh.cells]}"
        )

    tetra10_data = np.vstack([cell_block.data for cell_block in tetra10_blocks])
    _write_apdl_tet_mesh(apdl_file, mesh.points, tetra10_data)

    n_nodes = len(mesh.points)
    n_elems = len(tetra10_data)
    coords = np.asarray(mesh.points)

    if os.path.exists(apdl_file):
        apdl_size_kb = os.path.getsize(apdl_file) / 1024
        log_debug(f"APDL网格文件大小: {apdl_size_kb:.1f} KB")

    _cleanup_temp_files(msh_file)
    log_debug(f"外部网格完成: {n_nodes}节点, {n_elems}单元")
    return n_nodes, n_elems, coords, apdl_file


# 为兼容原主框架保留同名接口
def generate_mesh(
    radius, height, cdb_file, mesh_size_min=MESH_SIZE_MIN, mesh_size_max=MESH_SIZE_MAX
):
    z_profile, r_profile = build_initial_profile()
    r_profile[:] = float(radius)
    r_profile[0] = float(radius)
    r_profile[-1] = float(radius)
    return generate_mesh_from_profile(
        r_profile, z_profile, cdb_file, mesh_size_min, mesh_size_max
    )


# ==================== 求解 ====================
def solve_step(
    mapdl,
    cdb_file,
    voltage,
    radius_ref,
    height,
    dt_hours,
    step_info="",
    initial_temp=None,
    initial_field=None,
):
    init_temp = float(initial_temp if initial_temp is not None else T0)
    log_debug(
        f"{step_info} 开始电热耦合求解，电压={voltage:.4f}V, 初始温度={init_temp:.2f}℃"
    )

    _load_cdb_mesh(mapdl, cdb_file)

    mapdl.et(1, 227)
    mapdl.keyopt(1, 1, 110)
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

    # SURF152 辐射单元类型已定义；其辐射属性在 apply_side_radiation_sur152()
    # 内通过实常数集和环境温度设置，不再使用当前 MAPDL 版本不支持的 TB,RADI。

    mapdl.emodif("ALL", "TYPE", 1)
    mapdl.emodif("ALL", "MAT", 1)
    try:
        mapdl.emodif("ALL", "REAL", 1)
    except Exception:
        pass

    n_nodes, n_elems = _get_mesh_counts(mapdl)
    if n_nodes <= 0 or n_elems <= 0:
        raise RuntimeError(
            f"网格导入失败：节点或单元数为0 (nodes={n_nodes}, elems={n_elems})"
        )
    log_debug(f"{step_info} 网格: {n_nodes}节点, {n_elems}单元")

    try:
        mapdl.run("*GET,ETYPE1,ELEM,1,ATTR,TYPE")
        mapdl.run("*GET,EMAT1,ELEM,1,ATTR,MAT")
        etype1 = _get_param_float(mapdl, "ETYPE1", -1)
        emat1 = _get_param_float(mapdl, "EMAT1", -1)
        log_debug(f"{step_info} 首单元属性: TYPE={etype1}, MAT={emat1}")
    except Exception as exc:
        log_debug(f"{step_info} 首单元属性读取失败: {exc}", "WARN")

    z_min, z_max = _get_z_bounds(mapdl)
    tol_z = max(1e-6, min(2.5e-4, height * 0.01))

    mapdl.allsel()
    mapdl.nsel("S", "LOC", "Z", z_min - tol_z, z_min + tol_z)
    n_bottom = _count_selected_nodes(mapdl)
    if n_bottom == 0:
        raise RuntimeError("底面节点选择失败，无法施加接地电压")
    mapdl.d("ALL", "VOLT", 0.0)

    mapdl.allsel()
    mapdl.nsel("S", "LOC", "Z", z_max - tol_z, z_max + tol_z)
    n_top = _count_selected_nodes(mapdl)
    if n_top == 0:
        raise RuntimeError("顶面节点选择失败，无法施加加载电压")
    mapdl.d("ALL", "VOLT", voltage)

    mapdl.allsel()
    try:
        mapdl.esel("S", "TYPE", "", 2)
        mapdl.edele("ALL")
        mapdl.allsel()
    except Exception:
        pass

    t_ref_c = float(initial_temp if initial_temp is not None else T0)
    ext_all_count = apply_side_radiation_sur152(
        mapdl, z_min, z_max, tol_z, t_ref_c=t_ref_c, step_info=step_info
    )
    rad_side_count = ext_all_count - n_bottom - n_top

    log_debug(
        f"{step_info} 边界已施加: bottom_nodes={n_bottom}, top_nodes={n_top}, rad_side_nodes={max(rad_side_count, 0)}, ext_nodes={ext_all_count}, V={voltage:.4f}V"
    )

    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.nlgeom("OFF")
    mapdl.kbc(0)
    mapdl.outres("ALL", "ALL")
    mapdl.eqslv("SPARSE")
    mapdl.nropt("FULL")

    # ================= 核心非线性收敛控制（不要漏掉！） =================
    mapdl.cnvtol("TEMP", "", 1e-3)
    mapdl.cnvtol("VOLT", "", 1e-3)
    mapdl.run("CNVTOL,HEAT,,1E-3")
    mapdl.run("CNVTOL,AMPS,,1E-3")
    mapdl.neqit(CONFIRM_NEQIT)  # 设置最大平衡迭代次数
    mapdl.nsubst(*CONFIRM_NSUBST)  # 子步数设置

    mapdl.autots("ON")  # 【致命修复】必须ON！遇到发散会自动对半切分载荷步
    mapdl.lnsrch("ON")  # 【必须开启】线性搜索，压制 T^4 辐射强非线性导致的数值震荡
    mapdl.pred("ON")  # 【必须开启】预测器，帮助非线性收敛
    mapdl.run("NCNV,2")  # 【防坑神器】不收敛立刻终止，绝不输出假结果
    # ====================================================================

    mapdl.run("SPCTEMP,1,300")
    mapdl.tunif(init_temp)
    mapdl.ic("ALL", "TEMP", init_temp)

    if initial_field is not None:
        try:
            src_coords, src_temps = initial_field
            if hasattr(mapdl.mesh, "_clear_cache"):
                mapdl.mesh._clear_cache()
            dst_coords = np.asarray(mapdl.mesh.nodes, dtype=float)
            try:
                node_ids = np.asarray(mapdl.mesh.nnum, dtype=int)
            except Exception:
                node_ids = np.arange(1, len(dst_coords) + 1, dtype=int)
            interp_temps = interpolate_temperature_field(
                src_coords, src_temps, dst_coords, default_temp=init_temp
            )
            ic_file = os.path.splitext(cdb_file)[0] + "_ic.inp"
            try:
                write_initial_temperature_file(ic_file, node_ids, interp_temps)
                remote_name = os.path.basename(ic_file)
                mapdl.upload(ic_file, progress_bar=False)
                fname, ext = os.path.splitext(remote_name)
                mapdl.input(fname, ext[1:])
                log_debug(f"{step_info} 已施加插值温度场初值")
            finally:
                _cleanup_temp_files(ic_file)
        except Exception as exc:
            log_debug(f"{step_info} 完整温度场续接失败，回退为均匀初值: {exc}", "WARN")

    log_debug(f"{step_info} 电热耦合求解中...")
    mapdl.solve()
    log_debug(f"{step_info} 求解完成")

    mapdl.finish()
    mapdl.post1()
    mapdl.set("LAST")

    t_max = t_min = t_avg = T0
    temps = np.array([])
    coords = np.array([])
    try:
        temps = np.asarray(mapdl.post_processing.nodal_temperature(), dtype=float)
        if temps.size > 0:
            t_max = float(np.max(temps))
            t_min = float(np.min(temps))
            t_avg = float(np.mean(temps))
    except Exception as exc:
        log_debug(f"{step_info} 读取节点温度失败: {exc}", "WARN")

    try:
        if hasattr(mapdl.mesh, "_clear_cache"):
            mapdl.mesh._clear_cache()
        coords = np.asarray(mapdl.mesh.nodes, dtype=float)
    except Exception as exc:
        log_debug(f"{step_info} 读取节点坐标失败: {exc}", "WARN")
        coords = np.array([])

    current = None
    try:
        mapdl.finish()
        mapdl.post1()
        mapdl.set("LAST")
        mapdl.nsel("S", "LOC", "Z", z_max - tol_z, z_max + tol_z)
        mapdl.fsum()
        current = abs(float(mapdl.get_value("FSUM", "", "ITEM", "AMPS")))
        mapdl.allsel()
    except Exception as exc:
        log_debug(f"{step_info} 读取反力电流失败，改用理论估算: {exc}", "WARN")
        current = None

    rho_at_temp = rho_e(t_avg)
    resistance = rho_at_temp * height / (math.pi * max(radius_ref, 1e-12) ** 2)
    if current is None or not np.isfinite(current):
        current = voltage / resistance if resistance > 0 else 0.0
    power = voltage * current

    if not np.isfinite(t_max) or t_max < -200 or t_max > 10000:
        raise RuntimeError(f"{step_info} 温度结果异常: Tmax={t_max}")

    log_debug(
        f"{step_info} 结果: Tmax={t_max:.2f}℃, Tavg={t_avg:.2f}℃, P={power:.4f}W, I={current:.4f}A"
    )
    mapdl.finish()

    return {
        "t_max": t_max,
        "t_min": t_min,
        "t_avg": t_avg,
        "current": current,
        "power": power,
        "resistance": resistance,
        "temps": temps,
        "coords": coords,
    }


# ==================== 后处理：提取侧表面层温度 ====================
def sample_side_surface_temperatures(coords, temps, z_profile):
    """
    从节点结果中按 z 分层提取侧表面温度。
    方法：在每个 z 带内取最外圈节点，再对最外圈做平均。
    这样中间高温处会得到更高蒸发速率，从而形成缩颈。
    """
    z_profile = np.asarray(z_profile, dtype=float)
    coords = np.asarray(coords, dtype=float)
    temps = np.asarray(temps, dtype=float)

    if coords.size == 0 or temps.size == 0 or len(coords) != len(temps):
        return np.full_like(z_profile, T0, dtype=float)

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]
    radial = np.sqrt(x**2 + y**2)
    dz = z_profile[1] - z_profile[0] if len(z_profile) > 1 else H0
    z_tol = max(dz * 0.65, 2.0e-4)
    layer_temps = np.full_like(z_profile, T0, dtype=float)

    for i, z0 in enumerate(z_profile):
        band = np.abs(z - z0) <= z_tol
        if not np.any(band):
            continue
        band_r = radial[band]
        band_t = temps[band]
        rmax = np.max(band_r)
        shell = band_r >= (rmax - max(8.0e-5, 0.04 * max(rmax, 1e-6)))
        if np.any(shell):
            # 用最外圈节点的 80 分位温度替代极大值，降低单点噪声影响
            layer_temps[i] = float(np.percentile(band_t[shell], 80.0))
        else:
            layer_temps[i] = float(np.percentile(band_t, 80.0))

    layer_temps = smooth_profile(layer_temps, passes=2)
    return layer_temps


# ==================== 蒸发：轴向分层局部退化 ====================
def evaporate_profile_side_only(r_profile, z_profile, t_surface_layers, dt_hours):
    """
    问题A修复：不再整体等半径缩小，而是按 z 分层局部蒸发。
    每层侧面条带的退缩量：dr = (m_dot / rho) * dt
    其中 m_dot = A * exp(-B/T)

    说明：对圆柱侧面，质量通量转化成法向退缩速度后，与局部半径无关，
    因此可直接得到每层的局部缩径量，从而自然形成中间热区更快缩颈的沙漏形。
    """
    r_profile = clamp_profile(r_profile)
    z_profile = np.asarray(z_profile, dtype=float)
    t_surface_layers = smooth_profile(
        np.asarray(t_surface_layers, dtype=float), passes=2
    )
    dt = dt_hours * 3600.0

    new_profile = r_profile.copy()
    total_mass_loss = 0.0
    dr_layers = np.zeros_like(r_profile)

    for i in range(1, len(r_profile) - 1):
        t_k = t_surface_layers[i] + ABS0
        if t_k <= 1500.0:
            continue

        m_dot = A_LANG * math.exp(-B_LANG / t_k)
        v_recession = m_dot / RHO_W  # m/s
        dr = v_recession * dt
        dr_layers[i] = dr
        new_profile[i] = max(0.1e-3, r_profile[i] - dr)

    # 轮廓规整，避免局部节点噪声和尖梯度导致锯齿状几何
    new_profile = regularize_profile(new_profile)

    # 保持端面半径固定不变
    new_profile = clamp_profile(new_profile)

    # 用相邻条带积分估算总质量损失
    for i in range(len(z_profile) - 1):
        dz = z_profile[i + 1] - z_profile[i]
        r_mid = 0.5 * (r_profile[i] + r_profile[i + 1])
        t_mid = 0.5 * (t_surface_layers[i] + t_surface_layers[i + 1]) + ABS0
        if t_mid <= 1500.0:
            continue
        m_dot_mid = A_LANG * math.exp(-B_LANG / t_mid)
        side_area_band = 2.0 * math.pi * r_mid * dz
        total_mass_loss += m_dot_mid * side_area_band * dt

    log_debug(
        "蒸发分层: "
        f"Tmax_side={np.max(t_surface_layers):.2f}℃, "
        f"最小半径 {np.min(r_profile) * 1e3:.4f}->{np.min(new_profile) * 1e3:.4f} mm, "
        f"质量损失={total_mass_loss * 1e6:.4f}mg"
    )
    return new_profile, total_mass_loss, dr_layers


# ==================== 其他物理量 ====================
def calc_radiation_power(t_avg, r_profile, height):
    """按赛题双波段发射率估算侧壁总净辐射功率和0-3µm净辐射功率。"""
    t_avg_k = t_avg + ABS0
    t0_k = T0 + ABS0
    r_avg = float(np.nanmean(r_profile))
    if not np.isfinite(r_avg) or r_avg <= 0.0:
        raise ValueError(f"平均半径异常: {r_avg}")
    side_area = 2 * math.pi * r_avg * height

    p_rad_side_total = net_radiation_flux_dual_band(t_avg_k, t0_k) * side_area
    p_rad_side_0_3um = net_radiation_flux_0_3um(t_avg_k, t0_k) * side_area

    return p_rad_side_total, p_rad_side_0_3um


def calc_side_radiation_power_from_profile(r_profile, z_profile, side_temps):
    """按赛题双波段发射率计算侧壁分层总净辐射功率。"""
    r_profile = np.asarray(r_profile, dtype=float)
    z_profile = np.asarray(z_profile, dtype=float)
    side_temps = np.asarray(side_temps, dtype=float)
    if len(r_profile) != len(z_profile) or len(side_temps) != len(z_profile):
        raise ValueError("r_profile, z_profile, side_temps 长度不一致")

    t0_k = T0 + ABS0
    p_side = 0.0
    for i in range(len(z_profile) - 1):
        dz = z_profile[i + 1] - z_profile[i]
        r_mid = 0.5 * (r_profile[i] + r_profile[i + 1])
        t_mid_k = 0.5 * (side_temps[i] + side_temps[i + 1]) + ABS0
        band_area = 2.0 * math.pi * r_mid * dz
        p_side += net_radiation_flux_dual_band(t_mid_k, t0_k) * band_area
    return p_side


def calc_side_radiation_power_0_3um_from_profile(r_profile, z_profile, side_temps):
    """按赛题要求计算侧壁 0-3μm 波段净辐射功率。"""
    r_profile = np.asarray(r_profile, dtype=float)
    z_profile = np.asarray(z_profile, dtype=float)
    side_temps = np.asarray(side_temps, dtype=float)
    if len(r_profile) != len(z_profile) or len(side_temps) != len(z_profile):
        raise ValueError("r_profile, z_profile, side_temps 长度不一致")

    t0_k = T0 + ABS0
    p_side = 0.0
    for i in range(len(z_profile) - 1):
        dz = z_profile[i + 1] - z_profile[i]
        r_mid = 0.5 * (r_profile[i] + r_profile[i + 1])
        t_mid_k = 0.5 * (side_temps[i] + side_temps[i + 1]) + ABS0
        band_area = 2.0 * math.pi * r_mid * dz
        p_side += net_radiation_flux_0_3um(t_mid_k, t0_k) * band_area
    return p_side


def check_failure(r_profile, height, r0, h0):
    r_profile = np.asarray(r_profile, dtype=float)
    dr_ratio = (r0 - np.min(r_profile)) / r0
    dh_ratio = abs(height - h0) / h0
    if dr_ratio >= 0.20:
        return True, f"局部半径变化{dr_ratio * 100:.1f}% ≥ 20%"
    if dh_ratio >= 0.20:
        return True, f"高度变化{dh_ratio * 100:.1f}% ≥ 20%"
    return False, "正常"


def adjust_time_step(dt_current, temp_change):
    if abs(temp_change) > 120:
        dt_new = max(DT_HOURS_MIN, dt_current * 0.7)
        log_debug(f"温度变化大({temp_change:.2f}℃)，步长调整为{dt_new:.2f}h")
        return dt_new
    if abs(temp_change) < 20:
        dt_new = min(DT_HOURS_MAX, dt_current / 0.85)
        log_debug(f"温度稳定，步长调整为{dt_new:.2f}h")
        return dt_new
    return dt_current


def limit_dt_by_max_local_shrink(
    r_profile, t_surface_layers, dt_hours, max_local_shrink=MAX_LOCAL_SHRINK_PER_STEP
):
    """按最大局部缩径上限约束当前步时间步长，确保几何与寿命统计一致。"""
    r_profile = np.asarray(r_profile, dtype=float)
    t_surface_layers = smooth_profile(
        np.asarray(t_surface_layers, dtype=float), passes=2
    )
    dt = float(dt_hours) * 3600.0
    dr_layers = np.zeros_like(r_profile, dtype=float)

    for i in range(1, len(r_profile) - 1):
        t_k = t_surface_layers[i] + ABS0
        if t_k <= 1500.0:
            continue
        m_dot = A_LANG * math.exp(-B_LANG / t_k)
        v_recession = m_dot / RHO_W
        dr_layers[i] = v_recession * dt

    max_dr = float(np.max(dr_layers)) if dr_layers.size else 0.0
    if max_dr <= max_local_shrink or max_dr <= 0.0:
        return float(dt_hours), max_dr

    scale = max_local_shrink / max_dr
    dt_limited = max(DT_HOURS_MIN, float(dt_hours) * scale)

    # 如果已经碰到最小时间步，允许仍略超上限，但给出警告
    if dt_limited <= DT_HOURS_MIN + 1e-12:
        max_dr_at_min_dt = (
            max_dr * (DT_HOURS_MIN / float(dt_hours)) if dt_hours > 0 else max_dr
        )
        log_debug(
            f"局部缩径约束触发但已达到最小步长: dt={DT_HOURS_MIN:.2f}h, 预测max_dr≈{max_dr_at_min_dt * 1e6:.2f}µm",
            "WARN",
        )
        return DT_HOURS_MIN, max_dr_at_min_dt

    max_dr_limited = max_dr * scale
    log_debug(
        f"局部缩径约束触发: 预测max_dr={max_dr * 1e6:.2f}µm > {max_local_shrink * 1e6:.2f}µm, dt {dt_hours:.2f}h -> {dt_limited:.2f}h"
    )
    return dt_limited, max_dr_limited


# ==================== SDF/RDSF 全真退化引擎 ====================
def _build_full_sim_initial_sdf():
    """构建全真退化模拟的初始 SDF；后续每步直接在 SDF 上按分区蒸发退化。"""
    if FULL_SIM_SDF_MATRIX is not None:
        if FULL_SIM_SDF_ORIGIN is None or FULL_SIM_SDF_SPACING is None:
            raise ValueError("使用外部 FULL_SIM_SDF_MATRIX 时必须同时提供 FULL_SIM_SDF_ORIGIN 和 FULL_SIM_SDF_SPACING")
        return (
            np.asarray(FULL_SIM_SDF_MATRIX, dtype=float),
            np.asarray(FULL_SIM_SDF_ORIGIN, dtype=float),
            np.asarray(FULL_SIM_SDF_SPACING, dtype=float),
        )

    nx = int(FULL_SIM_SDF_GRID_NX)
    ny = int(FULL_SIM_SDF_GRID_NY)
    nz = int(FULL_SIM_SDF_GRID_NZ)
    mode = str(FULL_SIM_SAMPLE_GEOMETRY).strip().lower()
    if mode == "solid_cylinder":
        return proxy.create_sample_cylinder_sdf(nx=nx, ny=ny, nz=nz)
    if mode == "hollow_cylinder":
        return proxy.create_hollow_cylinder_sdf(nx=nx, ny=ny, nz=nz)
    if mode == "finned_cylinder":
        return proxy.create_finned_cylinder_sdf(nx=nx, ny=ny, nz=nz)
    if mode == "pitted_cylinder":
        return proxy.create_pitted_cylinder_sdf(nx=nx, ny=ny, nz=nz)
    if mode == "ml_optimized_hollow":
        return proxy.create_ml_optimized_hollow_sdf(nx=nx, ny=ny, nz=nz)
    raise ValueError(f"未知 FULL_SIM_SAMPLE_GEOMETRY: {FULL_SIM_SAMPLE_GEOMETRY}")


def _prepare_proxy_for_full_sim(sdf_matrix, force_builtin_regular_solid=False, regular_radius=None, regular_height=None):
    """让 FirstOrderLifeProxy 的网格/求解函数按当前 SDF 和侧壁 RDSF 硬约束运行。"""
    if force_builtin_regular_solid:
        # 规则圆柱使用解析 STL 路径，避免粗 SDF/Marching Cubes 在微米级退化后造出假内壁。
        proxy.SDF_MATRIX = None
        proxy.SAMPLE_GEOMETRY = "solid_cylinder"
    else:
        proxy.SDF_MATRIX = np.asarray(sdf_matrix, dtype=float)
        proxy.SAMPLE_GEOMETRY = str(FULL_SIM_SAMPLE_GEOMETRY)
    proxy.RDSF_INCLUDE_CAPS = False
    proxy.RADIATION_MODE = "radiosity"
    proxy.MAX_SURFACE_TRIANGLES = int(FULL_SIM_MAX_SURFACE_TRIANGLES)
    proxy.SDF_GRID_NX = int(FULL_SIM_SDF_GRID_NX)
    proxy.SDF_GRID_NY = int(FULL_SIM_SDF_GRID_NY)
    proxy.SDF_GRID_NZ = int(FULL_SIM_SDF_GRID_NZ)
    if hasattr(proxy, "REGULAR_CYLINDER_SURFACE_N_THETA"):
        proxy.REGULAR_CYLINDER_SURFACE_N_THETA = int(FULL_SIM_REGULAR_CYLINDER_N_THETA)
    if hasattr(proxy, "REGULAR_CYLINDER_SURFACE_N_Z"):
        proxy.REGULAR_CYLINDER_SURFACE_N_Z = int(FULL_SIM_REGULAR_CYLINDER_N_Z)
    if hasattr(proxy, "REGULAR_CYLINDER_RADIUS_M"):
        proxy.REGULAR_CYLINDER_RADIUS_M = float(R0 if regular_radius is None else regular_radius)
    if hasattr(proxy, "REGULAR_CYLINDER_HEIGHT_M"):
        proxy.REGULAR_CYLINDER_HEIGHT_M = float(H0 if regular_height is None else regular_height)
    proxy.RADIOSITY_SPACE_NODE_FACTOR = int(FULL_SIM_RADIOSITY_HEMI)
    proxy.RADIOSITY_RADOPT_MAX_ITER = int(FULL_SIM_RADOPT_MAX_ITER)
    proxy.RDSF_TRANS_RAMP_TIME_S = float(FULL_SIM_RAMP_TIME_S)
    proxy.RDSF_TRANS_RAMP_NSUBST = tuple(int(v) for v in FULL_SIM_RAMP_NSUBST)
    proxy.RDSF_TRANS_HOLD_NSUBST = tuple(int(v) for v in FULL_SIM_HOLD_NSUBST)
    proxy.RDSF_TRANS_HOLD_TIME_S = float(FULL_SIM_HOLD_TIME_S)
    if str(FULL_SIM_ELECTRODE_THERMAL_MODE).strip().lower() == "adiabatic":
        proxy.IMPLICIT_ELECTRODE_THERMAL_COUPLING = False
        proxy.IMPLICIT_ELECTRODE_CONDUCTIVE_HEAT_SINK = False


def _mesh_sdf_full_sim_step(
    sdf_matrix,
    origin,
    spacing,
    mesh_file,
    force_builtin_regular_solid=False,
    regular_radius=None,
    regular_height=None,
):
    _prepare_proxy_for_full_sim(
        sdf_matrix,
        force_builtin_regular_solid=force_builtin_regular_solid,
        regular_radius=regular_radius,
        regular_height=regular_height,
    )
    geometry_info = proxy.sdf_to_ansys_mesh(
        sdf_matrix,
        origin,
        spacing,
        mesh_file,
        max_surface_triangles=int(FULL_SIM_MAX_SURFACE_TRIANGLES),
    )
    geometry_info["sdf_matrix"] = np.asarray(sdf_matrix, dtype=float)
    geometry_info["sdf_origin"] = np.asarray(origin, dtype=float)
    geometry_info["sdf_spacing"] = np.asarray(spacing, dtype=float)
    geometry_info["surface_partition_policy"] = "radiating_triangles_excluding_caps"
    return geometry_info


def _solve_proxy_full_sim(mapdl, mesh_file, geometry_info, voltage, step_info, initial_temp, initial_field, radiation_ref_temp, warmup=False):
    """统一调用 FirstOrderLifeProxy.solve_step；默认只跑一次正式 RDSF，避免外层 Warm 重复耗时。"""
    old_hold = float(getattr(proxy, "RDSF_TRANS_HOLD_TIME_S", FULL_SIM_HOLD_TIME_S))
    old_hemi = int(getattr(proxy, "RADIOSITY_SPACE_NODE_FACTOR", FULL_SIM_RADIOSITY_HEMI))
    old_radopt_iter = int(getattr(proxy, "RADIOSITY_RADOPT_MAX_ITER", FULL_SIM_RADOPT_MAX_ITER))
    old_ramp_time = float(getattr(proxy, "RDSF_TRANS_RAMP_TIME_S", FULL_SIM_RAMP_TIME_S))
    old_ramp_nsubst = tuple(getattr(proxy, "RDSF_TRANS_RAMP_NSUBST", FULL_SIM_RAMP_NSUBST))
    old_hold_nsubst = tuple(getattr(proxy, "RDSF_TRANS_HOLD_NSUBST", FULL_SIM_HOLD_NSUBST))
    try:
        proxy.RADIOSITY_SPACE_NODE_FACTOR = int(FULL_SIM_RADIOSITY_HEMI)
        proxy.RADIOSITY_RADOPT_MAX_ITER = int(FULL_SIM_RADOPT_MAX_ITER)
        proxy.RDSF_TRANS_RAMP_TIME_S = float(FULL_SIM_RAMP_TIME_S)
        proxy.RDSF_TRANS_RAMP_NSUBST = tuple(int(v) for v in FULL_SIM_RAMP_NSUBST)
        proxy.RDSF_TRANS_HOLD_NSUBST = tuple(int(v) for v in FULL_SIM_HOLD_NSUBST)
        proxy.RDSF_TRANS_HOLD_TIME_S = float(FULL_SIM_WARM_HOLD_TIME_S if warmup else FULL_SIM_HOLD_TIME_S)
        return proxy.solve_step(
            mapdl,
            mesh_file,
            geometry_info,
            float(voltage),
            step_info=step_info,
            initial_temp=initial_temp,
            initial_field=initial_field,
            radiation_ref_temp=float(radiation_ref_temp) if radiation_ref_temp is not None else None,
            radiation_mode="radiosity",
            allow_overtemp=False,
        )
    finally:
        proxy.RDSF_TRANS_HOLD_TIME_S = old_hold
        proxy.RADIOSITY_SPACE_NODE_FACTOR = old_hemi
        proxy.RADIOSITY_RADOPT_MAX_ITER = old_radopt_iter
        proxy.RDSF_TRANS_RAMP_TIME_S = old_ramp_time
        proxy.RDSF_TRANS_RAMP_NSUBST = old_ramp_nsubst
        proxy.RDSF_TRANS_HOLD_NSUBST = old_hold_nsubst


def _surface_thickness_p5_from_metrics(surface_metrics):
    data = surface_metrics.get("stratified_data", {}) if isinstance(surface_metrics, dict) else {}
    tri_thickness = np.asarray(data.get("tri_thickness", []), dtype=float)
    vals = tri_thickness[np.isfinite(tri_thickness) & (tri_thickness > 0.0)]
    if vals.size == 0:
        layer_thickness = np.asarray(data.get("layer_thickness", []), dtype=float)
        vals = layer_thickness[np.isfinite(layer_thickness) & (layer_thickness > 0.0)]
    return float(np.percentile(vals, 5.0)) if vals.size else float("nan")


def _compute_sdf_surface_evaporation_partition(result, geometry_info, dt_hours):
    """按真实非端面自由表面三角面分区计算蒸发退缩量。"""
    node_ids = np.asarray(result.get("node_ids", []), dtype=int)
    coords = np.asarray(result.get("coords", []), dtype=float)
    temps = np.asarray(result.get("temps", []), dtype=float)
    tris = np.asarray(geometry_info.get("radiating_triangles", []), dtype=int)
    if node_ids.size == 0 or coords.size == 0 or temps.size == 0 or tris.size == 0:
        raise RuntimeError("SDF分区退化失败：缺少节点温度或radiating_triangles")

    tri_coords = proxy._lookup_values_by_node_ids(node_ids, coords, tris.reshape(-1)).reshape(-1, 3, 3)
    tri_temps = proxy._lookup_values_by_node_ids(node_ids, temps, tris.reshape(-1)).reshape(-1, 3)
    tri_temp_c = np.mean(tri_temps, axis=1)
    tri_areas = np.asarray(proxy._triangle_areas_from_node_ids(node_ids, coords, tris), dtype=float)
    tri_centers = np.mean(tri_coords, axis=1)
    normals = np.cross(tri_coords[:, 1, :] - tri_coords[:, 0, :], tri_coords[:, 2, :] - tri_coords[:, 0, :])
    normal_len = np.linalg.norm(normals, axis=1)
    valid_normals = normal_len > 1e-18
    normals_unit = np.zeros_like(normals)
    normals_unit[valid_normals] = normals[valid_normals] / normal_len[valid_normals, None]
    # 面片节点顺序不一定稳定，复杂构型退缩必须先把法向统一成 SDF 外法向：SDF>0 为外部，外法向约等于 grad(SDF)。
    sdf_matrix = np.asarray(geometry_info.get("sdf_matrix", []), dtype=float)
    sdf_origin = np.asarray(geometry_info.get("sdf_origin", []), dtype=float)
    sdf_spacing = np.asarray(geometry_info.get("sdf_spacing", []), dtype=float)
    if sdf_matrix.ndim == 3 and sdf_origin.size == 3 and sdf_spacing.size == 3:
        try:
            grad = np.gradient(sdf_matrix, *[float(abs(v)) for v in sdf_spacing], edge_order=1)
            idx_float = (tri_centers - sdf_origin[None, :]) / sdf_spacing[None, :]
            idx = np.rint(idx_float).astype(int)
            idx[:, 0] = np.clip(idx[:, 0], 0, sdf_matrix.shape[0] - 1)
            idx[:, 1] = np.clip(idx[:, 1], 0, sdf_matrix.shape[1] - 1)
            idx[:, 2] = np.clip(idx[:, 2], 0, sdf_matrix.shape[2] - 1)
            grad_vec = np.column_stack([g[idx[:, 0], idx[:, 1], idx[:, 2]] for g in grad])
            grad_len = np.linalg.norm(grad_vec, axis=1)
            grad_unit = np.zeros_like(grad_vec)
            valid_grad = grad_len > 1e-18
            grad_unit[valid_grad] = grad_vec[valid_grad] / grad_len[valid_grad, None]
            flip = np.einsum("ij,ij->i", normals_unit, grad_unit) < 0.0
            normals_unit[flip] *= -1.0
        except Exception:
            pass

    t_k = tri_temp_c + ABS0
    active = np.isfinite(t_k) & (t_k > float(MIN_EVAP_TEMP_K)) & np.isfinite(tri_areas) & (tri_areas > 0.0)
    m_dot = np.zeros_like(t_k, dtype=float)
    m_dot[active] = A_LANG * np.exp(-B_LANG / t_k[active])
    v_recession = m_dot / RHO_W
    raw_dr = v_recession * float(dt_hours) * 3600.0
    raw_max_dr = float(np.max(raw_dr)) if raw_dr.size else 0.0
    dt_step_hours = float(dt_hours)
    if raw_max_dr > float(MAX_LOCAL_SHRINK_PER_STEP) and raw_max_dr > 0.0:
        scale = float(MAX_LOCAL_SHRINK_PER_STEP) / raw_max_dr
        dt_step_hours = max(float(DT_HOURS_MIN), float(dt_hours) * scale)
        raw_dr = v_recession * dt_step_hours * 3600.0
        raw_max_dr = float(np.max(raw_dr)) if raw_dr.size else 0.0
        log_debug(
            f"SDF分区退化步长限制: max_dr={raw_max_dr * 1e6:.3f}µm, dt={float(dt_hours):.4f}h -> {dt_step_hours:.4f}h"
        )

    mass_loss = float(np.sum(m_dot * tri_areas * dt_step_hours * 3600.0))
    active_count = int(np.count_nonzero(raw_dr > 0.0))
    diag = _diagnose_partition_surface_geometry(geometry_info, tri_centers, tri_areas, raw_dr)
    return {
        "tri_centers": tri_centers,
        "tri_normals": normals_unit,
        "tri_areas": tri_areas,
        "tri_temps_c": tri_temp_c,
        "dr_m": raw_dr,
        "dt_hours": dt_step_hours,
        "mass_loss_kg": mass_loss,
        "max_dr_m": raw_max_dr,
        "mean_dr_m": float(np.mean(raw_dr[raw_dr > 0.0])) if active_count else 0.0,
        "active_triangle_count": active_count,
        "triangle_count": int(len(tris)),
        "side_tmax_c": float(np.nanmax(tri_temp_c)) if tri_temp_c.size else float("nan"),
        "side_tmin_c": float(np.nanmin(tri_temp_c)) if tri_temp_c.size else float("nan"),
        "geometry_diag": diag,
    }


def _build_solid_cylinder_sdf_for_radius(radius, height=H0):
    radius = float(max(float(FULL_SIM_MIN_SOLID_RADIUS_M), radius))
    return proxy.create_sample_cylinder_sdf(
        nx=int(FULL_SIM_SDF_GRID_NX),
        ny=int(FULL_SIM_SDF_GRID_NY),
        nz=int(FULL_SIM_SDF_GRID_NZ),
        radius=radius,
        height=float(height),
    )


def _diagnose_partition_surface_geometry(geometry_info, tri_centers, tri_areas, dr):
    centers = np.asarray(tri_centers, dtype=float)
    areas = np.asarray(tri_areas, dtype=float)
    dr = np.asarray(dr, dtype=float)
    if centers.ndim != 2 or centers.shape[0] == 0:
        return {
            "z_min_m": float("nan"),
            "z_max_m": float("nan"),
            "r_min_m": float("nan"),
            "r_max_m": float("nan"),
            "area_total_m2": 0.0,
            "active_area_m2": 0.0,
            "cap_like_fraction": 0.0,
            "geometry_type": "unknown",
            "thickness_source": "unknown",
        }
    r = np.hypot(centers[:, 0], centers[:, 1])
    z = centers[:, 2]
    active = np.isfinite(dr[: len(centers)]) & (dr[: len(centers)] > 0.0)
    valid_area = np.isfinite(areas[: len(centers)]) & (areas[: len(centers)] > 0.0)
    z_min = float(geometry_info.get("z_min", np.nan))
    z_max = float(geometry_info.get("z_max", np.nan))
    height = max(float(geometry_info.get("height", z_max - z_min if np.isfinite(z_max - z_min) else H0)), 1e-12)
    cap_band = max(0.02 * height, 0.10e-3)
    cap_like = np.zeros(len(centers), dtype=bool)
    if np.isfinite(z_min) and np.isfinite(z_max):
        cap_like = (z <= z_min + cap_band) | (z >= z_max - cap_band)
    thickness_diag = getattr(proxy._compute_local_thickness_from_triangles_v7, "last_diag", {})
    return {
        "z_min_m": float(np.nanmin(z)),
        "z_max_m": float(np.nanmax(z)),
        "r_min_m": float(np.nanmin(r)),
        "r_max_m": float(np.nanmax(r)),
        "area_total_m2": float(np.sum(areas[valid_area])) if np.any(valid_area) else 0.0,
        "active_area_m2": float(np.sum(areas[valid_area & active])) if np.any(valid_area & active) else 0.0,
        "cap_like_fraction": float(np.count_nonzero(cap_like) / max(len(centers), 1)),
        "geometry_type": str(thickness_diag.get("geometry_type", geometry_info.get("geometry_type", "unknown"))),
        "thickness_source": str(thickness_diag.get("thickness_source", "unknown")),
    }


def _partition_area_weighted_dr(partition):
    areas = np.asarray(partition.get("tri_areas", []), dtype=float)
    dr = np.asarray(partition.get("dr_m", []), dtype=float)
    n = min(len(areas), len(dr))
    if n == 0:
        return 0.0
    areas = areas[:n]
    dr = dr[:n]
    valid = np.isfinite(areas) & (areas > 0.0) & np.isfinite(dr) & (dr > 0.0)
    if not np.any(valid):
        return 0.0
    area_sum = float(np.sum(areas[valid]))
    if area_sum <= 0.0:
        return 0.0
    return float(np.sum(areas[valid] * dr[valid]) / area_sum)


def _reinitialize_sdf_signed_distance(sdf_values, spacing):
    if not bool(SDF_EROSION_REINITIALIZE_SIGNED_DISTANCE):
        return np.asarray(sdf_values, dtype=float)
    try:
        from scipy import ndimage
    except Exception:
        return np.asarray(sdf_values, dtype=float)

    vals = np.asarray(sdf_values, dtype=float)
    inside = vals <= 0.0
    if not (np.any(inside) and np.any(~inside)):
        return vals
    sampling = tuple(float(abs(v)) for v in np.asarray(spacing, dtype=float))
    outside_dist = ndimage.distance_transform_edt(~inside, sampling=sampling)
    inside_dist = ndimage.distance_transform_edt(inside, sampling=sampling)
    return np.asarray(outside_dist - inside_dist, dtype=float)


def _apply_partition_erosion_to_sdf(sdf_matrix, origin, spacing, geometry_info, partition):
    """把真实自由三角面分区退缩量沿 SDF 外法向扩展到窄带，实现任意构型局部蒸发退化。"""
    sdf = np.asarray(sdf_matrix, dtype=float)
    new_sdf = sdf.copy()
    centers = np.asarray(partition.get("tri_centers", []), dtype=float)
    normals = np.asarray(partition.get("tri_normals", []), dtype=float)
    dr = np.asarray(partition.get("dr_m", []), dtype=float)
    if centers.ndim != 2 or centers.shape[0] == 0 or dr.size == 0 or float(np.nanmax(dr)) <= 0.0:
        return new_sdf

    spacing = np.asarray(spacing, dtype=float)
    origin = np.asarray(origin, dtype=float)
    nx, ny, nz = sdf.shape
    x = origin[0] + np.arange(nx) * spacing[0]
    y = origin[1] + np.arange(ny) * spacing[1]
    z = origin[2] + np.arange(nz) * spacing[2]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    max_spacing = float(np.max(np.abs(spacing)))
    max_dr = float(np.nanmax(dr))
    narrow_band = max(
        float(SDF_EROSION_NARROW_BAND_SPACING_MULT) * max_spacing,
        float(SDF_EROSION_NARROW_BAND_DR_MULT) * max_dr,
        float(SDF_EROSION_NARROW_BAND_MIN_M),
    )
    z_min = float(geometry_info.get("z_min", np.min(z)))
    z_max = float(geometry_info.get("z_max", np.max(z)))
    cap_guard = max(float(SDF_EROSION_CAP_GUARD_MULT) * max_spacing, 0.08e-3)
    mask = (np.abs(sdf) <= narrow_band) & (Z > z_min + cap_guard) & (Z < z_max - cap_guard)
    idx = np.argwhere(mask)
    if idx.size == 0:
        return new_sdf

    query = np.column_stack((X[mask], Y[mask], Z[mask]))
    nearest_dr = np.zeros(len(query), dtype=float)
    signed_normal_offset = np.zeros(len(query), dtype=float)
    valid_center = np.all(np.isfinite(centers), axis=1) & np.isfinite(dr[: len(centers)])
    if normals.ndim == 2 and normals.shape[0] >= len(centers):
        nrm = normals[: len(centers)]
        nrm_len = np.linalg.norm(nrm, axis=1)
        valid_center &= np.all(np.isfinite(nrm), axis=1) & (nrm_len > 1e-18)
    else:
        nrm = np.zeros_like(centers)
        valid_center &= False
    centers = centers[valid_center]
    nrm = nrm[valid_center]
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-18)[:, None]
    dr = dr[: len(valid_center)][valid_center]
    if len(centers) == 0 or len(dr) == 0:
        return new_sdf

    block = 1024
    for start in range(0, len(query), block):
        stop = min(start + block, len(query))
        diff = query[start:stop, None, :] - centers[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)
        nearest = np.argmin(dist2, axis=1)
        nearest_dr[start:stop] = dr[nearest]
        signed_normal_offset[start:stop] = np.einsum("ij,ij->i", query[start:stop] - centers[nearest], nrm[nearest])

    nearest_dr = np.clip(nearest_dr, 0.0, float(MAX_LOCAL_SHRINK_PER_STEP))
    active_band = np.abs(signed_normal_offset) <= max(2.5 * max_spacing, 2.0 * max_dr, float(SDF_EROSION_NARROW_BAND_MIN_M))
    update_values = np.zeros_like(nearest_dr)
    update_values[active_band] = nearest_dr[active_band]
    new_sdf[mask] = sdf[mask] + float(SDF_EROSION_RELAXATION) * update_values
    return _reinitialize_sdf_signed_distance(new_sdf, spacing)


def _calc_surface_radiation_from_metrics(surface_metrics):
    p_total = float(surface_metrics.get("rad_total", 0.0) or 0.0)
    p_03 = float(surface_metrics.get("rad_0_3um", 0.0) or 0.0)
    return p_total, p_03


def _full_sim_radiation_ref_temp(results):
    mode = str(FULL_SIM_RADIATION_REF_MODE).strip().lower()
    if mode == "fixed" or not results:
        return float(FULL_SIM_RADIATION_REF_TEMP_C)
    if mode == "previous_side_or_fixed":
        prev = float(results[-1].get("side_t_max", float("nan")))
        if np.isfinite(prev) and prev > 100.0:
            return float(np.clip(prev, 500.0, float(T_TARGET)))
        return float(FULL_SIM_RADIATION_REF_TEMP_C)
    return float(FULL_SIM_RADIATION_REF_TEMP_C)


def _save_surface_partition_csv(step, partition):
    if not FULL_SIM_SAVE_SURFACE_PARTITIONS:
        return ""
    step_i = int(step)
    save_every = max(1, int(FULL_SIM_SAVE_SURFACE_PARTITIONS_EVERY_N))
    if step_i != 1 and (step_i % save_every) != 0:
        return ""
    file_name = f"{FULL_SIM_SURFACE_HISTORY_PREFIX}{step_i:04d}.csv"
    centers = np.asarray(partition.get("tri_centers", []), dtype=float)
    temps = np.asarray(partition.get("tri_temps_c", []), dtype=float)
    areas = np.asarray(partition.get("tri_areas", []), dtype=float)
    dr = np.asarray(partition.get("dr_m", []), dtype=float)
    if centers.ndim != 2 or centers.shape[0] == 0:
        return ""
    try:
        with open(file_name, "w", encoding="utf-8") as f:
            f.write("tri_index,x_m,y_m,z_m,nx,ny,nz,temp_C,area_m2,dr_m\n")
            n = min(len(centers), len(temps), len(areas), len(dr))
            normals = np.asarray(partition.get("tri_normals", []), dtype=float)
            for i in range(n):
                if normals.ndim == 2 and i < len(normals):
                    nx_i, ny_i, nz_i = normals[i]
                else:
                    nx_i = ny_i = nz_i = float("nan")
                f.write(
                    f"{i},{centers[i, 0]:.10e},{centers[i, 1]:.10e},{centers[i, 2]:.10e},"
                    f"{nx_i:.10e},{ny_i:.10e},{nz_i:.10e},"
                    f"{temps[i]:.10f},{areas[i]:.10e},{dr[i]:.10e}\n"
                )
        return file_name
    except Exception as exc:
        log_debug(f"表面分区CSV保存失败: {exc}", "WARN")
        return ""


def _install_full_sim_proxy_log_filter():
    if not bool(FULL_SIM_COMPACT_LOG):
        return
    if bool(getattr(proxy, "_cv_compact_log_installed", False)):
        return
    original_log_debug = proxy.log_debug

    def _filtered_proxy_log_debug(msg, level="INFO"):
        level_text = str(level).upper()
        msg_text = str(msg)
        if level_text in ("ERROR", "FATAL"):
            original_log_debug(msg_text, level_text)
            return
        if level_text == "WARN":
            important_markers = (
                "致命",
                "失败",
                "错误",
                "为空",
                "超温",
                "不收敛",
                "zero-row",
                "zero row",
                "Check the RDSF",
            )
            if any(marker in msg_text for marker in important_markers):
                original_log_debug(msg_text, level_text)

    proxy._cv_original_log_debug = original_log_debug
    proxy.log_debug = _filtered_proxy_log_debug
    proxy._cv_compact_log_installed = True


def _safe_metric(metrics, *names, default=float("nan")):
    for name in names:
        try:
            value = float(metrics.get(name, float("nan")))
        except Exception:
            value = float("nan")
        if np.isfinite(value):
            return value
    return float(default)


def _load_open_cage_decay_sidecar(path):
    candidates = [str(path)]
    if not os.path.isabs(str(path)):
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), str(path)))
    for candidate in candidates:
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                payload = json.load(f)
            metrics = payload.get("metrics", {}) if isinstance(payload, dict) else {}
            if not isinstance(metrics, dict):
                raise ValueError(f"sidecar metrics 字段不是对象: {candidate}")
            return candidate, payload, metrics
    raise FileNotFoundError(f"找不到 open-cage sidecar JSON: {path}")


def _area_weighted_percentile(values, weights, percentile):
    vals = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    n = min(vals.size, w.size)
    if n == 0:
        return float("nan")
    vals = vals[:n]
    w = w[:n]
    valid = np.isfinite(vals) & np.isfinite(w) & (w > 0.0)
    if not np.any(valid):
        return float("nan")
    vals = vals[valid]
    w = w[valid]
    order = np.argsort(vals)
    vals = vals[order]
    w = w[order]
    cdf = np.cumsum(w) / max(float(np.sum(w)), 1.0e-30)
    q = float(np.clip(percentile, 0.0, 100.0)) / 100.0
    return float(np.interp(q, cdf, vals))


def _solve_open_cage_quasi_steady_temperature(radius_m, radius0_m, t_ref_c):
    """定电压下用 sidecar 首步能量平衡标定，随半径变化求准稳态平均温度。"""
    radius_ratio = max(float(radius_m) / max(float(radius0_m), 1e-12), 1e-6)
    ref_flux = max(net_radiation_flux_dual_band(float(t_ref_c) + ABS0, T0 + ABS0), 1e-12)
    ref_rho = max(rho_e(float(t_ref_c)), 1e-12)

    def residual(t_c):
        joule_scale = radius_ratio**2 * ref_rho / max(rho_e(t_c), 1e-12)
        rad_scale = radius_ratio * net_radiation_flux_dual_band(t_c + ABS0, T0 + ABS0) / ref_flux
        return joule_scale - rad_scale

    lo = max(500.0, T0)
    hi = 3200.0
    f_lo = residual(lo)
    f_hi = residual(hi)
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        return float(t_ref_c)
    if f_lo * f_hi > 0.0:
        grid = np.linspace(lo, hi, 160)
        vals = np.asarray([abs(residual(float(t))) for t in grid], dtype=float)
        return float(grid[int(np.nanargmin(vals))])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = residual(mid)
        if f_lo * f_mid <= 0.0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid
    return float(0.5 * (lo + hi))


def _run_open_cage_decay_curve_from_anchor(sidecar_path, metrics, anchor, output_file):
    radius0_m = _safe_metric(metrics, "tube_radius_min_mm", "tube_radius_mm_solved") * 1e-3
    path_length_m = _safe_metric(metrics, "active_layer_path_length_mm", "path_length_total_mm") * 1e-3
    if not (np.isfinite(radius0_m) and radius0_m > 0.0 and np.isfinite(path_length_m) and path_length_m > 0.0):
        raise ValueError("open-cage sidecar 缺少有效 tube_radius/path_length，不能做蒸发退化")

    t_mean0 = float(anchor.get("t_mean_c", float("nan")))
    t_max0 = float(anchor.get("t_max_c", float("nan")))
    p_ref = float(anchor.get("p_total_w", float("nan")))
    p_03_ref = float(anchor.get("p_0_3um_w", float("nan")))
    voltage = float(anchor.get("voltage_v", _safe_metric(metrics, "fixed_voltage_v", default=FIXED_VOLTAGE)))
    if not (np.isfinite(t_mean0) and np.isfinite(t_max0) and t_max0 > t_mean0):
        raise ValueError("MAPDL/sidecar 温度锚点无效，不能做蒸发退化")
    if not (np.isfinite(p_ref) and p_ref > 0.0):
        p_ref = _safe_metric(metrics, "firstorder_screen_radiation_total_w_proxy", "radiation_total_w_proxy")
    if not (np.isfinite(p_03_ref) and p_03_ref > 0.0):
        p_03_ref = _safe_metric(metrics, "firstorder_screen_radiation_0_3um_w_proxy", "radiation_0_3um_w_proxy")

    radius_m = float(radius0_m)
    fail_radius_m = radius0_m * (1.0 - float(OPEN_CAGE_DECAY_FAILURE_SHRINK_RATIO))
    dt_hours = max(float(DT_HOURS_MIN), float(OPEN_CAGE_DECAY_DT_HOURS))
    delta_hot = float(t_max0 - t_mean0)
    rows = []
    cum_hours = 0.0
    ref_flux_03 = max(net_radiation_flux_0_3um(t_mean0 + ABS0, T0 + ABS0), 1e-12)
    ref_rho = max(rho_e(t_mean0), 1e-12)
    decay_control_temp_c = float(anchor.get("decay_control_temp_c", float("nan")))
    decay_temperature_source = str(anchor.get("decay_temperature_source", "MAPDL_surface_temperature_percentile"))
    control_anchor_used = np.isfinite(decay_control_temp_c) and decay_control_temp_c > 100.0
    control_delta_hot_c = (decay_control_temp_c - t_mean0) if control_anchor_used else delta_hot
    if not (np.isfinite(control_delta_hot_c) and control_delta_hot_c > 0.0):
        control_anchor_used = False
        control_delta_hot_c = delta_hot
    if control_anchor_used:
        print(
            f"退化温度口径: {decay_temperature_source} 初始控制带 = {decay_control_temp_c:.2f}C，"
            f"作为相对MAPDL均温的热斑偏移 +{control_delta_hot_c:.2f}C；随准稳态均温演化；"
            "不读取FO寿命、不直接指定寿命"
        )
    else:
        print(
            f"退化温度口径: MAPDL Tmax-Tmean 初始热斑偏移 +{control_delta_hot_c:.2f}C；"
            "随准稳态均温演化；不读取FO寿命、不直接指定寿命"
        )

    for step in range(1, int(MAX_ITER) + 1):
        t_mean = _solve_open_cage_quasi_steady_temperature(radius_m, radius0_m, t_mean0)
        t_max = t_mean + control_delta_hot_c
        t_k = t_max + ABS0
        m_dot = A_LANG * math.exp(-B_LANG / t_k) if t_k > float(MIN_EVAP_TEMP_K) else 0.0
        v_recession = m_dot / RHO_W
        raw_dr = v_recession * dt_hours * 3600.0
        dt_step = dt_hours
        if raw_dr > MAX_LOCAL_SHRINK_PER_STEP and raw_dr > 0.0:
            dt_step = max(DT_HOURS_MIN, dt_hours * MAX_LOCAL_SHRINK_PER_STEP / raw_dr)
            raw_dr = v_recession * dt_step * 3600.0
        if radius_m - raw_dr < fail_radius_m and raw_dr > 0.0:
            raw_dr = radius_m - fail_radius_m
            dt_step = raw_dr / max(v_recession, 1e-30) / 3600.0
        new_radius_m = max(fail_radius_m, radius_m - raw_dr)
        cum_hours += dt_step
        radius_ratio = radius_m / radius0_m
        p_joule = p_ref * radius_ratio**2 * ref_rho / max(rho_e(t_mean), 1e-12)
        p_rad_03 = p_03_ref * radius_ratio * net_radiation_flux_0_3um(t_mean + ABS0, T0 + ABS0) / ref_flux_03
        side_area = 2.0 * math.pi * radius_m * path_length_m
        mass_loss = RHO_W * math.pi * max(radius_m**2 - new_radius_m**2, 0.0) * path_length_m
        shrink_ratio = 1.0 - new_radius_m / radius0_m
        rows.append({
            "step": step,
            "cum_hours": cum_hours,
            "dt_hours": dt_step,
            "radius_m": radius_m,
            "new_radius_m": new_radius_m,
            "shrink_ratio": shrink_ratio,
            "t_mean_c": t_mean,
            "t_max_c": t_max,
            "m_dot_kg_m2_s": m_dot,
            "dr_m": raw_dr,
            "mass_loss_kg": mass_loss,
            "side_area_m2": side_area,
            "p_joule_w": p_joule,
            "p_rad_0_3um_w": p_rad_03,
        })
        print(
            f"{step:>4} cum={cum_hours:>8.3f}h R={new_radius_m * 1e3:>8.5f}mm "
            f"Tmax={t_max:>8.2f}C dr={raw_dr * 1e6:>7.3f}um shrink={shrink_ratio * 100:>6.2f}%"
        )
        radius_m = new_radius_m
        if radius_m <= fail_radius_m + 1e-15:
            break
        dt_hours = adjust_time_step(dt_step, 0.0)

    total_life_hours = rows[-1]["cum_hours"] if rows else 0.0
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# ConstantVoltage open-cage MAPDL/FirstOrder 锚点定压蒸发退化结果\n")
        f.write(f"# sidecar,{sidecar_path}\n")
        f.write(f"# anchor_source,{anchor.get('source', 'unknown')}\n")
        f.write(f"# anchor_Tmean_C,{t_mean0:.10f}\n")
        f.write(f"# anchor_Tmax_C,{t_max0:.10f}\n")
        f.write(f"# anchor_power_W,{p_ref:.10f}\n")
        f.write(f"# anchor_steady_status,{anchor.get('steady_status', 'unknown')}\n")
        f.write(f"# decay_temperature_source,{decay_temperature_source}\n")
        f.write("# decay_temperature_evolution,quasi_steady_Tmean_plus_MAPDL_initial_hotspot_offset\n")
        f.write(f"# decay_control_temp_C,{decay_control_temp_c:.10f}\n")
        f.write(f"# decay_control_temp_percentile,{float(OPEN_CAGE_DECAY_CONTROL_TEMP_PERCENTILE):.10f}\n")
        f.write(f"# decay_control_temp_offset_C,{control_delta_hot_c:.10f}\n")
        f.write(f"# total_life_hours,{total_life_hours:.10f}\n")
        f.write(
            "step,cum_hours,dt_hours,radius_mm,new_radius_mm,shrink_ratio,Tmean_C,Tmax_C,"
            "m_dot_kg_m2_s,dr_um,mass_loss_mg,side_area_m2,P_joule_W,P_rad_0_3um_W\n"
        )
        for r in rows:
            f.write(
                f"{r['step']},{r['cum_hours']:.10f},{r['dt_hours']:.10f},{r['radius_m'] * 1e3:.10f},"
                f"{r['new_radius_m'] * 1e3:.10f},{r['shrink_ratio']:.10f},{r['t_mean_c']:.10f},{r['t_max_c']:.10f},"
                f"{r['m_dot_kg_m2_s']:.10e},{r['dr_m'] * 1e6:.10f},{r['mass_loss_kg'] * 1e6:.10f},"
                f"{r['side_area_m2']:.10e},{r['p_joule_w']:.10f},{r['p_rad_0_3um_w']:.10f}\n"
            )
    return total_life_hours


def _main_open_cage_mapdl_anchor_decay():
    _install_full_sim_proxy_log_filter()
    if hasattr(proxy, "_maybe_chdir_to_script_dir_for_final_design"):
        proxy._maybe_chdir_to_script_dir_for_final_design()
    sidecar_path, payload, metrics = _load_open_cage_decay_sidecar(OPEN_CAGE_DECAY_SIDECAR)
    voltage = _safe_metric(metrics, "fixed_voltage_v", default=getattr(proxy, "FIXED_VOLTAGE", FIXED_VOLTAGE))

    print("=" * 80)
    print("ConstantVoltage: open-cage MAPDL/FirstOrder 正式锚点 + 定压蒸发退化")
    print("=" * 80)
    print(f"  sidecar: {sidecar_path}")
    print("  第一步会启动 ANSYS/MAPDL，复用本目录 FirstOrderLifeProxy.py 的 final_design/open-cage 求解链路")
    print(f"  目标电压: {voltage:.4f} V")

    old_sample = getattr(proxy, "SAMPLE_GEOMETRY", "final_design")
    old_sdf = getattr(proxy, "SDF_MATRIX", None)
    old_max_tris = getattr(proxy, "MAX_SURFACE_TRIANGLES", 1500)
    mapdl = None
    mesh_file = OPEN_CAGE_MAPDL_ANCHOR_MESH_FILE
    try:
        proxy.SAMPLE_GEOMETRY = "final_design"
        proxy.SDF_MATRIX = None
        proxy.RDSF_INCLUDE_CAPS = False
        proxy.RADIATION_MODE = "radiosity"
        if hasattr(proxy, "OPEN_CAGE_SIDECAR_POWER_THERMAL_OVERRIDE"):
            proxy.OPEN_CAGE_SIDECAR_POWER_THERMAL_OVERRIDE = True
        if hasattr(proxy, "OPEN_CAGE_SIDECAR_THERMAL_ONLY_DEVICE"):
            proxy.OPEN_CAGE_SIDECAR_THERMAL_ONLY_DEVICE = True
        if hasattr(proxy, "MESH_ELEMENT_ORDER"):
            proxy.MESH_ELEMENT_ORDER = "tetra4"
        if hasattr(proxy, "MAX_SURFACE_TRIANGLES"):
            proxy.MAX_SURFACE_TRIANGLES = max(int(old_max_tris), 1500)

        sdf_matrix, origin, spacing = proxy.build_sdf_geometry()
        geometry_info = proxy.sdf_to_ansys_mesh(
            sdf_matrix,
            origin,
            spacing,
            mesh_file,
            max_surface_triangles=int(getattr(proxy, "MAX_SURFACE_TRIANGLES", 1500)),
        )
        print(
            f"  MAPDL锚点网格: nodes={geometry_info.get('n_nodes')}, elems={geometry_info.get('n_elems')}, "
            f"side_tris={len(geometry_info.get('radiating_triangles', []))}"
        )
        mapdl = proxy.launch_mapdl_robust(nproc=1, ram=4096) if hasattr(proxy, "launch_mapdl_robust") else launch_mapdl(nproc=1, ram=4096, override=True, loglevel="ERROR")
        res = proxy.solve_step(
            mapdl,
            mesh_file,
            geometry_info,
            float(voltage),
            step_info="CV-OpenCage-MAPDL-Anchor",
            initial_temp=float(getattr(proxy, "INITIAL_SOLVE_TEMP", T0)),
            initial_field=None,
            radiation_ref_temp=float(getattr(proxy, "BASELINE_RADIATION_REF_TEMP", FULL_SIM_RADIATION_REF_TEMP_C)),
            radiation_mode="radiosity",
            allow_overtemp=False,
        )
        surface_metrics = proxy.evaluate_surface_metrics(res, geometry_info)
        steady_diag = proxy.diagnose_steady_power_balance(
            res,
            surface_metrics,
            step_info="CV-OpenCage-MAPDL-Anchor",
            vf_diag=geometry_info.get("radiosity_vf_diag", {}),
        )
        partition = _compute_sdf_surface_evaporation_partition(res, geometry_info, OPEN_CAGE_DECAY_DT_HOURS)
        tri_t = np.asarray(partition.get("tri_temps_c", []), dtype=float)
        tri_a = np.asarray(partition.get("tri_areas", []), dtype=float)
        valid = np.isfinite(tri_t) & np.isfinite(tri_a) & (tri_a > 0.0)
        side_mean = float(np.sum(tri_t[valid] * tri_a[valid]) / np.sum(tri_a[valid])) if np.any(valid) else float(res.get("t_avg", float("nan")))
        side_max = float(np.nanmax(tri_t[valid])) if np.any(valid) else float(res.get("t_max", float("nan")))
        p_total = float(res.get("power", surface_metrics.get("rad_total", float("nan"))))
        p_03 = float(surface_metrics.get("rad_0_3um", _safe_metric(metrics, "firstorder_screen_radiation_0_3um_w_proxy", "radiation_0_3um_w_proxy")))
        control_percentile = float(OPEN_CAGE_DECAY_CONTROL_TEMP_PERCENTILE)
        mapdl_control_temp_c = _area_weighted_percentile(tri_t[valid], tri_a[valid], control_percentile) if np.any(valid) else float("nan")
        anchor = {
            "source": "MAPDL_FirstOrder_current_open_cage",
            "voltage_v": float(voltage),
            "t_mean_c": side_mean,
            "t_max_c": side_max,
            "decay_control_temp_c": mapdl_control_temp_c,
            "decay_temperature_source": f"MAPDL_surface_area_weighted_p{control_percentile:g}",
            "p_total_w": p_total,
            "p_0_3um_w": p_03,
            "steady_status": str(steady_diag.get("status", "unknown")),
        }
        print(
            f"  MAPDL锚点完成: side_Tmean={side_mean:.2f}C, side_Tmax={side_max:.2f}C, "
            f"P={p_total:.3f}W, steady={anchor['steady_status']}"
        )
        total_life_hours = _run_open_cage_decay_curve_from_anchor(
            sidecar_path,
            metrics,
            anchor,
            OPEN_CAGE_MAPDL_ANCHOR_RESULTS_FILE,
        )
        print(f"\n固定电压 MAPDL锚点退化寿命: {total_life_hours:.4f} h")
        print(f"✓ 结果已保存到 {OPEN_CAGE_MAPDL_ANCHOR_RESULTS_FILE}")
    finally:
        if mapdl is not None:
            try:
                mapdl.exit()
            except Exception:
                pass
        _cleanup_temp_files(mesh_file)
        proxy.SAMPLE_GEOMETRY = old_sample
        proxy.SDF_MATRIX = old_sdf
        if hasattr(proxy, "MAX_SURFACE_TRIANGLES"):
            proxy.MAX_SURFACE_TRIANGLES = old_max_tris


def _main_open_cage_sidecar_decay():
    sidecar_path, payload, metrics = _load_open_cage_decay_sidecar(OPEN_CAGE_DECAY_SIDECAR)
    radius0_m = _safe_metric(metrics, "tube_radius_min_mm", "tube_radius_mm_solved") * 1e-3
    path_length_m = _safe_metric(metrics, "active_layer_path_length_mm", "path_length_total_mm") * 1e-3
    t_mean0 = _safe_metric(
        metrics,
        "firstorder_screen_temperature_mean_area_weighted_c_proxy",
        "temperature_mean_area_weighted_c_proxy",
    )
    t_max0 = _safe_metric(metrics, "firstorder_screen_temperature_max_c_proxy", "temperature_max_c_proxy")
    p_ref = _safe_metric(metrics, "firstorder_screen_radiation_total_w_proxy", "radiation_total_w_proxy")
    p_03_ref = _safe_metric(metrics, "firstorder_screen_radiation_0_3um_w_proxy", "radiation_0_3um_w_proxy")
    voltage = _safe_metric(metrics, "fixed_voltage_v", default=FIXED_VOLTAGE)
    if not (np.isfinite(radius0_m) and radius0_m > 0.0 and np.isfinite(path_length_m) and path_length_m > 0.0):
        raise ValueError("open-cage sidecar 缺少有效 tube_radius/path_length，不能做蒸发退化")
    if not (np.isfinite(t_mean0) and np.isfinite(t_max0) and t_max0 > t_mean0):
        raise ValueError("open-cage sidecar 缺少有效 FirstOrder/温度锚点，不能做蒸发退化")

    print("=" * 80)
    print("ConstantVoltage: open-cage sidecar 准稳态定压蒸发退化")
    print("=" * 80)
    print(f"  sidecar: {sidecar_path}")
    print("  口径: fixed-voltage energy-balance scaling + Langmuir evaporation；不启动 MAPDL")
    print(f"  初始 tube radius={radius0_m * 1e3:.6f}mm, path_length={path_length_m * 1e3:.3f}mm, V={voltage:.3f}V")
    print(f"  温度锚点: Tmean={t_mean0:.2f}℃, Tmax={t_max0:.2f}℃")

    radius_m = float(radius0_m)
    fail_radius_m = radius0_m * (1.0 - float(OPEN_CAGE_DECAY_FAILURE_SHRINK_RATIO))
    dt_hours = max(float(DT_HOURS_MIN), float(OPEN_CAGE_DECAY_DT_HOURS))
    delta_hot = float(t_max0 - t_mean0)
    rows = []
    cum_hours = 0.0
    ref_flux_03 = max(net_radiation_flux_0_3um(t_mean0 + ABS0, T0 + ABS0), 1e-12)
    ref_rho = max(rho_e(t_mean0), 1e-12)

    for step in range(1, int(MAX_ITER) + 1):
        t_mean = _solve_open_cage_quasi_steady_temperature(radius_m, radius0_m, t_mean0)
        t_max = t_mean + delta_hot
        t_k = t_max + ABS0
        m_dot = A_LANG * math.exp(-B_LANG / t_k) if t_k > float(MIN_EVAP_TEMP_K) else 0.0
        v_recession = m_dot / RHO_W
        raw_dr = v_recession * dt_hours * 3600.0
        dt_step = dt_hours
        if raw_dr > MAX_LOCAL_SHRINK_PER_STEP and raw_dr > 0.0:
            dt_step = max(DT_HOURS_MIN, dt_hours * MAX_LOCAL_SHRINK_PER_STEP / raw_dr)
            raw_dr = v_recession * dt_step * 3600.0
        if radius_m - raw_dr < fail_radius_m and raw_dr > 0.0:
            raw_dr = radius_m - fail_radius_m
            dt_step = raw_dr / max(v_recession, 1e-30) / 3600.0
        new_radius_m = max(fail_radius_m, radius_m - raw_dr)
        cum_hours += dt_step
        radius_ratio = radius_m / radius0_m
        p_joule = p_ref * radius_ratio**2 * ref_rho / max(rho_e(t_mean), 1e-12)
        p_rad_03 = p_03_ref * radius_ratio * net_radiation_flux_0_3um(t_mean + ABS0, T0 + ABS0) / ref_flux_03
        side_area = 2.0 * math.pi * radius_m * path_length_m
        mass_loss = RHO_W * math.pi * max(radius_m**2 - new_radius_m**2, 0.0) * path_length_m
        shrink_ratio = 1.0 - new_radius_m / radius0_m
        rows.append(
            {
                "step": step,
                "cum_hours": cum_hours,
                "dt_hours": dt_step,
                "radius_m": radius_m,
                "new_radius_m": new_radius_m,
                "shrink_ratio": shrink_ratio,
                "t_mean_c": t_mean,
                "t_max_c": t_max,
                "m_dot_kg_m2_s": m_dot,
                "dr_m": raw_dr,
                "mass_loss_kg": mass_loss,
                "side_area_m2": side_area,
                "p_joule_w": p_joule,
                "p_rad_0_3um_w": p_rad_03,
            }
        )
        print(
            f"{step:>4} cum={cum_hours:>8.3f}h R={new_radius_m * 1e3:>8.5f}mm "
            f"Tmax={t_max:>8.2f}C dr={raw_dr * 1e6:>7.3f}um shrink={shrink_ratio * 100:>6.2f}%"
        )
        radius_m = new_radius_m
        if radius_m <= fail_radius_m + 1e-15:
            break
        dt_hours = adjust_time_step(dt_step, 0.0)

    total_life_hours = rows[-1]["cum_hours"] if rows else 0.0
    try:
        with open(OPEN_CAGE_DECAY_RESULTS_FILE, "w", encoding="utf-8") as f:
            f.write("# ConstantVoltage open-cage sidecar 准稳态定压蒸发退化结果\n")
            f.write(f"# sidecar,{sidecar_path}\n")
            f.write("# 失效判据,tube radius shrink >= 20%; 温度由首步sidecar能量平衡随半径缩放求解\n")
            f.write(f"# total_life_hours,{total_life_hours:.10f}\n")
            f.write(
                "step,cum_hours,dt_hours,radius_mm,new_radius_mm,shrink_ratio,Tmean_C,Tmax_C,"
                "m_dot_kg_m2_s,dr_um,mass_loss_mg,side_area_m2,P_joule_W,P_rad_0_3um_W\n"
            )
            for r in rows:
                f.write(
                    f"{r['step']},{r['cum_hours']:.10f},{r['dt_hours']:.10f},{r['radius_m'] * 1e3:.10f},"
                    f"{r['new_radius_m'] * 1e3:.10f},{r['shrink_ratio']:.10f},{r['t_mean_c']:.10f},{r['t_max_c']:.10f},"
                    f"{r['m_dot_kg_m2_s']:.10e},{r['dr_m'] * 1e6:.10f},{r['mass_loss_kg'] * 1e6:.10f},"
                    f"{r['side_area_m2']:.10e},{r['p_joule_w']:.10f},{r['p_rad_0_3um_w']:.10f}\n"
                )
        print(f"\n固定电压准稳态蒸发寿命: {total_life_hours:.4f} h")
        print(f"✓ 结果已保存到 {OPEN_CAGE_DECAY_RESULTS_FILE}")
    except Exception as exc:
        print(f"\n✗ 保存失败: {exc}")


def _main_sdf_rdsf_full_sim():
    _install_full_sim_proxy_log_filter()
    print("=" * 80)
    print("ConstantVoltage: SDF/RDSF 多构型全真定压蒸发退化模拟")
    print("=" * 80)
    print(f"  初始构型: {FULL_SIM_SAMPLE_GEOMETRY}")
    print(f"  电压策略: 单次内部缓爬升 + 固定电压慢跑退化, V={FIXED_VOLTAGE:.4f}V")
    print("  辐射/蒸发: 仅真实非端面自由表面；顶底不辐射、不蒸发")
    print("  求解链路: 复用 FirstOrderLifeProxy.py 的 SOLID227 + RDSF + 显式黑体外包络")

    sdf_matrix, origin, spacing = _build_full_sim_initial_sdf()
    voltage = float(FIXED_VOLTAGE)
    dt_hours = float(DT_HOURS_DEFAULT)
    solid_radius = float(R0)
    solid_height = float(H0)
    prev_temp = T0
    prev_field = None
    results = []
    initial_thickness_p5 = None
    mapdl = None

    print("\n【启动ANSYS】")
    try:
        mapdl = launch_mapdl(nproc=1, ram=4096, override=True, loglevel="ERROR")
        print(f"✓ 成功，工作目录: {getattr(mapdl, 'directory', 'N/A')}")
    except Exception as exc:
        print(f"✗ 失败: {exc}")
        return

    try:
        for step in range(MAX_ITER):
            print(f"\n{'=' * 80}")
            print(f"【SDF-RDSF步骤 {step + 1}/{MAX_ITER}】dt={dt_hours:.4f}h, V={voltage:.4f}V")
            mesh_file = f"cv_sdf_step{step}.inp"
            geometry_info = None
            try:
                builtin_solid = (
                    str(FULL_SIM_SAMPLE_GEOMETRY).strip().lower() == "solid_cylinder"
                    and FULL_SIM_SDF_MATRIX is None
                )
                force_regular = (
                    bool(FULL_SIM_USE_PROXY_REGULAR_CYLINDER_FOR_INITIAL_SOLID)
                    and builtin_solid
                    and (step == 0 or bool(FULL_SIM_SOLID_CYLINDER_ANALYTIC_UPDATE))
                )
                geometry_info = _mesh_sdf_full_sim_step(
                    sdf_matrix,
                    origin,
                    spacing,
                    mesh_file,
                    force_builtin_regular_solid=force_regular,
                    regular_radius=solid_radius,
                    regular_height=solid_height,
                )
                log_debug(
                    f"Step{step + 1} SDF网格: nodes={geometry_info['n_nodes']}, elems={geometry_info['n_elems']}, "
                    f"side_tris={len(geometry_info.get('radiating_triangles', []))}, rdsf_tris={len(geometry_info.get('rdsf_triangles', []))}"
                )
            except Exception as exc:
                log_debug(f"SDF/RDSF网格失败: {exc}", "ERROR")
                break

            step_info = f"CV-SDF-Step{step + 1}"
            try:
                initial_temp = results[-1]["t_avg"] if results else float(FULL_SIM_INITIAL_SOLVE_TEMP)
                initial_field = prev_field
                if step == 0 and ENABLE_INITIAL_WARM_START and FULL_SIM_ENABLE_INITIAL_WARM_START:
                    warm_voltages = tuple(float(v) for v in FULL_SIM_WARM_START_VOLTAGES)
                    if warm_voltages:
                        warm_temp = float(INITIAL_WARM_START_TEMP)
                        warm_field = None
                        warm_res = None
                        for i, v_warm in enumerate(warm_voltages, start=1):
                            warm_info = f"{step_info}-Warm{i}"
                            if warm_res is not None:
                                warm_temp = float(warm_res["t_avg"])
                                warm_field = (warm_res["coords"], warm_res["temps"])
                            warm_res = _solve_proxy_full_sim(
                                mapdl,
                                mesh_file,
                                geometry_info,
                                float(v_warm),
                                step_info=warm_info,
                                initial_temp=warm_temp,
                                initial_field=warm_field,
                                radiation_ref_temp=float(FULL_SIM_RADIATION_REF_TEMP_C),
                                warmup=True,
                            )
                        if warm_res is None:
                            raise RuntimeError(f"{step_info} 预热阶段未产生结果")
                        initial_temp = float(warm_res["t_avg"])
                        initial_field = (warm_res["coords"], warm_res["temps"])
                        log_debug(f"{step_info} 预热完成: Tavg={initial_temp:.2f}℃, 转入固定电压 {voltage:.4f}V")
                    else:
                        log_debug(f"{step_info} FULL_SIM_WARM_START_VOLTAGES 为空，跳过外层 Warm 预热", "WARN")
                elif step == 0 and ENABLE_INITIAL_WARM_START:
                    log_debug(
                        f"{step_info} 已跳过 SDF/RDSF 外层 Warm 预热: FULL_SIM_ENABLE_INITIAL_WARM_START=False；"
                        f"直接用均匀 {initial_temp:.0f}℃ 初值进入一次正式固定电压解，避免 Warm1/Warm2/Warm3 重复完整 RDSF。",
                        "WARN",
                    )

                res = _solve_proxy_full_sim(
                    mapdl,
                    mesh_file,
                    geometry_info,
                    voltage,
                    step_info=step_info,
                    initial_temp=initial_temp,
                    initial_field=initial_field,
                    radiation_ref_temp=_full_sim_radiation_ref_temp(results),
                    warmup=False,
                )
            except Exception as exc:
                log_debug(f"SDF/RDSF求解失败: {exc}", "ERROR")
                break
            finally:
                _cleanup_temp_files(mesh_file)

            surface_metrics = proxy.evaluate_surface_metrics(res, geometry_info)
            steady_diag = proxy.diagnose_steady_power_balance(
                res,
                surface_metrics,
                step_info=step_info,
                vf_diag=geometry_info.get("radiosity_vf_diag", {}),
            )
            partition = _compute_sdf_surface_evaporation_partition(res, geometry_info, dt_hours)
            surface_csv = _save_surface_partition_csv(step + 1, partition)
            p_rad_total, p_rad_03 = _calc_surface_radiation_from_metrics(surface_metrics)
            thickness_p5 = _surface_thickness_p5_from_metrics(surface_metrics)
            if initial_thickness_p5 is None and np.isfinite(thickness_p5) and thickness_p5 > 0.0:
                initial_thickness_p5 = thickness_p5
            shrink_ratio = (
                1.0 - thickness_p5 / initial_thickness_p5
                if initial_thickness_p5 and np.isfinite(thickness_p5)
                else float("nan")
            )

            new_origin = origin
            new_spacing = spacing
            new_solid_radius = solid_radius
            if (
                str(FULL_SIM_SAMPLE_GEOMETRY).strip().lower() == "solid_cylinder"
                and FULL_SIM_SDF_MATRIX is None
                and bool(FULL_SIM_SOLID_CYLINDER_ANALYTIC_UPDATE)
            ):
                dr_radius = _partition_area_weighted_dr(partition)
                new_solid_radius = max(float(FULL_SIM_MIN_SOLID_RADIUS_M), solid_radius - dr_radius)
                new_sdf, new_origin, new_spacing = _build_solid_cylinder_sdf_for_radius(new_solid_radius, solid_height)
                log_debug(
                    f"solid_cylinder 解析半径退化: R={solid_radius * 1e3:.6f}mm -> {new_solid_radius * 1e3:.6f}mm, "
                    f"area_weighted_dr={dr_radius * 1e6:.3f}µm；跳过粗SDF窄带直接改值，避免假空腔"
                )
            else:
                new_sdf = _apply_partition_erosion_to_sdf(sdf_matrix, origin, spacing, geometry_info, partition)
            total_time = sum(float(r["dt_hours"]) for r in results) + float(partition["dt_hours"])
            partition_diag = partition.get("geometry_diag", {}) if isinstance(partition, dict) else {}
            results.append({
                "step": step + 1,
                "geometry": str(FULL_SIM_SAMPLE_GEOMETRY),
                "height": float(geometry_info.get("height", H0)),
                "voltage": voltage,
                "dt_hours": float(partition["dt_hours"]),
                "cum_hours": float(total_time),
                "t_max": float(res.get("t_max", float("nan"))),
                "t_avg": float(res.get("t_avg", float("nan"))),
                "side_t_max": float(res.get("side_t_max", partition.get("side_tmax_c", float("nan")))),
                "power": float(res.get("power", float("nan"))),
                "current": float(res.get("current", float("nan"))),
                "resistance": float(res.get("resistance", float("nan"))),
                "p_rad_side_total": p_rad_total,
                "p_rad_side_0_3um": p_rad_03,
                "mass_loss_kg": float(partition["mass_loss_kg"]),
                "max_dr_m": float(partition["max_dr_m"]),
                "mean_dr_m": float(partition["mean_dr_m"]),
                "active_surface_triangles": int(partition["active_triangle_count"]),
                "surface_triangles": int(partition["triangle_count"]),
                "thickness_p5_m": float(thickness_p5),
                "shrink_ratio": float(shrink_ratio),
                "steady_status": str(steady_diag.get("status", "unknown")),
                "life_internal_valid": bool(steady_diag.get("life_proxy_formal_valid", False)),
                "partition_geometry_type": str(partition_diag.get("geometry_type", "unknown")),
                "partition_thickness_source": str(partition_diag.get("thickness_source", "unknown")),
                "partition_area_total_m2": float(partition_diag.get("area_total_m2", float("nan"))),
                "partition_active_area_m2": float(partition_diag.get("active_area_m2", float("nan"))),
                "partition_cap_like_fraction": float(partition_diag.get("cap_like_fraction", float("nan"))),
                "partition_r_min_m": float(partition_diag.get("r_min_m", float("nan"))),
                "partition_r_max_m": float(partition_diag.get("r_max_m", float("nan"))),
                "partition_z_min_m": float(partition_diag.get("z_min_m", float("nan"))),
                "partition_z_max_m": float(partition_diag.get("z_max_m", float("nan"))),
                "surface_partition_csv": surface_csv,
            })

            print(
                f"结果: Tmax={res['t_max']:.2f}℃, side_Tmax={results[-1]['side_t_max']:.2f}℃, "
                f"P={results[-1]['power']:.3f}W, Prad_free={p_rad_total:.3f}W, "
                f"dt={partition['dt_hours']:.4f}h, max_dr={partition['max_dr_m'] * 1e6:.3f}µm, "
                f"cum={total_time:.2f}h"
            )
            print(
                f"退化: active_tris={partition['active_triangle_count']}/{partition['triangle_count']}, "
                f"mass_loss={partition['mass_loss_kg'] * 1e6:.4f}mg, thickness_p5={thickness_p5 * 1e3 if np.isfinite(thickness_p5) else float('nan'):.4f}mm, "
                f"shrink={shrink_ratio * 100 if np.isfinite(shrink_ratio) else float('nan'):.2f}%, "
                f"geom={results[-1]['partition_geometry_type']}, source={results[-1]['partition_thickness_source']}"
            )

            if float(res.get("t_max", 0.0)) > float(T_TARGET):
                print(f"\n【超温终止】最高温度 {float(res['t_max']):.2f}℃ 超过 {T_TARGET:.0f}℃")
                break
            if np.isfinite(shrink_ratio) and shrink_ratio >= 0.20:
                print(f"\n【失效】局部特征厚度p5变化 {shrink_ratio * 100:.2f}% ≥ 20%")
                sdf_matrix = new_sdf
                origin = new_origin
                spacing = new_spacing
                solid_radius = new_solid_radius
                break
            if not (np.min(new_sdf) < 0.0 and np.max(new_sdf) > 0.0):
                print("\n【失效】SDF 已不再同时包含内/外区域，几何退化到不可继续网格化")
                sdf_matrix = new_sdf
                origin = new_origin
                spacing = new_spacing
                solid_radius = new_solid_radius
                break

            temp_change = float(res["t_max"]) - float(prev_temp)
            dt_hours = adjust_time_step(float(partition["dt_hours"]), temp_change)
            prev_temp = float(res["t_max"])
            prev_field = (res["coords"], res["temps"])
            sdf_matrix = new_sdf
            origin = new_origin
            spacing = new_spacing
            solid_radius = new_solid_radius

    except KeyboardInterrupt:
        print("\n[中断]")
    finally:
        if mapdl is not None:
            try:
                mapdl.exit()
            except Exception:
                pass

    if not results:
        print("无结果")
        return

    total_life_hours = sum(float(r["dt_hours"]) for r in results)
    print("\n" + "=" * 80)
    print("SDF/RDSF 全真退化结果汇总")
    print("=" * 80)
    print(
        f"{'步':>4} {'cum(h)':>9} {'Tmax':>9} {'sideTmax':>10} {'P(W)':>10} {'Prad(W)':>10} "
        f"{'max_dr(um)':>11} {'thick_p5(mm)':>13} {'shrink%':>9}"
    )
    for r in results:
        print(
            f"{r['step']:>4} {r['cum_hours']:>9.2f} {r['t_max']:>9.2f} {r['side_t_max']:>10.2f} "
            f"{r['power']:>10.3f} {r['p_rad_side_total']:>10.3f} {r['max_dr_m'] * 1e6:>11.3f} "
            f"{r['thickness_p5_m'] * 1e3:>13.4f} {r['shrink_ratio'] * 100:>9.2f}"
        )
    print(f"固定电压全真退化总寿命: {total_life_hours:.4f} h")

    try:
        with open(FULL_SIM_RESULTS_FILE, "w", encoding="utf-8") as f:
            f.write("# ConstantVoltage SDF/RDSF 多构型全真定压退化结果\n")
            f.write(f"# 初始构型,{FULL_SIM_SAMPLE_GEOMETRY}\n")
            f.write("# 辐射/蒸发,仅真实非端面自由表面；顶底不辐射、不蒸发\n")
            f.write(f"# 固定电压退化总寿命(h),{total_life_hours:.10f}\n")
            f.write(
                "step,geometry,cum_hours,dt_hours,height_m,voltage_V,Tmax_C,Tavg_C,side_Tmax_C,"
                "P_elec_W,current_A,resistance_ohm,P_rad_side_total_W,P_rad_side_0_3um_W,"
                "mass_loss_kg,max_dr_m,mean_dr_m,active_surface_triangles,surface_triangles,"
                "thickness_p5_m,shrink_ratio,steady_status,life_internal_valid,"
                "partition_geometry_type,partition_thickness_source,partition_area_total_m2,partition_active_area_m2,"
                "partition_cap_like_fraction,partition_r_min_m,partition_r_max_m,partition_z_min_m,partition_z_max_m,"
                "surface_partition_csv\n"
            )
            for r in results:
                f.write(
                    f"{r['step']},{r['geometry']},{r['cum_hours']:.10f},{r['dt_hours']:.10f},{r['height']:.10e},"
                    f"{r['voltage']:.10f},{r['t_max']:.10f},{r['t_avg']:.10f},{r['side_t_max']:.10f},"
                    f"{r['power']:.10f},{r['current']:.10e},{r['resistance']:.10e},{r['p_rad_side_total']:.10f},"
                    f"{r['p_rad_side_0_3um']:.10f},{r['mass_loss_kg']:.10e},{r['max_dr_m']:.10e},"
                    f"{r['mean_dr_m']:.10e},{r['active_surface_triangles']},{r['surface_triangles']},"
                    f"{r['thickness_p5_m']:.10e},{r['shrink_ratio']:.10f},{r['steady_status']},{int(r['life_internal_valid'])},"
                    f"{r.get('partition_geometry_type', 'unknown')},{r.get('partition_thickness_source', 'unknown')},"
                    f"{r.get('partition_area_total_m2', float('nan')):.10e},{r.get('partition_active_area_m2', float('nan')):.10e},"
                    f"{r.get('partition_cap_like_fraction', float('nan')):.10f},{r.get('partition_r_min_m', float('nan')):.10e},"
                    f"{r.get('partition_r_max_m', float('nan')):.10e},{r.get('partition_z_min_m', float('nan')):.10e},"
                    f"{r.get('partition_z_max_m', float('nan')):.10e},{r.get('surface_partition_csv', '')}\n"
                )
        print(f"\n✓ 结果已保存到 {FULL_SIM_RESULTS_FILE}")
    except Exception as exc:
        print(f"\n✗ 保存失败: {exc}")


# ==================== 主程序 ====================
def main():
    engine = str(FULL_SIM_ENGINE).strip().lower()
    if engine == "open_cage_mapdl_anchor_decay":
        _main_open_cage_mapdl_anchor_decay()
        return
    if engine == "open_cage_sidecar_decay":
        _main_open_cage_sidecar_decay()
        return
    if engine == "sdf_rdsf":
        _main_sdf_rdsf_full_sim()
        return
    print("=" * 80)
    print("钨发热体电热耦合+蒸发烧蚀仿真（赛题优化版本）")
    print("=" * 80)
    print("\n【赛题约束条件】")
    print("  几何: 直径5mm（固定），高度15mm（固定）")
    print("  蒸发: 只有侧面蒸发，上下圆面不参与蒸发")
    print("  温度上限: 3000℃")
    print("  散热: 真空辐射散热（无对流）")
    print("  失效条件: 尺寸变化 ≥ 20%")
    print("\n【物理模型】")
    print("  单元类型: SOLID227 (10节点四面体热电耦合)")
    print("  网格: Gmsh外部二阶四面体")
    print("  几何退化: 轴向分层局部蒸发，允许沙漏形缩颈")
    print("  散热: 真空辐射散热（无对流、无底面接触散热）")
    print(f"  电压策略: 固定电压退化模拟，V = {FIXED_VOLTAGE:.4f}V")

    z_profile, r_profile = build_initial_profile()
    height = H0
    voltage = FIXED_VOLTAGE
    dt_hours = DT_HOURS_DEFAULT
    results = []
    prev_temp = T0
    prev_field = None
    mapdl = None

    print("\n【测试网格生成】")
    try:
        n, e, _, test_mesh_file = generate_mesh_from_profile(
            r_profile, z_profile, "test_mesh.inp"
        )
        print(f"✓ 成功: {n}节点, {e}单元")
        _cleanup_temp_files(test_mesh_file)
    except Exception as exc:
        print(f"✗ 失败: {exc}")
        return

    print("\n【启动ANSYS】")
    try:
        mapdl = launch_mapdl(nproc=1, ram=4096, override=True, loglevel="ERROR")
        print(f"✓ 成功，工作目录: {getattr(mapdl, 'directory', 'N/A')}")
    except Exception as exc:
        print(f"✗ 失败: {exc}")
        return

    try:
        for step in range(MAX_ITER):
            min_radius = float(np.min(r_profile))
            avg_radius = float(np.mean(r_profile))
            print(f"\n{'=' * 80}")
            print(f"【步骤 {step + 1}/{MAX_ITER}】")
            print(
                f"状态: r_min={min_radius * 1e3:.4f}mm, r_avg={avg_radius * 1e3:.4f}mm, h={height * 1e3:.4f}mm, V={voltage:.4f}V, dt={dt_hours:.2f}h"
            )

            mesh_file = f"mesh_step{step}.inp"
            try:
                n, e, _, mesh_file = generate_mesh_from_profile(
                    r_profile, z_profile, mesh_file
                )
                log_debug(
                    f"Step{step + 1} 外部网格: {n}节点, {e}单元, file={mesh_file}"
                )
            except Exception as exc:
                log_debug(f"网格失败: {exc}", "ERROR")
                break

            step_info = f"Step{step + 1}"
            res = None
            try:
                initial_temp = results[-1]["t_avg"] if results else T0
                initial_field = prev_field

                if step == 0 and ENABLE_INITIAL_WARM_START:
                    warm_temp = 2000.0
                    warm_field = None
                    warm_res = None
                    for i, v_warm in enumerate(WARM_START_VOLTAGES, start=1):
                        warm_info = f"{step_info}-Warm{i}"
                        if warm_res is not None:
                            warm_temp = warm_res["t_avg"]
                            warm_field = (warm_res["coords"], warm_res["temps"])
                        warm_res = solve_step(
                            mapdl,
                            mesh_file,
                            v_warm,
                            avg_radius,
                            height,
                            dt_hours,
                            warm_info,
                            warm_temp,
                            warm_field,
                        )
                    if warm_res is None:
                        raise RuntimeError(f"{step_info} 预热阶段未产生结果")
                    initial_temp = warm_res["t_avg"]
                    initial_field = (warm_res["coords"], warm_res["temps"])
                    log_debug(
                        f"{step_info} 预热完成: Tavg={initial_temp:.2f}℃, 转入固定电压 {voltage:.4f}V"
                    )

                res = solve_step(
                    mapdl,
                    mesh_file,
                    voltage,
                    avg_radius,
                    height,
                    dt_hours,
                    step_info,
                    initial_temp,
                    initial_field,
                )
                if step == 0 and res["t_max"] < MIN_REASONABLE_TMAX_FOR_FIXED_VOLTAGE:
                    raise RuntimeError(
                        f"{step_info} 固定电压冷/热启动后仍落入异常低温分支: Tmax={res['t_max']:.2f}℃ @ {voltage:.4f}V"
                    )
                log_debug(
                    f"{step_info} 固定电压求解完成: Tmax={res['t_max']:.2f}℃, V={voltage:.4f}V"
                )
            except Exception as exc:
                log_debug(f"求解失败: {exc}", "ERROR")
                break
            finally:
                _cleanup_temp_files(mesh_file)

            side_temps = sample_side_surface_temperatures(
                res["coords"], res["temps"], z_profile
            )
            dt_step_hours, predicted_max_dr = limit_dt_by_max_local_shrink(
                r_profile, side_temps, dt_hours
            )
            if abs(dt_step_hours - dt_hours) > 1e-12:
                log_debug(
                    f"{step_info} 局部缩径约束生效: 预测最大缩径={predicted_max_dr * 1e6:.2f}µm, "
                    f"本步时间从 {dt_hours:.2f}h 限制到 {dt_step_hours:.4f}h"
                )
            new_profile, mass_loss, dr_layers = evaporate_profile_side_only(
                r_profile, z_profile, side_temps, dt_step_hours
            )

            p_rad_side_total, p_rad_side_0_3um = calc_radiation_power(
                res["t_avg"], r_profile, height
            )
            p_rad_side_layered = calc_side_radiation_power_from_profile(
                r_profile, z_profile, side_temps
            )
            p_rad_side_0_3um_layered = calc_side_radiation_power_0_3um_from_profile(
                r_profile, z_profile, side_temps
            )
            imbalance_ratio = abs(res["power"] - p_rad_side_layered) / max(
                abs(res["power"]), 1.0
            )
            if imbalance_ratio > ENERGY_BALANCE_TOL:
                log_debug(
                    f"{step_info} 分层侧壁辐射诊断警告：Pj={res['power']:.3f}W, "
                    f"Prad_side≈{p_rad_side_layered:.3f}W, 不平衡比={imbalance_ratio:.3f}",
                    "WARN",
                )

            results.append(
                {
                    "step": step + 1,
                    "radius": min_radius,
                    "radius_avg": avg_radius,
                    "height": height,
                    "voltage": voltage,
                    "dt_hours": dt_step_hours,
                    "p_rad_side_total": p_rad_side_total,
                    "p_rad_side_0_3um": p_rad_side_0_3um,
                    "p_rad_side_total_layered": p_rad_side_layered,
                    "p_rad_side_0_3um_layered": p_rad_side_0_3um_layered,
                    "side_temps_max": float(np.max(side_temps)),
                    "side_temps_min": float(np.min(side_temps)),
                    **res,
                }
            )

            print(
                f"\n结果: Tmax={res['t_max']:.2f}℃, Tavg={res['t_avg']:.2f}℃, P_joule={res['power']:.4f}W, I={res['current']:.4f}A"
            )
            print(
                f"      P_rad_side_total={p_rad_side_total:.4f}W, P_rad_0_3um={p_rad_side_0_3um:.4f}W, T_side_max={np.max(side_temps):.2f}℃"
            )

            if res["t_max"] > 3000.0:
                print(
                    f"\n【超温终止】控压后最高温度仍为 {res['t_max']:.2f}℃，已超过 3000℃"
                )
                break

            temp_change = res["t_max"] - prev_temp
            dt_hours = adjust_time_step(dt_step_hours, temp_change)
            prev_temp = res["t_max"]
            prev_field = (res["coords"], res["temps"])
            if (step + 1) % 5 == 0:
                new_profile = regularize_profile(new_profile, smooth_passes=1)
                log_debug(f"Step{step + 1} 几何轻度平滑已执行（3点moving average）")
            print(
                f"蒸发: 质量损失={mass_loss * 1e6:.4f}mg, 最小半径={np.min(new_profile) * 1e3:.4f}mm, 最大局部缩径={np.max(dr_layers) * 1e6:.2f}µm"
            )

            failed, reason = check_failure(new_profile, height, R0, H0)
            if failed:
                print(f"\n【失效】{reason}")
                break

            if np.min(new_profile) < 0.5e-3:
                print("\n【完成】局部半径小于0.5mm")
                break

            r_profile = new_profile

    except KeyboardInterrupt:
        print("\n[中断]")
    except Exception as exc:
        print(f"\n[错误: {exc}]")
        import traceback

        traceback.print_exc()
    finally:
        if mapdl is not None:
            try:
                mapdl.exit()
            except Exception:
                pass

    print("\n" + "=" * 80)
    print("结果汇总")
    print("=" * 80)
    if len(results) == 0:
        print("无结果")
        return

    total_life_hours = sum(float(r["dt_hours"]) for r in results)

    print(
        f"{'步骤':>4} {'r_min(mm)':>12} {'r_avg(mm)':>12} {'电压(V)':>10} {'Tmax(℃)':>10} {'P_joule(W)':>12} {'P_rad_total(W)':>14} {'P_rad_0_3um(W)':>16} {'dt(h)':>8} {'cum(h)':>8} {'电流(A)':>10}"
    )
    print("-" * 140)
    cumulative_time = 0.0
    for r in results:
        cumulative_time += float(r["dt_hours"])
        print(
            f"{r['step']:>4} {r['radius'] * 1e3:>12.4f} {r['radius_avg'] * 1e3:>12.4f} {r['voltage']:>10.4f} "
            f"{r['t_max']:>10.2f} {r['power']:>12.4f} {r['p_rad_side_total']:>14.4f} {r['p_rad_side_0_3um']:>16.4f} {r['dt_hours']:>8.2f} {cumulative_time:>8.2f} {r['current']:>10.4f}"
        )

    print("-" * 140)
    print(f"固定电压退化总寿命: {total_life_hours:.2f} h")

    # ============================================================================
    # 一阶解析寿命预测法参数计算
    # ============================================================================
    print("\n" + "=" * 80)
    print("一阶解析寿命预测法 (First-Order Analytical Lifespan Proxy)")
    print("=" * 80)

    if len(results) > 0:
        # 提取第一步（进入固定电压后的初始状态）的参数
        first_step = results[0]

        # Step 1: 初始极值温度
        T_max_K = first_step["t_max"] + 273.15
        T_max_C = first_step["t_max"]

        # Step 2: 计算极限质量蒸发率
        A_LANG = 3.9e9  # kg/(m^2·s)
        B_LANG = 1.023e5  # K
        Y_e_max = A_LANG * np.exp(-B_LANG / T_max_K)  # kg/(m^2·s)

        # Step 3: 转化为几何衰减速度
        rho_W = 19350  # kg/m^3
        v_loss = Y_e_max / rho_W  # m/s

        # Step 4: 一阶寿命预测
        L_local_min = first_step["radius"] * 2 * 0.2  # 初始最小特征尺寸（直径的20%）
        life_seconds_predicted = (
            (L_local_min * 0.20) / v_loss if v_loss > 0 else float("inf")
        )
        life_hours_predicted = life_seconds_predicted / 3600.0

        # 计算其他一阶参数
        # 1. 生命周期平均总功率
        avg_total_power = np.mean(
            [float(r["power"]) + float(r["p_rad_side_total"]) for r in results]
        )

        # 2. 0-3μm 有效辐射功率平均值
        avg_rad_0_3um = np.mean([float(r["p_rad_side_0_3um"]) for r in results])

        # 3. 温度均匀度 σ_T（初始状态）
        # 这里用侧壁温度的标准差作为代理
        side_temps_max = float(first_step["side_temps_max"])
        side_temps_min = float(first_step["side_temps_min"])
        init_t_std = (side_temps_max - side_temps_min) / 2  # 简化估计

        # 4. 最大热应力梯度 ∇T（初始状态）
        # 用最高温和平均温的差异除以特征长度
        t_avg = float(first_step["t_avg"])
        init_grad_t = (
            (T_max_C - t_avg) / (first_step["radius"] * 1e3)
            if first_step["radius"] > 0
            else 0
        )

        # 5. 最大电流密度 J_max（初始状态）
        # 电流密度 = 电流 / 截面积
        current = float(first_step["current"])
        area = np.pi * (first_step["radius"] ** 2)
        init_j_max = current / area if area > 0 else 0

        # 6. 初始电阻
        init_resistance = float(first_step["resistance"])

        # 打印一阶参数
        print(f"\n【初始稳态极值参数】")
        print(f"  最高温度 T_max:           {T_max_C:.2f} ℃ ({T_max_K:.2f} K)")
        print(f"  极限蒸发率 Y_e,max:       {Y_e_max:.4e} kg/(m²·s)")
        print(f"  几何衰减速度 v_loss:      {v_loss:.4e} m/s")
        print(f"  初始最小特征尺寸 L_min:   {L_local_min * 1e3:.4f} mm")

        print(f"\n【一阶寿命预测】")
        print(f"  预测寿命 (一阶法):        {life_hours_predicted:.2f} h")
        print(f"  全真模拟寿命:             {total_life_hours:.2f} h")
        print(
            f"  相对误差:                 {abs(life_hours_predicted - total_life_hours) / total_life_hours * 100:.2f}%"
        )

        print(f"\n【生命周期平均参数】")
        print(f"  平均总功率:               {avg_total_power:.2f} W")
        print(f"  平均0-3μm辐射功率:       {avg_rad_0_3um:.4f} W")

        print(f"\n【初始状态物理参数】")
        print(f"  温度均匀度 σ_T:           {init_t_std:.2f} ℃")
        print(f"  最大热应力梯度 ∇T:       {init_grad_t:.4e} K/m")
        print(f"  最大电流密度 J_max:      {init_j_max:.4e} A/m²")
        print(f"  初始电阻:                 {init_resistance:.6f} Ω")

        # 保存到文件
        try:
            with open("constant_voltage_results.txt", "w", encoding="utf-8") as f:
                f.write("# 寿命口径: 仅统计正式固定电压退化阶段, 不计预热/续接阶段\n")
                f.write(f"# 固定电压退化总寿命(h): {total_life_hours:.6f}\n")
                f.write(
                    "步骤,r_min(mm),r_avg(mm),高度(mm),电压(V),Tmax(C),Tavg(C),P_joule(W),P_rad_side_total(W),P_rad_side_0_3um(W),P_rad_side_total_layered(W),P_rad_side_0_3um_layered(W),"
                    "电流(A),电阻(Ω),时间步长(h),累计时间(h),T_side_max(C),T_side_min(C)\n"
                )
                total_time = 0.0
                for r in results:
                    total_time += r["dt_hours"]
                    f.write(
                        f"{r['step']},{r['radius'] * 1e3:.6f},{r['radius_avg'] * 1e3:.6f},{r['height'] * 1e3:.6f},"
                        f"{r['voltage']:.6f},{r['t_max']:.2f},{r['t_avg']:.2f},"
                        f"{r['power']:.6f},{r['p_rad_side_total']:.6f},{r['p_rad_side_0_3um']:.6f},{r['p_rad_side_total_layered']:.6f},{r['p_rad_side_0_3um_layered']:.6f},"
                        f"{r['current']:.6f},{r['resistance']:.6f},{r['dt_hours']:.2f},{total_time:.2f},"
                        f"{r['side_temps_max']:.2f},{r['side_temps_min']:.2f}\n"
                    )

                # 写入一阶参数汇总
                f.write(f"\n【一阶解析寿命预测法参数】\n")
                f.write(f"初始最高温度(℃),{T_max_C:.2f}\n")
                f.write(f"初始最高温度(K),{T_max_K:.2f}\n")
                f.write(f"极限蒸发率(kg/m²·s),{Y_e_max:.4e}\n")
                f.write(f"几何衰减速度(m/s),{v_loss:.4e}\n")
                f.write(f"初始最小特征尺寸(mm),{L_local_min * 1e3:.4f}\n")
                f.write(f"一阶预测寿命(h),{life_hours_predicted:.6f}\n")
                f.write(f"全真模拟寿命(h),{total_life_hours:.6f}\n")
                f.write(
                    f"相对误差(%),{abs(life_hours_predicted - total_life_hours) / total_life_hours * 100:.2f}\n"
                )
                f.write(f"\n【生命周期平均参数】\n")
                f.write(f"平均总功率(W),{avg_total_power:.2f}\n")
                f.write(f"平均0-3μm辐射功率(W),{avg_rad_0_3um:.4f}\n")
                f.write(f"\n【初始状态物理参数】\n")
                f.write(f"温度均匀度σ_T(℃),{init_t_std:.2f}\n")
                f.write(f"最大热应力梯度∇T(K/m),{init_grad_t:.4e}\n")
                f.write(f"最大电流密度J_max(A/m²),{init_j_max:.4e}\n")
                f.write(f"初始电阻(Ω),{init_resistance:.6f}\n")
                f.write(f"\n固定电压退化总寿命(h),{total_life_hours:.6f}\n")
            print("\n✓ 结果已保存到 constant_voltage_results.txt")
        except Exception as exc:
            print(f"\n✗ 保存失败: {exc}")
    else:
        print("无结果数据，无法计算一阶参数")


if __name__ == "__main__":
    main()
