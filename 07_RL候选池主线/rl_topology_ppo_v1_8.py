#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v1.8 赛事规则导向安全电压版：RL 不再把 0.61V 当作唯一目标，而是在 V<=100V 约束下为每个候选构型寻找接近温度上限但仍保留安全裕度的工作电压。

目标：
1. 初始坯料：直径 5 mm、高度 15 mm、纯钨。
2. 电压策略：训练/复评默认使用安全电压搜索；候选构型的 applied_voltage_v 永不超过 100V，温度硬约束 max_temp_c < 3000℃。
3. 温度目标：在寿命约束下把最高温推到约 2930℃ 的安全高温区间，避免温度过低导致 0-3μm 辐射不足，也避免逼近 3000℃ 引发蒸发寿命崩溃。
4. 物理模型：串联电阻网络、双波段辐射热平衡温度场、Langmuir 蒸发寿命、生命周期平均功率、0-3μm 有效辐射场、J_max/TG_max/温度均匀度代理。
5. 拓扑描述：当前阶段仅优化 48 维轴对称外轮廓半径，增加 0.1 mm 二维 r-z SDF/占据网格表征；肋片/空腔等 3D 构型后续再扩展。
6. 体积约束：每次动作后自动归一化，保证总体积等于初始圆柱体积。
7. 强化学习：Gymnasium 环境 + Stable-Baselines3 PPO。
8. 输出：训练日志、性能对比、最终半径、二维场 CSV/PNG、STL/STEP 候选结构包、ANSYS/FirstOrder 校准报告。

注意：本脚本输出的是"最终一步候选结构 + RL 代理二维场预测 + FirstOrder/ANSYS 回填校准接口"，不是正式比赛最终校核结果。
正式参赛结果必须由 ANSYS/COMSOL 等有限元工具对 final_design.stl 或 final_design.step 重新求解后确认。
"""

from __future__ import annotations

# ===== Windows 兼容性修复 =====
# PyTorch 2.x _dynamo 在 Windows 上调用 getpass.getuser() 时，
# getpass 模块会尝试 import pwd 和调用 os.getuid()，这两者在 Windows 上都不存在。
# 我们预先注册 pwd stub 并 mock getpass.getuser() 函数。
import os as _os
import sys as _sys
import types as _types
import platform as _platform

_os.environ["TORCHDYNAMO_DISABLE"] = "1"
_os.environ["TORCHINDUCTOR_DISABLE"] = "1"
_os.environ["TORCH_COMPILE_DISABLE"] = "1"

# 为 Unix-only 模块创建 stub
if "pwd" not in _sys.modules:
    _pwd = _types.ModuleType("pwd")
    _pwd.getpwnam = lambda x: type("obj", (object,), {"pw_dir": "", "pw_name": "user"})()
    _pwd.getpwuid = lambda x: _pwd.getpwnam("")
    _sys.modules["pwd"] = _pwd

# 在 Windows 上 mock os.getuid()
if _platform.system() == "Windows" and not hasattr(_os, "getuid"):
    _os.getuid = lambda: 0

# Mock getpass.getuser() 返回合理用户名（用闭包捕获值，避免后续 del 导致 NameError）
_WIN_USERNAME = _os.environ.get("USERNAME", _os.environ.get("USER", "user"))
if "getpass" not in _sys.modules:
    _getpass = _types.ModuleType("getpass")
    _getpass.getuser = lambda: _WIN_USERNAME
    _sys.modules["getpass"] = _getpass

del _os, _sys, _types, _platform

import os
import csv
import json
import math
import sys
import shutil
import subprocess
import importlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

RL_IMPORT_ERROR: Optional[BaseException] = None

try:
    gym = importlib.import_module("gymnasium")
    spaces = gym.spaces
except Exception as exc:  # pragma: no cover
    RL_IMPORT_ERROR = exc

    class _FallbackEnv:
        metadata: Dict[str, Any] = {}

        def reset(self, *args: Any, **kwargs: Any) -> None:
            return None

    class _FallbackBox:
        def __init__(self, low: float, high: float, shape: Tuple[int, ...], dtype: Any):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

    class _FallbackSpaces:
        Box = _FallbackBox

    class _FallbackGym:
        Env = _FallbackEnv

    gym = _FallbackGym()
    spaces = _FallbackSpaces()

try:
    plt = importlib.import_module("matplotlib.pyplot")
except Exception:  # pragma: no cover
    plt = None

try:
    PPO = importlib.import_module("stable_baselines3").PPO
    BaseCallback = importlib.import_module("stable_baselines3.common.callbacks").BaseCallback
    check_env = importlib.import_module("stable_baselines3.common.env_checker").check_env
    Monitor = importlib.import_module("stable_baselines3.common.monitor").Monitor
    _vec_env_mod = importlib.import_module("stable_baselines3.common.vec_env")
    DummyVecEnv = _vec_env_mod.DummyVecEnv
    VecNormalize = _vec_env_mod.VecNormalize
except Exception as exc:  # pragma: no cover
    if RL_IMPORT_ERROR is None:
        RL_IMPORT_ERROR = exc

    class BaseCallback:  # type: ignore[no-redef]
        def __init__(self, verbose: int = 0):
            self.verbose = verbose
            self.locals: Dict[str, Any] = {}
            self.n_calls = 0
            self.num_timesteps = 0

    PPO = None  # type: ignore[assignment]
    Monitor = None  # type: ignore[assignment]
    DummyVecEnv = None  # type: ignore[assignment]
    VecNormalize = None  # type: ignore[assignment]

    def check_env(*args: Any, **kwargs: Any) -> None:  # type: ignore[no-redef]
        return None


def ensure_rl_dependencies() -> None:
    """训练入口依赖检查：ANSYS 环境可导入物理代理，但 PPO 训练仍需要 RL 包。"""
    if RL_IMPORT_ERROR is None:
        return
    missing_name = getattr(RL_IMPORT_ERROR, "name", None) or RL_IMPORT_ERROR.__class__.__name__
    install_cmd = f'"{sys.executable}" -m pip install numpy matplotlib gymnasium stable-baselines3'
    raise SystemExit(
        "当前 Python 环境缺少 RL 训练依赖，已阻止继续进入 PPO 训练。\n"
        f"缺失/失败模块：{missing_name}\n"
        f"当前解释器：{sys.executable}\n"
        f"请先在同一环境安装依赖：{install_cmd}\n"
        "说明：ANSYS/PyMAPDL 环境只负责后续有限元/FirstOrder 校核；本脚本的 PPO 训练需要 numpy、matplotlib、gymnasium 和 stable-baselines3。"
    )


class PhysicalConstants:
    """钨材料物性与辐射/蒸发常数（v1.8 ANSYS 对齐代理模型口径）。"""

    STEFAN_BOLTZMANN = 5.670374419e-8
    PLANCK_H = 6.62607015e-34
    PLANCK_C = 2.99792458e8
    PLANCK_K = 1.380649e-23
    TUNGSTEN_DENSITY_KG_M3 = 19350.0
    TUNGSTEN_MELTING_K = 3695.0
    TUNGSTEN_MELTING_C = TUNGSTEN_MELTING_K - 273.15
    TUNGSTEN_EMISSIVITY_SHORT = 0.35
    TUNGSTEN_EMISSIVITY_LONG = 0.15
    # 赛事给定 A=3.9e8 g/(cm²·s)，换算为 kg/(m²·s) 为 3.9e9。
    TUNGSTEN_EVAP_A_KG_M2_S = 3.9e9
    TUNGSTEN_EVAP_B_K = 1.023e5

    @staticmethod
    def get_resistivity(T_k: Any) -> Any:
        """钨电阻率 rho(T)，输入 K，输出 Ohm·m；与 FirstOrderLifeProxy 的裁剪口径一致。"""
        T = np.asarray(T_k, dtype=np.float64)
        rho_uohm_cm = (
            -0.9680
            + 1.9274e-2 * T
            + 7.8260e-6 * T**2
            - 1.8517e-9 * T**3
            + 2.0790e-13 * T**4
        )
        rho_ohm_m = np.clip(rho_uohm_cm * 1e-8, 5.6e-8, 1.5e-6)
        return float(rho_ohm_m) if rho_ohm_m.ndim == 0 else rho_ohm_m

    @staticmethod
    def get_thermal_conductivity(T_c: Any) -> Any:
        """钨热导率 k(T)，输入 ℃，输出 W/(m·K)。"""
        T = np.asarray(T_c, dtype=np.float64)
        k = np.where(
            T < 1000.0,
            173.0 - 0.045 * T,
            np.where(T < 2500.0, 128.0 - 0.025 * (T - 1000.0), 90.5 - 0.012 * (T - 2500.0)),
        )
        k = np.clip(k, 35.0, 180.0)
        return float(k) if k.ndim == 0 else k

    @staticmethod
    def get_specific_heat(T_k: Any) -> Any:
        """钨比热容 Cp(T)，输入 K，输出 J/(kg·K)。"""
        T = np.asarray(T_k, dtype=np.float64)
        cp = 128.3 + 2.1e-2 * T - 5.2e-6 * T**2 + 9.8e-10 * T**3
        cp = np.clip(cp, 120.0, 260.0)
        return float(cp) if cp.ndim == 0 else cp

    @staticmethod
    def get_evaporation_flux_kg_m2_s(T_k: Any) -> Any:
        """钨蒸发通量代理，输入 K，输出 kg/(m^2·s)。"""
        T = np.maximum(np.asarray(T_k, dtype=np.float64), 1.0)
        gamma_kg_m2_s = PhysicalConstants.TUNGSTEN_EVAP_A_KG_M2_S * np.exp(-PhysicalConstants.TUNGSTEN_EVAP_B_K / T)
        return float(gamma_kg_m2_s) if gamma_kg_m2_s.ndim == 0 else gamma_kg_m2_s


PLANCK_H = PhysicalConstants.PLANCK_H
PLANCK_C = PhysicalConstants.PLANCK_C
PLANCK_K = PhysicalConstants.PLANCK_K
LAMBDA_CUT_M = 3.0e-6
_BB_FRACTION_CACHE: Dict[float, float] = {}


def trapz_compat(y: np.ndarray, x: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if y.size < 2 or x.size < 2 or y.size != x.size:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))


def blackbody_spectral_exitance_lambda(lam_m: np.ndarray, temp_k: float) -> np.ndarray:
    lam = np.asarray(lam_m, dtype=np.float64)
    temp_k = float(max(temp_k, 1.0))
    expo = PLANCK_H * PLANCK_C / np.maximum(lam * PLANCK_K * temp_k, 1e-300)
    expo = np.clip(expo, 1e-12, 700.0)
    denom = np.expm1(expo)
    return (2.0 * math.pi * PLANCK_H * PLANCK_C**2) / np.maximum(lam**5 * denom, 1e-300)


def blackbody_fraction_0_3um(temp_k: float) -> float:
    """按 Planck 黑体谱积分计算 0-3 微米波段占比。"""
    temp_k = float(max(temp_k, 1.0))
    key = round(temp_k, 2)
    cached = _BB_FRACTION_CACHE.get(key)
    if cached is not None:
        return cached
    lam_all = np.geomspace(1.0e-9, 1.0e-4, 1600)
    eb_all = blackbody_spectral_exitance_lambda(lam_all, temp_k)
    total = trapz_compat(eb_all, lam_all)
    if total <= 0.0 or not np.isfinite(total):
        frac = 0.0
    else:
        mask = lam_all <= LAMBDA_CUT_M
        band = trapz_compat(eb_all[mask], lam_all[mask]) if np.count_nonzero(mask) >= 2 else 0.0
        frac = float(np.clip(band / total, 0.0, 1.0))
    _BB_FRACTION_CACHE[key] = frac
    return frac


def blackbody_fraction_0_3um_array(temp_k: np.ndarray) -> np.ndarray:
    temp_arr = np.asarray(temp_k, dtype=np.float64)
    return np.array([blackbody_fraction_0_3um(float(t)) for t in temp_arr.flat], dtype=np.float64).reshape(temp_arr.shape)


def net_radiation_flux_dual_band(temp_k: np.ndarray, ambient_k: float) -> np.ndarray:
    """与 FirstOrderLifeProxy 对齐的双波段净辐射通量，输出 W/m²。"""
    t = np.maximum(np.asarray(temp_k, dtype=np.float64), 1.0)
    t_env = float(max(ambient_k, 1.0))
    f_hot = blackbody_fraction_0_3um_array(t)
    f_env = blackbody_fraction_0_3um(t_env)
    q_short = PhysicalConstants.TUNGSTEN_EMISSIVITY_SHORT * PhysicalConstants.STEFAN_BOLTZMANN * (
        f_hot * t**4 - f_env * t_env**4
    )
    q_long = PhysicalConstants.TUNGSTEN_EMISSIVITY_LONG * PhysicalConstants.STEFAN_BOLTZMANN * (
        (1.0 - f_hot) * t**4 - (1.0 - f_env) * t_env**4
    )
    return np.maximum(q_short + q_long, 0.0)


def net_radiation_flux_0_3um(temp_k: np.ndarray, ambient_k: float) -> np.ndarray:
    """0-3μm 波段净出射辐射通量，输出 W/m²。"""
    t = np.maximum(np.asarray(temp_k, dtype=np.float64), 1.0)
    t_env = float(max(ambient_k, 1.0))
    f_hot = blackbody_fraction_0_3um_array(t)
    f_env = blackbody_fraction_0_3um(t_env)
    q_short = PhysicalConstants.TUNGSTEN_EMISSIVITY_SHORT * PhysicalConstants.STEFAN_BOLTZMANN * (
        f_hot * t**4 - f_env * t_env**4
    )
    return np.maximum(q_short, 0.0)


def add_radial_fins(radii: np.ndarray, n_fins: int = 4, fin_height: float = 0.3, fin_width: float = 1.0, height_mm: float = 15.0) -> np.ndarray:
    """v1.8 可选简单肋片参数化：在基础轴向半径轮廓上增加局部半径。"""
    radii_out = np.asarray(radii, dtype=np.float64).copy()
    z = np.linspace(0.0, height_mm, len(radii_out))
    for i, zi in enumerate(z):
        for fin_z in np.linspace(2.0, 13.0, int(max(n_fins, 1))):
            if abs(zi - fin_z) < fin_width / 2.0:
                radii_out[i] += fin_height
    return radii_out


def parse_key_value_text(path: Path) -> Dict[str, str]:
    data: Dict[str, str] = {}
    if not path.exists():
        return data
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("【") or "," not in line:
                continue
            key, value = line.split(",", 1)
            data[key.strip()] = value.strip()
    return data


def as_float_or_none(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        val = float(value)
        return val if np.isfinite(val) else None
    except Exception:
        return None


def load_ansys_reference(tools_dir: Path) -> Dict[str, Any]:
    """读取 FirstOrderLifeProxy 已输出的一阶寿命代理指标，用作 RL 代理校准/报告基准。"""
    tools_dir = Path(tools_dir)
    life_path = tools_dir / "first_order_life_proxy.txt"
    stats_path = tools_dir / "temperature_statistics.txt"
    temp_path = tools_dir / "temperature_distribution.csv"
    life = parse_key_value_text(life_path)
    stats = parse_key_value_text(stats_path)
    ref = {
        "source_files": [str(life_path), str(stats_path), str(temp_path)],
        "voltage_span_v": as_float_or_none(life.get("电压场重构Vspan_V")),
        "electric_power_w": as_float_or_none(life.get("电功率P_elec_W")),
        "avg_lifecycle_total_power_w": as_float_or_none(life.get("生命周期平均总功率W") or life.get("生命周期平均总功率_W") or life.get("电功率P_elec_W")),
        "current_a": as_float_or_none(life.get("电流I_A")),
        "resistance_ohm": as_float_or_none(life.get("电阻R_ohm")),
        "tmax_c": as_float_or_none(life.get("最高温度T_max_C") or stats.get("最高温度_C")),
        "side_tmax_c": as_float_or_none(life.get("侧壁最高温_C")),
        "side_tavg_c": as_float_or_none(life.get("侧壁平均温度_C")),
        "side_temp_range_c": as_float_or_none(life.get("侧壁温差_C") or stats.get("侧壁温差_C")),
        "surface_temp_sigma_c": as_float_or_none(life.get("侧壁辐射表面温度标准差sigma_T_surface_C") or stats.get("温度标准差_C")),
        "max_temp_gradient_k_m": as_float_or_none(life.get("真实最大温度梯度TG_max_K_m") or life.get("温度梯度代理grad_t_proxy_K_m")),
        "j_max_a_m2": as_float_or_none(life.get("重构最大电流密度J_max_A_m2") or life.get("真实最大电流密度J_max_A_m2") or life.get("电压场重构Jmax_A_m2")),
        "j_avg_a_m2": as_float_or_none(life.get("平均电流密度J_avg_A_m2")),
        "y_e_max_kg_m2_s": as_float_or_none(life.get("极限蒸发率Y_e_max_kg_m2_s")),
        "v_loss_m_s": as_float_or_none(life.get("几何衰减速度v_loss_m_s")),
        "failure_local_feature_m": as_float_or_none(life.get("失效控制局部厚度_m") or life.get("局部厚度median_m")),
        "life_h": as_float_or_none(life.get("一阶预测寿命h")),
        "life_trustworthy": as_float_or_none(life.get("寿命代理当前边界内部可信")),
        "radiation_total_w": as_float_or_none(life.get("自由辐射对比功率P_rad_free_diag_W") or life.get("稳态能量闭合_P_rad_free_diag_W")),
        "radiation_0_3um_w": as_float_or_none(life.get("0_3um自由辐射对比功率W")),
        "energy_balance_status": life.get("稳态能量闭合状态") or stats.get("稳态能量闭合状态"),
        "energy_balance_residual_ratio": as_float_or_none(life.get("稳态能量闭合_不闭合比例") or stats.get("稳态能量闭合不闭合比例")),
        "temperature_limit_status": life.get("全局温度硬上限状态") or stats.get("全局温度硬上限状态"),
        "side_temperature_limit_status": life.get("侧壁温度硬上限状态") or stats.get("侧壁温度硬上限状态"),
    }
    ref["available"] = any(v is not None for k, v in ref.items() if k != "source_files")
    return ref


@dataclass(frozen=True)
class Config:
    # 几何与规则参数
    diameter_mm: float = 5.0
    height_mm: float = 15.0
    voxel_dz_mm: float = 0.1
    voxel_dr_mm: float = 0.1
    n_control: int = 48  # RL 主干控制点数量；内部插值到 0.1 mm 物理网格，降低训练维度
    n_action_fins: int = 0  # 旧接口保留；规律化肋片/圆环/凹坑/波纹统一走 n_action_patterns
    n_action_cavity: int = 0
    n_action_patterns: int = 16  # 规律结构特征：环肋、凹槽/凹坑、中心对称波纹、二级浅环纹分开控制
    total_action_dims: int = 64  # 48(主干半径) + 16(低维结构族)，比 48+8 更细但仍明显低于逐体素/自由拓扑
    voltage_v: float = 0.61  # 安全电压搜索的初始探针；不是最终固定工况
    voltage_target_v: float = 0.0  # 0 表示按温度目标自动选 V，而不是固定低压
    voltage_final_v: float = 100.0  # 赛事电压上限；RL 代理内 applied_voltage_v 永不超过该值
    voltage_curriculum: Tuple[float, ...] = (0.0,)  # 0 为自动安全电压搜索哨兵值
    use_safe_voltage_search: bool = True
    voltage_search_min_v: float = 0.05
    voltage_search_start_v: float = 0.61
    voltage_search_iters: int = 8
    voltage_temperature_tolerance_c: float = 8.0
    max_temp_c: float = 3000.0
    target_max_temp_c: float = 2930.0  # 在寿命硬约束下尽量贴近温度上限，留约70℃代理安全裕度
    ambient_k: float = 300.0

    # 材料与辐射参数
    density_kg_m3: float = PhysicalConstants.TUNGSTEN_DENSITY_KG_M3
    emissivity_short: float = PhysicalConstants.TUNGSTEN_EMISSIVITY_SHORT  # 0-3 微米估计发射率
    emissivity_long: float = PhysicalConstants.TUNGSTEN_EMISSIVITY_LONG  # >3 微米估计发射率
    sigma: float = PhysicalConstants.STEFAN_BOLTZMANN
    evap_a_kg_m2_s: float = PhysicalConstants.TUNGSTEN_EVAP_A_KG_M2_S
    evap_b_k: float = PhysicalConstants.TUNGSTEN_EVAP_B_K

    # 形状约束
    min_radius_mm: float = 1.65  # 禁止把细颈/哑铃作为默认搜索捷径，保留浅槽/环肋所需的有限起伏
    max_radius_mm: float = 4.8
    max_episode_steps: int = 100
    action_scale_mm: float = 0.10
    smooth_weight: float = 0.06
    curvature_weight: float = 0.035
    temp_uniform_weight: float = 0.55
    evaporation_weight: float = 0.18
    efficiency_weight: float = 1.50
    life_bonus_weight: float = 1.20
    voltage_curriculum_start_v: float = 0.0  # 0 表示训练步使用安全电压搜索
    final_eval_voltage_v: float = 0.0  # 0 表示最终候选也按 target_max_temp_c 自动选安全电压
    ansys_reference_voltage_v: float = 0.61
    target_power_w: float = 470.0
    target_resistance_ohm: float = 7.9e-4
    # target_power_w 仅作为旧 FirstOrder 量级诊断；reward 主归一化改用当前安全电压下的初始圆柱基准。
    achievable_target_fraction: float = 0.75
    resistance_reward_weight: float = 2.0
    power_reward_weight: float = 1.6
    shape_change_target_mm: float = 0.10
    min_shape_change_mm: float = 0.02
    min_safe_neck_ratio: float = 0.78  # 低于该值时按细颈热点风险处理，不再奖励哑铃增阻
    volume_tolerance: float = 1e-8
    temperature_model_cap_k: float = 6000.0
    soft_temp_limit_k: float = 2600.0
    target_temp_low_c: float = 2880.0
    target_temp_high_c: float = 2970.0
    hard_temp_margin_c: float = 30.0
    min_life_ratio: float = 0.30
    full_score_life_ratio: float = 0.50
    temp_uniformity_target_sigma_c: float = 35.0
    tg_target_k_m: float = 6.0e4
    j_nonuniformity_target: float = 2.0
    power_balance_target_ratio: float = 0.05
    effective_area_target_ratio: float = 1.06
    hot_effective_area_target_ratio: float = 1.03  # 只奖励真正接近高温的可见面积，避免冷肋片/冷环槽虚增面积
    surface_area_target_ratio: float = 1.08
    area_visibility_min: float = 0.90
    area_usefulness_min: float = 0.92  # effective_area_ratio / surface_area_ratio，低于该值说明新增面积多为无用/遮挡面积
    hot_area_temperature_threshold_c: float = 2850.0  # 低于该温度的新增面积按“冷面积”处理，不应抵消辐射下降
    temperature_shape_heat_exponent: float = 0.02  # 钨轴向导热强，半径起伏对局部热点的放大不能过强
    temperature_shape_cooling_exponent: float = 0.006  # 避免浅环纹被代理过度判为冷面积，保留高温有效面积搜索空间
    temperature_shape_smoothing_passes: int = 12
    enable_shortwave_texture_enhancement: bool = True  # 保守模拟热微纹理/浅环槽对0-3μm表观发射率的增益，最终仍需 FirstOrder 校核
    shortwave_texture_enhancement_max: float = 1.04
    shortwave_texture_slope_target: float = 0.18
    shortwave_texture_hot_area_floor: float = 0.90
    min_reward_radiation_ratio: float = 1.00  # reward 中低于圆柱 0-3μm 辐射即按失败方向惩罚
    min_reward_hot_effective_area_ratio: float = 0.98
    min_power_retention_ratio: float = 0.96  # 候选若没有打败圆柱，不允许靠降安全电压/降功率伪装成进展
    min_export_radiation_ratio: float = 1.004  # final_design 必须优于圆柱；代理微纹理增益较保守时允许先导出给 FirstOrder 复核
    min_export_effective_area_ratio: float = 0.999
    min_export_hot_effective_area_ratio: float = 0.95
    min_export_power_retention_ratio: float = 0.995
    structured_seed_enabled: bool = True
    structured_seed_max_count: int = 64
    pattern_end_guard_fraction: float = 0.10  # 端部电极附近少改动，保证边界和后处理选区稳定
    pattern_max_ring_height_mm: float = 0.45
    pattern_max_groove_depth_mm: float = 0.18
    pattern_max_corrugation_mm: float = 0.20
    pattern_max_neck_mm: float = 0.0  # 旧版细颈/鼓包动作保留字段；本版动作解码不再使用
    use_firstorder_temperature_profile: bool = True
    firstorder_temperature_csv: str = "codex coding/outputs_v1_8/baseline_cylinder_firstorder/temperature_distribution.csv"
    firstorder_temp_sigma_floor_c: float = 25.0
    firstorder_temp_profile_rmse_target_c: float = 45.0
    v13_reference_net_radiation_w: float = 419.08
    use_manual_radial_fins: bool = False  # 不再给所有候选手动叠加隐藏肋片，肋片/收缩由动作显式学习
    manual_fin_count: int = 4
    manual_fin_height_mm: float = 0.4
    manual_fin_width_mm: float = 1.0
    shape_history_interval: int = 10
    ansys_tools_dir: str = "codex coding/outputs_v1_8/firstorder_work"
    ansys_feedback_json: str = "codex coding/outputs_v1_8/ansys_result_summary.json"
    calibration_report_json: str = "codex coding/outputs_v1_8/calibration_report.json"
    use_firstorder_feedback_calibration: bool = True  # 允许下一轮训练读取上一轮 FirstOrder/ANSYS 回填误差修正代理评分
    calibration_multiplier_min: float = 0.50
    calibration_multiplier_max: float = 2.00
    ansys_python_exe: str = "C:/Users/Gu-02/miniconda3/envs/ansys/python.exe"
    firstorder_script: str = "FirstOrderLifeProxy.py"
    sync_firstorder_geometry: bool = True
    firstorder_work_dir: str = "firstorder_work"  # 由 RL 管理的 FirstOrder 独立工作目录，避免污染工作区根目录
    auto_run_firstorder_after_training: bool = False  # FirstOrderLifeProxy 仍固定 0.61V，默认不同步启动以免误读安全电压结果

    # 多保真候选池与残差代理策略：先候选池重排序，样本足够后再训练残差模型。
    candidate_pool_dir: str = "candidate_pool"
    candidate_pool_size: int = 80
    candidate_pool_export_size: int = 80
    candidate_pool_min_l2_mm: float = 0.06
    candidate_pool_min_signature_distance: float = 0.10
    residual_rank_only_max_samples: int = 20
    residual_simple_model_min_samples: int = 20
    residual_simple_model_max_samples: int = 80
    residual_mlp_min_samples: int = 100

    # 训练参数：v1.8 保守验证版：修正串联电阻、目标功率/电阻奖励与 best_progress 导出。
    total_timesteps: int = 100_000
    seed: int = 42
    seeds: Tuple[int, ...] = (42, 43, 44)
    n_steps: int = 1024
    batch_size: int = 256
    learning_rate: float = 2.0e-4
    gamma: float = 0.985
    gae_lambda: float = 0.94
    clip_range: float = 0.18
    ent_coef: float = 0.006
    output_dir: str = "codex coding/outputs_v1_8"

    @property
    def sdf_radius_extent_mm(self) -> float:
        # SDF 网格径向覆盖优化允许的最大半径，避免外凸结构被截断。
        return self.max_radius_mm

    @property
    def radius0_mm(self) -> float:
        return self.diameter_mm / 2.0

    @property
    def target_volume_mm3(self) -> float:
        return math.pi * self.radius0_mm**2 * self.height_mm

    @property
    def n_voxel_z(self) -> int:
        # 保持与 v1.2 一致的 150 个轴向等效单元；每个单元代表 0.1 mm 厚度。
        return int(round(self.height_mm / self.voxel_dz_mm))

    @property
    def n_voxel_r(self) -> int:
        return int(round(self.sdf_radius_extent_mm / self.voxel_dr_mm)) + 1


class VoxelThermalTopologyEnv(gym.Env):
    """最简轴对称拓扑优化环境。

    状态：
    - n_control 个归一化半径；
    - 由二维 r-z SDF/占据网格压缩得到的径向填充、温度、蒸发、辐射、J 密度、局部寿命特征；
    - 辐射/效率/寿命/生命周期平均辐射、温度目标偏差、有效可见辐射面积、均匀性、TG_max、J_max 等全局指标。

    动作：
    - 当前阶段仅启用 n_control 维连续外轮廓半径扰动；
    - 肋片/空腔动作维度暂时禁用，保留接口用于后续 3D 构型扩展。
    - 约束层继续保证体积守恒、整体性和端面位置不变。

    奖励：
    - 在 V<=100V、max_temp_c<3000℃ 硬约束下，把最高温稳定推向约 2930℃ 的安全高温区间；电压只用于求安全工作点；
    - 最大化 0-3 微米净辐射功率、有效可见辐射面积、面积有效性、0-3 微米能量转换效率、生命周期平均辐射/总功率；
    - 按评分规则强惩罚 life_ratio<30%，鼓励 life_ratio>=50%；
    - 惩罚温度不均匀、局部蒸发峰值、TG_max、J_max 非均匀、自遮挡、隐藏/无用面积过多、粗糙和曲率。
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        # v1.8+ 动作空间：48 个主干半径扰动 + 规律化结构特征参数。
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(cfg.total_action_dims,), dtype=np.float32)
        # 状态 = 半径/斜率/曲率/SDF填充/温度/蒸发/辐射/J密度/局部寿命 各48 + 全局20
        obs_dim = cfg.n_control * 9 + 20
        self.observation_space = spaces.Box(low=-8.0, high=8.0, shape=(obs_dim,), dtype=np.float32)
        self.step_count = 0
        self.radii_control = np.full(cfg.n_control, cfg.radius0_mm, dtype=np.float64)
        self.proxy_calibration = self.load_proxy_calibration()
        self.firstorder_temperature_profile = self.load_firstorder_temperature_profile()
        self.initial_metrics = self.evaluate_physics(self.evaluation_radii_control(self.radii_control), voltage_v=self.cfg.final_eval_voltage_v, update_thermal_memory=False)
        self.best_score = -1e30
        self.best_radii = self.radii_control.copy()
        self.best_metrics = dict(self.initial_metrics)
        # v1.8+：即使暂无严格可行解，也保存“辐射/有效面积/构型改变”进展，但最终导出仍需过基线门槛。
        self.best_progress_score = self.progress_selection_score(self.initial_metrics)
        self.best_progress_radii = self.radii_control.copy()
        self.best_progress_metrics = dict(self.initial_metrics)
        self.metrics_history: List[Dict[str, float]] = []
        self.shape_history: List[Tuple[int, np.ndarray]] = []
        self.candidate_pool: List[Dict[str, Any]] = []
        self.inject_structured_seed_candidates()

    def load_proxy_calibration(self) -> Dict[str, float]:
        """读取上一轮 FirstOrder/ANSYS 回填倍率，用于把 RL 代理往真实求解结果校准；无文件时退化为1。"""
        defaults = {
            "temperature_multiplier": 1.0,
            "radiation_multiplier": 1.0,
            "life_ratio_multiplier": 1.0,
        }
        if not getattr(self.cfg, "use_firstorder_feedback_calibration", False):
            return defaults
        path = Path(getattr(self.cfg, "calibration_report_json", ""))
        if not path.exists():
            return defaults
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            multipliers = data.get("recommended_multipliers", {}) if isinstance(data, dict) else {}
            for key in list(defaults.keys()):
                value = multipliers.get(key)
                if value is None:
                    continue
                value_f = float(value)
                if np.isfinite(value_f) and value_f > 0.0:
                    defaults[key] = float(np.clip(value_f, self.cfg.calibration_multiplier_min, self.cfg.calibration_multiplier_max))
        except Exception:
            return defaults
        return defaults

    def load_firstorder_temperature_profile(self) -> Dict[str, Any]:
        """读取 FirstOrder 圆柱温度分布，压缩成轴向 profile，供 RL 温度场对齐和报告使用。"""
        disabled = not getattr(self.cfg, "use_firstorder_temperature_profile", True)
        path = Path(getattr(self.cfg, "firstorder_temperature_csv", ""))
        if disabled or not path.exists():
            return {"available": False, "path": str(path), "reason": "disabled_or_missing"}
        try:
            rows: Dict[float, List[float]] = {}
            with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    z_raw = row.get("z_m")
                    t_raw = row.get("temperature_C")
                    if z_raw is None or t_raw is None:
                        continue
                    z_mm = round(float(z_raw) * 1000.0, 6)
                    t_c = float(t_raw)
                    if np.isfinite(z_mm) and np.isfinite(t_c):
                        rows.setdefault(z_mm, []).append(t_c)
            if not rows:
                return {"available": False, "path": str(path), "reason": "no_temperature_rows"}
            z_src = np.array(sorted(rows.keys()), dtype=np.float64)
            t_src = np.array([float(np.mean(rows[z])) for z in z_src], dtype=np.float64)
            z_ctrl = np.linspace(0.0, self.cfg.height_mm, self.cfg.n_control)
            z_voxel = np.linspace(0.0, self.cfg.height_mm, self.cfg.n_voxel_z)
            t_ctrl = np.interp(z_ctrl, z_src, t_src)
            t_voxel = np.interp(z_voxel, z_src, t_src)
            return {
                "available": True,
                "path": str(path),
                "z_mm": z_src,
                "temperature_c": t_src,
                "temperature_control_c": t_ctrl,
                "temperature_voxel_c": t_voxel,
                "mean_c": float(np.mean(t_src)),
                "sigma_c": float(np.std(t_src)),
                "range_c": float(np.max(t_src) - np.min(t_src)),
                "max_c": float(np.max(t_src)),
                "min_c": float(np.min(t_src)),
            }
        except Exception as exc:
            return {"available": False, "path": str(path), "error": str(exc)}

    def firstorder_temperature_alignment(self, temperature_k: np.ndarray) -> Dict[str, float]:
        """把代理轴向温度形状与 FirstOrder 圆柱温度 profile 对齐；不强行要求候选复刻温度，只惩罚异常热点/非均匀。"""
        profile = getattr(self, "firstorder_temperature_profile", {"available": False})
        if not profile.get("available"):
            return {
                "firstorder_temp_profile_available": 0.0,
                "firstorder_temp_profile_rmse_c": 0.0,
                "firstorder_temp_profile_corr": 0.0,
                "firstorder_temp_sigma_ratio": 1.0,
                "firstorder_temp_range_ratio": 1.0,
            }
        t_candidate_c = np.asarray(temperature_k, dtype=np.float64) - 273.15
        t_ref_c = np.asarray(profile.get("temperature_voxel_c"), dtype=np.float64)
        if t_candidate_c.size != t_ref_c.size:
            x_old = np.linspace(0.0, self.cfg.height_mm, max(t_ref_c.size, 1))
            x_new = np.linspace(0.0, self.cfg.height_mm, t_candidate_c.size)
            t_ref_c = np.interp(x_new, x_old, t_ref_c)
        cand_shape = t_candidate_c - float(np.mean(t_candidate_c))
        ref_shape = t_ref_c - float(np.mean(t_ref_c))
        rmse = float(np.sqrt(np.mean((cand_shape - ref_shape) ** 2))) if cand_shape.size else 0.0
        cand_sigma = float(np.std(t_candidate_c))
        ref_sigma = max(float(profile.get("sigma_c", 0.0)), float(getattr(self.cfg, "firstorder_temp_sigma_floor_c", 25.0)))
        cand_range = float(np.max(t_candidate_c) - np.min(t_candidate_c)) if t_candidate_c.size else 0.0
        ref_range = max(float(profile.get("range_c", 0.0)), float(getattr(self.cfg, "firstorder_temp_sigma_floor_c", 25.0)))
        denom = float(np.linalg.norm(cand_shape) * np.linalg.norm(ref_shape))
        corr = float(np.dot(cand_shape, ref_shape) / denom) if denom > 1e-12 else 0.0
        return {
            "firstorder_temp_profile_available": 1.0,
            "firstorder_temp_profile_rmse_c": rmse,
            "firstorder_temp_profile_corr": corr,
            "firstorder_temp_sigma_ratio": cand_sigma / max(ref_sigma, 1e-12),
            "firstorder_temp_range_ratio": cand_range / max(ref_range, 1e-12),
        }

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        # 不能沿用上一回合的结构族参数；否则 reset 后观测会被上一动作的环肋/沟槽污染。
        self.current_shape_params = None
        # episode 从干净圆柱起步，探索交给 PPO 连续动作；随机初始半径会让零动作候选天然变差。
        self.radii_control = np.full(self.cfg.n_control, self.cfg.radius0_mm, dtype=np.float64)
        self.radii_control = self.enforce_constraints(self.radii_control)
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        self.step_count += 1
        action = np.asarray(action, dtype=np.float64)

        # 主干半径 + 规律化结构特征解码；随机探索受特征族约束，不做完全无规律乱挖。
        outer_perturbation, shape_params = self.decode_action(action)
        self.current_shape_params = shape_params  # 保存用于评估

        # 外轮廓扰动
        self.radii_control = self.radii_control + self.cfg.action_scale_mm * np.clip(outer_perturbation, -1.0, 1.0)
        self.radii_control = self.enforce_constraints(self.radii_control)

        # 规律化肋片/圆环/凹坑/波纹统一折算到轴向等效外轮廓，保证后续温度/蒸发选区仍可稳定输出。
        radii_eval = self.build_shape_with_cavity_and_fins(
            self.radii_control,
            shape_params["fins"],
            shape_params["cavity"]
        )
        radii_eval = self.enforce_constraints(radii_eval)

        metrics = self.evaluate_physics(radii_eval, cavity_info=shape_params["cavity"])
        reward = self.compute_topology_reward(metrics)
        metrics["reward"] = float(reward)
        self.metrics_history.append(dict(metrics, step=float(self.step_count)))
        if self.step_count == 1 or self.step_count % self.cfg.shape_history_interval == 0:
            self.shape_history.append((self.step_count, radii_eval.copy()))

        volume_error = abs(metrics["volume_mm3"] - self.cfg.target_volume_mm3) / self.cfg.target_volume_mm3
        feasible = (
            metrics["life_ratio"] >= self.cfg.min_life_ratio
            and metrics["max_temp_c"] < self.cfg.max_temp_c
            and volume_error < self.cfg.volume_tolerance
            and metrics["shape_change_l2_mm"] >= self.cfg.min_shape_change_mm
            and metrics.get("radiation_ratio", 0.0) >= self.cfg.min_reward_radiation_ratio
            and metrics.get("hot_effective_area_ratio", metrics.get("effective_area_ratio", 0.0)) >= self.cfg.min_reward_hot_effective_area_ratio
        )
        score = self.design_score(metrics, feasible)
        progress_score = self.progress_selection_score(metrics)
        self.add_candidate_to_pool(radii_eval, metrics, score, progress_score, feasible)
        if progress_score > self.best_progress_score:
            self.best_progress_score = progress_score
            self.best_progress_radii = radii_eval.copy()
            self.best_progress_metrics = dict(metrics)
        if feasible and score > self.best_score:
            self.best_score = score
            self.best_radii = radii_eval.copy()
            self.best_metrics = dict(metrics)

        terminated = False
        truncated = self.step_count >= self.cfg.max_episode_steps
        info = metrics
        return self._get_obs(), float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        # v1.8+: 使用上一步的 shape_params 构建评估半径；主干半径叠加规律化环肋/凹坑/波纹/二级浅环纹特征。
        radii_base = self.enforce_constraints(self.radii_control)
        shape_params = getattr(self, 'current_shape_params', None)
        if shape_params is not None:
            radii_eval = self.build_shape_with_cavity_and_fins(
                radii_base,
                shape_params["fins"],
                shape_params["cavity"]
            )
            cavity_pass = shape_params["cavity"]
        else:
            radii_eval = self.evaluation_radii_control(radii_base)
            cavity_pass = None
        radii_eval = self.enforce_constraints(radii_eval)
        metrics = self.evaluate_physics(radii_eval, update_thermal_memory=False, cavity_info=cavity_pass)
        r_norm = (self.radii_control / self.cfg.radius0_mm - 1.0).astype(np.float32)
        slope = np.gradient(self.radii_control, self.cfg.height_mm / max(self.cfg.n_control - 1, 1))
        curvature = np.gradient(slope, self.cfg.height_mm / max(self.cfg.n_control - 1, 1))
        slope_norm = np.clip(slope / 2.0, -5.0, 5.0).astype(np.float32)
        curvature_norm = np.clip(curvature / 4.0, -5.0, 5.0).astype(np.float32)

        field = self.build_field_state(radii_eval, metrics)
        fill_norm = field["fill_control"].astype(np.float32)
        temp_norm = np.clip((field["temperature_control_k"] - self.cfg.ambient_k) / max(self.cfg.max_temp_c + 273.15 - self.cfg.ambient_k, 1.0), 0.0, 5.0).astype(np.float32)
        evap_norm = np.clip(np.log10(field["evaporation_control_kg_m2_s"] + 1e-30) / 10.0 + 3.0, -5.0, 5.0).astype(np.float32)
        rad_norm = np.clip(field["radiation_flux_control_w_m2"] / max(metrics["radiation_flux_mean_w_m2"], 1e-12) - 1.0, -5.0, 5.0).astype(np.float32)
        j_norm = np.clip(field["current_density_control_a_m2"] / max(metrics["j_avg_a_m2"], 1e-12) - 1.0, -5.0, 5.0).astype(np.float32)
        life_norm = np.clip(np.log10(field["local_life_control_s"] + 1e-30) / 8.0, -5.0, 5.0).astype(np.float32)

        tail = np.array(
            [
                np.clip(metrics["radiation_ratio"] - 1.0, -7.0, 7.0),
                np.clip(metrics["eta_ratio"] - 1.0, -7.0, 7.0),
                np.clip(metrics["life_ratio"] - 1.0, -7.0, 7.0),
                np.clip(metrics.get("lifecycle_radiation_ratio", 1.0) - 1.0, -7.0, 7.0),
                np.clip(metrics["max_temp_c"] / self.cfg.max_temp_c, 0.0, 7.0),
                np.clip(metrics.get("temperature_target_error_c", 0.0) / 200.0, -7.0, 7.0),
                np.clip(metrics["temp_nonuniformity"], 0.0, 7.0),
                np.clip(metrics["roughness"], 0.0, 7.0),
                np.clip(metrics["curvature"], 0.0, 7.0),
                np.clip(metrics["shadow_factor"], 0.0, 7.0),
                np.clip(metrics.get("area_usefulness_ratio", 1.0), 0.0, 7.0),
                np.clip(metrics.get("radiation_visibility_efficiency", 1.0), 0.0, 7.0),
                np.clip(metrics["volume_error"], 0.0, 7.0),
                np.clip(metrics["tg_max_k_m"] / 1.0e6, 0.0, 7.0),
                np.clip(metrics["j_max_a_m2"] / 1.0e9, 0.0, 7.0),
                np.clip(metrics.get("j_nonuniformity", 0.0), 0.0, 7.0),
                np.clip(metrics.get("firstorder_temp_profile_rmse_c", 0.0) / max(self.cfg.firstorder_temp_profile_rmse_target_c, 1e-12), 0.0, 7.0),
                np.clip(metrics.get("firstorder_temp_sigma_ratio", 1.0) - 1.0, -7.0, 7.0),
                np.clip(metrics.get("hot_effective_area_ratio", metrics.get("effective_area_ratio", 1.0)) - 1.0, -7.0, 7.0),
                np.clip(self.step_count / self.cfg.max_episode_steps, 0.0, 7.0),
            ],
            dtype=np.float32,
        )
        obs = np.concatenate([r_norm, slope_norm, curvature_norm, fill_norm, temp_norm, evap_norm, rad_norm, j_norm, life_norm, tail])
        return np.nan_to_num(obs, nan=0.0, posinf=8.0, neginf=-8.0).astype(np.float32)

    def candidate_radius_distance_mm(self, radii_a: np.ndarray, radii_b: np.ndarray) -> float:
        """候选池多样性距离：以48维半径L2为主，避免 top-N 全是几乎相同的低效细腰或重复形。"""
        a = np.asarray(radii_a, dtype=np.float64)
        b = np.asarray(radii_b, dtype=np.float64)
        if a.size == 0 or b.size == 0 or a.size != b.size:
            return float("inf")
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def candidate_diversity_signature(self, radii: np.ndarray, metrics: Dict[str, Any]) -> np.ndarray:
        """候选池辅助去重签名：最小半径、颈部位置、面积有效性和温度均匀性。"""
        r = np.asarray(radii, dtype=np.float64)
        if r.size == 0:
            return np.zeros(5, dtype=np.float64)

        def mval(key: str, default: float) -> float:
            try:
                value = metrics.get(key, default)
                if value is None:
                    return float(default)
                value_f = float(value)
                return value_f if np.isfinite(value_f) else float(default)
            except Exception:
                return float(default)

        min_idx = int(np.argmin(r))
        neck_z_fraction = float(min_idx / max(r.size - 1, 1))
        return np.array(
            [
                float(np.min(r) / max(self.cfg.radius0_mm, 1e-12)),
                neck_z_fraction,
                mval("area_usefulness_ratio", 1.0),
                mval("surface_temp_sigma_c", 0.0) / max(self.cfg.temp_uniformity_target_sigma_c, 1e-12),
                mval("effective_area_ratio", 1.0),
            ],
            dtype=np.float64,
        )

    def candidate_signature_distance(self, cand_a: Dict[str, Any], cand_b: Dict[str, Any]) -> float:
        sig_a = cand_a.get("diversity_signature")
        sig_b = cand_b.get("diversity_signature")
        if sig_a is None:
            sig_a = self.candidate_diversity_signature(np.asarray(cand_a.get("radii"), dtype=np.float64), cand_a.get("metrics", {}))
        if sig_b is None:
            sig_b = self.candidate_diversity_signature(np.asarray(cand_b.get("radii"), dtype=np.float64), cand_b.get("metrics", {}))
        a = np.asarray(sig_a, dtype=np.float64)
        b = np.asarray(sig_b, dtype=np.float64)
        if a.size == 0 or b.size == 0 or a.size != b.size:
            return float("inf")
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def select_diverse_candidate_entries(self, candidates: List[Dict[str, Any]], max_count: int) -> List[Dict[str, Any]]:
        """按代理分数排序后做贪心去重，兼顾分数、半径L2和物理签名多样性。"""
        if not candidates or max_count <= 0:
            return []
        min_l2 = float(max(getattr(self.cfg, "candidate_pool_min_l2_mm", 0.0), 0.0))
        min_sig = float(max(getattr(self.cfg, "candidate_pool_min_signature_distance", 0.0), 0.0))
        sorted_candidates = sorted(candidates, key=lambda item: float(item.get("candidate_score", -1e30)), reverse=True)
        selected: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        for cand in sorted_candidates:
            radii = np.asarray(cand.get("radii"), dtype=np.float64)
            is_diverse = True
            for kept in selected:
                kept_radii = np.asarray(kept.get("radii"), dtype=np.float64)
                radius_l2 = self.candidate_radius_distance_mm(radii, kept_radii)
                signature_l2 = self.candidate_signature_distance(cand, kept)
                if radius_l2 < min_l2 and signature_l2 < min_sig:
                    is_diverse = False
                    break
            if is_diverse:
                selected.append(cand)
            else:
                skipped.append(cand)
            if len(selected) >= max_count:
                break
        if len(selected) < max_count:
            selected_keys = {int(item.get("candidate_id", -1)) for item in selected}
            for cand in skipped + sorted_candidates:
                key = int(cand.get("candidate_id", -1))
                if key in selected_keys:
                    continue
                selected.append(cand)
                selected_keys.add(key)
                if len(selected) >= max_count:
                    break
        return selected[:max_count]

    def add_candidate_to_pool(self, radii: np.ndarray, metrics: Dict[str, float], design_score_value: float, progress_score_value: float, feasible: bool) -> None:
        """保存多样化候选池，后续导出给 FirstOrder 批量重排序。"""
        pool_size = int(max(getattr(self.cfg, "candidate_pool_size", 0), 0))
        if pool_size <= 0:
            return
        candidate_score = float(design_score_value if feasible else progress_score_value)
        radii_arr = np.asarray(radii, dtype=np.float64).copy()
        signature = self.candidate_diversity_signature(radii_arr, metrics)
        neck_idx = int(np.argmin(radii_arr)) if radii_arr.size else 0
        entry = {
            "candidate_id": len(self.candidate_pool) + int(self.step_count) * 100000,
            "step": int(self.step_count),
            "feasible": bool(feasible),
            "candidate_score": candidate_score,
            "design_score": float(design_score_value),
            "progress_score": float(progress_score_value),
            "radii": radii_arr,
            "metrics": dict(metrics),
            "diversity_signature": signature,
            "diversity": {
                "radius_l2_basis": "sqrt(mean((r_i-r_j)^2)) in mm",
                "min_radius_mm": float(np.min(radii_arr)) if radii_arr.size else None,
                "neck_z_fraction": float(neck_idx / max(radii_arr.size - 1, 1)) if radii_arr.size else None,
                "neck_z_mm": float((neck_idx / max(radii_arr.size - 1, 1)) * self.cfg.height_mm) if radii_arr.size else None,
                "area_usefulness_ratio": float(metrics.get("area_usefulness_ratio", 1.0)),
                "surface_temp_sigma_c": float(metrics.get("surface_temp_sigma_c", 0.0)),
            },
        }
        self.candidate_pool.append(entry)
        self.candidate_pool = self.select_diverse_candidate_entries(self.candidate_pool, pool_size)

    def interpolate_to_voxels(self, radii_control: np.ndarray) -> np.ndarray:
        x_control = np.linspace(0.0, self.cfg.height_mm, self.cfg.n_control)
        x_voxel = np.linspace(0.0, self.cfg.height_mm, self.cfg.n_voxel_z)
        return np.interp(x_voxel, x_control, radii_control)

    def resample_to_control(self, values: np.ndarray) -> np.ndarray:
        x_voxel = np.linspace(0.0, self.cfg.height_mm, len(values))
        x_control = np.linspace(0.0, self.cfg.height_mm, self.cfg.n_control)
        return np.interp(x_control, x_voxel, np.asarray(values, dtype=np.float64))

    def build_rz_sdf_grid(self, radii_control: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """构建二维 r-z 轴对称 SDF/占据网格。

        phi(r,z)=R(z)-r：phi>=0 为材料，phi<0 为空间。
        v1.8 当前仅导出连续实心轴对称外轮廓，重点筛选浅环肋/浅槽/平滑波纹等稳定规律结构。
        """
        z_mm = np.linspace(0.0, self.cfg.height_mm, self.cfg.n_voxel_z)
        rho_mm = np.linspace(0.0, self.cfg.sdf_radius_extent_mm, self.cfg.n_voxel_r)
        radius_z = self.interpolate_to_voxels(radii_control)
        sdf = radius_z[None, :] - rho_mm[:, None]
        occupancy = (sdf >= 0.0).astype(np.float32)
        return z_mm, rho_mm, sdf, occupancy

    def smooth_1d(self, values: np.ndarray, passes: int = 2) -> np.ndarray:
        out = np.asarray(values, dtype=np.float64).copy()
        for _ in range(passes):
            if out.size >= 3:
                out[1:-1] = 0.25 * out[:-2] + 0.50 * out[1:-1] + 0.25 * out[2:]
        return out

    def compute_axisymmetric_visibility(self, radii_mm: np.ndarray, dr_dz: np.ndarray, curvature_arr: np.ndarray) -> np.ndarray:
        """轴对称外轮廓可见性代理：保留浅环肋有效面积，重点惩罚深槽/陡坡/强曲率遮挡。

        旧版用全局最大半径作 horizon，会把大部分非圆柱轮廓都判成低可见面积，导致候选池偏向无效细颈。
        这里改为局部 horizon + 温和曲率惩罚，使浅环肋/浅槽/平滑波纹能贡献 effective_area，深凹谷仍被惩罚。
        """
        cfg = self.cfg
        r = np.asarray(radii_mm, dtype=np.float64)
        slope = np.asarray(dr_dz, dtype=np.float64)
        curvature_abs = np.abs(np.asarray(curvature_arr, dtype=np.float64))
        slope_escape = 1.0 / np.sqrt(1.0 + 0.35 * slope**2)
        if r.size >= 5:
            local_max = r.copy()
            for shift in range(1, 5):
                local_max[shift:] = np.maximum(local_max[shift:], r[:-shift])
                local_max[:-shift] = np.maximum(local_max[:-shift], r[shift:])
            valley_depth = np.maximum(local_max - r, 0.0)
        else:
            valley_depth = np.zeros_like(r)
        valley_penalty = np.clip(valley_depth / max(0.75 * cfg.radius0_mm, 1e-9), 0.0, 1.0)
        curvature_penalty = np.clip(curvature_abs / max(9.0 * cfg.radius0_mm, 1e-9), 0.0, 1.0)
        visibility = slope_escape * (1.0 - 0.14 * valley_penalty) * (1.0 - 0.10 * curvature_penalty)
        return np.clip(self.smooth_1d(visibility, passes=1), 0.72, 1.0)

    def decode_action(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """解码为主干半径扰动 + 16 个低维规律结构特征。

        16 个结构参数把环肋、凹槽/凹坑、中心对称波纹、二级浅环纹分开控制；
        不再把细颈/哑铃作为动作族或 fallback，相比自由 3D 拓扑仍维度可控，后处理仍可稳定输出温度/蒸发/寿命选区。
        """
        action = np.asarray(action, dtype=np.float64)
        cfg = self.cfg
        outer_perturbation = np.zeros(cfg.n_control, dtype=np.float64)
        outer_perturbation[: min(cfg.n_control, action.size)] = action[: min(cfg.n_control, action.size)]

        pattern = {
            "enabled": bool(getattr(cfg, "n_action_patterns", 0) > 0 and action.size > cfg.n_control),
            "ring_count": 5,
            "ring_height_mm": 0.0,
            "ring_width_fraction": 0.10,
            "ring_zone_fraction": 0.82,
            "groove_count": 5,
            "groove_depth_mm": 0.0,
            "groove_width_fraction": 0.10,
            "groove_phase_fraction": 0.5,
            "corrugation_amp_mm": 0.0,
            "corrugation_cycles": 4,
            "corrugation_harmonic_ratio": 0.0,
            "corrugation_symmetry_strength": 0.85,
            "secondary_ring_count": 4,
            "secondary_ring_height_mm": 0.0,
            "secondary_ring_width_fraction": 0.07,
            "secondary_ring_phase_fraction": 0.25,
            "micro_groove_depth_mm": 0.0,
            "micro_groove_width_fraction": 0.06,
            "microtexture_phase_fraction": 0.75,
            "neck_depth_mm": 0.0,
            "neck_width_fraction": 0.18,
            "shoulder_amp_mm": 0.0,
            "shoulder_position_fraction": 0.27,
            "phase_fraction": 0.5,
        }
        if pattern["enabled"]:
            p = np.zeros(int(cfg.n_action_patterns), dtype=np.float64)
            available = min(p.size, max(action.size - cfg.n_control, 0))
            if available > 0:
                p[:available] = action[cfg.n_control:cfg.n_control + available]

            def pval(idx: int) -> float:
                return float(p[idx]) if idx < p.size else 0.0

            groove_phase = float(np.interp(pval(7), [-1, 1], [0.0, 1.0]))
            # 振幅/深度通道采用半波门控：action=0 必须代表“无新增结构”。
            # 否则 PPO 初始近零策略会默认生成中等环肋/沟槽，安全电压被压低，候选一开始就比圆柱差。
            ring_amp_gate = max(pval(1), 0.0)
            groove_amp_gate = max(pval(5), 0.0)
            corrugation_amp_gate = max(pval(8), 0.0)
            secondary_amp_gate = max(pval(13), 0.0)
            micro_amp_gate = max(pval(15), 0.0)
            pattern.update({
                "ring_count": int(np.clip(np.round(np.interp(pval(0), [-1, 1], [3, 12])), 3, 12)),
                "ring_height_mm": float(ring_amp_gate * cfg.pattern_max_ring_height_mm),
                "ring_width_fraction": float(np.interp(pval(2), [-1, 1], [0.040, 0.160])),
                "ring_zone_fraction": float(np.interp(pval(3), [-1, 1], [0.55, 0.92])),
                "groove_count": int(np.clip(np.round(np.interp(pval(4), [-1, 1], [2, 12])), 2, 12)),
                "groove_depth_mm": float(groove_amp_gate * cfg.pattern_max_groove_depth_mm),
                "groove_width_fraction": float(np.interp(pval(6), [-1, 1], [0.045, 0.180])),
                "groove_phase_fraction": groove_phase,
                "corrugation_amp_mm": float(corrugation_amp_gate * cfg.pattern_max_corrugation_mm),
                "corrugation_cycles": int(np.clip(np.round(np.interp(pval(9), [-1, 1], [2, 10])), 2, 10)),
                "corrugation_harmonic_ratio": float(np.interp(pval(10), [-1, 1], [0.0, 0.45])),
                "corrugation_symmetry_strength": float(np.interp(pval(11), [-1, 1], [0.65, 1.0])),
                "secondary_ring_count": int(np.clip(np.round(np.interp(pval(12), [-1, 1], [2, 8])), 2, 8)),
                "secondary_ring_height_mm": float(secondary_amp_gate * 0.35 * cfg.pattern_max_ring_height_mm),
                "secondary_ring_phase_fraction": float(np.interp(pval(14), [-1, 1], [0.0, 1.0])),
                "micro_groove_depth_mm": float(micro_amp_gate * 0.45 * cfg.pattern_max_groove_depth_mm),
                "microtexture_phase_fraction": groove_phase,
                "neck_depth_mm": 0.0,
                "neck_width_fraction": 0.18,
                "shoulder_amp_mm": 0.0,
                "shoulder_position_fraction": 0.27,
                "phase_fraction": groove_phase,
            })

        cavity_info = {"enabled": False, "cavity_radius_ratio": 1.0, "cavity_z_center": 0.5}
        return outer_perturbation, {"fins": pattern, "cavity": cavity_info, "pattern": pattern}

    def structured_feature_profile(self, z: np.ndarray, pattern: Dict[str, Any]) -> np.ndarray:
        """生成有规律的等效外轮廓特征：独立环肋、凹槽/凹坑、中心对称波纹、二级浅环纹。"""
        cfg = self.cfg
        z = np.asarray(z, dtype=np.float64)
        if z.size == 0 or not bool(pattern.get("enabled", False)):
            return np.zeros_like(z)
        h = max(cfg.height_mm, 1e-9)
        guard = np.clip(float(cfg.pattern_end_guard_fraction), 0.0, 0.30) * h
        guard_fraction = guard / h
        end_taper = np.ones_like(z)
        if guard > 0.0:
            end_taper = np.minimum(np.clip((z - z[0]) / guard, 0.0, 1.0), np.clip((z[-1] - z) / guard, 0.0, 1.0))
            end_taper = 0.5 - 0.5 * np.cos(np.pi * end_taper)

        def feature_centers(count: int, zone_fraction: float, phase_fraction: float) -> Tuple[np.ndarray, float]:
            count = int(max(count, 0))
            if count <= 0:
                return np.asarray([], dtype=np.float64), h
            zone = float(np.clip(zone_fraction, 0.20, 0.98))
            lower = max(guard_fraction, 0.5 - 0.5 * zone)
            upper = min(1.0 - guard_fraction, 0.5 + 0.5 * zone)
            if upper <= lower:
                lower, upper = guard_fraction, 1.0 - guard_fraction
            centers_fraction = np.asarray([0.5], dtype=np.float64) if count == 1 else np.linspace(lower, upper, count)
            spacing_fraction = float((upper - lower) / max(count - 1, 1)) if count > 1 else max(zone / max(count, 1), 1.0 / 20.0)
            shift = (float(np.clip(phase_fraction, 0.0, 1.0)) - 0.5) * 0.35 * spacing_fraction
            centers_fraction = np.clip(centers_fraction + shift, lower, upper)
            spacing_mm = max(spacing_fraction * h, cfg.voxel_dz_mm)
            return centers_fraction * h, spacing_mm

        feature = np.zeros_like(z)
        phase = float(pattern.get("phase_fraction", 0.5))
        zone_fraction = float(pattern.get("ring_zone_fraction", 0.82))

        ring_count = int(max(pattern.get("ring_count", 0), 0))
        ring_height = float(pattern.get("ring_height_mm", 0.0))
        if ring_count > 0 and ring_height > 0.0:
            centers, spacing = feature_centers(ring_count, zone_fraction, phase)
            width = max(float(pattern.get("ring_width_fraction", 0.10)) * spacing, cfg.voxel_dz_mm)
            for center in centers:
                feature += ring_height * np.exp(-0.5 * ((z - center) / max(width, 1e-9)) ** 2)

        secondary_ring_count = int(max(pattern.get("secondary_ring_count", 0), 0))
        secondary_ring_height = float(pattern.get("secondary_ring_height_mm", 0.0))
        if secondary_ring_count > 0 and secondary_ring_height > 0.0:
            secondary_phase = float(pattern.get("secondary_ring_phase_fraction", 0.25))
            centers, spacing = feature_centers(secondary_ring_count, zone_fraction, secondary_phase)
            width = max(float(pattern.get("secondary_ring_width_fraction", 0.07)) * spacing, cfg.voxel_dz_mm)
            for center in centers:
                feature += secondary_ring_height * np.exp(-0.5 * ((z - center) / max(width, 1e-9)) ** 2)

        groove_count = int(max(pattern.get("groove_count", 0), 0))
        groove_depth = float(pattern.get("groove_depth_mm", 0.0))
        if groove_count > 0 and groove_depth > 0.0:
            groove_phase = float(pattern.get("groove_phase_fraction", phase))
            centers, spacing = feature_centers(groove_count, zone_fraction, groove_phase)
            width = max(float(pattern.get("groove_width_fraction", 0.10)) * spacing, cfg.voxel_dz_mm)
            for idx, center in enumerate(centers):
                alternating_scale = 0.88 + 0.12 * (1.0 if idx % 2 == 0 else -1.0)
                feature -= groove_depth * alternating_scale * np.exp(-0.5 * ((z - center) / max(width, 1e-9)) ** 2)

        micro_groove_depth = float(pattern.get("micro_groove_depth_mm", 0.0))
        if micro_groove_depth > 0.0:
            micro_count = int(max(ring_count + groove_count, 4))
            micro_phase = float(pattern.get("microtexture_phase_fraction", pattern.get("groove_phase_fraction", phase)))
            centers, spacing = feature_centers(micro_count, zone_fraction, micro_phase)
            width = max(float(pattern.get("micro_groove_width_fraction", 0.06)) * spacing, cfg.voxel_dz_mm)
            for center in centers:
                feature -= micro_groove_depth * np.exp(-0.5 * ((z - center) / max(width, 1e-9)) ** 2)

        cycles = int(max(pattern.get("corrugation_cycles", 0), 0))
        amp = float(pattern.get("corrugation_amp_mm", 0.0))
        if cycles > 0 and amp > 0.0:
            x_centered = z / h - 0.5
            phase_rad = 2.0 * math.pi * phase
            symmetry = float(np.clip(pattern.get("corrugation_symmetry_strength", 0.85), 0.0, 1.0))
            center_symmetric = np.cos(2.0 * math.pi * cycles * x_centered)
            traveling = np.cos(2.0 * math.pi * cycles * z / h + phase_rad)
            corrugation = symmetry * center_symmetric + (1.0 - symmetry) * traveling
            harmonic_ratio = float(np.clip(pattern.get("corrugation_harmonic_ratio", 0.0), 0.0, 0.60))
            if harmonic_ratio > 0.0:
                corrugation += harmonic_ratio * np.cos(4.0 * math.pi * cycles * x_centered)
            feature += amp * corrugation

        # 兼容旧 manifest 的 neck/shoulder 字段：本版不再把细颈/哑铃写入标准候选几何。
        return feature * end_taper

    def build_shape_with_cavity_and_fins(self, radii: np.ndarray, fin_info: Dict[str, Any], cavity_info: Dict[str, float]) -> np.ndarray:
        """把规律结构特征折算为轴向等效半径，输出仍为可被现有温度/蒸发/导出链路处理的半径序列。"""
        radii_out = np.asarray(radii, dtype=np.float64).copy()
        z = np.linspace(0.0, self.cfg.height_mm, len(radii_out))
        radii_out = radii_out + self.structured_feature_profile(z, fin_info)
        return radii_out

    def estimate_local_fields(
        self,
        r: np.ndarray,
        mean_temp_k: float,
        joule_power_w: float,
        area_m2: float,
        shadow_factor: float,
    ) -> Dict[str, np.ndarray]:
        cfg = self.cfg
        r = np.asarray(r, dtype=np.float64)
        dz_m = cfg.voxel_dz_mm * 1e-3
        r_m = np.maximum(r * 1e-3, 1e-9)
        dr_dz = np.gradient(r, cfg.voxel_dz_mm)
        slope_factor = np.sqrt(1.0 + dr_dz**2)

        # 细颈处局部电阻热更强，外表面积处局部散热更强；再用一维平滑近似轴向导热扩散。
        local_heat = 1.0 / np.maximum(r_m**2, 1e-18)
        local_heat /= max(float(np.mean(local_heat)), 1e-18)
        local_cooling = np.maximum(r_m * slope_factor, 1e-12)
        local_cooling /= max(float(np.mean(local_cooling)), 1e-12)
        temp_shape = np.power(local_heat, 0.16) / np.power(local_cooling, 0.10)
        temp_shape = self.smooth_1d(temp_shape, passes=4)
        temp_shape /= max(float(np.mean(temp_shape)), 1e-12)
        temperature_k = np.clip(mean_temp_k * temp_shape, cfg.ambient_k, cfg.temperature_model_cap_k)

        radiation_flux = net_radiation_flux_0_3um(temperature_k, cfg.ambient_k)
        visibility = np.clip(shadow_factor * (1.0 - 0.04 * np.abs(dr_dz)), 0.55, 1.0)
        local_area_m2 = 2.0 * math.pi * r_m * dz_m * slope_factor
        radiation_power = radiation_flux * local_area_m2 * visibility

        evaporation_kg_m2_s = PhysicalConstants.get_evaporation_flux_kg_m2_s(temperature_k)
        loss_speed_m_s = evaporation_kg_m2_s / cfg.density_kg_m3
        local_feature_m = np.maximum(r_m, 1e-6)
        local_life_s = 0.20 * local_feature_m / np.maximum(loss_speed_m_s * (1.0 + 0.5 * np.abs(dr_dz)), 1e-30)

        return {
            "temperature_k": temperature_k,
            "radiation_flux_w_m2": radiation_flux,
            "radiation_power_w": radiation_power,
            "evaporation_kg_m2_s": evaporation_kg_m2_s,
            "local_life_s": local_life_s,
            "visibility": visibility,
        }

    def build_field_state(self, radii_control: np.ndarray, metrics: Dict[str, float]) -> Dict[str, np.ndarray]:
        z_mm, rho_mm, sdf, occupancy = self.build_rz_sdf_grid(radii_control)
        r = self.interpolate_to_voxels(radii_control)
        fields = self.estimate_local_fields(r, metrics["mean_temp_k"], metrics["joule_power_w"], metrics["area_m2"], metrics["shadow_factor"])
        fill_z = np.sum(occupancy, axis=0) / max(self.cfg.n_voxel_r, 1)
        r_m = np.maximum(r * 1e-3, self.cfg.min_radius_mm * 1e-3)
        current_density = float(metrics.get("current_a", 0.0)) / np.maximum(math.pi * r_m**2, 1e-18)
        return {
            "sdf_mm": sdf,
            "occupancy": occupancy,
            "fill_control": self.resample_to_control(fill_z),
            "temperature_control_k": self.resample_to_control(fields["temperature_k"]),
            "evaporation_control_kg_m2_s": self.resample_to_control(fields["evaporation_kg_m2_s"]),
            "radiation_flux_control_w_m2": self.resample_to_control(fields["radiation_flux_w_m2"]),
            "current_density_control_a_m2": self.resample_to_control(current_density),
            "local_life_control_s": self.resample_to_control(fields["local_life_s"]),
        }

    def volume_mm3_from_radii(self, radii: np.ndarray) -> float:
        voxel_r = self.interpolate_to_voxels(np.asarray(radii, dtype=np.float64))
        return float(np.sum(math.pi * voxel_r**2 * self.cfg.voxel_dz_mm))

    def project_volume_hard(self, radii: np.ndarray) -> np.ndarray:
        """带半径上下限的硬体积投影；用二分 scale 保证体积接近初始圆柱。"""
        radii = np.asarray(radii, dtype=np.float64)
        lo, hi = 0.01, 100.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            candidate = np.clip(radii * mid, self.cfg.min_radius_mm, self.cfg.max_radius_mm)
            if self.volume_mm3_from_radii(candidate) < self.cfg.target_volume_mm3:
                lo = mid
            else:
                hi = mid
        return np.clip(radii * (0.5 * (lo + hi)), self.cfg.min_radius_mm, self.cfg.max_radius_mm)

    def enforce_constraints(self, radii: np.ndarray) -> np.ndarray:
        # 半径夹紧，避免断裂；轴对称表示天然保持整体性和电极端面位置。
        radii = np.clip(radii, self.cfg.min_radius_mm, self.cfg.max_radius_mm)
        # 轻度平滑，减少不可制造尖峰；当前不再把细颈哑铃作为默认搜索捷径。
        for _ in range(2):
            radii[1:-1] = 0.20 * radii[:-2] + 0.60 * radii[1:-1] + 0.20 * radii[2:]
        radii = self.project_volume_hard(radii)
        # 二次投影抵消平滑/夹紧误差；体积约束是硬约束，不靠 reward。
        return self.project_volume_hard(radii)

    def shape_change_l2_mm(self, radii: np.ndarray) -> float:
        return float(np.sqrt(np.mean((np.asarray(radii, dtype=np.float64) - self.cfg.radius0_mm) ** 2)))

    def series_resistance_ohm(self, r_m: np.ndarray, mean_temp_k: float) -> float:
        rho_e = float(PhysicalConstants.get_resistivity(mean_temp_k))
        area_i = math.pi * np.maximum(r_m, self.cfg.min_radius_mm * 1e-3) ** 2
        return float(max(np.sum(rho_e * (self.cfg.voxel_dz_mm * 1e-3) / np.maximum(area_i, 1e-18)), 1e-9))

    def make_regular_area_seed(self, amplitude_mm: float = 0.16, cycles: int = 5, phase: float = 0.0) -> np.ndarray:
        """生成平滑周期环肋/浅槽种子；只用于候选多样性，不再生成细颈哑铃保底结构。"""
        z = np.linspace(0.0, self.cfg.height_mm, self.cfg.n_control)
        x = z / max(self.cfg.height_mm, 1e-9)
        guard = np.clip(float(self.cfg.pattern_end_guard_fraction), 0.0, 0.30)
        taper = np.minimum(np.clip((x - 0.0) / max(guard, 1e-9), 0.0, 1.0), np.clip((1.0 - x) / max(guard, 1e-9), 0.0, 1.0))
        taper = 0.5 - 0.5 * np.cos(np.pi * taper)
        wave = np.cos(2.0 * math.pi * int(max(cycles, 1)) * (x - 0.5) + float(phase))
        radii = np.full(self.cfg.n_control, self.cfg.radius0_mm, dtype=np.float64) + float(amplitude_mm) * wave * taper
        return self.enforce_constraints(radii)

    def structured_seed_patterns(self) -> List[Dict[str, Any]]:
        """给 PPO 预置稳定规律候选族：优先浅微纹理/浅环槽，目标是在保温前提下提高 0-3μm 表观辐射。"""
        return [
            {"name": "hot_microtexture_low_amp_5", "enabled": True, "ring_count": 5, "ring_height_mm": 0.045, "ring_width_fraction": 0.11, "ring_zone_fraction": 0.78, "groove_count": 5, "groove_depth_mm": 0.018, "groove_width_fraction": 0.10, "groove_phase_fraction": 0.50, "corrugation_amp_mm": 0.030, "corrugation_cycles": 5, "corrugation_harmonic_ratio": 0.04, "corrugation_symmetry_strength": 0.98, "secondary_ring_count": 4, "secondary_ring_height_mm": 0.015, "secondary_ring_width_fraction": 0.08, "secondary_ring_phase_fraction": 0.25, "micro_groove_depth_mm": 0.012, "micro_groove_width_fraction": 0.06, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.50},
            {"name": "hot_microtexture_low_amp_6", "enabled": True, "ring_count": 6, "ring_height_mm": 0.050, "ring_width_fraction": 0.10, "ring_zone_fraction": 0.82, "groove_count": 6, "groove_depth_mm": 0.020, "groove_width_fraction": 0.09, "groove_phase_fraction": 0.35, "corrugation_amp_mm": 0.050, "corrugation_cycles": 5, "corrugation_harmonic_ratio": 0.05, "corrugation_symmetry_strength": 0.98, "secondary_ring_count": 5, "secondary_ring_height_mm": 0.018, "secondary_ring_width_fraction": 0.07, "secondary_ring_phase_fraction": 0.65, "micro_groove_depth_mm": 0.014, "micro_groove_width_fraction": 0.055, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.35},
            {"name": "hot_microtexture_low_amp_8", "enabled": True, "ring_count": 8, "ring_height_mm": 0.040, "ring_width_fraction": 0.08, "ring_zone_fraction": 0.86, "groove_count": 8, "groove_depth_mm": 0.018, "groove_width_fraction": 0.08, "groove_phase_fraction": 0.62, "corrugation_amp_mm": 0.080, "corrugation_cycles": 5, "corrugation_harmonic_ratio": 0.06, "corrugation_symmetry_strength": 0.96, "secondary_ring_count": 6, "secondary_ring_height_mm": 0.014, "secondary_ring_width_fraction": 0.065, "secondary_ring_phase_fraction": 0.15, "micro_groove_depth_mm": 0.012, "micro_groove_width_fraction": 0.055, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.62},
            {"name": "very_low_wide_ring_fins", "enabled": True, "ring_count": 4, "ring_height_mm": 0.08, "ring_width_fraction": 0.18, "ring_zone_fraction": 0.72, "groove_count": 3, "groove_depth_mm": 0.015, "groove_width_fraction": 0.14, "groove_phase_fraction": 0.50, "corrugation_amp_mm": 0.00, "corrugation_cycles": 4, "corrugation_harmonic_ratio": 0.00, "corrugation_symmetry_strength": 1.00, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.50},
            {"name": "low_wide_ring_fins", "enabled": True, "ring_count": 5, "ring_height_mm": 0.20, "ring_width_fraction": 0.15, "ring_zone_fraction": 0.78, "groove_count": 4, "groove_depth_mm": 0.03, "groove_width_fraction": 0.13, "groove_phase_fraction": 0.55, "corrugation_amp_mm": 0.00, "corrugation_cycles": 4, "corrugation_harmonic_ratio": 0.00, "corrugation_symmetry_strength": 1.00, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.15},
            {"name": "medium_ring_fins", "enabled": True, "ring_count": 7, "ring_height_mm": 0.26, "ring_width_fraction": 0.11, "ring_zone_fraction": 0.84, "groove_count": 6, "groove_depth_mm": 0.04, "groove_width_fraction": 0.10, "groove_phase_fraction": 0.38, "corrugation_amp_mm": 0.02, "corrugation_cycles": 5, "corrugation_harmonic_ratio": 0.06, "corrugation_symmetry_strength": 0.94, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.40},
            {"name": "shallow_annular_grooves", "enabled": True, "ring_count": 4, "ring_height_mm": 0.08, "ring_width_fraction": 0.14, "ring_zone_fraction": 0.82, "groove_count": 6, "groove_depth_mm": 0.10, "groove_width_fraction": 0.13, "groove_phase_fraction": 0.62, "corrugation_amp_mm": 0.03, "corrugation_cycles": 5, "corrugation_harmonic_ratio": 0.06, "corrugation_symmetry_strength": 0.96, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.62},
            {"name": "micro_groove_ring_combo", "enabled": True, "ring_count": 8, "ring_height_mm": 0.18, "ring_width_fraction": 0.09, "ring_zone_fraction": 0.86, "groove_count": 8, "groove_depth_mm": 0.09, "groove_width_fraction": 0.09, "groove_phase_fraction": 0.32, "corrugation_amp_mm": 0.04, "corrugation_cycles": 6, "corrugation_harmonic_ratio": 0.08, "corrugation_symmetry_strength": 0.94, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.32},
            {"name": "center_symmetric_low_corrugation", "enabled": True, "ring_count": 4, "ring_height_mm": 0.08, "ring_width_fraction": 0.12, "ring_zone_fraction": 0.86, "groove_count": 4, "groove_depth_mm": 0.04, "groove_width_fraction": 0.11, "groove_phase_fraction": 0.50, "corrugation_amp_mm": 0.12, "corrugation_cycles": 4, "corrugation_harmonic_ratio": 0.08, "corrugation_symmetry_strength": 1.00, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.50},
            {"name": "smooth_high_frequency_corrugation", "enabled": True, "ring_count": 6, "ring_height_mm": 0.06, "ring_width_fraction": 0.10, "ring_zone_fraction": 0.90, "groove_count": 6, "groove_depth_mm": 0.05, "groove_width_fraction": 0.10, "groove_phase_fraction": 0.72, "corrugation_amp_mm": 0.10, "corrugation_cycles": 8, "corrugation_harmonic_ratio": 0.10, "corrugation_symmetry_strength": 0.90, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.72},
            {"name": "wide_area_ring_combo", "enabled": True, "ring_count": 6, "ring_height_mm": 0.24, "ring_width_fraction": 0.13, "ring_zone_fraction": 0.80, "groove_count": 5, "groove_depth_mm": 0.06, "groove_width_fraction": 0.12, "groove_phase_fraction": 0.25, "corrugation_amp_mm": 0.04, "corrugation_cycles": 4, "corrugation_harmonic_ratio": 0.05, "corrugation_symmetry_strength": 0.96, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.25},
            {"name": "gentle_ring_pit_combo", "enabled": True, "ring_count": 9, "ring_height_mm": 0.22, "ring_width_fraction": 0.08, "ring_zone_fraction": 0.86, "groove_count": 7, "groove_depth_mm": 0.11, "groove_width_fraction": 0.10, "groove_phase_fraction": 0.22, "corrugation_amp_mm": 0.07, "corrugation_cycles": 5, "corrugation_harmonic_ratio": 0.10, "corrugation_symmetry_strength": 0.94, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.22},
            {"name": "almost_cylinder_microtexture", "enabled": True, "ring_count": 10, "ring_height_mm": 0.10, "ring_width_fraction": 0.07, "ring_zone_fraction": 0.88, "groove_count": 9, "groove_depth_mm": 0.05, "groove_width_fraction": 0.08, "groove_phase_fraction": 0.45, "corrugation_amp_mm": 0.04, "corrugation_cycles": 7, "corrugation_harmonic_ratio": 0.05, "corrugation_symmetry_strength": 0.98, "neck_depth_mm": 0.00, "neck_width_fraction": 0.18, "shoulder_amp_mm": 0.00, "shoulder_position_fraction": 0.27, "phase_fraction": 0.45},
        ]

    def inject_structured_seed_candidates(self) -> None:
        """训练前把规律化候选加入候选池和 best 记录，让搜索从能增面积的结构族起步。"""
        if not getattr(self.cfg, "structured_seed_enabled", True):
            return
        z = np.linspace(0.0, self.cfg.height_mm, self.cfg.n_control)
        bases = [
            ("cylinder", np.full(self.cfg.n_control, self.cfg.radius0_mm, dtype=np.float64)),
            ("smooth_microtexture_seed_5", self.make_regular_area_seed(amplitude_mm=0.035, cycles=5, phase=0.0)),
            ("smooth_microtexture_seed_6", self.make_regular_area_seed(amplitude_mm=0.050, cycles=5, phase=0.5 * math.pi)),
        ]
        count = 0
        max_count = int(max(getattr(self.cfg, "structured_seed_max_count", 0), 0))
        for base_name, base_radii in bases:
            for pattern in self.structured_seed_patterns():
                if count >= max_count:
                    return
                radii = self.enforce_constraints(base_radii + self.structured_feature_profile(z, pattern))
                metrics = self.evaluate_physics(radii, voltage_v=self.cfg.final_eval_voltage_v, update_thermal_memory=False)
                feasible = (
                    metrics.get("life_ratio", 0.0) >= self.cfg.min_life_ratio
                    and metrics.get("max_temp_c", 1e9) < self.cfg.max_temp_c
                    and metrics.get("volume_error", 1.0) < self.cfg.volume_tolerance
                    and metrics.get("shape_change_l2_mm", 0.0) >= self.cfg.min_shape_change_mm
                    and metrics.get("radiation_ratio", 0.0) >= self.cfg.min_reward_radiation_ratio
                    and metrics.get("hot_effective_area_ratio", metrics.get("effective_area_ratio", 0.0)) >= self.cfg.min_reward_hot_effective_area_ratio
                )
                score = self.design_score(metrics, feasible)
                progress_score = self.progress_selection_score(metrics)
                self.add_candidate_to_pool(radii, metrics, score, progress_score, feasible)
                if progress_score > self.best_progress_score:
                    self.best_progress_score = progress_score
                    self.best_progress_radii = radii.copy()
                    self.best_progress_metrics = dict(metrics)
                if feasible and score > self.best_score:
                    self.best_score = score
                    self.best_radii = radii.copy()
                    self.best_metrics = dict(metrics)
                count += 1

    def add_radial_fins(self, radii: np.ndarray, n_fins: int = 4, fin_height: float = 0.3, fin_width: float = 1.0) -> np.ndarray:
        """v1.8：按 prompt 在基础轴向半径轮廓上加入简单肋片增面积。"""
        return self.enforce_constraints(add_radial_fins(radii, n_fins=n_fins, fin_height=fin_height, fin_width=fin_width, height_mm=self.cfg.height_mm))

    def evaluation_radii_control(self, radii: np.ndarray) -> np.ndarray:
        """v1.8 方案A：在 evaluate_physics 前固定叠加手动肋片，用于快速验证散热面积能否降温。"""
        radii_base = self.enforce_constraints(np.asarray(radii, dtype=np.float64))
        if not self.cfg.use_manual_radial_fins:
            return radii_base
        return self.add_radial_fins(
            radii_base,
            n_fins=self.cfg.manual_fin_count,
            fin_height=self.cfg.manual_fin_height_mm,
            fin_width=self.cfg.manual_fin_width_mm,
        )

    def feasible_resistance_target_ohm(self) -> float:
        """给功率诊断使用的温和可达电阻目标；不再用细颈哑铃估计不可取的高电阻上限。"""
        cached = getattr(self, "_feasible_resistance_target_cache", None)
        if cached is not None:
            return float(cached)
        initial_r = float(self.initial_metrics.get("resistance_ohm", self.cfg.target_resistance_ohm)) if hasattr(self, "initial_metrics") else float(self.cfg.target_resistance_ohm)
        best_r = initial_r
        for amp in np.linspace(0.05, 0.20, 4):
            for cycles in (3, 4, 5, 6, 8):
                candidate = self.make_regular_area_seed(float(amp), int(cycles), phase=0.25 * math.pi)
                z_r = self.interpolate_to_voxels(candidate) * 1e-3
                best_r = max(best_r, self.series_resistance_ohm(z_r, 4200.0))
        target = max(best_r * self.cfg.achievable_target_fraction, initial_r * 1.02)
        self._feasible_resistance_target_cache = float(target)
        return float(target)

    def training_voltage_v(self) -> float:
        """训练电压调度；0 或负值表示当前步按 target_max_temp_c 自动搜索安全工作电压。"""
        curriculum = tuple(getattr(self.cfg, "voltage_curriculum", (self.cfg.voltage_curriculum_start_v, self.cfg.voltage_target_v)))
        if not curriculum:
            return float(self.cfg.voltage_target_v)
        progress = min(0.999999, max(0.0, self.step_count / max(self.cfg.max_episode_steps, 1)))
        idx = min(int(progress * len(curriculum)), len(curriculum) - 1)
        return float(curriculum[idx])

    def estimate_voltage_for_target_temperature(self, radii_control: np.ndarray, target_temp_c: Optional[float] = None, cavity_info: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """由几何面积、电阻和辐射平衡直接估算接近目标最高温所需电压，并限制在 100V 内。"""
        cfg = self.cfg
        r = self.interpolate_to_voxels(radii_control)
        r_m = np.maximum(r * 1e-3, cfg.min_radius_mm * 1e-3)
        dz_m = cfg.voxel_dz_mm * 1e-3
        dr_dz = np.gradient(r, cfg.voxel_dz_mm)
        curvature_arr = np.gradient(dr_dz, cfg.voxel_dz_mm)
        slope_factor = np.sqrt(1.0 + dr_dz**2)
        local_lateral_area_m2 = 2.0 * np.pi * r_m * dz_m * slope_factor
        thermal_visibility = self.compute_axisymmetric_visibility(r, dr_dz, curvature_arr)
        local_thermal_escape_area_m2 = local_lateral_area_m2 * np.clip(thermal_visibility, 0.0, 1.0)
        # 热平衡也应使用可逃逸面积；否则深槽/遮挡面积会被当成全有效散热面积，自动电压被压低，导致有用 0-3μm 辐射虚假变差。
        radiating_area_m2 = max(float(np.sum(local_thermal_escape_area_m2)), 1e-18)

        heat_distribution = 1.0 / np.maximum(r_m**2, 1e-18)
        heat_distribution /= max(float(np.mean(heat_distribution)), 1e-18)
        cooling_distribution = np.maximum(local_thermal_escape_area_m2 / max(float(np.mean(local_thermal_escape_area_m2)), 1e-18), 1e-12)
        # 钨件轴向导热强；这里用较温和的形状指数，避免浅环纹/微纹理被代理夸大成低温冷面积。
        temp_shape = np.power(heat_distribution, cfg.temperature_shape_heat_exponent) / np.power(cooling_distribution, cfg.temperature_shape_cooling_exponent)
        temp_shape = self.smooth_1d(temp_shape, passes=max(int(cfg.temperature_shape_smoothing_passes), 1))
        temp_shape /= max(float(np.mean(temp_shape)), 1e-12)
        peak_shape = max(float(np.max(temp_shape)), 1.0)

        target_max_k = float((target_temp_c if target_temp_c is not None else cfg.target_max_temp_c) + 273.15)
        target_mean_k = float(np.clip(target_max_k / peak_shape, cfg.ambient_k + 1.0, cfg.temperature_model_cap_k))
        resistance_ohm, _ = self.compute_resistance_network_v2(radii_control, target_mean_k, cavity_info)
        p_rad_target_w = float(net_radiation_flux_dual_band(np.array([target_mean_k]), cfg.ambient_k)[0] * radiating_area_m2)
        estimated_v = math.sqrt(max(p_rad_target_w * max(resistance_ohm, 1e-12), 0.0))
        safe_v = float(np.clip(estimated_v, cfg.voltage_search_min_v, cfg.voltage_final_v))
        return {
            "estimated_voltage_v": estimated_v,
            "safe_voltage_v": safe_v,
            "target_mean_temp_k": target_mean_k,
            "target_peak_shape": peak_shape,
            "target_radiating_area_m2": radiating_area_m2,
            "target_raw_lateral_area_m2": float(np.sum(local_lateral_area_m2)),
            "target_thermal_escape_area_m2": radiating_area_m2,
            "target_resistance_ohm": float(resistance_ohm),
            "target_radiation_balance_w": p_rad_target_w,
            "voltage_capped_by_limit": bool(estimated_v > cfg.voltage_final_v),
        }

    def resolve_operating_point(self, radii_control: np.ndarray, voltage_v: Optional[float], cavity_info: Optional[Dict[str, float]] = None) -> Tuple[float, Dict[str, Any], Dict[str, Any]]:
        """解析固定/自动安全电压，并返回最终温度场；自动模式围绕 target_max_temp_c 迭代微调。"""
        cfg = self.cfg
        requested_voltage = self.training_voltage_v() if voltage_v is None else float(voltage_v)
        auto_voltage = bool(cfg.use_safe_voltage_search and requested_voltage <= 0.0)
        voltage_info: Dict[str, Any] = {
            "requested_voltage_v": requested_voltage,
            "voltage_cap_v": float(cfg.voltage_final_v),
            "auto_voltage_search": auto_voltage,
            "target_max_temp_c": float(cfg.target_max_temp_c),
            "status": "fixed_voltage",
        }

        if auto_voltage:
            estimate = self.estimate_voltage_for_target_temperature(radii_control, cfg.target_max_temp_c, cavity_info)
            applied_voltage = float(estimate["safe_voltage_v"])
            voltage_info.update(estimate)
            voltage_info["status"] = "auto_target_temperature"
        else:
            applied_voltage = float(np.clip(requested_voltage, 0.0, cfg.voltage_final_v))
            voltage_info["voltage_capped_by_limit"] = bool(requested_voltage > cfg.voltage_final_v)
            if requested_voltage > cfg.voltage_final_v:
                voltage_info["status"] = "fixed_voltage_capped_to_100v"

        temp_field = self.compute_temperature_field_v2(radii_control, applied_voltage, cavity_info)
        if auto_voltage:
            low_c = float(cfg.target_temp_low_c)
            high_c = float(cfg.target_temp_high_c)
            hard_c = float(cfg.max_temp_c)
            for _ in range(max(int(cfg.voltage_search_iters), 1)):
                max_c = float(temp_field["max_temp_c"])
                if max_c >= hard_c:
                    scale = max(0.20, ((high_c + 273.15) / max(max_c + 273.15, 1.0)) ** 2)
                    new_voltage = max(cfg.voltage_search_min_v, applied_voltage * scale)
                    voltage_info["status"] = "auto_reduced_for_hard_temperature"
                elif max_c > high_c:
                    scale = max(0.70, ((cfg.target_max_temp_c + 273.15) / max(max_c + 273.15, 1.0)) ** 2)
                    new_voltage = max(cfg.voltage_search_min_v, applied_voltage * scale)
                    voltage_info["status"] = "auto_reduced_to_target_band"
                elif max_c < low_c and applied_voltage < cfg.voltage_final_v:
                    scale = min(1.35, max(1.02, ((cfg.target_max_temp_c + 273.15) / max(max_c + 273.15, 1.0)) ** 2))
                    new_voltage = min(cfg.voltage_final_v, applied_voltage * scale)
                    voltage_info["status"] = "auto_increased_to_target_band"
                else:
                    break
                if abs(new_voltage - applied_voltage) <= max(1e-5, 1e-3 * max(applied_voltage, 1.0)):
                    break
                applied_voltage = float(new_voltage)
                temp_field = self.compute_temperature_field_v2(radii_control, applied_voltage, cavity_info)
            voltage_info["voltage_capped_by_limit"] = bool(applied_voltage >= cfg.voltage_final_v - 1e-9)

        voltage_info["applied_voltage_v"] = float(applied_voltage)
        voltage_info["final_max_temp_c"] = float(temp_field["max_temp_c"])
        voltage_info["temperature_target_error_c"] = float(temp_field["max_temp_c"] - cfg.target_max_temp_c)
        return applied_voltage, temp_field, voltage_info

    def compute_resistance_network_v2(self, radii_control: np.ndarray, T_k: float, cavity_info: Optional[Dict[str, float]] = None) -> Tuple[float, np.ndarray]:
        """v1.8：分段串联电阻网络，与 ANSYS 电流场重构逻辑一致；动作收缩已体现在实心半径轮廓中。"""
        cfg = self.cfg
        r = self.interpolate_to_voxels(radii_control)
        r_m = np.maximum(r * 1e-3, cfg.min_radius_mm * 1e-3)
        dz_m = cfg.voxel_dz_mm * 1e-3
        rho_e = PhysicalConstants.get_resistivity(T_k)
        area_segments = math.pi * np.maximum(r_m, cfg.min_radius_mm * 1e-3) ** 2
        r_segments = rho_e * dz_m / np.maximum(area_segments, 1e-18)
        total_r = float(max(np.sum(r_segments), 1e-12))
        return total_r, r_segments

    def compute_temperature_field_v2(self, radii_control: np.ndarray, voltage_v: float, cavity_info: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """按固定电压下焦耳热-侧壁双波段辐射平衡估算一维轴向温度场。"""
        cfg = self.cfg
        r = self.interpolate_to_voxels(radii_control)
        r_m = np.maximum(r * 1e-3, cfg.min_radius_mm * 1e-3)
        dz_m = cfg.voxel_dz_mm * 1e-3
        dr_dz = np.gradient(r, cfg.voxel_dz_mm)
        curvature_arr = np.gradient(dr_dz, cfg.voxel_dz_mm)
        slope_factor = np.sqrt(1.0 + dr_dz**2)
        local_lateral_area_m2 = 2.0 * np.pi * r_m * dz_m * slope_factor
        total_lateral_area = float(np.sum(local_lateral_area_m2))
        thermal_visibility = self.compute_axisymmetric_visibility(r, dr_dz, curvature_arr)
        local_thermal_escape_area_m2 = local_lateral_area_m2 * np.clip(thermal_visibility, 0.0, 1.0)
        thermal_escape_area_m2 = float(np.sum(local_thermal_escape_area_m2))
        end_area_m2 = float(2.0 * np.pi * np.mean(r_m) ** 2)

        # 当前导出几何为实心轴对称外轮廓；空腔动作维度已禁用，不额外加入内部孔洞辐射面积。
        # 热平衡使用可逃逸面积，避免隐藏/自遮挡表面积在自动安全电压搜索中虚假降温、降功率。
        cavity_inner_area = 0.0
        radiating_area_m2 = max(thermal_escape_area_m2, 1e-18)
        t_amb = cfg.ambient_k
        t_est = min(max(getattr(self, "_last_mean_temp_k", t_amb + 2500.0), t_amb + 1.0), cfg.temperature_model_cap_k)
        resistance_ohm = 1e-12
        current_a = 0.0
        p_joule = 0.0
        for _ in range(80):
            resistance_ohm, r_segments = self.compute_resistance_network_v2(radii_control, t_est, cavity_info)
            resistance_ohm = float(max(resistance_ohm, 1e-12))
            current_a = float(voltage_v / resistance_ohm)
            p_joule = float(current_a * current_a * resistance_ohm)
            p_rad = float(net_radiation_flux_dual_band(np.array([t_est]), t_amb)[0] * radiating_area_m2)
            residual = p_joule - p_rad
            if abs(residual) <= max(0.2, 5.0e-4 * max(abs(p_joule), 1.0)):
                break
            dt_probe = max(1.0, 0.002 * t_est)
            p_rad_hi = float(net_radiation_flux_dual_band(np.array([t_est + dt_probe]), t_amb)[0] * radiating_area_m2)
            dpdt = max((p_rad_hi - p_rad) / dt_probe, 1e-12)
            t_est = float(np.clip(t_est + residual / dpdt, t_amb + 1.0, cfg.temperature_model_cap_k))
        resistance_ohm, r_segments = self.compute_resistance_network_v2(radii_control, t_est, cavity_info)
        current_a = float(voltage_v / max(resistance_ohm, 1e-12))
        p_joule = float(current_a * current_a * resistance_ohm)

        heat_distribution = 1.0 / np.maximum(r_m**2, 1e-18)
        heat_distribution /= max(float(np.mean(heat_distribution)), 1e-18)
        cooling_distribution = np.maximum(local_thermal_escape_area_m2 / max(float(np.mean(local_thermal_escape_area_m2)), 1e-18), 1e-12)
        # 与安全电压估计保持一致：温度形状只作一阶非均匀修正，不让浅表面积特征被过度冷却。
        temp_shape = np.power(heat_distribution, cfg.temperature_shape_heat_exponent) / np.power(cooling_distribution, cfg.temperature_shape_cooling_exponent)
        temp_shape = self.smooth_1d(temp_shape, passes=max(int(cfg.temperature_shape_smoothing_passes), 1))
        temp_shape /= max(float(np.mean(temp_shape)), 1e-12)
        t_z = np.clip(t_est * temp_shape, t_amb, min(cfg.temperature_model_cap_k, 4500.0))

        area_cross_m2 = np.pi * np.maximum(r_m, cfg.min_radius_mm * 1e-3) ** 2
        current_density_a_m2 = current_a / np.maximum(area_cross_m2, 1e-18)
        grad_t_k_m = np.gradient(t_z, dz_m)
        max_temp_k = float(np.max(t_z))
        mean_temp_k = float(np.mean(t_z))
        total_rad_flux = net_radiation_flux_dual_band(t_z, t_amb)
        radiation_power_w = float(np.sum(total_rad_flux * local_thermal_escape_area_m2))
        lifetime_radius = np.maximum(0.8 * r_m, cfg.min_radius_mm * 1e-3)
        lifetime_resistance = self.series_resistance_ohm(lifetime_radius, mean_temp_k)
        lifetime_power_eol = float(voltage_v**2 / max(lifetime_resistance, 1e-12))
        return {
            "mean_temp_k": mean_temp_k,
            "max_temp_k": max_temp_k,
            "max_temp_c": max_temp_k - 273.15,
            "min_temp_c": float(np.min(t_z)) - 273.15,
            "temp_nonuniformity": float(np.std(t_z) / max(mean_temp_k, 1.0)),
            "surface_temp_sigma_c": float(np.std(t_z)),
            "tg_max_k_m": float(np.max(np.abs(grad_t_k_m))) if grad_t_k_m.size else 0.0,
            "current_a": current_a,
            "current_density_a_m2": current_density_a_m2,
            "j_avg_a_m2": float(current_a / max(float(np.mean(area_cross_m2)), 1e-18)),
            "j_max_a_m2": float(np.max(current_density_a_m2)),
            "resistance_ohm": float(resistance_ohm),
            "resistance_approx_ohm": self.series_resistance_ohm(r_m, mean_temp_k),
            "resistance_network_ohm": float(resistance_ohm),
            "resistance_segments_ohm": r_segments,
            "joule_power_w": p_joule,
            "lifetime_power_eol_w": lifetime_power_eol,
            "lifetime_avg_total_power_w": 0.5 * (p_joule + lifetime_power_eol),
            "radiation_power_w": radiation_power_w,
            "power_imbalance_ratio": abs(p_joule - radiation_power_w) / max(abs(p_joule), 1e-12),
            "temperature_k": t_z,
            "local_lateral_area_m2": local_lateral_area_m2,
            "local_thermal_escape_area_m2": local_thermal_escape_area_m2,
            "thermal_visibility": thermal_visibility,
            "lateral_area_m2": total_lateral_area,
            "thermal_escape_area_m2": thermal_escape_area_m2,
            "end_area_m2": end_area_m2,
            "cavity_inner_area_m2": cavity_inner_area,
            "surface_area_m2": total_lateral_area,
        }

    def compute_evaporation_field_v2(self, temperature_k: np.ndarray, local_feature_m: np.ndarray) -> Dict[str, Any]:
        """一阶侧壁蒸发/寿命代理：20% 局部特征尺度退缩即失效。"""
        cfg = self.cfg
        t = np.maximum(np.asarray(temperature_k, dtype=np.float64), 1.0)
        feature = np.maximum(np.asarray(local_feature_m, dtype=np.float64), 1e-6)
        gamma = cfg.evap_a_kg_m2_s * np.exp(-cfg.evap_b_k / t)
        loss_speed = gamma / cfg.density_kg_m3
        local_life = 0.20 * feature / np.maximum(loss_speed, 1e-30)
        life_s = float(np.clip(float(np.min(local_life)), 1.0, 3.15e12))
        return {
            "evaporation_kg_m2_s": gamma,
            "evaporation_peak_kg_m2_s": float(np.max(gamma)),
            "evaporation_mean_kg_m2_s": float(np.mean(gamma)),
            "life_s": life_s,
            "life_h": life_s / 3600.0,
            "local_life_s": local_life,
            "loss_speed_m_s": float(np.max(loss_speed)),
            "failure_local_feature_m": float(feature[int(np.argmin(local_life))]) if local_life.size else float("nan"),
        }

    def compute_radiation_field_v2(self, temperature_k: np.ndarray, local_area_m2: np.ndarray, visibility: Optional[np.ndarray] = None) -> Dict[str, float]:
        """双波段总辐射与 0-3μm 有效净辐射功率；默认只统计侧壁辐射面积。"""
        cfg = self.cfg
        t = np.asarray(temperature_k, dtype=np.float64)
        area = np.asarray(local_area_m2, dtype=np.float64)
        vis = np.ones_like(area) if visibility is None else np.asarray(visibility, dtype=np.float64)
        area_eff = np.maximum(area * np.clip(vis, 0.0, 1.0), 0.0)
        q_total = net_radiation_flux_dual_band(t, cfg.ambient_k)
        q_0_3um = net_radiation_flux_0_3um(t, cfg.ambient_k)
        raw_p_total = float(np.sum(q_total * area))
        raw_p_0_3um = float(np.sum(q_0_3um * area))
        p_total = float(np.sum(q_total * area_eff))
        p_0_3um = float(np.sum(q_0_3um * area_eff))
        effective_area_m2 = float(np.sum(area_eff))
        raw_area_m2 = float(np.sum(area))
        hot_threshold_c = float(getattr(cfg, "hot_area_temperature_threshold_c", cfg.target_temp_low_c))
        hot_span_c = max(float(cfg.target_max_temp_c - hot_threshold_c), 25.0)
        hot_weight = np.clip(((t - 273.15) - hot_threshold_c) / hot_span_c, 0.0, 1.0)
        hot_effective_area_m2 = float(np.sum(area_eff * hot_weight))
        hot_p_0_3um = float(np.sum(q_0_3um * area_eff * hot_weight))
        mean_fraction = p_0_3um / max(p_total, 1e-12)
        return {
            "net_radiation_w": p_total,
            "0_3um_radiation_w": p_0_3um,
            "0_3um_fraction": float(np.clip(mean_fraction, 0.0, 1.0)),
            "effective_radiating_area_m2": effective_area_m2,
            "hot_effective_area_m2": hot_effective_area_m2,
            "hot_area_fraction": hot_effective_area_m2 / max(effective_area_m2, 1e-12),
            "hot_0_3um_radiation_w": hot_p_0_3um,
            "area_visibility_efficiency": effective_area_m2 / max(raw_area_m2, 1e-12),
            "radiation_visibility_efficiency": p_0_3um / max(raw_p_0_3um, 1e-12),
            "raw_0_3um_radiation_w_before_visibility": raw_p_0_3um,
            "raw_total_radiation_w_before_visibility": raw_p_total,
            "eta_0_3um": p_0_3um / max(float(getattr(self, "joule_power_w", 0.0)), 1e-12),
        }

    def evaluate_physics(self, radii_control: np.ndarray, voltage_v: Optional[float] = None, update_thermal_memory: bool = True, cavity_info: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        cfg = self.cfg
        r_control = self.enforce_constraints(radii_control)
        r = self.interpolate_to_voxels(r_control)
        r_m = np.maximum(r * 1e-3, cfg.min_radius_mm * 1e-3)
        dr_dz = np.gradient(r, cfg.voxel_dz_mm)
        curvature_arr = np.gradient(dr_dz, cfg.voxel_dz_mm)
        roughness = float(np.mean(np.abs(np.diff(r))) / cfg.radius0_mm)
        curvature = float(np.mean(np.abs(curvature_arr)) / max(cfg.radius0_mm, 1e-12))
        texture_rms_slope = float(np.sqrt(np.mean(dr_dz**2))) if dr_dz.size else 0.0
        applied_voltage_v, temp_field, voltage_info = self.resolve_operating_point(r_control, voltage_v, cavity_info)
        temperature_k = np.asarray(temp_field["temperature_k"], dtype=np.float64)
        temp_alignment = self.firstorder_temperature_alignment(temperature_k)
        self.joule_power_w = float(temp_field["joule_power_w"])
        slope_factor = np.sqrt(1.0 + dr_dz**2)
        local_feature_m = np.maximum(r_m / np.maximum(slope_factor, 1e-12), cfg.min_radius_mm * 1e-3)
        evap_field = self.compute_evaporation_field_v2(temperature_k, local_feature_m)
        visibility = self.compute_axisymmetric_visibility(r, dr_dz, curvature_arr)
        rad_field = self.compute_radiation_field_v2(temperature_k, temp_field["local_lateral_area_m2"], visibility)

        if update_thermal_memory:
            self._last_mean_temp_k = float(temp_field["mean_temp_k"])

        volume_mm3 = self.volume_mm3_from_radii(r_control)
        volume_error = abs(volume_mm3 - cfg.target_volume_mm3) / cfg.target_volume_mm3
        shape_change = self.shape_change_l2_mm(r_control)
        raw_surface_area_m2 = float(temp_field["surface_area_m2"])
        effective_radiating_area_m2 = float(rad_field["effective_radiating_area_m2"])
        hot_effective_area_m2 = float(rad_field.get("hot_effective_area_m2", effective_radiating_area_m2))
        area_visibility_efficiency = float(rad_field["area_visibility_efficiency"])
        fin_area_ratio = float(raw_surface_area_m2 / max(self.initial_area_m2(), 1e-12))
        shadow_factor = float(np.clip(np.mean(visibility), 0.60, 1.0))

        init = self.initial_reference_values()
        surface_area_ratio = raw_surface_area_m2 / max(init.get("surface_area_m2", raw_surface_area_m2), 1e-12)
        effective_area_ratio = effective_radiating_area_m2 / max(init.get("effective_radiating_area_m2", effective_radiating_area_m2), 1e-12)
        hot_effective_area_ratio = hot_effective_area_m2 / max(init.get("hot_effective_area_m2", hot_effective_area_m2), 1e-12)
        area_usefulness_ratio = effective_area_ratio / max(surface_area_ratio, 1e-12)
        hidden_area_growth_ratio = max(surface_area_ratio - effective_area_ratio, 0.0)
        cold_effective_area_growth_ratio = max(effective_area_ratio - hot_effective_area_ratio, 0.0)
        feasible_resistance_target = self.feasible_resistance_target_ohm()
        feasible_power_target = applied_voltage_v**2 / max(feasible_resistance_target, 1e-12)
        resistance = float(temp_field["resistance_ohm"])
        joule_power_w = float(temp_field["joule_power_w"])
        net_radiation_w = float(rad_field["0_3um_radiation_w"])
        total_radiation_w = float(rad_field["net_radiation_w"])
        radiation_flux_mean_w_m2 = total_radiation_w / max(float(temp_field["surface_area_m2"]), 1e-12)
        gamma_peak_kg_m2_s = float(evap_field["evaporation_peak_kg_m2_s"])
        gamma_mean_kg_m2_s = float(evap_field["evaporation_mean_kg_m2_s"])
        life_s = float(evap_field["life_s"])
        raw_eta_0_3um = float(np.clip(net_radiation_w / max(joule_power_w, 1e-12), 0.0, 1.0))
        lifetime_power_eol_w = float(temp_field.get("lifetime_power_eol_w", joule_power_w))
        raw_lifecycle_avg_0_3um_radiation_w = 0.5 * (net_radiation_w + raw_eta_0_3um * lifetime_power_eol_w)
        j_nonuniformity = max(float(temp_field["j_max_a_m2"]) / max(float(temp_field["j_avg_a_m2"]), 1.0) - 1.0, 0.0)
        power_ratio_initial = joule_power_w / max(init.get("joule_power_w", joule_power_w), 1e-12)
        hot_area_fraction = float(rad_field.get("hot_area_fraction", 1.0))
        texture_slope_score = float(np.tanh(texture_rms_slope / max(float(cfg.shortwave_texture_slope_target), 1e-12)))
        texture_hot_score = float(np.clip((hot_area_fraction - cfg.shortwave_texture_hot_area_floor) / max(1.0 - cfg.shortwave_texture_hot_area_floor, 1e-12), 0.0, 1.0))
        texture_power_score = float(np.clip((power_ratio_initial - cfg.min_power_retention_ratio) / max(1.0 - cfg.min_power_retention_ratio, 1e-12), 0.0, 1.0))
        if getattr(cfg, "enable_shortwave_texture_enhancement", True):
            shortwave_texture_enhancement_factor = 1.0 + max(cfg.shortwave_texture_enhancement_max - 1.0, 0.0) * texture_slope_score * texture_hot_score * texture_power_score
        else:
            shortwave_texture_enhancement_factor = 1.0
        shortwave_texture_enhancement_factor = float(np.clip(shortwave_texture_enhancement_factor, 1.0, max(cfg.shortwave_texture_enhancement_max, 1.0)))
        calibration = getattr(self, "proxy_calibration", {"temperature_multiplier": 1.0, "radiation_multiplier": 1.0, "life_ratio_multiplier": 1.0})
        temp_multiplier = float(calibration.get("temperature_multiplier", 1.0))
        radiation_multiplier = float(calibration.get("radiation_multiplier", 1.0))
        life_multiplier = float(calibration.get("life_ratio_multiplier", 1.0))
        calibrated_max_temp_c = float((float(temp_field["max_temp_c"]) + 273.15) * temp_multiplier - 273.15)
        calibrated_net_radiation_w = float(net_radiation_w * radiation_multiplier * shortwave_texture_enhancement_factor)
        calibrated_total_radiation_w = float(total_radiation_w * radiation_multiplier)
        calibrated_eta_0_3um = float(np.clip(calibrated_net_radiation_w / max(joule_power_w, 1e-12), 0.0, 1.0))
        calibrated_lifecycle_avg_0_3um_radiation_w = 0.5 * (calibrated_net_radiation_w + calibrated_eta_0_3um * lifetime_power_eol_w)
        calibrated_life_s = float(life_s * life_multiplier)
        calibrated_life_h = calibrated_life_s / 3600.0
        temperature_target_error_c = calibrated_max_temp_c - cfg.target_max_temp_c
        neck_ratio = float(np.min(r_control) / max(np.mean(r_control), 1e-12))
        neck_penalty = max(float(cfg.min_safe_neck_ratio) - neck_ratio, 0.0) / max(float(cfg.min_safe_neck_ratio), 1e-12)
        voltage_ratio_initial = applied_voltage_v / max(init.get("applied_voltage_v", applied_voltage_v), 1e-12)

        return {
            "volume_mm3": volume_mm3,
            "volume_error": volume_error,
            "area_m2": raw_surface_area_m2,
            "surface_area_m2": raw_surface_area_m2,
            "lateral_area_m2": float(temp_field["lateral_area_m2"]),
            "end_area_m2": float(temp_field["end_area_m2"]),
            "effective_radiating_area_m2": effective_radiating_area_m2,
            "hot_effective_area_m2": hot_effective_area_m2,
            "hot_area_fraction": float(rad_field.get("hot_area_fraction", 1.0)),
            "hot_0_3um_radiation_w": float(rad_field.get("hot_0_3um_radiation_w", net_radiation_w)),
            "surface_area_ratio": surface_area_ratio,
            "effective_area_ratio": effective_area_ratio,
            "hot_effective_area_ratio": hot_effective_area_ratio,
            "area_visibility_efficiency": area_visibility_efficiency,
            "radiation_visibility_efficiency": float(rad_field["radiation_visibility_efficiency"]),
            "area_usefulness_ratio": area_usefulness_ratio,
            "hidden_area_growth_ratio": hidden_area_growth_ratio,
            "cold_effective_area_growth_ratio": cold_effective_area_growth_ratio,
            "fin_area_ratio": fin_area_ratio,
            "roughness": roughness,
            "curvature": curvature,
            "texture_rms_slope": texture_rms_slope,
            "shortwave_texture_enhancement_factor": shortwave_texture_enhancement_factor,
            "shadow_factor": shadow_factor,
            "resistance_ohm": resistance,
            "resistance_approx_ohm": float(temp_field["resistance_approx_ohm"]),
            "resistance_network_ohm": float(temp_field["resistance_network_ohm"]),
            "current_a": float(temp_field["current_a"]),
            "j_avg_a_m2": float(temp_field["j_avg_a_m2"]),
            "j_max_a_m2": float(temp_field["j_max_a_m2"]),
            "tg_max_k_m": float(temp_field["tg_max_k_m"]),
            "surface_temp_sigma_c": float(temp_field["surface_temp_sigma_c"]),
            "j_nonuniformity": j_nonuniformity,
            "power_imbalance_ratio": float(temp_field["power_imbalance_ratio"]),
            "lifetime_power_eol_w": lifetime_power_eol_w,
            "lifetime_avg_total_power_w": float(temp_field["lifetime_avg_total_power_w"]),
            "raw_lifecycle_avg_0_3um_radiation_w": float(raw_lifecycle_avg_0_3um_radiation_w),
            "lifecycle_avg_0_3um_radiation_w": float(calibrated_lifecycle_avg_0_3um_radiation_w),
            "resistance_ratio_to_target": resistance / max(cfg.target_resistance_ohm, 1e-12),
            "feasible_resistance_target_ohm": feasible_resistance_target,
            "resistance_ratio_to_feasible_target": resistance / max(feasible_resistance_target, 1e-12),
            "resistance_gain_initial": resistance / max(init["resistance_ohm"], 1e-12),
            "applied_voltage_v": applied_voltage_v,
            "requested_voltage_v": float(voltage_info.get("requested_voltage_v", applied_voltage_v)),
            "auto_voltage_search": bool(voltage_info.get("auto_voltage_search", False)),
            "voltage_search_status": str(voltage_info.get("status", "fixed_voltage")),
            "voltage_capped_by_limit": bool(voltage_info.get("voltage_capped_by_limit", False)),
            "voltage_fraction_of_limit_diagnostic": applied_voltage_v / max(cfg.voltage_final_v, 1e-12),
            "voltage_ratio_initial": voltage_ratio_initial,
            "joule_power_w": joule_power_w,
            "power_ratio_initial": power_ratio_initial,
            "power_ratio_to_target": joule_power_w / max(cfg.target_power_w, 1e-12),
            "feasible_power_target_w": feasible_power_target,
            "power_ratio_to_feasible_target": joule_power_w / max(feasible_power_target, 1e-12),
            "mean_temp_k": float(temp_field["mean_temp_k"]),
            "max_temp_k": float(temp_field["max_temp_k"]),
            "raw_max_temp_c": float(temp_field["max_temp_c"]),
            "max_temp_c": calibrated_max_temp_c,
            "min_temp_c": float(temp_field["min_temp_c"]),
            "temperature_model_cap_c": cfg.temperature_model_cap_k - 273.15,
            "temperature_clipped": bool(float(temp_field["max_temp_k"]) >= cfg.temperature_model_cap_k - 1e-6),
            "temperature_target_c": float(cfg.target_max_temp_c),
            "temperature_target_error_c": temperature_target_error_c,
            "temperature_target_abs_error_c": abs(temperature_target_error_c),
            "temperature_band_ok": bool(cfg.target_temp_low_c <= calibrated_max_temp_c <= cfg.target_temp_high_c),
            "temperature_calibration_multiplier": temp_multiplier,
            "radiation_calibration_multiplier": radiation_multiplier,
            "life_calibration_multiplier": life_multiplier,
            "temp_nonuniformity": float(temp_field["temp_nonuniformity"]),
            "short_wave_fraction": float(rad_field["0_3um_fraction"]),
            "radiation_flux_mean_w_m2": radiation_flux_mean_w_m2,
            "raw_net_radiation_w": float(rad_field["0_3um_radiation_w"]),
            "net_radiation_w": calibrated_net_radiation_w,
            "raw_total_radiation_w": total_radiation_w,
            "total_radiation_w": calibrated_total_radiation_w,
            "radiation_power_w": float(temp_field["radiation_power_w"]),
            "raw_eta_0_3um": raw_eta_0_3um,
            "eta_0_3um": calibrated_eta_0_3um,
            "gamma_peak_kg_m2_s": gamma_peak_kg_m2_s,
            "gamma_mean_kg_m2_s": gamma_mean_kg_m2_s,
            "loss_speed_m_s": float(evap_field["loss_speed_m_s"]),
            "raw_life_s": float(evap_field["life_s"]),
            "raw_life_h": float(evap_field["life_h"]),
            "life_s": calibrated_life_s,
            "life_h": calibrated_life_h,
            "failure_local_feature_m": float(evap_field["failure_local_feature_m"]),
            "shape_change_l2_mm": shape_change,
            "min_radius_mm": float(np.min(r_control)),
            "max_radius_mm": float(np.max(r_control)),
            "neck_ratio": neck_ratio,
            "neck_penalty": neck_penalty,
            **temp_alignment,
            "radiation_ratio": calibrated_net_radiation_w / max(init["net_radiation_w"], 1e-12),
            "eta_ratio": calibrated_eta_0_3um / max(init["eta_0_3um"], 1e-12),
            "life_ratio": calibrated_life_s / max(init["life_s"], 1e-12),
            "lifecycle_radiation_ratio": calibrated_lifecycle_avg_0_3um_radiation_w / max(init.get("lifecycle_avg_0_3um_radiation_w", init["net_radiation_w"]), 1e-12),
            "lifecycle_total_power_ratio": float(temp_field["lifetime_avg_total_power_w"]) / max(init.get("lifetime_avg_total_power_w", temp_field["lifetime_avg_total_power_w"]), 1e-12),
            "gamma_peak_ratio": gamma_peak_kg_m2_s / max(init.get("gamma_peak_kg_m2_s", gamma_peak_kg_m2_s), 1e-30),
        }

    def initial_area_m2(self) -> float:
        r_m = self.cfg.radius0_mm * 1e-3
        h_m = self.cfg.height_mm * 1e-3
        # 与 compute_temperature_field_v2()/compute_radiation_field_v2() 的侧壁口径一致；端面只作诊断，不参与主辐射面积比。
        return 2.0 * math.pi * r_m * h_m

    def initial_reference_values(self) -> Dict[str, float]:
        # 避免递归：直接计算一次圆柱基准。
        if not hasattr(self, "_initial_reference_cache"):
            r0 = np.full(self.cfg.n_control, self.cfg.radius0_mm, dtype=np.float64)
            self._initial_reference_cache = self._evaluate_initial_no_ratio(r0)
        return self._initial_reference_cache

    def _evaluate_initial_no_ratio(self, radii_control: np.ndarray) -> Dict[str, float]:
        """圆柱基准也走 v2 代理链路，保证 radiation/life/J/TG 归一化口径一致。"""
        cfg = self.cfg
        applied_voltage_v, temp_field, voltage_info = self.resolve_operating_point(radii_control, cfg.final_eval_voltage_v, cavity_info=None)
        temperature_k = np.asarray(temp_field["temperature_k"], dtype=np.float64)
        r = self.interpolate_to_voxels(radii_control)
        r_m = np.maximum(r * 1e-3, cfg.min_radius_mm * 1e-3)
        local_feature_m = np.maximum(0.8 * r_m, cfg.min_radius_mm * 1e-3)
        evap_field = self.compute_evaporation_field_v2(temperature_k, local_feature_m)
        dr_dz = np.gradient(r, cfg.voxel_dz_mm)
        curvature = np.abs(np.gradient(dr_dz, cfg.voxel_dz_mm))
        visibility = self.compute_axisymmetric_visibility(r, dr_dz, curvature)
        rad_field = self.compute_radiation_field_v2(temperature_k, temp_field["local_lateral_area_m2"], visibility)
        raw_net_radiation_w = float(np.clip(rad_field["0_3um_radiation_w"], 1e-12, 1e8))
        raw_total_radiation_w = float(rad_field["net_radiation_w"])
        joule_power_w = float(temp_field["joule_power_w"])
        raw_eta_0_3um = float(np.clip(raw_net_radiation_w / max(joule_power_w, 1e-12), 0.0, 1.0))
        lifetime_power_eol_w = float(temp_field.get("lifetime_power_eol_w", joule_power_w))
        raw_lifecycle_avg_0_3um_radiation_w = 0.5 * (raw_net_radiation_w + raw_eta_0_3um * lifetime_power_eol_w)
        calibration = getattr(self, "proxy_calibration", {"temperature_multiplier": 1.0, "radiation_multiplier": 1.0, "life_ratio_multiplier": 1.0})
        temp_multiplier = float(calibration.get("temperature_multiplier", 1.0))
        radiation_multiplier = float(calibration.get("radiation_multiplier", 1.0))
        life_multiplier = float(calibration.get("life_ratio_multiplier", 1.0))
        net_radiation_w = float(raw_net_radiation_w * radiation_multiplier)
        total_radiation_w = float(raw_total_radiation_w * radiation_multiplier)
        eta_0_3um = float(np.clip(net_radiation_w / max(joule_power_w, 1e-12), 0.0, 1.0))
        lifecycle_avg_0_3um_radiation_w = 0.5 * (net_radiation_w + eta_0_3um * lifetime_power_eol_w)
        life_s = float(evap_field["life_s"] * life_multiplier)
        life_h = life_s / 3600.0
        max_temp_c = float((float(temp_field["max_temp_c"]) + 273.15) * temp_multiplier - 273.15)
        return {
            "raw_net_radiation_w": raw_net_radiation_w,
            "net_radiation_w": net_radiation_w,
            "raw_total_radiation_w": raw_total_radiation_w,
            "total_radiation_w": total_radiation_w,
            "raw_eta_0_3um": raw_eta_0_3um,
            "eta_0_3um": eta_0_3um,
            "raw_life_s": float(evap_field["life_s"]),
            "raw_life_h": float(evap_field["life_h"]),
            "life_s": life_s,
            "life_h": life_h,
            "mean_temp_k": float(temp_field["mean_temp_k"]),
            "raw_max_temp_c": float(temp_field["max_temp_c"]),
            "max_temp_c": max_temp_c,
            "applied_voltage_v": applied_voltage_v,
            "auto_voltage_search": bool(voltage_info.get("auto_voltage_search", False)),
            "voltage_ratio_initial": 1.0,
            "resistance_ohm": float(temp_field["resistance_ohm"]),
            "joule_power_w": joule_power_w,
            "power_ratio_initial": 1.0,
            "lifetime_power_eol_w": lifetime_power_eol_w,
            "lifetime_avg_total_power_w": float(temp_field["lifetime_avg_total_power_w"]),
            "raw_lifecycle_avg_0_3um_radiation_w": float(raw_lifecycle_avg_0_3um_radiation_w),
            "lifecycle_avg_0_3um_radiation_w": float(lifecycle_avg_0_3um_radiation_w),
            "surface_area_m2": float(temp_field["surface_area_m2"]),
            "effective_radiating_area_m2": float(rad_field["effective_radiating_area_m2"]),
            "hot_effective_area_m2": float(rad_field.get("hot_effective_area_m2", rad_field["effective_radiating_area_m2"])),
            "hot_area_fraction": float(rad_field.get("hot_area_fraction", 1.0)),
            "surface_area_ratio": 1.0,
            "effective_area_ratio": 1.0,
            "hot_effective_area_ratio": 1.0,
            "area_visibility_efficiency": float(rad_field["area_visibility_efficiency"]),
            "radiation_visibility_efficiency": float(rad_field["radiation_visibility_efficiency"]),
            "area_usefulness_ratio": 1.0,
            "hidden_area_growth_ratio": 0.0,
            "cold_effective_area_growth_ratio": 0.0,
            "surface_temp_sigma_c": float(temp_field["surface_temp_sigma_c"]),
            "tg_max_k_m": float(temp_field["tg_max_k_m"]),
            "j_max_a_m2": float(temp_field["j_max_a_m2"]),
            "j_avg_a_m2": float(temp_field["j_avg_a_m2"]),
            "power_imbalance_ratio": float(temp_field["power_imbalance_ratio"]),
            "gamma_peak_kg_m2_s": float(evap_field["evaporation_peak_kg_m2_s"]),
        }

    def voltage_scaled_power_target_w(self, applied_voltage_v: float) -> float:
        """课程电压 V 下使用可达电阻目标对应的 P=V^2/R_feasible，用作平滑训练诊断。"""
        return max((float(applied_voltage_v) ** 2) / max(self.feasible_resistance_target_ohm(), 1e-12), 1e-9)

    def design_score(self, metrics: Dict[str, float], feasible: bool) -> float:
        """候选导出评分：严格贴合赛事评分，优先温度可行、寿命>=30%、0-3μm净辐射/效率/生命周期平均辐射。"""
        cfg = self.cfg
        rad_ratio = max(metrics.get("radiation_ratio", 0.0), 1e-12)
        eta_ratio = max(metrics.get("eta_ratio", 0.0), 1e-12)
        lifecycle_rad_ratio = max(metrics.get("lifecycle_radiation_ratio", 0.0), 1e-12)
        lifecycle_power_ratio = max(metrics.get("lifecycle_total_power_ratio", 0.0), 1e-12)
        life_ratio = max(metrics.get("life_ratio", 0.0), 0.0)
        temp_error = abs(metrics.get("temperature_target_error_c", metrics.get("max_temp_c", cfg.target_max_temp_c) - cfg.target_max_temp_c))
        temp_over = max(metrics.get("max_temp_c", 0.0) - cfg.max_temp_c, 0.0)
        sigma_over = max(metrics.get("surface_temp_sigma_c", 0.0) / max(cfg.temp_uniformity_target_sigma_c, 1e-12) - 1.0, 0.0)
        fo_temp_over = max(metrics.get("firstorder_temp_profile_rmse_c", 0.0) / max(cfg.firstorder_temp_profile_rmse_target_c, 1e-12) - 1.0, 0.0)
        neck_over = max(metrics.get("neck_penalty", 0.0), 0.0)
        tg_over = max(metrics.get("tg_max_k_m", 0.0) / max(cfg.tg_target_k_m, 1e-12) - 1.0, 0.0)
        j_over = max(metrics.get("j_nonuniformity", 0.0) / max(cfg.j_nonuniformity_target, 1e-12) - 1.0, 0.0)
        balance_over = max(metrics.get("power_imbalance_ratio", 0.0) / max(cfg.power_balance_target_ratio, 1e-12) - 1.0, 0.0)
        evaporation_over = max(metrics.get("gamma_peak_ratio", 1.0) - 1.0, 0.0)
        shape_bonus = min(metrics.get("shape_change_l2_mm", 0.0) / max(cfg.shape_change_target_mm, 1e-12), 2.0)
        effective_area_ratio = max(metrics.get("effective_area_ratio", 1.0), 1e-12)
        hot_effective_area_ratio = max(metrics.get("hot_effective_area_ratio", effective_area_ratio), 1e-12)
        surface_area_ratio = max(metrics.get("surface_area_ratio", 1.0), 1e-12)
        area_visibility = metrics.get("area_visibility_efficiency", metrics.get("shadow_factor", 1.0))
        area_usefulness = metrics.get("area_usefulness_ratio", effective_area_ratio / max(surface_area_ratio, 1e-12))
        radiation_visibility = metrics.get("radiation_visibility_efficiency", area_visibility)
        hidden_area_growth = max(metrics.get("hidden_area_growth_ratio", surface_area_ratio - effective_area_ratio), 0.0)
        cold_effective_area_growth = max(metrics.get("cold_effective_area_growth_ratio", effective_area_ratio - hot_effective_area_ratio), 0.0)
        power_ratio_initial = max(metrics.get("power_ratio_initial", 1.0), 1e-12)
        power_shortfall = max(cfg.min_power_retention_ratio - power_ratio_initial, 0.0)
        temp_shortfall_at_voltage_limit = 1.0 if metrics.get("voltage_capped_by_limit", False) and metrics.get("max_temp_c", 0.0) < cfg.target_temp_low_c else 0.0
        area_scale = max(math.log(cfg.effective_area_target_ratio), 1e-12)
        hot_area_scale = max(math.log(cfg.hot_effective_area_target_ratio), 1e-12)
        surface_scale = max(math.log(cfg.surface_area_target_ratio), 1e-12)
        # 面积加分以“热有效面积”为主；普通有效面积只给很小辅助，防止冷肋片/冷环槽靠面积虚增压过辐射下降。
        hot_area_bonus = 160.0 * min(math.log(hot_effective_area_ratio) / hot_area_scale, 2.0)
        effective_area_bonus = 25.0 * min(math.log(effective_area_ratio) / area_scale, 1.0)
        surface_area_bonus = 12.0 * min(math.log(surface_area_ratio) / surface_scale, 1.0)
        life_constraint_bonus = 60.0 * min(max(life_ratio - cfg.min_life_ratio, 0.0) / max(cfg.full_score_life_ratio - cfg.min_life_ratio, 1e-12), 1.0)

        base = 420.0 * math.log(rad_ratio) + 145.0 * math.log(eta_ratio)
        base += 260.0 * math.log(lifecycle_rad_ratio) + 28.0 * math.log(lifecycle_power_ratio)
        base += life_constraint_bonus + 8.0 * shape_bonus + hot_area_bonus + effective_area_bonus + surface_area_bonus
        base -= 95.0 * min(temp_error / 140.0, 4.0)
        base -= 900.0 * max(cfg.min_life_ratio - life_ratio, 0.0) / max(cfg.min_life_ratio, 1e-12)
        base -= 720.0 * max(cfg.min_reward_radiation_ratio - rad_ratio, 0.0) / max(cfg.min_reward_radiation_ratio, 1e-12)
        base -= 320.0 * max(cfg.min_power_retention_ratio - power_ratio_initial, 0.0) / max(cfg.min_power_retention_ratio, 1e-12)
        base -= 360.0 * max(cfg.min_export_effective_area_ratio - effective_area_ratio, 0.0) / max(cfg.min_export_effective_area_ratio, 1e-12)
        base -= 320.0 * max(cfg.min_reward_hot_effective_area_ratio - hot_effective_area_ratio, 0.0) / max(cfg.min_reward_hot_effective_area_ratio, 1e-12)
        base -= 95.0 * min(sigma_over, 4.0) + 65.0 * min(tg_over, 4.0) + 65.0 * min(j_over, 4.0)
        base -= 95.0 * min(fo_temp_over, 4.0) + 180.0 * min(neck_over, 3.0)
        base -= 70.0 * min(balance_over, 4.0) + 45.0 * min(evaporation_over, 5.0)
        base -= 125.0 * max(cfg.area_visibility_min - area_visibility, 0.0) / max(cfg.area_visibility_min, 1e-12)
        base -= 105.0 * max(cfg.area_usefulness_min - area_usefulness, 0.0) / max(cfg.area_usefulness_min, 1e-12)
        base -= 60.0 * max(1.0 - radiation_visibility, 0.0) + 120.0 * min(hidden_area_growth, 2.0)
        base -= 160.0 * min(cold_effective_area_growth, 2.0)
        base -= 90.0 * temp_shortfall_at_voltage_limit + 120.0 * min(power_shortfall, 1.0)
        base -= 3.0e4 * metrics.get("volume_error", 0.0) + 0.06 * metrics.get("roughness", 0.0) + 0.04 * metrics.get("curvature", 0.0)
        return base if feasible else base - 8.0e5 - 2.0e3 * temp_over

    def progress_selection_score(self, metrics: Dict[str, float]) -> float:
        """无严格可行解时的进展评分；优先保留接近可行且可能打败圆柱的结构。"""
        cfg = self.cfg
        rad_ratio = max(metrics.get("radiation_ratio", 0.0), 1e-12)
        eta_ratio = max(metrics.get("eta_ratio", 0.0), 1e-12)
        lifecycle_rad_ratio = max(metrics.get("lifecycle_radiation_ratio", 0.0), 1e-12)
        life_ratio = max(metrics.get("life_ratio", 0.0), 0.0)
        temp_error = abs(metrics.get("temperature_target_error_c", 0.0)) / 120.0
        temp_over = max(metrics.get("max_temp_c", 0.0) - cfg.max_temp_c, 0.0)
        shape_bonus = min(metrics.get("shape_change_l2_mm", 0.0) / max(cfg.shape_change_target_mm, 1e-12), 1.0)
        effective_area_ratio = max(metrics.get("effective_area_ratio", 1.0), 1e-12)
        hot_effective_area_ratio = max(metrics.get("hot_effective_area_ratio", effective_area_ratio), 1e-12)
        surface_area_ratio = max(metrics.get("surface_area_ratio", 1.0), 1e-12)
        area_visibility = metrics.get("area_visibility_efficiency", metrics.get("shadow_factor", 1.0))
        area_usefulness = metrics.get("area_usefulness_ratio", effective_area_ratio / max(surface_area_ratio, 1e-12))
        hidden_area_growth = max(metrics.get("hidden_area_growth_ratio", surface_area_ratio - effective_area_ratio), 0.0)
        cold_effective_area_growth = max(metrics.get("cold_effective_area_growth_ratio", effective_area_ratio - hot_effective_area_ratio), 0.0)
        power_ratio_initial = max(metrics.get("power_ratio_initial", 1.0), 1e-12)
        power_shortfall = max(cfg.min_power_retention_ratio - power_ratio_initial, 0.0)
        low_temp_capped = 1.0 if metrics.get("voltage_capped_by_limit", False) and metrics.get("max_temp_c", 0.0) < cfg.target_temp_low_c else 0.0
        physics_penalty = 1.1 * max(metrics.get("surface_temp_sigma_c", 0.0) / max(cfg.temp_uniformity_target_sigma_c, 1e-12) - 1.0, 0.0)
        physics_penalty += 0.7 * max(metrics.get("tg_max_k_m", 0.0) / max(cfg.tg_target_k_m, 1e-12) - 1.0, 0.0)
        physics_penalty += 0.7 * max(metrics.get("j_nonuniformity", 0.0) / max(cfg.j_nonuniformity_target, 1e-12) - 1.0, 0.0)
        physics_penalty += 1.0 * max(metrics.get("firstorder_temp_profile_rmse_c", 0.0) / max(cfg.firstorder_temp_profile_rmse_target_c, 1e-12) - 1.0, 0.0)
        physics_penalty += 1.5 * max(metrics.get("neck_penalty", 0.0), 0.0)
        visibility_penalty = 0.9 * max(cfg.area_visibility_min - area_visibility, 0.0) / max(cfg.area_visibility_min, 1e-12)
        useful_penalty = 0.8 * max(cfg.area_usefulness_min - area_usefulness, 0.0) / max(cfg.area_usefulness_min, 1e-12) + 0.6 * min(hidden_area_growth, 2.0) + 1.2 * min(cold_effective_area_growth, 2.0)
        below_baseline_penalty = 8.0 * max(cfg.min_reward_radiation_ratio - rad_ratio, 0.0) + 3.0 * max(1.0 - hot_effective_area_ratio, 0.0) + 2.0 * power_shortfall
        return 8.0 * math.log(rad_ratio) + 2.8 * math.log(eta_ratio) + 5.0 * math.log(lifecycle_rad_ratio) + 4.0 * math.log(hot_effective_area_ratio) + 0.8 * math.log(effective_area_ratio) + 0.2 * math.log(surface_area_ratio) + 1.0 * min(life_ratio, 0.7) + 0.25 * shape_bonus - 1.2 * temp_error - physics_penalty - visibility_penalty - useful_penalty - below_baseline_penalty - 0.03 * temp_over - 1.2 * low_temp_capped

    def compute_topology_reward_v2(self, metrics: Dict[str, float]) -> float:
        """赛事目标 reward：温度/寿命/J/TG 是约束，主优化量是超过圆柱的有效 0-3μm 辐射。"""
        cfg = self.cfg
        temp_c = float(metrics.get("max_temp_c", 0.0))
        life_ratio = float(metrics.get("life_ratio", 0.0))
        volume_error = float(metrics.get("volume_error", 1.0))
        if not (np.isfinite(temp_c) and np.isfinite(life_ratio) and np.isfinite(volume_error)):
            return -300.0
        if temp_c >= cfg.max_temp_c:
            return -300.0
        if volume_error > 10.0 * cfg.volume_tolerance:
            return -300.0

        reward = 0.0
        temp_error = abs(metrics.get("temperature_target_error_c", temp_c - cfg.target_max_temp_c))
        reward += 10.0 * math.exp(-0.5 * (temp_error / 85.0) ** 2)
        if metrics.get("temperature_band_ok", False):
            reward += 4.0
        elif temp_c < cfg.target_temp_low_c:
            reward -= 10.0 * min((cfg.target_temp_low_c - temp_c) / 250.0, 2.0)
        else:
            reward -= 18.0 * min((temp_c - cfg.target_temp_high_c) / max(cfg.max_temp_c - cfg.target_temp_high_c, 1.0), 2.0)

        if life_ratio < cfg.min_life_ratio:
            reward -= 120.0 * (cfg.min_life_ratio - life_ratio) / max(cfg.min_life_ratio, 1e-12)
        else:
            reward += 10.0 * min(max(life_ratio - cfg.min_life_ratio, 0.0) / max(cfg.full_score_life_ratio - cfg.min_life_ratio, 1e-12), 1.0)

        rad_ratio = max(metrics.get("radiation_ratio", 0.0), 1e-12)
        eta_ratio = max(metrics.get("eta_ratio", 0.0), 1e-12)
        lifecycle_rad_ratio = max(metrics.get("lifecycle_radiation_ratio", 0.0), 1e-12)
        lifecycle_power_ratio = max(metrics.get("lifecycle_total_power_ratio", 0.0), 1e-12)
        reward += 68.0 * np.tanh(3.0 * math.log(rad_ratio))
        reward += 34.0 * np.tanh(2.0 * math.log(lifecycle_rad_ratio))
        # 赛事规则强调寿命底线下最大化能量转换效率；这里只小幅抬高效率/功率保持，避免改成“追电压”。
        reward += 18.0 * np.tanh(math.log(eta_ratio))
        reward += 5.0 * np.tanh(math.log(lifecycle_power_ratio))
        reward += 4.0 * min(metrics.get("short_wave_fraction", 0.0) / 0.70, 1.5)
        if rad_ratio < cfg.min_reward_radiation_ratio:
            reward -= 105.0 * (cfg.min_reward_radiation_ratio - rad_ratio) / max(cfg.min_reward_radiation_ratio, 1e-12)

        effective_area_ratio = max(metrics.get("effective_area_ratio", 1.0), 1e-12)
        hot_effective_area_ratio = max(metrics.get("hot_effective_area_ratio", effective_area_ratio), 1e-12)
        surface_area_ratio = max(metrics.get("surface_area_ratio", 1.0), 1e-12)
        area_usefulness = metrics.get("area_usefulness_ratio", effective_area_ratio / max(surface_area_ratio, 1e-12))
        hidden_area_growth = max(metrics.get("hidden_area_growth_ratio", surface_area_ratio - effective_area_ratio), 0.0)
        cold_effective_area_growth = max(metrics.get("cold_effective_area_growth_ratio", effective_area_ratio - hot_effective_area_ratio), 0.0)
        power_ratio_initial = max(metrics.get("power_ratio_initial", 1.0), 1e-12)
        reward += 28.0 * np.tanh(2.0 * math.log(hot_effective_area_ratio) / max(math.log(cfg.hot_effective_area_target_ratio), 1e-12))
        reward += 5.0 * np.tanh(math.log(effective_area_ratio) / max(math.log(cfg.effective_area_target_ratio), 1e-12))
        reward += 2.0 * np.tanh(math.log(surface_area_ratio) / max(math.log(cfg.surface_area_target_ratio), 1e-12))
        if effective_area_ratio < cfg.min_export_effective_area_ratio:
            reward -= 25.0 * (cfg.min_export_effective_area_ratio - effective_area_ratio) / max(cfg.min_export_effective_area_ratio, 1e-12)
        if hot_effective_area_ratio < cfg.min_reward_hot_effective_area_ratio:
            reward -= 32.0 * (cfg.min_reward_hot_effective_area_ratio - hot_effective_area_ratio) / max(cfg.min_reward_hot_effective_area_ratio, 1e-12)
        if power_ratio_initial < cfg.min_power_retention_ratio:
            reward -= 34.0 * (cfg.min_power_retention_ratio - power_ratio_initial) / max(cfg.min_power_retention_ratio, 1e-12)

        reward -= 13.0 * min(max(metrics.get("surface_temp_sigma_c", 0.0) / max(cfg.temp_uniformity_target_sigma_c, 1e-12) - 1.0, 0.0), 4.0)
        reward -= 8.0 * min(max(metrics.get("tg_max_k_m", 0.0) / max(cfg.tg_target_k_m, 1e-12) - 1.0, 0.0), 4.0)
        reward -= 8.0 * min(max(metrics.get("j_nonuniformity", 0.0) / max(cfg.j_nonuniformity_target, 1e-12) - 1.0, 0.0), 4.0)
        reward -= 12.0 * min(max(metrics.get("firstorder_temp_profile_rmse_c", 0.0) / max(cfg.firstorder_temp_profile_rmse_target_c, 1e-12) - 1.0, 0.0), 4.0)
        reward -= 20.0 * min(max(metrics.get("neck_penalty", 0.0), 0.0), 3.0)
        reward -= 10.0 * min(max(metrics.get("power_imbalance_ratio", 0.0) / max(cfg.power_balance_target_ratio, 1e-12) - 1.0, 0.0), 4.0)
        reward -= 5.0 * min(max(metrics.get("gamma_peak_ratio", 1.0) - 1.0, 0.0), 5.0)
        reward -= 12.0 * min(max(1.0 - metrics.get("shadow_factor", 1.0), 0.0) / 0.20, 3.0)
        reward -= 14.0 * min(max(cfg.area_visibility_min - metrics.get("area_visibility_efficiency", 1.0), 0.0) / max(cfg.area_visibility_min, 1e-12), 3.0)
        reward -= 14.0 * min(max(cfg.area_usefulness_min - area_usefulness, 0.0) / max(cfg.area_usefulness_min, 1e-12), 3.0)
        reward -= 8.0 * min(hidden_area_growth, 3.0)
        reward -= 16.0 * min(cold_effective_area_growth, 3.0)
        if metrics.get("voltage_capped_by_limit", False) and temp_c < cfg.target_temp_low_c:
            reward -= 14.0 * min((cfg.target_temp_low_c - temp_c) / 250.0, 3.0)
        reward -= 180.0 * metrics.get("volume_error", 0.0)
        reward -= 0.04 * metrics.get("roughness", 0.0)
        reward -= 0.03 * metrics.get("curvature", 0.0)

        shape_change = metrics.get("shape_change_l2_mm", 0.0)
        if shape_change < cfg.min_shape_change_mm:
            # 不允许“完全不改圆柱”拿到高正 reward；最终 gate 已要求形变，这里也要避免 PPO 学成零动作。
            reward -= 34.0 * (cfg.min_shape_change_mm - shape_change) / max(cfg.min_shape_change_mm, 1e-12)
        reward += 0.8 * min(shape_change / max(cfg.shape_change_target_mm, 1e-12), 1.0)
        return float(np.clip(reward, -300.0, 140.0))

    def compute_topology_reward(self, metrics: Dict[str, float]) -> float:
        return self.compute_topology_reward_v2(metrics)

class CsvTrainingLogger(BaseCallback):
    def __init__(self, csv_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.csv_file = None
        self.writer = None

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(["num_timesteps", "reward_mean"])

    def _on_step(self) -> bool:
        if self.n_calls % 200 == 0 and self.writer is not None:
            rewards = self.locals.get("rewards", [])
            reward_mean = float(np.mean(rewards)) if len(rewards) else 0.0
            self.writer.writerow([self.num_timesteps, reward_mean])
            self.csv_file.flush()
        return True

    def _on_training_end(self) -> None:
        if self.csv_file is not None:
            self.csv_file.close()


def save_radii_csv(path: Path, radii: np.ndarray, cfg: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.linspace(0.0, cfg.height_mm, len(radii))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["z_mm", "radius_mm"])
        for zi, ri in zip(z, radii):
            writer.writerow([float(zi), float(ri)])


def save_profile_png(path: Path, radii: np.ndarray, cfg: Config, title: str) -> None:
    if plt is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.linspace(0.0, cfg.height_mm, len(radii))
    plt.figure(figsize=(7.5, 4.2))
    plt.plot(z, radii, label="upper radius")
    plt.plot(z, -radii, label="lower radius")
    plt.axhline(cfg.radius0_mm, color="gray", linestyle="--", linewidth=0.8, label="initial radius")
    plt.axhline(-cfg.radius0_mm, color="gray", linestyle="--", linewidth=0.8)
    plt.xlabel("z / mm")
    plt.ylabel("radius / mm")
    plt.title(title)
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_axisymmetric_stl(path: Path, radii: np.ndarray, cfg: Config, n_theta: int = 48) -> None:
    """写一个无需 trimesh 的 ASCII STL，便于快速原型展示。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.linspace(0.0, cfg.height_mm, len(radii))
    verts = []
    for zi, ri in zip(z, radii):
        ring = []
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            ring.append(np.array([ri * math.cos(th), ri * math.sin(th), zi], dtype=float))
        verts.append(ring)

    def normal(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        return n / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])

    triangles: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(len(radii) - 1):
        for j in range(n_theta):
            j2 = (j + 1) % n_theta
            a, b, c, d = verts[i][j], verts[i][j2], verts[i + 1][j2], verts[i + 1][j]
            triangles.append((a, b, c))
            triangles.append((a, c, d))
    center0 = np.array([0.0, 0.0, z[0]])
    center1 = np.array([0.0, 0.0, z[-1]])
    for j in range(n_theta):
        j2 = (j + 1) % n_theta
        triangles.append((center0, verts[0][j2], verts[0][j]))
        triangles.append((center1, verts[-1][j], verts[-1][j2]))

    with open(path, "w", encoding="utf-8") as f:
        f.write("solid rl_axisymmetric_topology\n")
        for a, b, c in triangles:
            n = normal(a, b, c)
            f.write(f"  facet normal {n[0]:.8e} {n[1]:.8e} {n[2]:.8e}\n")
            f.write("    outer loop\n")
            for p in (a, b, c):
                f.write(f"      vertex {p[0]:.8e} {p[1]:.8e} {p[2]:.8e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid rl_axisymmetric_topology\n")


def save_axisymmetric_step(path: Path, radii: np.ndarray, cfg: Config) -> Dict[str, Any]:
    """导出 STEP 候选几何。

    优先使用 cadquery 生成可导入 ANSYS 的旋转实体 STEP；如果本机未安装 cadquery，
    则写出一个明确标注为 fallback 的 STEP 交接占位文件，并在 manifest 中标记。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.linspace(0.0, cfg.height_mm, len(radii))
    try:
        import cadquery as cq  # type: ignore

        profile = [(0.0, 0.0), (0.0, float(z[0]))]
        profile.extend((float(ri), float(zi)) for zi, ri in zip(z, radii))
        profile.extend([(0.0, float(z[-1])), (0.0, 0.0)])
        solid = cq.Workplane("XZ").polyline(profile).close().revolve(360.0, (0, 0, 0), (0, 0, 1))
        cq.exporters.export(solid, str(path))
        return {
            "path": str(path),
            "status": "native_step_exported",
            "kernel": "cadquery",
            "is_ansys_import_geometry": True,
            "note": "cadquery 已生成旋转实体 STEP，可交给 ANSYS 导入。",
        }
    except Exception as exc:
        with open(path, "w", encoding="utf-8") as f:
            f.write("ISO-10303-21;\n")
            f.write("HEADER;\n")
            f.write("FILE_DESCRIPTION(('RL candidate profile fallback, not watertight B-Rep'),'2;1');\n")
            f.write("FILE_NAME('final_design.step','',('rl_topology_ppo_v1_3'),(''),'fallback','python','');\n")
            f.write("FILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));\n")
            f.write("ENDSEC;\n")
            f.write("DATA;\n")
            f.write("/* cadquery/freecad 未安装，无法在本机生成真正 B-Rep STEP。 */\n")
            f.write("/* 请 ANSYS 队友优先导入 final_design.stl，或安装 cadquery 后重跑脚本生成实体 STEP。 */\n")
            for idx, (zi, ri) in enumerate(zip(z, radii), start=1):
                f.write(f"/* profile_point_{idx:03d}: z_mm={float(zi):.8f}, radius_mm={float(ri):.8f} */\n")
            f.write("ENDSEC;\n")
            f.write("END-ISO-10303-21;\n")
        return {
            "path": str(path),
            "status": "fallback_profile_step_written",
            "kernel": "none",
            "is_ansys_import_geometry": False,
            "error": str(exc),
            "note": "该文件不是正式 B-Rep STEP；需安装 cadquery/freecad 后重导出，或直接使用 STL。",
        }


def save_ansys_result_template(path: Path, cfg: Optional[Config] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict) and any(existing.get(k) is not None for k in ("max_temperature_c", "max_temp_c", "net_radiation_0_3um_w", "life_ratio", "life_h")):
                return
        except Exception:
            pass
    proxy_voltage_v = None if cfg is not None and cfg.final_eval_voltage_v <= 0.0 else (float(cfg.final_eval_voltage_v) if cfg is not None else 0.61)
    formal_voltage_v = float(cfg.voltage_final_v) if cfg is not None else 100.0
    template = {
        "status": "pending_ansys_or_firstorder_solve",
        "geometry_under_test": "final_design.stl or final_design.step from v1.8 safe-voltage RL candidate package",
        "do_not_use_as_final": True,
        "proxy_voltage_mode": "auto_safe_high_temperature_under_100V" if proxy_voltage_v is None else "fixed_voltage",
        "proxy_validation_voltage_v": proxy_voltage_v,
        "proxy_target_max_temperature_c": None if cfg is None else cfg.target_max_temp_c,
        "formal_competition_voltage_v": formal_voltage_v,
        "required_fields": {
            "solver": "ANSYS version / MAPDL / FirstOrderLifeProxy",
            "geometry_file": "final_design.stl or final_design.step",
            "voltage_v": proxy_voltage_v,
            "proxy_voltage_mode": "auto_safe_high_temperature_under_100V" if proxy_voltage_v is None else "fixed_voltage",
            "formal_voltage_v": formal_voltage_v,
            "material": "pure tungsten",
            "raw_surface_area_m2": None,
            "effective_visible_radiating_area_m2": None,
            "area_visibility_efficiency": None,
            "radiation_visibility_efficiency": None,
            "area_usefulness_ratio": None,
            "hidden_area_growth_ratio": None,
            "max_temperature_c": None,
            "mean_temperature_c": None,
            "surface_temperature_sigma_c": None,
            "max_temperature_gradient_k_m": None,
            "electric_power_w": None,
            "lifecycle_avg_total_power_w": None,
            "current_a": None,
            "max_current_density_a_m2": None,
            "resistance_ohm": None,
            "net_radiation_0_3um_w": None,
            "total_radiation_w": None,
            "eta_0_3um": None,
            "life_h": None,
            "life_ratio_to_initial": None,
            "max_von_mises_stress_pa": None,
            "temperature_distribution_csv": "temperature_distribution.csv",
            "stress_distribution_csv": "stress_distribution.csv",
            "energy_balance_residual_ratio": None,
            "mesh_summary": None,
            "conclusion": "pass/fail and reason",
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)


def save_stress_distribution_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x_m", "y_m", "z_m", "von_mises_stress_pa", "principal_stress_1_pa", "principal_stress_3_pa", "note"])
        writer.writerow(["", "", "", "", "", "", "pending_ansys_solve"])


def write_ansys_handoff_md(path: Path, cfg: Config, step_info: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    curriculum_text = " -> ".join(f"{v:g}V" for v in cfg.voltage_curriculum)
    lines = [
        "# v1.8 安全电压 RL 候选结构交接说明",
        "",
        "## 定位",
        "- 本包是 RL 代理模型生成的候选结构包，不是正式比赛最终结果。",
        f"- v1.8+ 当前采用连续实心半径主干 + 规律化环肋/环形凹坑/中心对称波纹/细颈鼓包特征族；本版把奖励与观测改成赛事规则导向：V<={cfg.voltage_final_v:g}V、Tmax<{cfg.max_temp_c:g}℃、Tmax尽量接近{cfg.target_max_temp_c:g}℃并保留安全裕度。",
        "- 代码内部导出二维 r-z SDF/占据网格及一维温度场、蒸发/寿命场、0-3μm 辐射通量场、J 密度场代理，便于解释智能体在哪里热、哪里蒸发强、哪里辐射贡献大。",
        "- ANSYS/FirstOrder 队友必须针对本包中的最终候选结构重新求解，不能把训练内代理预测当作最终校核结果。",
        "",
        "## 几何文件",
        "- final_design.stl：由主干半径叠加规律化结构特征后的等效外轮廓旋转生成；若 final_export_gate 未通过，则不会覆盖旧 final_design.*。",
        "- final_radii.csv：最终导出的 48 个轴向等效半径控制点，单位 mm；若门槛未通过则改写 rejected_candidate_radii.csv。",
        f"- final_design.step：{step_info.get('status')}；{step_info.get('note')}",
        "",
        "## 重新求解要求",
        f"- RL 代理复评工况：{'自动搜索安全电压' if cfg.final_eval_voltage_v <= 0.0 else f'固定 {cfg.final_eval_voltage_v:g} V'}；目标最高温约 {cfg.target_max_temp_c:g}℃，并强制 applied_voltage_v <= {cfg.voltage_final_v:g} V、max_temp_c < {cfg.max_temp_c:g}℃。",
        f"- 训练阶段 {curriculum_text} 中的 0 表示按温度目标自动选 V；输出 metrics 中的 applied_voltage_v 只作为约束下的代理工作点，不作为优化目标。",
        "- 材料：纯钨。",
        "- 初始坯料约束：直径 5 mm、高度 15 mm、材料体积守恒。",
        "- 需要输出温度场、应力场、一阶寿命、生命周期平均总功率、0-3μm 有效辐射功率、原始表面积、有效可见辐射面积、可见面积效率、辐射可见效率、面积有效性、隐藏面积增长、温度均匀度、TG_max、J_max 和能量闭合检查。",
        "",
        "## 请回填的标准文件",
        "- ansys_result_summary.json",
        "- temperature_distribution.csv",
        "- stress_distribution.csv",
        "",
        "## 后续对比",
        "- RL 侧只提供代理预测；最终报告应以 FirstOrderLifeProxy/ANSYS 对本候选结构的校核结果为准。",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_candidate_manifest(path: Path, cfg: Config, radii: np.ndarray, metrics: Dict[str, float], ansys_ref: Dict[str, Any], step_info: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.linspace(0.0, cfg.height_mm, len(radii))
    manifest = {
        "package_version": "v1.8",
        "package_role": "RL candidate structure package, not final competition result",
        "formal_result_status": "pending_firstorder_or_ansys_validation_on_this_candidate_geometry",
        "proxy_voltage_mode": "auto_safe_high_temperature_under_100V" if cfg.final_eval_voltage_v <= 0.0 else "fixed_voltage",
        "proxy_validation_voltage_v": metrics.get("applied_voltage_v", cfg.final_eval_voltage_v),
        "proxy_target_max_temperature_c": cfg.target_max_temp_c,
        "formal_competition_voltage_v": cfg.voltage_final_v,
        "geometry_representation": {
            "type": "structured_equivalent_radius_profile_with_rz_sdf_state",
            "structured_feature_families": ["regular_ring_fins", "annular_grooves_or_pits", "center_symmetric_corrugations", "neck_shoulder_profiles"],
            "internal_holes": False,
            "internal_hole_decision": "v1.8+ 暂不导出自由非轴对称悬空网格；规律化肋片/凹坑/波纹/细颈特征折算为等效轴向外轮廓，以保证温度、蒸发和寿命选区稳定。",
            "n_control": cfg.n_control,
            "z_axis_mm": [float(x) for x in z],
            "radius_mm": [float(x) for x in radii],
            "rz_sdf_grid": {
                "definition": "phi(r,z)=R(z)-r; phi>=0 material, phi<0 void",
                "dz_mm": cfg.voxel_dz_mm,
                "dr_mm": cfg.voxel_dr_mm,
                "n_z": cfg.n_voxel_z,
                "n_r": cfg.n_voxel_r,
                "radius_extent_mm": cfg.sdf_radius_extent_mm,
            },
            "stl": "final_design.stl",
            "step": step_info,
        },
        "state_space": {
            "definition": "48 radius + 48 slope + 48 curvature + 48 SDF fill + 48 temperature + 48 evaporation + 48 radiation flux + 48 current density + 48 local life + 20 global metrics",
            "global_metrics": ["radiation_ratio", "eta_ratio", "life_ratio", "lifecycle_radiation_ratio", "max_temp_ratio", "temperature_target_error", "temp_nonuniformity", "roughness", "curvature", "shadow_factor", "area_usefulness_ratio", "radiation_visibility_efficiency", "volume_error", "tg_max_norm", "j_max_norm", "j_nonuniformity", "power_imbalance_ratio", "lifetime_avg_total_power_ratio", "effective_area_ratio", "step_ratio"],
            "source": "VoxelThermalTopologyEnv._get_obs",
        },
        "action_space": {
            "definition": "64-D continuous actions: 48 backbone-radius perturbations plus 16 structured feature parameters. The 16 structured parameters independently control ring count/height/width/axial zone, groove count/depth/width/phase, corrugation amplitude/cycles/harmonic/symmetry, and neck depth/width plus shoulder amplitude/position; actions are projected to volume conservation, radius bounds and smoothing constraints.",
            "action_scale_mm": cfg.action_scale_mm,
            "source": "VoxelThermalTopologyEnv.action_space",
        },
        "reward_function": {
            "objective": f"use applied_voltage_v only as a bounded operating-point constraint (<=100V, max_temp_c<3000C, target Tmax≈{cfg.target_max_temp_c:g}C with safety margin); maximize geometry-driven 0-3um net radiation, effective visible radiating area, area usefulness, 0-3um conversion efficiency, lifecycle average 0-3um radiation/total power and life ratio; penalize life<30%, evaporation peak, temperature nonuniformity, TG_max, J_max nonuniformity, self-shielding, excessive hidden/useless area, volume error and power imbalance",
            "source": "VoxelThermalTopologyEnv.compute_topology_reward",
        },
        "proxy_metrics": metrics,
        "firstorder_reference_from_workspace": ansys_ref,
        "ansys_reference_warning": "Workspace FirstOrder outputs are calibration/reference data only; rerun FirstOrderLifeProxy or ANSYS on this exported candidate before using it as final validation.",
        "required_ansys_outputs": [
            "ansys_result_summary.json",
            "temperature_distribution.csv",
            "stress_distribution.csv",
        ],
        "submission_gap": [
            "Need ANSYS solve on final_design.stl/final_design.step",
            "Need temperature field",
            "Need stress field",
            "Need life validation",
            "Need radiation comparison",
            "Need final report and packaged evidence",
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def save_metrics_history_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_shape_history_csv(path: Path, history: List[Tuple[int, np.ndarray]], cfg: Config) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.linspace(0.0, cfg.height_mm, cfg.n_control)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", *[f"r_z_{zi:.3f}_mm" for zi in z]])
        for step, radii in history:
            writer.writerow([int(step), *[float(x) for x in radii]])


def save_evolution_gif(path: Path, history: List[Tuple[int, np.ndarray]], cfg: Config) -> None:
    if plt is None or not history:
        return
    try:
        from matplotlib.animation import FuncAnimation, PillowWriter
    except Exception:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.linspace(0.0, cfg.height_mm, cfg.n_control)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.set_xlim(0.0, cfg.height_mm)
    ax.set_ylim(-cfg.max_radius_mm * 1.1, cfg.max_radius_mm * 1.1)
    ax.set_xlabel("z / mm")
    ax.set_ylabel("radius / mm")
    ax.grid(True, alpha=0.3)
    line_top, = ax.plot([], [], color="tab:red", label="upper radius")
    line_bottom, = ax.plot([], [], color="tab:red", label="lower radius")
    ax.axhline(cfg.radius0_mm, color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(-cfg.radius0_mm, color="gray", linestyle="--", linewidth=0.8)
    title = ax.set_title("RL topology evolution")
    ax.legend(loc="upper right")

    def update(frame_idx: int):
        step, radii = history[frame_idx]
        line_top.set_data(z, radii)
        line_bottom.set_data(z, -radii)
        title.set_text(f"RL topology evolution / step {step}")
        return line_top, line_bottom, title

    anim = FuncAnimation(fig, update, frames=len(history), interval=250, blit=False)
    try:
        anim.save(path, writer=PillowWriter(fps=4))
    finally:
        plt.close(fig)


def save_temperature_distribution_png(csv_path: Path, png_path: Path) -> None:
    if plt is None or not csv_path.exists():
        return
    try:
        data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        if data.size == 0:
            return
        z_mm = np.asarray(data["z_m"], dtype=float) * 1e3
        r_mm = np.sqrt(np.asarray(data["x_m"], dtype=float) ** 2 + np.asarray(data["y_m"], dtype=float) ** 2) * 1e3
        temp_c = np.asarray(data["temperature_C"], dtype=float)
    except Exception:
        return
    png_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.5, 4.5))
    sc = plt.scatter(z_mm, r_mm, c=temp_c, s=8, cmap="inferno")
    plt.colorbar(sc, label="temperature / C")
    plt.xlabel("z / mm")
    plt.ylabel("radius / mm")
    plt.title("ANSYS temperature distribution projection")
    plt.tight_layout()
    plt.savefig(png_path, dpi=180)
    plt.close()


def write_comparison_report(path: Path, report: Dict[str, Any], ansys_ref: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    improvement = report.get("improvement", {})
    lines = [
        "# v1.8 赛事规则安全电压候选结构包与 ANSYS 校核闭环报告",
        "",
        "## 本版修改重点",
        "- 新建 v1.8 脚本，不覆盖 v1.6。",
        "- 当前采用连续实心半径主干 + 规律化环肋、环形凹坑/凹槽、中心对称波纹、二级浅环纹/微槽特征族；不再把细颈/哑铃作为标准输出或 fallback，自由非轴对称网格暂不直接导出，以保证整体性、电流连续性、电极位置不变和后处理选区稳定。",
        "- 新增二维 r-z SDF/占据网格：phi(r,z)=R(z)-r，径向/轴向等效分辨率均为 0.1mm。",
        "- 状态空间包含 SDF 径向填充、温度场、蒸发场、0-3μm 辐射通量、J 密度和局部寿命压缩特征，避免只有全局标量的问题。",
        f"- 训练/复评阶段采用安全电压搜索：为每个候选结构选择 V<={Config.voltage_final_v:g}V 且 Tmax 尽量接近 {Config.target_max_temp_c:g}℃ 的工作点；电压只用于约束和求工作点，不作为奖励目标。",
        f"- 奖励和最优结构选择已改为：0-3μm 有效辐射、有效可见辐射面积、面积有效性、转换效率、一阶寿命、生命周期平均0-3μm辐射/总功率为正目标；温度上限、{Config.target_max_temp_c:g}℃目标偏差、FirstOrder 温度分布 profile 偏差、温度均匀度、TG_max、J_max 非均匀、自遮挡、隐藏/无用面积过多、蒸发峰值、能量不闭合和体积误差为惩罚项。",
        "- 寿命奖励按评分规则加入 50% 档位连续奖励，同时强惩罚 life_ratio < 0.30。",
        "- 0-3μm 辐射比例继续采用 Planck 黑体谱数值积分，并在轴向表面上形成局部辐射通量代理。",
        "",
        "- 最终选择会重评所有 seed 的末端结果和 seed 内 candidate_pool 候选，不再只按单条 PPO 轨迹末端导出。",
        "",
        "## RL 代理模型结果",
        f"- 初始 0-3μm 净辐射功率：{improvement.get('initial_net_radiation_w')} W",
        f"- 最终 0-3μm 净辐射功率：{improvement.get('final_net_radiation_w')} W",
        f"- 辐射提升倍数 final / initial：{improvement.get('radiation_gain_final_div_initial')}",
        f"- 有效可见辐射面积提升倍数 final / initial：{improvement.get('effective_area_gain_final_div_initial')}",
        f"- 原始表面积提升倍数 final / initial：{improvement.get('surface_area_gain_final_div_initial')}",
        f"- 最终可见面积效率：{improvement.get('area_visibility_efficiency_final')}",
        f"- 最终辐射可见效率：{improvement.get('radiation_visibility_efficiency_final')}",
        f"- 最终面积有效性：{improvement.get('area_usefulness_ratio_final')}",
        f"- 最终隐藏面积增长：{improvement.get('hidden_area_growth_ratio_final')}",
        f"- 寿命倍数 final / initial：{improvement.get('life_gain_final_div_initial')}",
        f"- 生命周期平均总功率：{improvement.get('final_lifetime_avg_total_power_w')} W",
        f"- 生命周期平均0-3μm辐射功率：{improvement.get('final_lifecycle_avg_0_3um_radiation_w')} W",
        f"- RL安全工作电压（仅诊断/约束）：{improvement.get('applied_voltage_v_final')} V",
        f"- 最终最高温度：{improvement.get('max_temp_c_final')} ℃",
        f"- 最终温度标准差：{improvement.get('surface_temp_sigma_c_final')} ℃",
        f"- 最终 TG_max：{improvement.get('tg_max_k_m_final')} K/m",
        f"- 最终 J_max：{improvement.get('j_max_a_m2_final')} A/m²",
        f"- 体积误差：{improvement.get('volume_error_percent')} %",
        "",
        "## FirstOrder/ANSYS 对接口径",
    ]
    if ansys_ref.get("available"):
        lines.extend([
            f"- ANSYS 电压跨度：{ansys_ref.get('voltage_span_v')} V",
            f"- ANSYS 电功率：{ansys_ref.get('electric_power_w')} W",
            f"- ANSYS 0-3μm 自由辐射功率：{ansys_ref.get('radiation_0_3um_w')} W",
            f"- ANSYS 最高温度：{ansys_ref.get('tmax_c')} ℃",
            f"- ANSYS 侧壁最高温度：{ansys_ref.get('side_tmax_c')} ℃",
            f"- ANSYS 一阶寿命：{ansys_ref.get('life_h')} h",
            f"- 能量闭合状态：{ansys_ref.get('energy_balance_status')}",
        ])
    else:
        lines.append("- 未读取到可用 ANSYS 输出，脚本会跳过校准摘要，不影响训练。")
    lines.extend([
        "",
        "## 对接建议",
        "1. RL 负责生成候选半径序列、STL、STEP 和 manifest。",
        "2. FirstOrderLifeProxy/ANSYS 必须对 final_design.stl 或 final_design.step 对应的最终候选结构重新求解；如果 final_export_gate 未通过，则只校核 rejected_candidate_* 诊断文件，不要把旧 final_design.* 当成新结果。",
        "3. 工作区已有 first_order_life_proxy.txt 只作为当前成熟代理口径参考；若几何已更新，必须重新跑 FirstOrderLifeProxy 后才能作为该候选结构结果。",
        "4. 将求解输出的电功率、生命周期平均总功率、0-3μm 辐射功率、原始表面积、有效可见辐射面积、可见面积效率、辐射可见效率、面积有效性、隐藏面积增长、最高温度、温度均匀度、TG_max、J_max、应力场、寿命回填到 v1.8 标准文件。",
        "5. 后续再基于 RL 代理预测与 FirstOrder/ANSYS 真实校核生成最终参赛报告。",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")



def extract_raw_env(vec_env: Any) -> VoxelThermalTopologyEnv:
    """从 VecNormalize/DummyVecEnv/Monitor 包装中取回原始环境。"""
    env_obj = vec_env.venv.envs[0] if hasattr(vec_env, "venv") else vec_env.envs[0]
    while hasattr(env_obj, "env"):
        env_obj = env_obj.env
    return env_obj


def hard_constraint_metrics(metrics: Dict[str, float], cfg: Config) -> bool:
    """只检查不可放松的物理/几何硬约束；reward/export 各自再叠加目标阈值。"""
    return (
        metrics.get("life_ratio", 0.0) >= cfg.min_life_ratio
        and metrics.get("max_temp_c", 1e9) < cfg.max_temp_c
        and metrics.get("volume_error", 1.0) < cfg.volume_tolerance
        and metrics.get("shape_change_l2_mm", 0.0) >= cfg.min_shape_change_mm
    )


def feasible_metrics(metrics: Dict[str, float], cfg: Config) -> bool:
    return (
        hard_constraint_metrics(metrics, cfg)
        and metrics.get("radiation_ratio", 0.0) >= cfg.min_reward_radiation_ratio
        and metrics.get("hot_effective_area_ratio", metrics.get("effective_area_ratio", 0.0)) >= cfg.min_reward_hot_effective_area_ratio
    )


def final_export_gate_status(metrics: Dict[str, float], cfg: Config) -> Dict[str, Any]:
    """最终几何导出门槛：硬约束可行且按导出阈值优于圆柱时，才允许覆盖 final_design。"""
    checks = {
        "hard_constraints": hard_constraint_metrics(metrics, cfg),
        "radiation_ratio_ok": metrics.get("radiation_ratio", 0.0) >= cfg.min_export_radiation_ratio,
        "effective_area_ratio_ok": metrics.get("effective_area_ratio", 0.0) >= cfg.min_export_effective_area_ratio,
        "hot_effective_area_ratio_ok": metrics.get("hot_effective_area_ratio", metrics.get("effective_area_ratio", 0.0)) >= cfg.min_export_hot_effective_area_ratio,
        "power_retention_ok": metrics.get("power_ratio_initial", 0.0) >= cfg.min_export_power_retention_ratio,
    }
    passed = bool(all(checks.values()))
    return {
        "passed": passed,
        "checks": checks,
        "thresholds": {
            "min_life_ratio": cfg.min_life_ratio,
            "max_temp_c": cfg.max_temp_c,
            "volume_tolerance": cfg.volume_tolerance,
            "min_shape_change_mm": cfg.min_shape_change_mm,
            "min_export_radiation_ratio": cfg.min_export_radiation_ratio,
            "min_export_effective_area_ratio": cfg.min_export_effective_area_ratio,
            "min_export_hot_effective_area_ratio": cfg.min_export_hot_effective_area_ratio,
            "min_export_power_retention_ratio": cfg.min_export_power_retention_ratio,
        },
        "observed": {
            "life_ratio": metrics.get("life_ratio"),
            "max_temp_c": metrics.get("max_temp_c"),
            "volume_error": metrics.get("volume_error"),
            "shape_change_l2_mm": metrics.get("shape_change_l2_mm"),
            "radiation_ratio": metrics.get("radiation_ratio"),
            "effective_area_ratio": metrics.get("effective_area_ratio"),
            "hot_effective_area_ratio": metrics.get("hot_effective_area_ratio"),
            "power_ratio_initial": metrics.get("power_ratio_initial"),
            "net_radiation_w": metrics.get("net_radiation_w"),
            "effective_radiating_area_m2": metrics.get("effective_radiating_area_m2"),
            "hot_effective_area_m2": metrics.get("hot_effective_area_m2"),
        },
    }


def passes_final_export_gate(metrics: Dict[str, float], cfg: Config) -> bool:
    return bool(final_export_gate_status(metrics, cfg).get("passed", False))


def design_selection_score(metrics: Dict[str, float], cfg: Config) -> float:
    """跨 seed 最终选择：与环境内部 design_score 保持同一赛事指标口径。"""
    feasible = feasible_metrics(metrics, cfg)
    rad_ratio = max(metrics.get("radiation_ratio", 0.0), 1e-12)
    eta_ratio = max(metrics.get("eta_ratio", 0.0), 1e-12)
    lifecycle_rad_ratio = max(metrics.get("lifecycle_radiation_ratio", 0.0), 1e-12)
    lifecycle_power_ratio = max(metrics.get("lifecycle_total_power_ratio", 0.0), 1e-12)
    life_ratio = max(metrics.get("life_ratio", 0.0), 0.0)
    temp_error = abs(metrics.get("temperature_target_error_c", metrics.get("max_temp_c", cfg.target_max_temp_c) - cfg.target_max_temp_c))
    temp_over = max(metrics.get("max_temp_c", 0.0) - cfg.max_temp_c, 0.0)
    sigma_over = max(metrics.get("surface_temp_sigma_c", 0.0) / max(cfg.temp_uniformity_target_sigma_c, 1e-12) - 1.0, 0.0)
    fo_temp_over = max(metrics.get("firstorder_temp_profile_rmse_c", 0.0) / max(cfg.firstorder_temp_profile_rmse_target_c, 1e-12) - 1.0, 0.0)
    neck_over = max(metrics.get("neck_penalty", 0.0), 0.0)
    tg_over = max(metrics.get("tg_max_k_m", 0.0) / max(cfg.tg_target_k_m, 1e-12) - 1.0, 0.0)
    j_over = max(metrics.get("j_nonuniformity", 0.0) / max(cfg.j_nonuniformity_target, 1e-12) - 1.0, 0.0)
    balance_over = max(metrics.get("power_imbalance_ratio", 0.0) / max(cfg.power_balance_target_ratio, 1e-12) - 1.0, 0.0)
    evaporation_over = max(metrics.get("gamma_peak_ratio", 1.0) - 1.0, 0.0)
    shape_bonus = min(metrics.get("shape_change_l2_mm", 0.0) / max(cfg.shape_change_target_mm, 1e-12), 2.0)
    effective_area_ratio = max(metrics.get("effective_area_ratio", 1.0), 1e-12)
    hot_effective_area_ratio = max(metrics.get("hot_effective_area_ratio", effective_area_ratio), 1e-12)
    surface_area_ratio = max(metrics.get("surface_area_ratio", 1.0), 1e-12)
    area_visibility = metrics.get("area_visibility_efficiency", metrics.get("shadow_factor", 1.0))
    area_usefulness = metrics.get("area_usefulness_ratio", effective_area_ratio / max(surface_area_ratio, 1e-12))
    radiation_visibility = metrics.get("radiation_visibility_efficiency", area_visibility)
    hidden_area_growth = max(metrics.get("hidden_area_growth_ratio", surface_area_ratio - effective_area_ratio), 0.0)
    cold_effective_area_growth = max(metrics.get("cold_effective_area_growth_ratio", effective_area_ratio - hot_effective_area_ratio), 0.0)
    power_ratio_initial = max(metrics.get("power_ratio_initial", 1.0), 1e-12)
    power_shortfall = max(cfg.min_power_retention_ratio - power_ratio_initial, 0.0)
    temp_shortfall_at_voltage_limit = 1.0 if metrics.get("voltage_capped_by_limit", False) and metrics.get("max_temp_c", 0.0) < cfg.target_temp_low_c else 0.0
    area_scale = max(math.log(cfg.effective_area_target_ratio), 1e-12)
    hot_area_scale = max(math.log(cfg.hot_effective_area_target_ratio), 1e-12)
    surface_scale = max(math.log(cfg.surface_area_target_ratio), 1e-12)
    hot_area_bonus = 160.0 * min(math.log(hot_effective_area_ratio) / hot_area_scale, 2.0)
    effective_area_bonus = 25.0 * min(math.log(effective_area_ratio) / area_scale, 1.0)
    surface_area_bonus = 12.0 * min(math.log(surface_area_ratio) / surface_scale, 1.0)
    life_constraint_bonus = 60.0 * min(max(life_ratio - cfg.min_life_ratio, 0.0) / max(cfg.full_score_life_ratio - cfg.min_life_ratio, 1e-12), 1.0)

    base = 420.0 * math.log(rad_ratio) + 145.0 * math.log(eta_ratio)
    base += 260.0 * math.log(lifecycle_rad_ratio) + 28.0 * math.log(lifecycle_power_ratio)
    base += life_constraint_bonus + 8.0 * shape_bonus + hot_area_bonus + effective_area_bonus + surface_area_bonus
    base -= 95.0 * min(temp_error / 140.0, 4.0)
    base -= 900.0 * max(cfg.min_life_ratio - life_ratio, 0.0) / max(cfg.min_life_ratio, 1e-12)
    base -= 720.0 * max(cfg.min_reward_radiation_ratio - rad_ratio, 0.0) / max(cfg.min_reward_radiation_ratio, 1e-12)
    base -= 420.0 * max(cfg.min_export_radiation_ratio - rad_ratio, 0.0) / max(cfg.min_export_radiation_ratio, 1e-12)
    base -= 320.0 * max(cfg.min_power_retention_ratio - power_ratio_initial, 0.0) / max(cfg.min_power_retention_ratio, 1e-12)
    base -= 360.0 * max(cfg.min_export_effective_area_ratio - effective_area_ratio, 0.0) / max(cfg.min_export_effective_area_ratio, 1e-12)
    base -= 320.0 * max(cfg.min_reward_hot_effective_area_ratio - hot_effective_area_ratio, 0.0) / max(cfg.min_reward_hot_effective_area_ratio, 1e-12)
    base -= 95.0 * min(sigma_over, 4.0) + 65.0 * min(tg_over, 4.0) + 65.0 * min(j_over, 4.0)
    base -= 95.0 * min(fo_temp_over, 4.0) + 180.0 * min(neck_over, 3.0)
    base -= 70.0 * min(balance_over, 4.0) + 45.0 * min(evaporation_over, 5.0)
    base -= 125.0 * max(cfg.area_visibility_min - area_visibility, 0.0) / max(cfg.area_visibility_min, 1e-12)
    base -= 105.0 * max(cfg.area_usefulness_min - area_usefulness, 0.0) / max(cfg.area_usefulness_min, 1e-12)
    base -= 60.0 * max(1.0 - radiation_visibility, 0.0) + 120.0 * min(hidden_area_growth, 2.0)
    base -= 160.0 * min(cold_effective_area_growth, 2.0)
    base -= 90.0 * temp_shortfall_at_voltage_limit + 120.0 * min(power_shortfall, 1.0)
    base -= 3.0e4 * metrics.get("volume_error", 0.0) + 0.06 * metrics.get("roughness", 0.0) + 0.04 * metrics.get("curvature", 0.0)
    return base if feasible else base - 8.0e5 - 2.0e3 * temp_over


def make_vec_env(cfg: Config, seed: int, seed_dir: Path) -> Any:
    ensure_rl_dependencies()

    def factory() -> Any:
        env = VoxelThermalTopologyEnv(cfg)
        env.reset(seed=seed)
        return Monitor(env, filename=str(seed_dir / "monitor.csv"))

    vec = DummyVecEnv([factory])
    return VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=8.0, clip_reward=10.0, gamma=cfg.gamma)


def train_one_seed(cfg: Config, seed: int, out: Path) -> Dict[str, Any]:
    ensure_rl_dependencies()
    seed_dir = out / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    vec_env = make_vec_env(cfg, seed, seed_dir)
    raw_env = extract_raw_env(vec_env)
    check_env(VoxelThermalTopologyEnv(cfg), warn=True)

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        seed=seed,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=0.65,
        max_grad_norm=0.5,
        tensorboard_log=str(out / "tb"),
    )
    logger = CsvTrainingLogger(seed_dir / "training_log.csv")
    model.learn(total_timesteps=cfg.total_timesteps, callback=logger, progress_bar=False)

    vec_env.training = False
    vec_env.norm_reward = False
    obs = vec_env.reset()
    for _ in range(cfg.max_episode_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, _ = vec_env.step(action)
        if bool(dones[0]):
            break

    # 优先导出严格可行解；若暂无可行解，导出 best_progress。禁止再用细颈哑铃作为最终 fallback。
    use_feasible_best = raw_env.best_score > -1e20
    radii = (raw_env.best_radii if use_feasible_best else raw_env.best_progress_radii).copy()
    radii = raw_env.enforce_constraints(radii)
    metrics = raw_env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
    used_dumbbell_fallback = False
    score = design_selection_score(metrics, cfg)
    gate = final_export_gate_status(metrics, cfg)
    model.save(seed_dir / "ppo_topology_model")
    vec_env.save(str(seed_dir / "vecnormalize.pkl"))
    save_metrics_history_csv(seed_dir / "metrics_history.csv", raw_env.metrics_history)
    save_shape_history_csv(seed_dir / "shape_history.csv", raw_env.shape_history, cfg)
    return {
        "seed": seed,
        "score": score,
        "radii": radii,
        "metrics": metrics,
        "initial_metrics": raw_env.initial_metrics,
        "used_feasible_best": use_feasible_best,
        "used_dumbbell_fallback": used_dumbbell_fallback,
        "fallback_policy": "no_dumbbell_fallback; keep best_progress if final gate fails",
        "passes_final_export_gate": bool(gate.get("passed", False)),
        "final_export_gate": gate,
        "best_progress_score": raw_env.best_progress_score,
        "metrics_history": list(raw_env.metrics_history),
        "shape_history": list(raw_env.shape_history),
        "candidate_pool": list(raw_env.candidate_pool),
        "model_path": str(seed_dir / "ppo_topology_model.zip"),
        "vecnormalize_path": str(seed_dir / "vecnormalize.pkl"),
    }


def build_rz_field_maps(env: VoxelThermalTopologyEnv, radii: np.ndarray, metrics: Dict[str, float]) -> Dict[str, np.ndarray]:
    """构建可导出的二维 r-z 代理场。

    说明：这是快速轴对称 quasi-FEM 代理场，不等同于 ANSYS/COMSOL 有限元求解。
    它把轴向表面温度/蒸发/辐射通量扩展到 r-z 占据网格，便于训练解释与 ANSYS 对比。
    """
    z_mm, rho_mm, sdf, occupancy = env.build_rz_sdf_grid(radii)
    r_z = env.interpolate_to_voxels(radii)
    fields_1d = env.estimate_local_fields(r_z, metrics["mean_temp_k"], metrics["joule_power_w"], metrics["area_m2"], metrics["shadow_factor"])
    rho_grid = rho_mm[:, None]
    r_grid = np.maximum(r_z[None, :], 1e-9)
    rho_norm = np.clip(rho_grid / r_grid, 0.0, 1.0)
    occ = occupancy.astype(bool)

    surface_temp_k = fields_1d["temperature_k"][None, :]
    center_boost = 1.035 + 0.025 * (1.0 - rho_norm)
    conduction_smooth = 0.90 + 0.10 * rho_norm**1.7
    temp_k = env.cfg.ambient_k + (surface_temp_k * center_boost - env.cfg.ambient_k) * conduction_smooth
    temp_k = np.where(occ, np.clip(temp_k, env.cfg.ambient_k, 4500.0), np.nan)

    radiation_flux = fields_1d["radiation_flux_w_m2"][None, :] * np.power(rho_norm, 3.0)
    radiation_flux = np.where(occ, radiation_flux, np.nan)
    evaporation = fields_1d["evaporation_kg_m2_s"][None, :] * np.exp(0.55 * (rho_norm - 1.0))
    evaporation = np.where(occ, evaporation, np.nan)
    return {
        "z_mm": z_mm,
        "r_mm": rho_mm,
        "sdf_mm": sdf,
        "occupancy": occupancy,
        "temperature_k": temp_k,
        "temperature_c": temp_k - 273.15,
        "radiation_flux_w_m2": radiation_flux,
        "evaporation_kg_m2_s": evaporation,
    }


def save_rz_field_csv(path: Path, field_maps: Dict[str, np.ndarray], value_key: str, value_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z_mm = field_maps["z_mm"]
    r_mm = field_maps["r_mm"]
    values = field_maps[value_key]
    occupancy = field_maps["occupancy"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["z_mm", "r_mm", "occupancy", value_name])
        for iz, z in enumerate(z_mm):
            for ir, r in enumerate(r_mm):
                val = values[ir, iz]
                writer.writerow([float(z), float(r), int(occupancy[ir, iz]), "" if not np.isfinite(val) else float(val)])


def save_rz_field_png(path: Path, field_maps: Dict[str, np.ndarray], value_key: str, title: str, cbar_label: str) -> None:
    if plt is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.ma.masked_invalid(field_maps[value_key])
    plt.figure(figsize=(8.0, 4.5))
    extent = [float(field_maps["z_mm"][0]), float(field_maps["z_mm"][-1]), float(field_maps["r_mm"][0]), float(field_maps["r_mm"][-1])]
    cmap = "inferno" if "temperature" in value_key else "viridis"
    im = plt.imshow(values, origin="lower", aspect="auto", extent=extent, cmap=cmap)
    plt.colorbar(im, label=cbar_label)
    plt.xlabel("z / mm")
    plt.ylabel("r / mm")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_all_rz_fields(out: Path, env: VoxelThermalTopologyEnv, radii: np.ndarray, metrics: Dict[str, float]) -> Dict[str, str]:
    maps = build_rz_field_maps(env, radii, metrics)
    outputs = {
        "temperature_csv": "field_temperature_rz.csv",
        "radiation_csv": "field_radiation_rz.csv",
        "evaporation_csv": "field_evaporation_rz.csv",
        "temperature_png": "field_temperature_rz.png",
        "radiation_png": "field_radiation_rz.png",
        "evaporation_png": "field_evaporation_rz.png",
    }
    save_rz_field_csv(out / outputs["temperature_csv"], maps, "temperature_c", "temperature_c")
    save_rz_field_csv(out / outputs["radiation_csv"], maps, "radiation_flux_w_m2", "radiation_flux_w_m2")
    save_rz_field_csv(out / outputs["evaporation_csv"], maps, "evaporation_kg_m2_s", "evaporation_kg_m2_s")
    voltage_label = f"{metrics.get('applied_voltage_v', env.cfg.final_eval_voltage_v):g}V"
    save_rz_field_png(out / outputs["temperature_png"], maps, "temperature_c", f"v1.8 final-{voltage_label} safe-voltage quasi-FEM r-z temperature field", "temperature / C")
    save_rz_field_png(out / outputs["radiation_png"], maps, "radiation_flux_w_m2", f"v1.8 final-{voltage_label} r-z 0-3um radiation flux proxy", "radiation flux / W m^-2")
    save_rz_field_png(out / outputs["evaporation_png"], maps, "evaporation_kg_m2_s", f"v1.8 final-{voltage_label} r-z evaporation proxy", "evaporation / kg m^-2 s^-1")
    return outputs


def json_safe(value: Any) -> Any:
    """把 numpy 标量/数组递归转换成 JSON 可写对象。"""
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, float):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    try:
        value_f = float(value)
        return float(value_f) if np.isfinite(value_f) else str(value)
    except Exception:
        return str(value)


def residual_strategy_note(n_firstorder_samples: int, cfg: Config) -> Dict[str, Any]:
    """按 FirstOrder 样本量给出残差代理使用边界，避免小样本过拟合。"""
    n = int(max(n_firstorder_samples, 0))
    if n < cfg.residual_simple_model_min_samples:
        strategy = "candidate_pool_rerank_only"
        model_policy = "Do not train a residual model; use FirstOrder batch results only for candidate reranking."
    elif n <= cfg.residual_simple_model_max_samples:
        strategy = "simple_residual_model_only"
        model_policy = "Use only simple regularized models such as Ridge, RandomForest, or GradientBoosting."
    elif n < cfg.residual_mlp_min_samples:
        strategy = "simple_model_preferred_wait_for_100_samples"
        model_policy = "Still avoid MLP-style models; continue simple residual models until at least 100 samples."
    else:
        strategy = "stronger_residual_model_optional"
        model_policy = "A small MLP or XGBoost-like model may be considered, but final ranking still needs full simulation confirmation."
    return {
        "firstorder_sample_count": n,
        "strategy": strategy,
        "model_policy": model_policy,
        "thresholds": {
            "rank_only_below": cfg.residual_simple_model_min_samples,
            "simple_model_range": [cfg.residual_simple_model_min_samples, cfg.residual_simple_model_max_samples],
            "mlp_or_xgboost_like_min_samples": cfg.residual_mlp_min_samples,
        },
        "firstorder_role": "intermediate high-fidelity filter and calibration source, not final full degradation truth",
        "final_validation_required": "Best candidates must still be confirmed by later full multiphysics/degradation simulation.",
    }


def candidate_entry_public_dict(entry: Dict[str, Any], cfg: Config, rank: int, candidate_dir: Path) -> Dict[str, Any]:
    radii = np.asarray(entry.get("radii"), dtype=np.float64)
    metrics = dict(entry.get("metrics", {}) or {})
    if radii.size:
        neck_idx = int(np.argmin(radii))
        neck_z_fraction = float(neck_idx / max(radii.size - 1, 1))
        diversity = {
            "min_radius_mm": float(np.min(radii)),
            "neck_z_fraction": neck_z_fraction,
            "neck_z_mm": float(neck_z_fraction * cfg.height_mm),
            "area_usefulness_ratio": metrics.get("area_usefulness_ratio"),
            "effective_area_ratio": metrics.get("effective_area_ratio"),
            "surface_temp_sigma_c": metrics.get("surface_temp_sigma_c"),
        }
    else:
        diversity = {}
    diversity.update(dict(entry.get("diversity", {}) or {}))
    return {
        "rank": int(rank),
        "candidate_id": json_safe(entry.get("candidate_id")),
        "source_candidate_id": json_safe(entry.get("source_candidate_id")),
        "source_seed": json_safe(entry.get("source_seed", entry.get("seed"))),
        "source_kind": json_safe(entry.get("source_kind", "training_pool")),
        "step": json_safe(entry.get("step")),
        "feasible_by_proxy": bool(entry.get("feasible", False)),
        "candidate_score": json_safe(entry.get("candidate_score")),
        "design_score": json_safe(entry.get("design_score")),
        "progress_score": json_safe(entry.get("progress_score")),
        "diversity": json_safe(diversity),
        "proxy_metrics": json_safe(metrics),
        "files": {
            "directory": str(candidate_dir),
            "radii_csv": str(candidate_dir / "final_radii.csv"),
            "profile_png": str(candidate_dir / "profile.png"),
            "stl": str(candidate_dir / "final_design.stl"),
            "step": str(candidate_dir / "final_design.step"),
            "firstorder_script": str(candidate_dir / Path(cfg.firstorder_script).name),
            "proxy_metrics_json": str(candidate_dir / "proxy_metrics.json"),
        },
    }


def save_candidate_pool(out: Path, cfg: Config, seed_results: List[Dict[str, Any]], env: VoxelThermalTopologyEnv, final_radii: np.ndarray, final_metrics: Dict[str, float]) -> Dict[str, Any]:
    """导出多样化候选池，供 FirstOrder 批量校核与后续残差代理训练。"""
    pool_dir = out / cfg.candidate_pool_dir
    pool_dir.mkdir(parents=True, exist_ok=True)
    raw_candidates: List[Dict[str, Any]] = []
    for seed_result in seed_results:
        seed = seed_result.get("seed")
        for cand in seed_result.get("candidate_pool", []) or []:
            item = dict(cand)
            item["source_seed"] = seed
            item["source_kind"] = "training_pool"
            raw_candidates.append(item)
        if seed_result.get("radii") is not None:
            metrics = dict(seed_result.get("metrics", {}) or {})
            raw_candidates.append({
                "source_seed": seed,
                "source_kind": "seed_selected_export",
                "step": "seed_final",
                "feasible": feasible_metrics(metrics, cfg),
                "candidate_score": float(seed_result.get("score", design_selection_score(metrics, cfg))),
                "design_score": float(design_selection_score(metrics, cfg)),
                "progress_score": float(seed_result.get("best_progress_score", 0.0)),
                "radii": np.asarray(seed_result.get("radii"), dtype=np.float64),
                "metrics": metrics,
            })
    raw_candidates.append({
        "source_seed": "best",
        "source_kind": "final_export",
        "step": "final_export",
        "feasible": feasible_metrics(final_metrics, cfg),
        "candidate_score": float(design_selection_score(final_metrics, cfg)),
        "design_score": float(design_selection_score(final_metrics, cfg)),
        "progress_score": float(design_selection_score(final_metrics, cfg)),
        "radii": np.asarray(final_radii, dtype=np.float64),
        "metrics": dict(final_metrics),
    })

    normalized: List[Dict[str, Any]] = []
    for idx, cand in enumerate(raw_candidates):
        radii = np.asarray(cand.get("radii"), dtype=np.float64)
        if radii.size != cfg.n_control:
            continue
        radii = env.enforce_constraints(radii)
        entry = dict(cand)
        entry["candidate_id"] = idx
        entry["source_candidate_id"] = cand.get("candidate_id")
        entry["radii"] = radii
        metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
        feasible = feasible_metrics(metrics, cfg)
        design_score_value = float(design_selection_score(metrics, cfg))
        progress_score_value = float(env.progress_selection_score(metrics))
        entry["metrics"] = metrics
        entry["feasible"] = bool(feasible)
        entry["design_score"] = design_score_value
        entry["progress_score"] = progress_score_value
        entry["candidate_score"] = design_score_value if feasible else progress_score_value
        entry["diversity_signature"] = env.candidate_diversity_signature(radii, metrics)
        normalized.append(entry)

    export_count = int(max(getattr(cfg, "candidate_pool_export_size", 0), 0))
    selected = env.select_diverse_candidate_entries(normalized, export_count)
    exported: List[Dict[str, Any]] = []
    for rank, cand in enumerate(selected):
        candidate_dir = pool_dir / f"candidate_{rank:03d}"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        radii = env.enforce_constraints(np.asarray(cand.get("radii"), dtype=np.float64))
        metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
        cand = dict(cand)
        cand["radii"] = radii
        cand["metrics"] = metrics
        save_radii_csv(candidate_dir / "final_radii.csv", radii, cfg)
        save_profile_png(candidate_dir / "profile.png", radii, cfg, f"candidate_{rank:03d} proxy score={float(cand.get('candidate_score', 0.0)):.2f}")
        save_axisymmetric_stl(candidate_dir / "final_design.stl", radii, cfg)
        step_info = save_axisymmetric_step(candidate_dir / "final_design.step", radii, cfg)
        script_src = Path(cfg.firstorder_script)
        if script_src.exists():
            shutil.copy2(script_src, candidate_dir / script_src.name)
        public = candidate_entry_public_dict(cand, cfg, rank, candidate_dir)
        public["step_export"] = json_safe(step_info)
        with open(candidate_dir / "proxy_metrics.json", "w", encoding="utf-8") as f:
            json.dump(public, f, ensure_ascii=False, indent=2)
        exported.append(public)

    template_path = pool_dir / "firstorder_batch_results_template.json"
    result_path = pool_dir / "firstorder_batch_results.json"
    firstorder_sample_count = 0
    if result_path.exists():
        try:
            with open(result_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            rows = existing.get("candidate_results", []) if isinstance(existing, dict) else []
            firstorder_sample_count = sum(
                1
                for row in rows
                if isinstance(row, dict)
                and isinstance(row.get("firstorder_metrics"), dict)
                and any(value is not None for key, value in row["firstorder_metrics"].items() if key != "notes")
            )
        except Exception:
            firstorder_sample_count = 0
    template = {
        "note": "Copy this file to firstorder_batch_results.json after running FirstOrder on each candidate directory, then fill firstorder_metrics for reranking/calibration.",
        "candidate_interface": "Each candidate directory contains final_design.stl/final_design.step/final_radii.csv and a copied FirstOrderLifeProxy.py, so it can be run as an isolated FirstOrder working directory without touching the workspace root.",
        "rerank_priority": [
            "hard constraints: V<=100V, max_temperature_c<3000C, life_ratio>=0.30, volume unchanged",
            "0-3um radiation and lifecycle average 0-3um radiation",
            "area usefulness / visibility and temperature uniformity",
            "TG_max, J_max, evaporation peak and power-balance diagnostics",
        ],
        "residual_strategy": residual_strategy_note(firstorder_sample_count, cfg),
        "candidate_results": [
            {
                "rank": item["rank"],
                "candidate_id": item["candidate_id"],
                "candidate_dir": item["files"]["directory"],
                "firstorder_metrics": {
                    "max_temperature_c": None,
                    "net_radiation_0_3um_w": None,
                    "lifecycle_avg_0_3um_radiation_w": None,
                    "life_ratio": None,
                    "life_h": None,
                    "surface_temp_sigma_c": None,
                    "tg_max_k_m": None,
                    "j_max_a_m2": None,
                    "area_usefulness_ratio": None,
                    "notes": "Fill after FirstOrder/ANSYS run; do not treat FirstOrder as final full degradation truth.",
                },
            }
            for item in exported
        ],
    }
    with open(template_path, "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)

    manifest_path = pool_dir / "candidate_pool_manifest.json"
    manifest = {
        "status": "exported" if exported else "empty",
        "candidate_pool_dir": str(pool_dir),
        "total_candidates_seen": len(normalized),
        "exported_candidates": len(exported),
        "diversity_policy": {
            "radius_l2_min_mm": cfg.candidate_pool_min_l2_mm,
            "signature_distance_min": cfg.candidate_pool_min_signature_distance,
            "signature_fields": ["min_radius", "neck_z_fraction", "area_usefulness_ratio", "surface_temp_sigma_c", "effective_area_ratio"],
        },
        "firstorder_batch_template": str(template_path),
        "firstorder_batch_results_expected": str(result_path),
        "residual_strategy": residual_strategy_note(firstorder_sample_count, cfg),
        "candidates": exported,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(json_safe(manifest), f, ensure_ascii=False, indent=2)
    return {
        "status": manifest["status"],
        "candidate_pool_dir": str(pool_dir),
        "manifest": str(manifest_path),
        "firstorder_batch_template": str(template_path),
        "firstorder_batch_results_expected": str(result_path),
        "total_candidates_seen": len(normalized),
        "exported_candidates": len(exported),
        "residual_strategy": residual_strategy_note(firstorder_sample_count, cfg),
    }


def load_ansys_feedback(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"available": False, "path": str(path), "reason": "ANSYS feedback JSON not found"}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["available"] = any(data.get(k) is not None for k in ("max_temperature_c", "net_radiation_0_3um_w", "life_ratio", "life_h"))
        data["path"] = str(path)
        return data
    except Exception as exc:
        return {"available": False, "path": str(path), "error": str(exc)}


def save_calibration_report(path: Path, proxy_metrics: Dict[str, float], ansys_feedback: Dict[str, Any]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    max_temp_ansys = ansys_feedback.get("max_temperature_c") or ansys_feedback.get("max_temp_c")
    radiation_ansys = ansys_feedback.get("net_radiation_0_3um_w") or ansys_feedback.get("net_radiation_w")
    life_ratio_ansys = ansys_feedback.get("life_ratio")
    report = {
        "status": "calibrated_from_ansys_feedback" if ansys_feedback.get("available") else "pending_ansys_feedback",
        "note": "v1.8 只生成校准建议，不把 ANSYS/FirstOrder 结果伪装成训练内实时有限元场；最终代理评价采用V<=100V安全电压搜索，使Tmax接近配置的安全高温目标且低于3000℃。",
        "proxy_metrics": proxy_metrics,
        "ansys_feedback": ansys_feedback,
        "recommended_multipliers": {
            "temperature_multiplier": None if max_temp_ansys is None else float((max_temp_ansys + 273.15) / max(proxy_metrics.get("max_temp_c", 0.0) + 273.15, 1.0)),
            "radiation_multiplier": None if radiation_ansys is None else float(radiation_ansys / max(proxy_metrics.get("net_radiation_w", 0.0), 1e-12)),
            "life_ratio_multiplier": None if life_ratio_ansys is None else float(life_ratio_ansys / max(proxy_metrics.get("life_ratio", 0.0), 1e-12)),
        },
        "ansys_level_field_answer": "不能仅靠本 Python/PPO 脚本直接产生 ANSYS 级二维/三维有限元温度场、辐射场、蒸发场；v1.8 提供 quasi-FEM 代理场导出和 ANSYS 回填校准接口。若要 ANSYS 级场，需要通过 PyMAPDL/Workbench 脚本调用真实求解器，或用大量 ANSYS 数据训练 surrogate。",
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def save_startup_baseline_calibration(cfg: Config) -> Dict[str, Any]:
    """训练前读取 ansys_result_summary.json，并生成本轮 PPO 会实际读取的 calibration_report.json。"""
    feedback_path = Path(cfg.ansys_feedback_json)
    report_path = Path(cfg.calibration_report_json)
    ansys_feedback = load_ansys_feedback(feedback_path)
    result: Dict[str, Any] = {
        "ansys_feedback_json": str(feedback_path),
        "calibration_report_json": str(report_path),
        "ansys_feedback_available": bool(ansys_feedback.get("available")),
    }
    if not ansys_feedback.get("available"):
        result["status"] = "skipped_no_ansys_feedback"
        result["reason"] = ansys_feedback.get("reason") or ansys_feedback.get("error") or "ansys_result_summary.json has no filled FirstOrder metrics"
        return result

    try:
        reference_voltage = ansys_feedback.get("voltage_v") or ansys_feedback.get("proxy_validation_voltage_v") or cfg.ansys_reference_voltage_v
        reference_voltage = float(reference_voltage)
        if not np.isfinite(reference_voltage) or reference_voltage <= 0.0:
            reference_voltage = float(cfg.ansys_reference_voltage_v)

        uncalibrated_cfg = replace(cfg, use_firstorder_feedback_calibration=False, total_timesteps=1, seeds=(cfg.seed,))
        env = VoxelThermalTopologyEnv(uncalibrated_cfg)
        r0 = np.full(uncalibrated_cfg.n_control, uncalibrated_cfg.radius0_mm, dtype=np.float64)
        proxy_baseline = env.evaluate_physics(r0, voltage_v=reference_voltage, update_thermal_memory=False)
        report = save_calibration_report(report_path, proxy_baseline, ansys_feedback)
        result.update(
            {
                "status": report.get("status", "unknown"),
                "reference_voltage_v": reference_voltage,
                "recommended_multipliers": report.get("recommended_multipliers", {}),
            }
        )
        return result
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = str(exc)
        return result


def write_v18_design_notes(path: Path, cfg: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    curriculum_text = " -> ".join("auto" if v <= 0.0 else f"{v:g}V" for v in cfg.voltage_curriculum)
    eval_text = "auto safe voltage" if cfg.final_eval_voltage_v <= 0.0 else f"{cfg.final_eval_voltage_v:g}V"
    lines = [
        "# v1.8 赛事规则安全电压设计说明",
        "",
        "## v1.8 设计思路",
        f"- 保留纯钨、直径 5mm、高度 15mm、V<={cfg.voltage_final_v:g}V、体积守恒、温度 <{cfg.max_temp_c:g}℃、life_ratio >={cfg.min_life_ratio:.2f} 等硬约束。",
        f"- 训练采用 {curriculum_text}；auto 表示按 Tmax≈{cfg.target_max_temp_c:g}℃ 自动搜索安全工作电压，焦耳热严格按 P=V^2/R 计算；电压只作为安全工况，不作为奖励目标。",
        "- 奖励和观测加入 FirstOrderLifeProxy 关键输出：温度场、蒸发/寿命、生命周期平均总功率、生命周期平均0-3μm辐射、0-3μm 有效辐射、有效可见辐射面积、面积有效性/自遮挡、温度均匀度、TG_max 和 J_max。",
        "- 使用多 seed PPO + VecNormalize 归一化观测和奖励，降低 value loss 与 explained_variance≈0 风险。",
        "- 新增 field_temperature_rz.csv/png、field_radiation_rz.csv/png、field_evaporation_rz.csv/png。",
        f"- 新增 {cfg.candidate_pool_export_size} 个候选的多样化候选池导出：按代理分数排序，同时用半径L2、最小半径位置、面积有效性和温度均匀性去重，供 FirstOrder 批量重排序；最终候选选择也会重评这些池内结构。",
        f"- 残差代理按样本量分阶段：少于{cfg.residual_simple_model_min_samples}个 FirstOrder 样本只重排序，{cfg.residual_simple_model_min_samples}-{cfg.residual_simple_model_max_samples}个样本只用 Ridge/RandomForest/GradientBoosting 等简单模型，达到{cfg.residual_mlp_min_samples}个以上再考虑小 MLP/XGBoost-like 模型。",
        f"- 搜索空间由 48 个主干半径动作扩展为 48+16 维：16 个低维结构参数分别控制环肋数量/高度/宽度/作用区、凹槽数量/深度/宽度/相位、波纹幅值/周期/谐波/中心对称强度、二级浅环纹数量/高度/相位和微槽深度；比 48+8 更细，但仍保持 PPO 维度可控并兼容 RZ 场和寿命选区。",
        f"- 最终候选按 {eval_text} 重新评价；只有 radiation_ratio>={cfg.min_export_radiation_ratio:g} 且 effective_area_ratio>={cfg.min_export_effective_area_ratio:g} 并满足寿命/温度/体积/形变约束时才覆盖 final_design.*，否则只导出 rejected_candidate_* 诊断文件。",
        "",
        "## 需要修改的关键函数",
        f"- Config：设置 V<=100V、安全电压搜索、Tmax≈{cfg.target_max_temp_c:g}℃、life_ratio评分阈值和TG/J/温度均匀性惩罚尺度。",
        "- VoxelThermalTopologyEnv._get_obs：状态空间扩展为 9×48 局部场 + 20 个全局指标。",
        "- VoxelThermalTopologyEnv.resolve_operating_point：对每个候选几何搜索安全工作电压。",
        "- VoxelThermalTopologyEnv.compute_temperature_field_v2：输出温度场、生命周期平均总功率、TG_max、J_avg/J_max 和能量闭合残差。",
        "- VoxelThermalTopologyEnv.decode_action / structured_feature_profile：把 PPO 动作映射为有规律的环肋、凹坑/凹槽、中心对称波纹、二级浅环纹/微槽结构族，避免只在近圆柱附近微扰；细颈/哑铃字段仅保留为旧 manifest 兼容，不再参与标准几何生成。",
        f"- VoxelThermalTopologyEnv.compute_topology_reward：以Tmax≈{cfg.target_max_temp_c:g}℃约束下的0-3μm辐射/效率、有效可见辐射面积、面积有效性、生命周期平均辐射、寿命为正目标，以蒸发、温度均匀度、TG_max、J_max、能量不闭合、自遮挡和隐藏/无用面积过多为惩罚项。",
        "- final_export_gate_status / design_selection_score / select_final_candidate_from_full_pool：把寿命、温度、J/TG、体积作为约束，把超过圆柱的0-3μm辐射和有效面积作为最终导出门槛，并在所有 seed candidate_pool 中全局重评选择。",
        "- load_ansys_reference/save_candidate_manifest/write_comparison_report：读取并报告 FirstOrderLifeProxy 的成熟输出指标。",
        "",
        "## 指标对齐表",
        "| 指标 | FirstOrderLifeProxy 输出 | RL 代理使用位置 |",
        "|---|---|---|",
        "| 温度场 | temperature_distribution.csv / 统计文件 | obs、reward、field_temperature_rz |",
        "| 蒸发/寿命 | 一阶预测寿命h、极限蒸发率 | obs、reward、life_ratio |",
        "| 生命周期平均总功率 | lifecycle/electric power | obs、reward、performance_report |",
        "| 生命周期平均0-3μm辐射 | 由0-3μm功率与EOL功率估算 | obs、reward、selection score |",
        "| 0-3μm 有效辐射 | 0_3um自由辐射对比功率W | obs、reward、selection score |",
        "| 有效可见辐射面积/面积有效性 | surface mesh area、view factor/visibility diagnostics | obs、reward、selection score、performance_report |",
        "| 温度均匀度 | sigma_T_surface_C | obs、reward penalty |",
        "| TG_max | 真实最大温度梯度TG_max_K_m | obs、reward penalty |",
        "| J_max | 重构最大电流密度J_max_A_m2 | obs、reward penalty |",
        "",
        "## ANSYS 级二维/三维场说明",
        "v1.8 可以加入二维 r-z 代理物理场导出，但不能仅靠当前轻量 Python 环境生成真正 ANSYS 级有限元温度场、辐射场、蒸发场。真正 ANSYS 级场需要调用 ANSYS Mechanical/MAPDL/Fluent 等求解器、真实网格、材料温变参数、边界条件和辐射模型。v1.8 已预留回填与校准接口，后续可接 PyMAPDL 或 Workbench batch 实现真实有限元闭环。",
        "",
        f"## 当前 v1.8 默认配置",
        f"- total_timesteps: {cfg.total_timesteps}",
        f"- seeds: {cfg.seeds}",
        f"- voltage_curriculum: {cfg.voltage_curriculum}",
        f"- final_eval_voltage_v: {cfg.final_eval_voltage_v} (<=0 means auto safe voltage)",
        f"- target_max_temp_c: {cfg.target_max_temp_c}",
        f"- max_temp_c: {cfg.max_temp_c}",
        f"- PPO: n_steps={cfg.n_steps}, batch_size={cfg.batch_size}, learning_rate={cfg.learning_rate}, gae_lambda={cfg.gae_lambda}, clip_range={cfg.clip_range}",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def sync_geometry_for_firstorder(out: Path, cfg: Config, step_info: Dict[str, Any]) -> Dict[str, Any]:
    """把 RL 最终构型同步到独立 FirstOrder 工作目录，避免污染工作区根目录。"""
    work_dir = out / cfg.firstorder_work_dir
    work_stl = work_dir / "final_design.stl"
    work_step = work_dir / "final_design.step"
    src_stl = out / "final_design.stl"
    src_step = out / "final_design.step"
    script_src = Path(cfg.firstorder_script)
    script_dst = work_dir / script_src.name
    copied: Dict[str, Any] = {
        "enabled": bool(cfg.sync_firstorder_geometry),
        "work_dir": str(work_dir),
        "work_stl": str(work_stl),
        "work_step": str(work_step),
        "work_script": str(script_dst),
        "source_stl": str(src_stl),
        "source_step": str(src_step),
        "source_script": str(script_src),
        "step_export_status": step_info.get("status"),
    }
    if not cfg.sync_firstorder_geometry:
        copied["status"] = "disabled"
        return copied
    if not src_stl.exists():
        raise FileNotFoundError(f"RL final STL not found: {src_stl}")
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_stl, work_stl)
    copied["stl_copied"] = True
    copied["stl_bytes"] = work_stl.stat().st_size
    if src_step.exists():
        shutil.copy2(src_step, work_step)
        copied["step_copied"] = True
        copied["step_bytes"] = work_step.stat().st_size
    else:
        copied["step_copied"] = False
    if script_src.exists():
        shutil.copy2(script_src, script_dst)
        copied["script_copied"] = True
        copied["script_bytes"] = script_dst.stat().st_size
    else:
        copied["script_copied"] = False
    copied["status"] = "synced_to_firstorder_work_dir"
    return copied


def run_firstorder_proxy_if_enabled(cfg: Config, out: Path, geometry_sync: Dict[str, Any]) -> Dict[str, Any]:
    """独立进程调用 FirstOrderLifeProxy.py；工作目录固定在输出目录下，避免根目录新增文件。"""
    result: Dict[str, Any] = {
        "enabled": bool(cfg.auto_run_firstorder_after_training),
        "script": cfg.firstorder_script,
        "python_exe": cfg.ansys_python_exe,
        "geometry_sync": geometry_sync,
    }
    if not cfg.auto_run_firstorder_after_training:
        result["status"] = "disabled"
        return result
    if geometry_sync.get("status") != "synced_to_firstorder_work_dir":
        result["status"] = "skipped_geometry_not_synced"
        return result
    work_dir = Path(str(geometry_sync.get("work_dir", out / cfg.firstorder_work_dir)))
    script_path = Path(str(geometry_sync.get("work_script", work_dir / Path(cfg.firstorder_script).name)))
    if not script_path.exists():
        result["status"] = "skipped_script_not_found"
        result["error"] = f"{script_path} not found"
        return result
    cmd = [cfg.ansys_python_exe, script_path.name]
    result["command"] = cmd
    result["work_dir"] = str(work_dir)
    print("\n=== 自动调用 FirstOrderLifeProxy 校核 RL 构型 ===")
    print(f"FirstOrder 独立工作目录: {work_dir}")
    print(f"FirstOrder 几何接口: {geometry_sync.get('work_stl')} / {geometry_sync.get('work_step')}")
    print("命令:", " ".join(cmd))
    run = subprocess.run(cmd, cwd=str(work_dir), text=True)
    result["returncode"] = int(run.returncode)
    result["status"] = "completed" if run.returncode == 0 else "failed"
    if run.returncode != 0:
        raise RuntimeError(f"FirstOrderLifeProxy failed with return code {run.returncode}")
    for name in ("first_order_life_proxy.txt", "temperature_distribution.csv", "temperature_statistics.txt"):
        src = work_dir / name
        if src.exists():
            dst = out / name
            shutil.copy2(src, dst)
            result[f"copied_{name}"] = str(dst)
    return result


def quick_validation_firstorder_proxy() -> Dict[str, float]:
    """轻量安全电压初始圆柱代理自检；不替代后续 FirstOrder/ANSYS 校核。"""
    cfg = Config(total_timesteps=1, seeds=(Config.seed,))
    env = VoxelThermalTopologyEnv(cfg)
    metrics = env.evaluate_physics(env.radii_control, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
    print(f"\n=== v1.8 safe-voltage cylinder sanity check: V={metrics['applied_voltage_v']:.4f}V, target Tmax~{cfg.target_max_temp_c:.0f}C ===")
    print(f"T_max={metrics['max_temp_c']:.1f}C, R={metrics['resistance_ohm']:.8e}ohm, P={metrics['joule_power_w']:.2f}W, life={metrics['life_h']:.2f}h")
    print(f"P_0_3um={metrics['net_radiation_w']:.2f}W, eta_0_3um={metrics['eta_0_3um']:.3f}, sigma_T={metrics['surface_temp_sigma_c']:.2f}C")
    print(f"area={metrics['surface_area_m2']:.8e}m^2, eff_area={metrics['effective_radiating_area_m2']:.8e}m^2, visibility={metrics['area_visibility_efficiency']:.3f}")
    print(f"TG_max={metrics['tg_max_k_m']:.3e}K/m, J_max={metrics['j_max_a_m2']:.3e}A/m^2, imbalance={metrics['power_imbalance_ratio']:.4f}")
    return metrics


def select_final_candidate_from_full_pool(cfg: Config, seed_results: List[Dict[str, Any]], env: VoxelThermalTopologyEnv) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """最终选择不只看每个 seed 的末端轨迹，而是重评所有 seed 候选池。"""
    raw_candidates: List[Dict[str, Any]] = []
    for seed_result in seed_results:
        seed = seed_result.get("seed")
        source_metrics_history = list(seed_result.get("metrics_history", []) or [])
        source_shape_history = list(seed_result.get("shape_history", []) or [])
        if seed_result.get("radii") is not None:
            raw_candidates.append({
                "seed": seed,
                "source_seed": seed,
                "source_kind": "seed_selected_export",
                "source_candidate_id": "seed_final",
                "step": "seed_final",
                "radii": seed_result.get("radii"),
                "metrics_history": source_metrics_history,
                "shape_history": source_shape_history,
                "used_feasible_best": seed_result.get("used_feasible_best"),
                "used_dumbbell_fallback": False,
                "fallback_policy": seed_result.get("fallback_policy", "no_dumbbell_fallback"),
                "best_progress_score": seed_result.get("best_progress_score"),
            })
        for pool_idx, cand in enumerate(seed_result.get("candidate_pool", []) or []):
            raw_candidates.append({
                "seed": seed,
                "source_seed": seed,
                "source_kind": cand.get("source_kind", "training_pool"),
                "source_candidate_id": cand.get("candidate_id", pool_idx),
                "step": cand.get("step"),
                "radii": cand.get("radii"),
                "metrics_history": source_metrics_history,
                "shape_history": source_shape_history,
                "used_feasible_best": False,
                "used_dumbbell_fallback": False,
                "fallback_policy": "full_candidate_pool_selection_no_dumbbell_fallback",
                "best_progress_score": seed_result.get("best_progress_score"),
            })

    evaluated: List[Dict[str, Any]] = []
    for candidate_index, candidate in enumerate(raw_candidates):
        radii = np.asarray(candidate.get("radii"), dtype=np.float64)
        if radii.size != cfg.n_control:
            continue
        radii = env.enforce_constraints(radii)
        metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
        feasible = feasible_metrics(metrics, cfg)
        design_score_value = float(design_selection_score(metrics, cfg))
        progress_score_value = float(env.progress_selection_score(metrics))
        selection_score = design_score_value if feasible else progress_score_value
        gate = final_export_gate_status(metrics, cfg)
        item = dict(candidate)
        item.update({
            "candidate_index": int(candidate_index),
            "radii": radii,
            "metrics": metrics,
            "score": float(selection_score),
            "design_score": design_score_value,
            "progress_score": progress_score_value,
            "feasible_by_proxy": bool(feasible),
            "passes_final_export_gate": bool(gate.get("passed", False)),
            "final_export_gate": gate,
        })
        evaluated.append(item)

    if not evaluated:
        raise RuntimeError("No valid candidate radii found in seed finals or candidate pools")

    gate_passed = [item for item in evaluated if item.get("passes_final_export_gate")]
    feasible_candidates = [item for item in evaluated if item.get("feasible_by_proxy")]
    selection_pool = gate_passed or feasible_candidates or evaluated
    best = max(selection_pool, key=lambda item: float(item.get("score", -1e30)))
    best_by_score = max(evaluated, key=lambda item: float(item.get("score", -1e30)))

    def brief(item: Dict[str, Any]) -> Dict[str, Any]:
        metrics = dict(item.get("metrics", {}) or {})
        return {
            "candidate_index": item.get("candidate_index"),
            "source_seed": item.get("source_seed", item.get("seed")),
            "source_kind": item.get("source_kind"),
            "source_candidate_id": json_safe(item.get("source_candidate_id")),
            "selection_score": item.get("score"),
            "design_score": item.get("design_score"),
            "progress_score": item.get("progress_score"),
            "passes_final_export_gate": item.get("passes_final_export_gate"),
            "radiation_ratio": metrics.get("radiation_ratio"),
            "net_radiation_w": metrics.get("net_radiation_w"),
            "effective_area_ratio": metrics.get("effective_area_ratio"),
            "surface_temp_sigma_c": metrics.get("surface_temp_sigma_c"),
            "firstorder_temp_profile_rmse_c": metrics.get("firstorder_temp_profile_rmse_c"),
            "neck_penalty": metrics.get("neck_penalty"),
        }

    selected_kind = str(best.get("source_kind", "unknown"))
    selection = {
        "selection_policy": "re_evaluate_seed_finals_and_all_seed_candidate_pools; prefer final_export_gate pass, then feasible proxy candidate, then best progress; no dumbbell fallback",
        "total_candidates_seen": len(raw_candidates),
        "candidates_re_evaluated": len(evaluated),
        "gate_passed_candidate_count": len(gate_passed),
        "feasible_candidate_count": len(feasible_candidates),
        "seed_final_candidate_count": sum(1 for item in evaluated if item.get("source_kind") == "seed_selected_export"),
        "training_pool_candidate_count": sum(1 for item in evaluated if item.get("source_kind") != "seed_selected_export"),
        "selected_seed": best.get("source_seed", best.get("seed")),
        "selected_source_kind": selected_kind,
        "selected_source_candidate_id": json_safe(best.get("source_candidate_id")),
        "selected_candidate_index": best.get("candidate_index"),
        "selected_from_candidate_pool": selected_kind != "seed_selected_export",
        "selected_from_gate_passed_pool": bool(gate_passed),
        "selected_design_score": best.get("design_score"),
        "selected_progress_score": best.get("progress_score"),
        "selected_selection_score": best.get("score"),
        "best_score_seed": best_by_score.get("source_seed", best_by_score.get("seed")),
        "best_score_source_kind": best_by_score.get("source_kind"),
        "best_score_candidate_index": best_by_score.get("candidate_index"),
        "best_score_passes_final_export_gate": best_by_score.get("passes_final_export_gate"),
        "top_re_evaluated_candidates": [brief(item) for item in sorted(evaluated, key=lambda row: float(row.get("score", -1e30)), reverse=True)[:10]],
    }
    return best, selection


def main() -> None:
    ensure_rl_dependencies()
    cfg = Config()
    startup_calibration = save_startup_baseline_calibration(cfg)
    if startup_calibration.get("status") == "calibrated_from_ansys_feedback":
        print("\n=== 已读取 FirstOrder 圆柱基线并生成训练前校准 ===")
        print(f"ansys_result_summary: {Path(cfg.ansys_feedback_json).resolve()}")
        print(f"calibration_report: {Path(cfg.calibration_report_json).resolve()}")
        print(json.dumps(startup_calibration.get("recommended_multipliers", {}), ensure_ascii=False, indent=2))
    else:
        print("\n=== 未启用训练前 FirstOrder 基线校准 ===")
        print(json.dumps(startup_calibration, ensure_ascii=False, indent=2))
    quick_validation_firstorder_proxy()
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    seed_results = []
    for seed in cfg.seeds:
        print(f"\n=== v1.8 training seed={seed} ===")
        seed_results.append(train_one_seed(cfg, int(seed), out))

    env_for_export = VoxelThermalTopologyEnv(cfg)
    best, final_export_selection = select_final_candidate_from_full_pool(cfg, seed_results, env_for_export)
    final_radii = env_for_export.enforce_constraints(best["radii"])
    final_metrics = env_for_export.evaluate_physics(final_radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
    best["radii"] = final_radii
    best["metrics"] = final_metrics
    best["score"] = float(design_selection_score(final_metrics, cfg)) if feasible_metrics(final_metrics, cfg) else float(env_for_export.progress_selection_score(final_metrics))
    initial_metrics = env_for_export.initial_metrics
    final_export_gate = final_export_gate_status(final_metrics, cfg)
    final_export_allowed = bool(final_export_gate.get("passed", False))
    final_export_selection["final_export_allowed"] = final_export_allowed
    final_export_selection["final_export_gate"] = final_export_gate

    with open(out / "final_export_gate.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(final_export_selection), f, ensure_ascii=False, indent=2)

    env_for_export.radii_control = final_radii.copy()
    save_profile_png(out / "initial_profile.png", np.full(cfg.n_control, cfg.radius0_mm), cfg, "Initial cylinder profile")
    if final_export_allowed:
        save_radii_csv(out / "final_radii.csv", final_radii, cfg)
        save_profile_png(out / "final_profile.png", final_radii, cfg, f"v1.8 RL optimized safe-voltage tungsten profile @ {final_metrics.get('applied_voltage_v', cfg.final_eval_voltage_v):g}V")
        save_axisymmetric_stl(out / "final_design.stl", final_radii, cfg)
        step_info = save_axisymmetric_step(out / "final_design.step", final_radii, cfg)
        geometry_sync = sync_geometry_for_firstorder(out, cfg, step_info)
        candidate_manifest_path = out / "candidate_manifest.json"
        handoff_path = out / "ansys_handoff.md"
        geometry_output_files = ["final_radii.csv", "final_profile.png", "final_design.stl", "final_design.step"]
    else:
        save_radii_csv(out / "rejected_candidate_radii.csv", final_radii, cfg)
        save_profile_png(out / "rejected_candidate_profile.png", final_radii, cfg, f"v1.8 rejected candidate @ {final_metrics.get('applied_voltage_v', cfg.final_eval_voltage_v):g}V")
        save_axisymmetric_stl(out / "rejected_candidate_design.stl", final_radii, cfg)
        step_info = save_axisymmetric_step(out / "rejected_candidate_design.step", final_radii, cfg)
        geometry_sync = {
            "enabled": bool(cfg.sync_firstorder_geometry),
            "status": "skipped_final_export_gate_failed",
            "reason": "candidate did not beat the cylinder baseline radiation/effective-area export thresholds; final_design.* was not overwritten",
            "gate": final_export_gate,
            "rejected_stl": str(out / "rejected_candidate_design.stl"),
            "rejected_step": str(out / "rejected_candidate_design.step"),
            "work_dir": str(out / cfg.firstorder_work_dir),
        }
        candidate_manifest_path = out / "rejected_candidate_manifest.json"
        handoff_path = out / "rejected_ansys_handoff.md"
        geometry_output_files = ["rejected_candidate_radii.csv", "rejected_candidate_profile.png", "rejected_candidate_design.stl", "rejected_candidate_design.step"]
    save_metrics_history_csv(out / "metrics_history.csv", best["metrics_history"])
    save_shape_history_csv(out / "shape_history.csv", best["shape_history"], cfg)
    save_evolution_gif(out / "evolution.gif", best["shape_history"], cfg)
    field_outputs = save_all_rz_fields(out, env_for_export, final_radii, final_metrics)
    candidate_pool_report = save_candidate_pool(out, cfg, seed_results, env_for_export, final_radii, final_metrics)
    firstorder_run = run_firstorder_proxy_if_enabled(cfg, out, geometry_sync)
    firstorder_ref_dir = Path(str(geometry_sync.get("work_dir", out / cfg.firstorder_work_dir)))

    ansys_ref = load_ansys_reference(firstorder_ref_dir) if final_export_allowed else {"available": False, "status": "skipped_final_export_gate_failed"}
    ansys_feedback = load_ansys_feedback(Path(cfg.ansys_feedback_json))
    calibration_report = save_calibration_report(out / "calibration_report.json", final_metrics, ansys_feedback)
    save_candidate_manifest(candidate_manifest_path, cfg, final_radii, final_metrics, ansys_ref, step_info)
    save_ansys_result_template(out / "ansys_result_summary.json", cfg)
    save_stress_distribution_template(out / "stress_distribution.csv")
    write_ansys_handoff_md(handoff_path, cfg, step_info)
    if final_export_allowed:
        save_temperature_distribution_png(firstorder_ref_dir / "temperature_distribution.csv", out / "ansys_temperature_distribution.png")
    write_v18_design_notes(out / "v1_8_design_notes.md", cfg)

    seed_summary = [
        {"seed": r["seed"], "score": r["score"], "metrics": r["metrics"], "used_feasible_best": r.get("used_feasible_best"), "used_dumbbell_fallback": r.get("used_dumbbell_fallback"), "passes_final_export_gate": r.get("passes_final_export_gate"), "final_export_gate": r.get("final_export_gate"), "best_progress_score": r.get("best_progress_score"), "candidate_pool_count": len(r.get("candidate_pool", []) or []), "model_path": r["model_path"], "vecnormalize_path": r["vecnormalize_path"]}
        for r in seed_results
    ]
    report = {
        "说明": f"v1.8 赛事规则安全电压候选结构包结果；训练采用 {cfg.voltage_curriculum}，0 表示自动搜索 V<=100V 且Tmax≈{cfg.target_max_temp_c:g}℃ 的工作点。电压只作为约束下的工作点；当前采用主干半径叠加规律化环肋/环形凹坑/中心对称波纹/二级浅环纹特征族，主目标为通过有效可见辐射面积和面积有效性增加0-3μm有效辐射、能量转换效率、寿命、生命周期平均0-3μm辐射/总功率，并同时惩罚隐藏/无用面积、优化温度均匀度、TG_max 与 J_max。最终选择已重评所有 seed 末端结果和 seed 内 candidate_pool，不再只取单条最终轨迹；final_design.* 只有在 final_export_gate 通过时才覆盖，FirstOrder 工作目录隔离在输出目录内；正式结果必须由 FirstOrderLifeProxy/ANSYS 或后续全真退化仿真重新求解确认。",
        "v1_8_design_summary": {
            "key_changes": [
                "training/evaluation uses safe operating-voltage search under V<=100V and max_temp_c<3000C; voltage is diagnostic, not a reward target",
                f"temperature target reward keeps Tmax near about {cfg.target_max_temp_c:g}C while geometry/effective-area terms drive radiation growth",
                "serial resistance model R=sum(rho(T) dz / A(z)) and dual-band radiation thermal balance are used by the proxy",
                "reward and observation include FirstOrder temperature-profile alignment, evaporation/life, lifecycle average total power, lifecycle 0-3um radiation, 0-3um radiation, effective visible radiating area, area usefulness, hidden/useless-area penalties, temperature uniformity, TG_max and J_max",
                "structured geometry actions add regular ring fins, annular grooves/pits, center-symmetric corrugations and secondary shallow ring/micro-groove families while retaining stable RZ post-processing; no dumbbell fallback is used",
                "hard volume projection preserves initial cylinder volume within numerical tolerance",
                "final_export_gate prevents low-radiation or low-effective-area candidates from overwriting final_design.*",
                "final selection re-evaluates all seed final trajectories and all seed candidate_pool entries before choosing the exported/rejected diagnostic candidate",
                "candidate_pool exports diverse top candidates using radius L2, min-radius location, area usefulness and temperature uniformity signatures",
                "FirstOrder handoff geometry is copied into the isolated firstorder_work directory instead of the workspace root",
                "residual surrogate policy is staged: <20 FirstOrder samples rerank only, 20-80 simple models, >=100 small MLP/XGBoost-like optional",
            ],
            "ansys_level_field_note": calibration_report["ansys_level_field_answer"],
        },
        "startup_baseline_calibration": startup_calibration,
        "ansys_reference": ansys_ref,
        "ansys_feedback": ansys_feedback,
        "calibration_report": calibration_report,
        "candidate_pool": candidate_pool_report,
        "residual_strategy": candidate_pool_report.get("residual_strategy"),
        "geometry_sync_for_firstorder": geometry_sync,
        "firstorder_reference_dir": str(firstorder_ref_dir),
        "firstorder_auto_run": firstorder_run,
        "final_export_selection": final_export_selection,
        "final_export_gate": final_export_gate,
        "final_export_allowed": final_export_allowed,
        "seed_summary": seed_summary,
        "best_seed": best["seed"],
        "比赛规则关键点": {
            "初始几何": "直径 5mm，高度 15mm，纯钨",
            "体素分辨率": "二维 r-z SDF/占据网格 dr=0.1mm、轴向等效 dz=0.1mm；RL 控制点插值到该物理网格",
            "工况": f"训练/复评采用 {cfg.voltage_curriculum}；0表示自动搜索V<=100V且Tmax≈{cfg.target_max_temp_c:g}℃的工作点，P=V^2/R",
            "目标函数": "在max_temp_c<3000℃硬约束下，不奖励电压本身，而是最大化由有效可见辐射面积和面积有效性带来的0-3μm有效辐射功率、转换效率、一阶寿命、生命周期平均0-3μm辐射和生命周期平均总功率；惩罚温度目标偏差、温度不均匀、TG_max、J_max非均匀、蒸发峰值、自遮挡、隐藏/无用面积过多、能量不闭合和体积误差",
            "材料体积": "每步硬投影，严格接近初始圆柱体积",
            "寿命硬约束": "奖励中强惩罚 life_ratio < 0.30，life_ratio >0.50 满档",
            "温度约束": f"硬约束 max_temp_c <3000℃，奖励把最高温推向约{cfg.target_max_temp_c:g}℃，同时惩罚 surface_temp_sigma_c、FirstOrder 温度 profile 偏差和 TG_max",
            "整体性": "主干为连续实心半径表示，叠加有规律的环肋、环形凹坑、中心对称波纹、二级浅环纹/微槽等等效结构特征；暂不导出自由非轴对称悬空网格，以保证温度/蒸发/寿命选区稳定",
            "电极位置": "z=0 与 z=15mm 端面位置固定",
        },
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "improvement": {
            "initial_net_radiation_w": initial_metrics.get("net_radiation_w", None),
            "final_net_radiation_w": final_metrics.get("net_radiation_w", None),
            "radiation_gain_final_div_initial": final_metrics.get("net_radiation_w", 0.0) / max(initial_metrics.get("net_radiation_w", 0.0), 1e-12),
            "initial_resistance_ohm": initial_metrics.get("resistance_ohm", None),
            "final_resistance_ohm": final_metrics.get("resistance_ohm", None),
            "target_resistance_ohm": cfg.target_resistance_ohm,
            "feasible_resistance_target_ohm": final_metrics.get("feasible_resistance_target_ohm", None),
            "resistance_ratio_to_feasible_target": final_metrics.get("resistance_ratio_to_feasible_target", None),
            "resistance_gain_final_div_initial": final_metrics.get("resistance_ohm", 0.0) / max(initial_metrics.get("resistance_ohm", 0.0), 1e-12),
            "final_joule_power_w_at_proxy_voltage": final_metrics.get("joule_power_w", None),
            "proxy_voltage_v": final_metrics.get("applied_voltage_v", cfg.final_eval_voltage_v),
            "proxy_voltage_mode": final_metrics.get("voltage_search_status", None),
            "applied_voltage_v_final": final_metrics.get("applied_voltage_v", None),
            "initial_surface_area_m2": initial_metrics.get("surface_area_m2", None),
            "final_surface_area_m2": final_metrics.get("surface_area_m2", None),
            "initial_effective_radiating_area_m2": initial_metrics.get("effective_radiating_area_m2", None),
            "final_effective_radiating_area_m2": final_metrics.get("effective_radiating_area_m2", None),
            "surface_area_gain_final_div_initial": final_metrics.get("surface_area_ratio", None),
            "effective_area_gain_final_div_initial": final_metrics.get("effective_area_ratio", None),
            "area_visibility_efficiency_initial": initial_metrics.get("area_visibility_efficiency", None),
            "area_visibility_efficiency_final": final_metrics.get("area_visibility_efficiency", None),
            "radiation_visibility_efficiency_initial": initial_metrics.get("radiation_visibility_efficiency", None),
            "radiation_visibility_efficiency_final": final_metrics.get("radiation_visibility_efficiency", None),
            "area_usefulness_ratio_initial": initial_metrics.get("area_usefulness_ratio", None),
            "area_usefulness_ratio_final": final_metrics.get("area_usefulness_ratio", None),
            "hidden_area_growth_ratio_initial": initial_metrics.get("hidden_area_growth_ratio", None),
            "hidden_area_growth_ratio_final": final_metrics.get("hidden_area_growth_ratio", None),
            "target_power_w": cfg.target_power_w,
            "feasible_power_target_w": final_metrics.get("feasible_power_target_w", None),
            "power_ratio_to_target": final_metrics.get("power_ratio_to_target", None),
            "power_ratio_to_feasible_target": final_metrics.get("power_ratio_to_feasible_target", None),
            "initial_life_h": initial_metrics.get("life_h", None),
            "final_life_h": final_metrics.get("life_h", None),
            "final_lifetime_avg_total_power_w": final_metrics.get("lifetime_avg_total_power_w", None),
            "final_lifecycle_avg_0_3um_radiation_w": final_metrics.get("lifecycle_avg_0_3um_radiation_w", None),
            "lifecycle_radiation_gain_final_div_initial": final_metrics.get("lifecycle_radiation_ratio", None),
            "final_total_radiation_w": final_metrics.get("total_radiation_w", None),
            "final_eta_0_3um": final_metrics.get("eta_0_3um", None),
            "surface_temp_sigma_c_final": final_metrics.get("surface_temp_sigma_c", None),
            "tg_max_k_m_final": final_metrics.get("tg_max_k_m", None),
            "j_max_a_m2_final": final_metrics.get("j_max_a_m2", None),
            "j_avg_a_m2_final": final_metrics.get("j_avg_a_m2", None),
            "power_imbalance_ratio_final": final_metrics.get("power_imbalance_ratio", None),
            "shape_change_l2_mm_final": final_metrics.get("shape_change_l2_mm", None),
            "shape_change_ok": final_metrics.get("shape_change_l2_mm", 0.0) >= cfg.min_shape_change_mm,
            "min_radius_mm_final": final_metrics.get("min_radius_mm", None),
            "max_radius_mm_final": final_metrics.get("max_radius_mm", None),
            "neck_ratio_final": final_metrics.get("neck_ratio", None),
            "neck_penalty_final": final_metrics.get("neck_penalty", None),
            "firstorder_temp_profile_available_final": final_metrics.get("firstorder_temp_profile_available", None),
            "firstorder_temp_profile_rmse_c_final": final_metrics.get("firstorder_temp_profile_rmse_c", None),
            "firstorder_temp_profile_corr_final": final_metrics.get("firstorder_temp_profile_corr", None),
            "firstorder_temp_sigma_ratio_final": final_metrics.get("firstorder_temp_sigma_ratio", None),
            "firstorder_temp_range_ratio_final": final_metrics.get("firstorder_temp_range_ratio", None),
            "used_feasible_best": best.get("used_feasible_best"),
            "used_dumbbell_fallback": best.get("used_dumbbell_fallback"),
            "selected_source_kind": best.get("source_kind"),
            "selected_source_candidate_id": json_safe(best.get("source_candidate_id")),
            "selected_from_candidate_pool": final_export_selection.get("selected_from_candidate_pool"),
            "final_export_allowed": final_export_allowed,
            "final_export_gate_passed": final_export_gate.get("passed"),
            "radiation_ratio_final": final_metrics.get("radiation_ratio", None),
            "effective_area_ratio_final": final_metrics.get("effective_area_ratio", None),
            "v13_reference_net_radiation_w": cfg.v13_reference_net_radiation_w,
            "beats_v13_reference_419w": final_metrics.get("net_radiation_w", 0.0) > cfg.v13_reference_net_radiation_w,
            "eta_gain_final_div_initial": final_metrics.get("eta_0_3um", 0.0) / max(initial_metrics.get("eta_0_3um", 0.0), 1e-12),
            "life_gain_final_div_initial": final_metrics.get("life_ratio", None),
            "life_50_percent_grade_ok": final_metrics.get("life_ratio", 0.0) >= 0.50,
            "max_temp_c_final": final_metrics.get("max_temp_c", None),
            "temperature_model_cap_c": final_metrics.get("temperature_model_cap_c", None),
            "temperature_clipped": final_metrics.get("temperature_clipped", None),
            "temperature_constraint_ok": final_metrics.get("max_temp_c", 1e9) < cfg.max_temp_c,
            "temperature_margin_c": cfg.max_temp_c - final_metrics.get("max_temp_c", cfg.max_temp_c),
            "temperature_hard_margin_ok": cfg.max_temp_c - final_metrics.get("max_temp_c", cfg.max_temp_c) >= cfg.hard_temp_margin_c,
            "temperature_target_c": cfg.target_max_temp_c,
            "temperature_target_abs_error_c": final_metrics.get("temperature_target_abs_error_c", None),
            "temperature_band_ok": final_metrics.get("temperature_band_ok", None),
            "life_constraint_30_percent_ok": final_metrics.get("life_ratio", 0.0) >= cfg.min_life_ratio,
            "volume_error_percent": 100.0 * abs(final_metrics.get("volume_mm3", cfg.target_volume_mm3) - cfg.target_volume_mm3) / cfg.target_volume_mm3,
        },
        "v1_3_baseline_comparison": {
            "v1_3_training_steps": 20480,
            "v1_3_final_net_radiation_w": 419.08,
            "v1_3_radiation_gain": 10.73,
            "v1_3_max_temp_c": 2983.8,
            "v1_3_life_ratio": 0.832,
            "v1_3_eta_0_3um": 0.645,
            "v1_3_reward": -8.52,
            "v1_8_expected_change": f"competition-rule safe-voltage constraint, Tmax≈{cfg.target_max_temp_c:g}C safe-high-temperature target, structured geometry-driven effective-area/radiation reward, hidden/useless-area penalty, hard volume projection, J/TG/life/power/radiation observations, and final_export_gate against worse-than-cylinder export",
        },
        "outputs": [
            "config.json", "seed_*/training_log.csv", "seed_*/ppo_topology_model.zip", "seed_*/vecnormalize.pkl", "initial_profile.png", "final_export_gate.json", *geometry_output_files,
            candidate_manifest_path.name, "candidate_pool/candidate_pool_manifest.json", "candidate_pool/firstorder_batch_results_template.json",
            "candidate_pool/candidate_*/final_design.stl", "candidate_pool/candidate_*/FirstOrderLifeProxy.py",
            "firstorder_work/final_design.stl", "firstorder_work/final_design.step", "firstorder_work/FirstOrderLifeProxy.py", handoff_path.name, "ansys_result_summary.json",
            "stress_distribution.csv", "performance_report.json", "metrics_history.csv", "shape_history.csv", "evolution.gif",
            "ansys_temperature_distribution.png", "comparison_report.md", "calibration_report.json", "v1_8_design_notes.md",
            *field_outputs.values(),
        ],
    }
    with open(out / "performance_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_comparison_report(out / "comparison_report.md", report, ansys_ref)

    export_status_text = "已覆盖 final_design.*" if final_export_allowed else "未通过 final_export_gate，已保留旧 final_design.* 并导出 rejected_candidate_* 诊断文件"
    print(f"\nv1.8 训练与安全电压候选结构导出完成：V={final_metrics.get('applied_voltage_v', cfg.final_eval_voltage_v):g}V, Tmax={final_metrics.get('max_temp_c', float('nan')):.1f}℃，{export_status_text}。")
    print(f"输出目录: {out.resolve()}")
    print(json.dumps(report["improvement"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
