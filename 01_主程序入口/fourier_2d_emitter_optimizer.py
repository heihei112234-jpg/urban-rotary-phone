#!/usr/bin/env python3
"""Fourier 1D + circumferential Fourier tungsten emitter optimizer.

目标口径（按当前讨论重启一维 Fourier 路线）：
- 默认不再把圆柱和候选锁在同一个低电压，而是对每个候选自动求 V<=100 V 的安全工作电压；
- 自动电压目标是 Tmax≈2940±40 ℃，用于接近高 0--3 um 短波辐射区但仍避开 3000 ℃硬上限；
- 同时保留 50--60 V 锚点诊断：历史一维 Fourier 结果表明该电压段通常需要毫米以下甚至微米级 neck，必须单独报告最小半径/寿命/自遮挡风险；
- 第一目标是 0--3 um 净辐射功率，而不是总辐射或电压本身；
- 寿命按 FirstOrder/RL 一阶蒸发思路估算：20% 局部特征尺度退缩即失效；
- 寿命比默认要求 >= 初始圆柱自动安全电压代理寿命的 50%；
- 正式可制造门槛仍检查 0.1 mm 特征尺度；50--60 V 锚点另用 anchor 字段如实暴露其最小半径代价；
- 几何为连续实心体：轴向半径是一维 Fourier，横截面边界再叠加低到中阶周向 Fourier 扰动，并惩罚过强自遮挡。

说明：这是一个干净主脚本，用于替代 view_png_outputs 中分散的历史扫描脚本。
正式比赛结果仍需要 FirstOrder/ANSYS/COMSOL 对导出的 STL/STEP 再校核。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Constants and numerical helpers
# ---------------------------------------------------------------------------

SIGMA_SB = 5.670374419e-8
PLANCK_H = 6.62607015e-34
PLANCK_C = 2.99792458e8
PLANCK_K = 1.380649e-23
LAMBDA_CUT_M = 3.0e-6
TUNGSTEN_DENSITY_KG_M3 = 19350.0
TUNGSTEN_EVAP_A_KG_M2_S = 3.9e9  # 3.9e8 g/(cm2 s) -> kg/(m2 s)
TUNGSTEN_EVAP_B_K = 1.023e5


@dataclass(frozen=True)
class Fourier2DEmitterConfig:
    height_mm: float = 15.0
    initial_radius_mm: float = 2.5
    min_boundary_radius_mm: float = 0.10
    min_resolvable_feature_mm: float = 0.10
    max_outer_diameter_mm: float = 15.0
    fixed_end_guard_mm: float = 0.35
    n_z: int = 151
    n_theta: int = 96
    ambient_k: float = 300.0
    max_temp_c: float = 3000.0
    target_max_temp_c: float = 2940.0
    target_temp_tolerance_c: float = 40.0
    min_life_ratio_full_score: float = 0.50
    eps_short_0_3um: float = 0.35
    eps_long_rest: float = 0.15
    voltage_candidates_v: Tuple[float, ...] = (0.0,)
    voltage_cap_v: float = 100.0
    voltage_search_min_v: float = 0.05
    voltage_search_iters: int = 18
    target_voltage_min_v: float = 50.0
    target_voltage_max_v: float = 60.0
    anchor_min_boundary_radius_mm: float = 0.002
    anchor_diagnostic_random_samples: int = 48
    structured_candidate_limit: int = 0
    min_average_visibility: float = 0.82
    raw_axial_floor: float = 0.0005
    raw_ripple_floor: float = 0.035
    rho_min_ohm_m: float = 5.6e-8
    rho_max_ohm_m: float = 1.5e-6
    temp_model_cap_k: float = 6000.0
    heat_shape_exponent: float = 0.02
    cooling_shape_exponent: float = 0.006
    temperature_shape_smoothing_passes: int = 12
    max_axial_fourier_order: int = 22
    max_theta_fourier_order: int = 24
    fixed_maximin_axial_orders: Tuple[int, ...] = (3, 4, 5, 6, 8, 10, 12, 16, 20, 22)
    fixed_maximin_radius_targets_mm: Tuple[float, ...] = (0.00025, 0.00035, 0.00050, 0.00075, 0.0010, 0.0015, 0.0020, 0.0025, 0.0030, 0.0035, 0.0040, 0.0045, 0.0050, 0.0060, 0.0075, 0.0100, 0.0125, 0.0150, 0.0200, 0.0300, 0.0500, 0.0800, 0.1000)
    fixed_maximin_directions_per_order: int = 7
    random_samples: int = 180
    rng_seed: int = 20260504
    output_dir: str = "outputs_fourier_2d"

    @property
    def target_volume_mm3(self) -> float:
        return math.pi * self.initial_radius_mm**2 * self.height_mm

    @property
    def initial_side_area_mm2(self) -> float:
        return 2.0 * math.pi * self.initial_radius_mm * self.height_mm


@dataclass(frozen=True)
class Fourier2DCandidate:
    axial_coeffs: Tuple[float, ...]
    theta_order_1: int = 0
    theta_amp_1: float = 0.0
    theta_order_2: int = 0
    theta_amp_2: float = 0.0
    theta_phase_twist: float = 0.0
    theta_axial_bias: float = 0.0
    name: str = "candidate"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "axial_coeffs": [float(x) for x in self.axial_coeffs],
            "theta_order_1": int(self.theta_order_1),
            "theta_amp_1": float(self.theta_amp_1),
            "theta_order_2": int(self.theta_order_2),
            "theta_amp_2": float(self.theta_amp_2),
            "theta_phase_twist": float(self.theta_phase_twist),
            "theta_axial_bias": float(self.theta_axial_bias),
        }


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def trapz(y: np.ndarray, x: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if y.size < 2 or x.size < 2:
        return 0.0
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size <= 1:
        return np.ones_like(x)
    w = np.empty_like(x)
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    if x.size > 2:
        w[1:-1] = 0.5 * (x[2:] - x[:-2])
    return w


def smoothstep01(x: np.ndarray) -> np.ndarray:
    t = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth_1d(values: np.ndarray, passes: int) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    for _ in range(max(int(passes), 0)):
        if out.size >= 3:
            out[1:-1] = 0.25 * out[:-2] + 0.50 * out[1:-1] + 0.25 * out[2:]
    return out


def tungsten_resistivity_ohm_m(temp_k: np.ndarray | float, cfg: Fourier2DEmitterConfig) -> np.ndarray | float:
    t = np.asarray(temp_k, dtype=np.float64)
    rho_uohm_cm = -0.9680 + 1.9274e-2 * t + 7.8260e-6 * t**2 - 1.8517e-9 * t**3 + 2.0790e-13 * t**4
    rho = np.clip(rho_uohm_cm * 1.0e-8, cfg.rho_min_ohm_m, cfg.rho_max_ohm_m)
    return float(rho) if rho.ndim == 0 else rho


def tungsten_evaporation_flux_kg_m2_s(temp_k: np.ndarray | float) -> np.ndarray | float:
    t = np.maximum(np.asarray(temp_k, dtype=np.float64), 1.0)
    gamma = TUNGSTEN_EVAP_A_KG_M2_S * np.exp(-TUNGSTEN_EVAP_B_K / t)
    return float(gamma) if gamma.ndim == 0 else gamma


@lru_cache(maxsize=4096)
def blackbody_fraction_0_3um_cached(temp_k_rounded: int) -> float:
    temp_k = float(max(temp_k_rounded, 1))
    lam = np.geomspace(1.0e-9, 1.0e-4, 1800)
    expo = PLANCK_H * PLANCK_C / np.maximum(lam * PLANCK_K * temp_k, 1.0e-300)
    expo = np.clip(expo, 1.0e-12, 700.0)
    spectral = (2.0 * math.pi * PLANCK_H * PLANCK_C**2) / np.maximum(lam**5 * np.expm1(expo), 1.0e-300)
    total = trapz(spectral, lam)
    mask = lam <= LAMBDA_CUT_M
    band = trapz(spectral[mask], lam[mask]) if np.count_nonzero(mask) >= 2 else 0.0
    return float(np.clip(band / max(total, 1.0e-300), 0.0, 1.0))


def blackbody_fraction_0_3um(temp_k: float) -> float:
    return blackbody_fraction_0_3um_cached(int(round(float(temp_k))))


def blackbody_fraction_0_3um_array(temp_k: np.ndarray) -> np.ndarray:
    arr = np.asarray(temp_k, dtype=np.float64)
    return np.asarray([blackbody_fraction_0_3um(float(v)) for v in arr.flat], dtype=np.float64).reshape(arr.shape)


def net_radiation_flux_dual_band(temp_k: np.ndarray, ambient_k: float, cfg: Fourier2DEmitterConfig) -> np.ndarray:
    t = np.maximum(np.asarray(temp_k, dtype=np.float64), 1.0)
    te = float(max(ambient_k, 1.0))
    f_hot = blackbody_fraction_0_3um_array(t)
    f_env = blackbody_fraction_0_3um(te)
    q_short = cfg.eps_short_0_3um * SIGMA_SB * (f_hot * t**4 - f_env * te**4)
    q_long = cfg.eps_long_rest * SIGMA_SB * ((1.0 - f_hot) * t**4 - (1.0 - f_env) * te**4)
    return np.maximum(q_short + q_long, 0.0)


def net_radiation_flux_0_3um(temp_k: np.ndarray, ambient_k: float, cfg: Fourier2DEmitterConfig) -> np.ndarray:
    t = np.maximum(np.asarray(temp_k, dtype=np.float64), 1.0)
    te = float(max(ambient_k, 1.0))
    f_hot = blackbody_fraction_0_3um_array(t)
    f_env = blackbody_fraction_0_3um(te)
    return np.maximum(cfg.eps_short_0_3um * SIGMA_SB * (f_hot * t**4 - f_env * te**4), 0.0)


# ---------------------------------------------------------------------------
# Geometry: axial Fourier + circumferential Fourier boundary
# ---------------------------------------------------------------------------


def grids(cfg: Fourier2DEmitterConfig) -> Tuple[np.ndarray, np.ndarray]:
    z = np.linspace(0.0, cfg.height_mm, int(cfg.n_z), dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * math.pi, int(cfg.n_theta), endpoint=False, dtype=np.float64)
    return z, theta


def end_free_weight(z_mm: np.ndarray, cfg: Fourier2DEmitterConfig) -> np.ndarray:
    guard = max(float(cfg.fixed_end_guard_mm), 1.0e-9)
    left = smoothstep01(z_mm / guard)
    right = smoothstep01((cfg.height_mm - z_mm) / guard)
    return np.clip(left * right, 0.0, 1.0)


def raw_shape_factors(candidate: Fourier2DCandidate, cfg: Fourier2DEmitterConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z, theta = grids(cfg)
    u = z / max(cfg.height_mm, 1.0e-12)
    free = end_free_weight(z, cfg)
    axial = np.ones_like(z)
    for idx, coeff in enumerate(candidate.axial_coeffs, start=1):
        axial += free * float(coeff) * np.cos(2.0 * math.pi * float(idx) * u)
    axial = np.maximum(axial, cfg.raw_axial_floor)

    theta2d = theta[None, :]
    phase_z = 2.0 * math.pi * float(candidate.theta_phase_twist) * u[:, None]
    bias = 1.0 + float(candidate.theta_axial_bias) * np.cos(2.0 * math.pi * u)
    theta_envelope = free[:, None] * np.clip(bias[:, None], 0.0, 2.0)
    ripple = np.ones((z.size, theta.size), dtype=np.float64)
    if int(candidate.theta_order_1) > 0 and abs(float(candidate.theta_amp_1)) > 1.0e-12:
        ripple += theta_envelope * float(candidate.theta_amp_1) * np.cos(float(candidate.theta_order_1) * theta2d + phase_z)
    if int(candidate.theta_order_2) > 0 and abs(float(candidate.theta_amp_2)) > 1.0e-12:
        ripple += theta_envelope * float(candidate.theta_amp_2) * np.cos(float(candidate.theta_order_2) * theta2d - 0.6 * phase_z)
    ripple = np.maximum(ripple, cfg.raw_ripple_floor)
    return z, theta, free, axial[:, None] * ripple


def cross_section_area_mm2(boundary_r_mm: np.ndarray) -> np.ndarray:
    r = np.asarray(boundary_r_mm, dtype=np.float64)
    return math.pi * np.mean(r * r, axis=1)


def volume_mm3(boundary_r_mm: np.ndarray, z_mm: np.ndarray) -> float:
    return trapz(cross_section_area_mm2(boundary_r_mm), z_mm)


def build_boundary(candidate: Fourier2DCandidate, cfg: Fourier2DEmitterConfig) -> Dict[str, Any]:
    z, theta, free, raw = raw_shape_factors(candidate, cfg)
    fixed = 1.0 - free[:, None]

    def boundary_for_scale(scale_mm: float) -> np.ndarray:
        return fixed * cfg.initial_radius_mm + free[:, None] * float(scale_mm) * raw

    lo = 0.0
    hi = max(cfg.initial_radius_mm * 2.0, 1.0)
    target = cfg.target_volume_mm3
    while volume_mm3(boundary_for_scale(hi), z) < target and hi < 100.0:
        hi *= 1.7
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if volume_mm3(boundary_for_scale(mid), z) < target:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    r = boundary_for_scale(scale)
    return {"z_mm": z, "theta_rad": theta, "boundary_r_mm": r, "body_scale_mm": scale, "end_free_weight": free}


def geometry_terms(boundary: Dict[str, Any], candidate: Fourier2DCandidate, cfg: Fourier2DEmitterConfig) -> Dict[str, Any]:
    z = np.asarray(boundary["z_mm"], dtype=np.float64)
    theta = np.asarray(boundary["theta_rad"], dtype=np.float64)
    r = np.asarray(boundary["boundary_r_mm"], dtype=np.float64)
    dtheta = 2.0 * math.pi / max(theta.size, 1)
    dz = z[1] - z[0] if z.size >= 2 else cfg.height_mm
    r_theta = (np.roll(r, -1, axis=1) - np.roll(r, 1, axis=1)) / (2.0 * dtheta)
    r_z = np.gradient(r, dz, axis=0, edge_order=2 if z.size > 2 else 1)
    area_z_mm2 = cross_section_area_mm2(r)
    equiv_radius_mm = np.sqrt(np.maximum(area_z_mm2, 0.0) / math.pi)

    surface_density_mm = np.sqrt(np.maximum(r * r * (1.0 + r_z * r_z) + r_theta * r_theta, 1.0e-30))
    surface_line_mm = 2.0 * math.pi * np.mean(surface_density_mm, axis=1)
    r_mean = np.maximum(np.mean(r, axis=1), 1.0e-12)
    valley_depth = np.maximum(np.max(r, axis=1)[:, None] - r, 0.0)
    theta_slope = np.abs(r_theta) / np.maximum(r, 1.0e-12)
    z_slope = np.abs(r_z)
    visibility_grid = 1.0 / np.sqrt(1.0 + 0.035 * theta_slope * theta_slope)
    visibility_grid *= 1.0 / np.sqrt(1.0 + 0.08 * z_slope * z_slope)
    visibility_grid *= 1.0 - 0.16 * np.clip(valley_depth / np.maximum(r_mean[:, None], 1.0e-12), 0.0, 1.0)
    visibility_grid = np.clip(visibility_grid, 0.45, 1.0)
    visible_line_mm = 2.0 * math.pi * np.mean(surface_density_mm * visibility_grid, axis=1)

    theta_orders = [int(candidate.theta_order_1), int(candidate.theta_order_2)]
    active_orders = [o for o, a in zip(theta_orders, [candidate.theta_amp_1, candidate.theta_amp_2]) if o > 0 and abs(float(a)) > 1.0e-5]
    max_theta_order = max(active_orders) if active_orders else 0
    if max_theta_order > 0:
        circum_pitch_mm = 2.0 * math.pi * r_mean / float(max_theta_order)
        circum_feature_mm = 0.5 * circum_pitch_mm
    else:
        circum_feature_mm = np.full_like(r_mean, float("inf"))
    min_boundary_by_z = np.min(r, axis=1)
    local_feature_mm = np.minimum.reduce([equiv_radius_mm, min_boundary_by_z, circum_feature_mm])
    local_feature_mm = np.where(np.isfinite(local_feature_mm), local_feature_mm, equiv_radius_mm)

    z_weights_mm = trapezoid_weights(z)
    surface_area_mm2 = float(np.sum(surface_line_mm * z_weights_mm))
    visible_area_mm2 = float(np.sum(visible_line_mm * z_weights_mm))
    average_visibility = visible_area_mm2 / max(surface_area_mm2, 1.0e-30)
    max_radius_mm = float(np.max(r)) if r.size else cfg.initial_radius_mm
    min_radius_mm = float(np.min(r)) if r.size else cfg.initial_radius_mm

    return {
        "z_mm": z,
        "theta_rad": theta,
        "r_mm": r,
        "area_z_mm2": area_z_mm2,
        "equiv_radius_mm": equiv_radius_mm,
        "surface_line_mm": surface_line_mm,
        "visible_line_mm": visible_line_mm,
        "surface_area_mm2": surface_area_mm2,
        "visible_area_mm2": visible_area_mm2,
        "average_visibility_proxy": average_visibility,
        "self_shadowing_loss_fraction": float(np.clip(1.0 - average_visibility, 0.0, 1.0)),
        "min_boundary_radius_mm": min_radius_mm,
        "max_boundary_radius_mm": max_radius_mm,
        "max_outer_diameter_mm": 2.0 * max_radius_mm,
        "local_feature_mm": local_feature_mm,
        "min_feature_mm": float(np.min(local_feature_mm)),
        "max_theta_order_active": float(max_theta_order),
        "volume_mm3": volume_mm3(r, z),
    }


# ---------------------------------------------------------------------------
# Physics proxy: resistance, temperature, 0--3um radiation, evaporation life
# ---------------------------------------------------------------------------


def solve_temperature_field(geom: Dict[str, Any], voltage_v: float, cfg: Fourier2DEmitterConfig) -> Dict[str, Any]:
    z_mm = np.asarray(geom["z_mm"], dtype=np.float64)
    z_m = z_mm * 1.0e-3
    z_weights_m = trapezoid_weights(z_m)
    area_m2 = np.maximum(np.asarray(geom["area_z_mm2"], dtype=np.float64) * 1.0e-6, 1.0e-18)
    visible_line_m = np.maximum(np.asarray(geom["visible_line_mm"], dtype=np.float64) * 1.0e-3, 1.0e-18)
    area_weights_m2 = visible_line_m * z_weights_m

    temp_mean_k = cfg.ambient_k + 2500.0
    temp_z = np.full_like(area_m2, temp_mean_k)
    resistance_ohm = 1.0e-12
    current_a = 0.0
    joule_power_w = 0.0
    heat_shape = np.ones_like(area_m2)

    for _ in range(12):
        rho = float(tungsten_resistivity_ohm_m(temp_mean_k, cfg))
        resistance_ohm = max(rho * trapz(1.0 / area_m2, z_m), 1.0e-12)
        current_a = float(voltage_v / resistance_ohm)
        joule_power_w = float(voltage_v * voltage_v / resistance_ohm)
        heat_line_w_m = current_a * current_a * rho / area_m2
        cooling_line_m = visible_line_m
        heat_norm = heat_line_w_m / max(float(np.mean(heat_line_w_m)), 1.0e-30)
        cool_norm = cooling_line_m / max(float(np.mean(cooling_line_m)), 1.0e-30)
        heat_shape = np.power(np.maximum(heat_norm, 1.0e-12), cfg.heat_shape_exponent)
        heat_shape /= np.power(np.maximum(cool_norm, 1.0e-12), cfg.cooling_shape_exponent)
        heat_shape = smooth_1d(heat_shape, cfg.temperature_shape_smoothing_passes)
        heat_shape /= max(float(np.average(heat_shape, weights=np.maximum(area_weights_m2, 1.0e-30))), 1.0e-12)

        lo = cfg.ambient_k
        hi = cfg.temp_model_cap_k
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            temp_excess_k = max(mid - cfg.ambient_k, 0.0)
            trial = np.clip(cfg.ambient_k + temp_excess_k * heat_shape, cfg.ambient_k, cfg.temp_model_cap_k)
            rad = float(np.sum(net_radiation_flux_dual_band(trial, cfg.ambient_k, cfg) * area_weights_m2))
            if rad < joule_power_w:
                lo = mid
            else:
                hi = mid
        temp_excess_k = max(0.5 * (lo + hi) - cfg.ambient_k, 0.0)
        temp_z = np.clip(cfg.ambient_k + temp_excess_k * heat_shape, cfg.ambient_k, cfg.temp_model_cap_k)
        new_mean = float(np.average(temp_z, weights=np.maximum(area_weights_m2, 1.0e-30)))
        if abs(new_mean - temp_mean_k) < 0.5:
            temp_mean_k = new_mean
            break
        temp_mean_k = 0.55 * temp_mean_k + 0.45 * new_mean

    rho_z = tungsten_resistivity_ohm_m(temp_z, cfg)
    current_density_a_m2 = current_a / area_m2
    q_total = net_radiation_flux_dual_band(temp_z, cfg.ambient_k, cfg)
    q_short = net_radiation_flux_0_3um(temp_z, cfg.ambient_k, cfg)
    radiation_total_w = float(np.sum(q_total * area_weights_m2))
    radiation_0_3um_w = float(np.sum(q_short * area_weights_m2))
    return {
        "temperature_k": temp_z,
        "temperature_c": temp_z - 273.15,
        "temperature_shape": heat_shape,
        "mean_temp_k": temp_mean_k,
        "max_temp_c": float(np.max(temp_z) - 273.15),
        "mean_temp_area_weighted_c": float(np.average(temp_z - 273.15, weights=np.maximum(area_weights_m2, 1.0e-30))),
        "surface_temp_sigma_c": float(np.sqrt(np.average((temp_z - temp_mean_k) ** 2, weights=np.maximum(area_weights_m2, 1.0e-30)))),
        "resistance_ohm": float(resistance_ohm),
        "current_a": float(current_a),
        "joule_power_w": float(joule_power_w),
        "radiation_total_w": radiation_total_w,
        "radiation_0_3um_w": radiation_0_3um_w,
        "eta_0_3um": radiation_0_3um_w / max(joule_power_w, 1.0e-30),
        "energy_balance_residual_w": joule_power_w - radiation_total_w,
        "power_imbalance_ratio": abs(joule_power_w - radiation_total_w) / max(abs(joule_power_w), 1.0e-30),
        "current_density_a_m2": current_density_a_m2,
        "j_max_a_m2": float(np.max(current_density_a_m2)),
        "j_avg_a_m2": float(np.average(current_density_a_m2, weights=np.maximum(area_m2, 1.0e-30))),
        "rho_mean_ohm_m": float(np.mean(rho_z)),
        "area_weights_m2": area_weights_m2,
    }


def resolve_voltage_for_target_temperature(geom: Dict[str, Any], requested_voltage_v: float, cfg: Fourier2DEmitterConfig) -> Tuple[float, Dict[str, Any], Dict[str, Any]]:
    """Resolve fixed voltage or automatic safe voltage for Tmax≈target_max_temp_c.

    requested_voltage_v<=0 follows the v1.8 safe-voltage idea: voltage is an operating
    point bounded by voltage_cap_v, not the reward itself.
    """
    requested = float(requested_voltage_v)
    if requested > 0.0:
        thermal = solve_temperature_field(geom, requested, cfg)
        return requested, thermal, {
            "requested_voltage_v": requested,
            "auto_voltage_search": False,
            "voltage_capped_by_limit": requested > cfg.voltage_cap_v,
            "voltage_search_status": "fixed_voltage",
            "target_max_temp_c": float(cfg.target_max_temp_c),
            "voltage_target_error_c": float(thermal["max_temp_c"] - cfg.target_max_temp_c),
        }

    lo = max(float(cfg.voltage_search_min_v), 0.0)
    hi = max(float(cfg.voltage_cap_v), lo)
    target_c = float(cfg.target_max_temp_c)
    thermal_lo = solve_temperature_field(geom, lo, cfg)
    thermal_hi = solve_temperature_field(geom, hi, cfg)
    status = "auto_target_temperature"
    capped = False

    if float(thermal_lo["max_temp_c"]) >= target_c:
        voltage = lo
        thermal = thermal_lo
        status = "auto_min_voltage_already_above_target"
    elif float(thermal_hi["max_temp_c"]) < target_c:
        voltage = hi
        thermal = thermal_hi
        status = "auto_voltage_cap_below_target_temperature"
        capped = True
    else:
        best_voltage = lo
        best_thermal = thermal_lo
        for _ in range(max(int(cfg.voltage_search_iters), 1)):
            mid = 0.5 * (lo + hi)
            trial = solve_temperature_field(geom, mid, cfg)
            if abs(float(trial["max_temp_c"]) - target_c) < abs(float(best_thermal["max_temp_c"]) - target_c):
                best_voltage = mid
                best_thermal = trial
            if float(trial["max_temp_c"]) < target_c:
                lo = mid
                thermal_lo = trial
            else:
                hi = mid
                thermal_hi = trial
        if abs(float(thermal_hi["max_temp_c"]) - target_c) < abs(float(best_thermal["max_temp_c"]) - target_c):
            best_voltage = hi
            best_thermal = thermal_hi
        if abs(float(thermal_lo["max_temp_c"]) - target_c) < abs(float(best_thermal["max_temp_c"]) - target_c):
            best_voltage = lo
            best_thermal = thermal_lo
        voltage = best_voltage
        thermal = best_thermal

    return float(voltage), thermal, {
        "requested_voltage_v": requested,
        "auto_voltage_search": True,
        "voltage_capped_by_limit": bool(capped),
        "voltage_search_status": status,
        "target_max_temp_c": float(cfg.target_max_temp_c),
        "voltage_target_error_c": float(thermal["max_temp_c"] - cfg.target_max_temp_c),
    }


def evaporation_life_metrics(temp_k: np.ndarray, local_feature_mm: np.ndarray, cfg: Fourier2DEmitterConfig) -> Dict[str, Any]:
    actual_feature_m = np.asarray(local_feature_mm, dtype=np.float64) * 1.0e-3
    feature_m = np.maximum(actual_feature_m, 1.0e-9)
    gamma = np.asarray(tungsten_evaporation_flux_kg_m2_s(temp_k), dtype=np.float64)
    loss_speed_m_s = gamma / TUNGSTEN_DENSITY_KG_M3
    local_life_s = 0.20 * feature_m / np.maximum(loss_speed_m_s, 1.0e-300)
    life_s = float(np.clip(np.min(local_life_s), 1.0e-12, 1.0e30))
    return {
        "evaporation_kg_m2_s": gamma,
        "evaporation_peak_kg_m2_s": float(np.max(gamma)),
        "loss_speed_peak_m_s": float(np.max(loss_speed_m_s)),
        "local_life_s": local_life_s,
        "life_s": life_s,
        "life_h": life_s / 3600.0,
        "failure_feature_mm": float(local_feature_mm[int(np.argmin(local_life_s))]) if local_life_s.size else float("nan"),
    }


def evaluate_candidate(
    candidate: Fourier2DCandidate,
    voltage_v: float,
    cfg: Fourier2DEmitterConfig,
    baseline_metrics: Dict[str, float] | None = None,
    same_voltage_baseline_metrics: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    boundary = build_boundary(candidate, cfg)
    geom = geometry_terms(boundary, candidate, cfg)
    applied_voltage_v, thermal, voltage_info = resolve_voltage_for_target_temperature(geom, voltage_v, cfg)
    life = evaporation_life_metrics(thermal["temperature_k"], geom["local_feature_mm"], cfg)

    volume_ratio = geom["volume_mm3"] / max(cfg.target_volume_mm3, 1.0e-30)
    outer_ok = geom["max_outer_diameter_mm"] <= cfg.max_outer_diameter_mm + 1.0e-9
    temp_ok = thermal["max_temp_c"] < cfg.max_temp_c
    temp_band_ok = abs(float(thermal["max_temp_c"]) - cfg.target_max_temp_c) <= cfg.target_temp_tolerance_c
    feature_ok = geom["min_feature_mm"] >= cfg.min_resolvable_feature_mm - 1.0e-9
    boundary_ok = geom["min_boundary_radius_mm"] >= cfg.min_boundary_radius_mm - 1.0e-9
    visibility_ok = geom["average_visibility_proxy"] >= cfg.min_average_visibility - 1.0e-9
    volume_ok = abs(volume_ratio - 1.0) <= 5.0e-3

    baseline = baseline_metrics or {}
    same_voltage_baseline = same_voltage_baseline_metrics or baseline
    life_ratio = life["life_s"] / max(float(baseline.get("life_s", life["life_s"])), 1.0e-300)
    radiation_ratio = thermal["radiation_0_3um_w"] / max(float(baseline.get("radiation_0_3um_w", thermal["radiation_0_3um_w"])), 1.0e-300)
    total_radiation_ratio = thermal["radiation_total_w"] / max(float(baseline.get("radiation_total_w", thermal["radiation_total_w"])), 1.0e-300)
    eta_ratio = thermal["eta_0_3um"] / max(float(baseline.get("eta_0_3um", thermal["eta_0_3um"])), 1.0e-300)
    lifecycle_avg_0_3um_w = 0.5 * (thermal["radiation_0_3um_w"] + thermal["eta_0_3um"] * thermal["joule_power_w"])
    baseline_lifecycle = float(baseline.get("lifecycle_avg_0_3um_w", lifecycle_avg_0_3um_w))
    lifecycle_ratio = lifecycle_avg_0_3um_w / max(baseline_lifecycle, 1.0e-300)
    same_voltage_life_ratio = life["life_s"] / max(float(same_voltage_baseline.get("life_s", life["life_s"])), 1.0e-300)
    same_voltage_radiation_ratio = thermal["radiation_0_3um_w"] / max(float(same_voltage_baseline.get("radiation_0_3um_w", thermal["radiation_0_3um_w"])), 1.0e-300)
    same_voltage_total_radiation_ratio = thermal["radiation_total_w"] / max(float(same_voltage_baseline.get("radiation_total_w", thermal["radiation_total_w"])), 1.0e-300)
    same_voltage_eta_ratio = thermal["eta_0_3um"] / max(float(same_voltage_baseline.get("eta_0_3um", thermal["eta_0_3um"])), 1.0e-300)
    same_voltage_lifecycle = float(same_voltage_baseline.get("lifecycle_avg_0_3um_w", lifecycle_avg_0_3um_w))
    same_voltage_lifecycle_ratio = lifecycle_avg_0_3um_w / max(same_voltage_lifecycle, 1.0e-300)

    life_ok = life_ratio >= cfg.min_life_ratio_full_score
    hard_gate = bool(temp_ok and temp_band_ok and life_ok and volume_ok and feature_ok and boundary_ok and visibility_ok and outer_ok)
    shortwave = float(thermal["radiation_0_3um_w"])
    temperature_excess_c = max(float(thermal["max_temp_c"]) - cfg.max_temp_c, 0.0)
    life_ratio_deficit = max(cfg.min_life_ratio_full_score - life_ratio, 0.0)
    volume_abs_error = abs(volume_ratio - 1.0)
    volume_gate_excess = max(volume_abs_error - 5.0e-3, 0.0)
    feature_deficit_mm = max(cfg.min_resolvable_feature_mm - float(geom["min_feature_mm"]), 0.0)
    boundary_radius_deficit_mm = max(cfg.min_boundary_radius_mm - float(geom["min_boundary_radius_mm"]), 0.0)
    outer_diameter_excess_mm = max(float(geom["max_outer_diameter_mm"]) - cfg.max_outer_diameter_mm, 0.0)
    visibility_deficit = max(cfg.min_average_visibility - float(geom["average_visibility_proxy"]), 0.0)
    target_temp_abs_error_c = abs(float(thermal["max_temp_c"]) - cfg.target_max_temp_c)
    target_temp_band_excess_c = max(target_temp_abs_error_c - cfg.target_temp_tolerance_c, 0.0)
    voltage_anchor_50_60_ok = cfg.target_voltage_min_v <= applied_voltage_v <= cfg.target_voltage_max_v
    constraint_violation = (
        temperature_excess_c / max(cfg.max_temp_c, 1.0)
        + target_temp_band_excess_c / max(cfg.target_temp_tolerance_c, 1.0)
        + 4.0 * life_ratio_deficit / max(cfg.min_life_ratio_full_score, 1.0e-12)
        + 4.0 * volume_gate_excess / 5.0e-3
        + 3.0 * feature_deficit_mm / max(cfg.min_resolvable_feature_mm, 1.0e-12)
        + 3.0 * boundary_radius_deficit_mm / max(cfg.min_boundary_radius_mm, 1.0e-12)
        + 2.0 * visibility_deficit / max(cfg.min_average_visibility, 1.0e-12)
        + outer_diameter_excess_mm / max(cfg.max_outer_diameter_mm, 1.0e-12)
    )
    objective_score = shortwave
    objective_score += 160.0 * min(max(radiation_ratio, 0.0), 3.0)
    objective_score += 120.0 * min(max(life_ratio, 0.0), 2.0)
    objective_score += 60.0 * min(max(thermal["eta_0_3um"], 0.0), 1.0)
    objective_score += 40.0 * min(max(lifecycle_ratio, 0.0), 2.0)
    objective_score += 35.0 * math.exp(-0.5 * (target_temp_abs_error_c / max(cfg.target_temp_tolerance_c, 1.0)) ** 2)
    objective_score += 20.0 * min(max(float(geom["average_visibility_proxy"]), 0.0), 1.0)
    objective_score += 0.4 * min(max(applied_voltage_v, 0.0), cfg.voltage_cap_v)
    score = objective_score + (1.0e6 if hard_gate else 0.0) - 1.0e6 * constraint_violation

    z = np.asarray(geom["z_mm"], dtype=np.float64)
    out = {
        "candidate": candidate.to_dict(),
        "requested_voltage_v": float(voltage_v),
        "voltage_v": float(applied_voltage_v),
        "applied_voltage_v": float(applied_voltage_v),
        "auto_voltage_search": float(bool(voltage_info.get("auto_voltage_search", False))),
        "voltage_capped_by_limit": float(bool(voltage_info.get("voltage_capped_by_limit", False))),
        "voltage_search_status": str(voltage_info.get("voltage_search_status", "")),
        "voltage_target_error_c": float(voltage_info.get("voltage_target_error_c", thermal["max_temp_c"] - cfg.target_max_temp_c)),
        "target_temp_abs_error_c": float(target_temp_abs_error_c),
        "voltage_anchor_50_60_ok": float(voltage_anchor_50_60_ok),
        "body_scale_mm": float(boundary["body_scale_mm"]),
        "volume_mm3": float(geom["volume_mm3"]),
        "target_volume_mm3": float(cfg.target_volume_mm3),
        "volume_ratio": float(volume_ratio),
        "surface_area_mm2": float(geom["surface_area_mm2"]),
        "visible_area_mm2": float(geom["visible_area_mm2"]),
        "surface_area_ratio_vs_cylinder": float(geom["surface_area_mm2"] / max(cfg.initial_side_area_mm2, 1.0e-30)),
        "visible_area_ratio_vs_cylinder": float(geom["visible_area_mm2"] / max(cfg.initial_side_area_mm2, 1.0e-30)),
        "average_visibility_proxy": float(geom["average_visibility_proxy"]),
        "self_shadowing_loss_fraction": float(geom["self_shadowing_loss_fraction"]),
        "min_boundary_radius_mm": float(geom["min_boundary_radius_mm"]),
        "max_boundary_radius_mm": float(geom["max_boundary_radius_mm"]),
        "max_outer_diameter_mm": float(geom["max_outer_diameter_mm"]),
        "min_feature_mm": float(geom["min_feature_mm"]),
        "max_theta_order_active": float(geom["max_theta_order_active"]),
        "resistance_ohm": float(thermal["resistance_ohm"]),
        "current_a": float(thermal["current_a"]),
        "joule_power_w": float(thermal["joule_power_w"]),
        "radiation_total_w": float(thermal["radiation_total_w"]),
        "radiation_0_3um_w": shortwave,
        "eta_0_3um": float(thermal["eta_0_3um"]),
        "lifecycle_avg_0_3um_w": float(lifecycle_avg_0_3um_w),
        "temperature_max_c": float(thermal["max_temp_c"]),
        "temperature_mean_area_weighted_c": float(thermal["mean_temp_area_weighted_c"]),
        "surface_temp_sigma_c": float(thermal["surface_temp_sigma_c"]),
        "life_s": float(life["life_s"]),
        "life_h": float(life["life_h"]),
        "failure_feature_mm": float(life["failure_feature_mm"]),
        "evaporation_peak_kg_m2_s": float(life["evaporation_peak_kg_m2_s"]),
        "radiation_ratio_vs_initial_safe_baseline": float(radiation_ratio),
        "total_radiation_ratio_vs_initial_safe_baseline": float(total_radiation_ratio),
        "lifecycle_radiation_ratio_vs_initial_safe_baseline": float(lifecycle_ratio),
        "eta_ratio_vs_initial_safe_baseline": float(eta_ratio),
        "life_ratio_vs_initial_safe_baseline": float(life_ratio),
        "radiation_ratio_vs_initial_same_voltage": float(same_voltage_radiation_ratio),
        "total_radiation_ratio_vs_initial_same_voltage": float(same_voltage_total_radiation_ratio),
        "lifecycle_radiation_ratio_vs_initial_same_voltage": float(same_voltage_lifecycle_ratio),
        "eta_ratio_vs_initial_same_voltage": float(same_voltage_eta_ratio),
        "life_ratio_vs_initial_same_voltage": float(same_voltage_life_ratio),
        "temperature_ok": float(temp_ok),
        "life_50pct_ok": float(life_ok),
        "target_temp_band_ok": float(temp_band_ok),
        "volume_ok": float(volume_ok),
        "feature_ok": float(feature_ok),
        "boundary_radius_ok": float(boundary_ok),
        "visibility_ok": float(visibility_ok),
        "outer_diameter_ok": float(outer_ok),
        "hard_gate_passed": float(hard_gate),
        "constraint_violation_score": float(constraint_violation),
        "objective_score": float(objective_score),
        "temperature_excess_c": float(temperature_excess_c),
        "life_ratio_deficit": float(life_ratio_deficit),
        "volume_abs_error": float(volume_abs_error),
        "volume_gate_excess": float(volume_gate_excess),
        "feature_deficit_mm": float(feature_deficit_mm),
        "boundary_radius_deficit_mm": float(boundary_radius_deficit_mm),
        "outer_diameter_excess_mm": float(outer_diameter_excess_mm),
        "visibility_deficit": float(visibility_deficit),
        "target_temp_band_excess_c": float(target_temp_band_excess_c),
        "score": float(score),
        "z_mm": z,
        "equiv_radius_mm": np.asarray(geom["equiv_radius_mm"], dtype=np.float64),
        "min_radius_by_z_mm": np.min(np.asarray(geom["r_mm"], dtype=np.float64), axis=1),
        "max_radius_by_z_mm": np.max(np.asarray(geom["r_mm"], dtype=np.float64), axis=1),
        "local_feature_mm": np.asarray(geom["local_feature_mm"], dtype=np.float64),
        "visible_line_mm": np.asarray(geom["visible_line_mm"], dtype=np.float64),
        "surface_line_mm": np.asarray(geom["surface_line_mm"], dtype=np.float64),
        "temperature_c": np.asarray(thermal["temperature_c"], dtype=np.float64),
        "local_life_s": np.asarray(life["local_life_s"], dtype=np.float64),
        "boundary_r_mm": np.asarray(geom["r_mm"], dtype=np.float64),
        "theta_rad": np.asarray(geom["theta_rad"], dtype=np.float64),
    }
    return out


# ---------------------------------------------------------------------------
# Candidate generation and scan
# ---------------------------------------------------------------------------


def cylinder_candidate() -> Fourier2DCandidate:
    return Fourier2DCandidate(axial_coeffs=(0.0,), name="initial_cylinder")


def _trim_coeffs(coeffs: Sequence[float], max_order: int) -> Tuple[float, ...]:
    limit = max(int(max_order), 1)
    return tuple(float(x) for x in coeffs[:limit])



def _scaled_coeffs(coeffs_mm: Sequence[float], cfg: Fourier2DEmitterConfig, scale: float = 1.0) -> Tuple[float, ...]:
    denom = max(float(cfg.initial_radius_mm), 1.0e-12)
    return _trim_coeffs([float(scale) * float(x) / denom for x in coeffs_mm], cfg.max_axial_fourier_order)



def structured_candidates(cfg: Fourier2DEmitterConfig) -> List[Fourier2DCandidate]:
    rows: List[Fourier2DCandidate] = [cylinder_candidate()]
    idx = 0

    # 历史 v1.8 输出的电压锚点方向：能把自动安全电压推到 50--100 V，
    # 但通常依赖 0.002--0.003 mm 级 neck。这里作为诊断方向慢慢升阶，
    # 默认硬门槛仍用 0.1 mm，因此这类候选大多会被如实标记为不可制造/寿命失败。
    maximin_order5_mm = (0.6672148034259657, 0.18802844534295296, 0.03461240091090061, -1.8993349832858748, -0.3286913750544788)
    frontier_order10_mm = (0.6995950823705357, 0.18754095047379066, 0.03083622328302394, -1.8862143068851815, -0.3407214573715987, 0.010125482585268767, -0.0002770516110738552, -0.004111860410806274, 0.0, 0.0)

    axial_sets: List[Tuple[str, Tuple[float, ...]]] = [
        ("safe_o1_a004", (0.04,)),
        ("safe_o1_a008", (0.08,)),
        ("safe_o2_a012", (0.12, -0.02)),
        ("safe_o3_a018", (0.18, -0.035, 0.012)),
        ("safe_o4_a026", (0.26, -0.055, 0.020, -0.010)),
        ("safe_o5_a034", (0.34, -0.075, 0.030, -0.018, 0.010)),
        ("a1_neck_045", (0.45,)),
        ("a1_neck_060", (0.60,)),
        ("a1_neck_075", (0.75,)),
        ("a1_neck_088", (0.88,)),
        ("a1_neck_096", (0.96,)),
        ("a1_micro_anchor_0990", (0.9900,)),
        ("a1_micro_anchor_0995", (0.9950,)),
        ("a1_micro_anchor_0998", (0.9980,)),
        ("a1_micro_anchor_0999", (0.9990,)),
        ("a1_micro_anchor_09995", (0.9995,)),
        ("a1_a2_neck", (0.82, 0.14)),
        ("a1_a2_a3_neck", (0.88, 0.16, -0.05)),
        ("hist_maximin_o5_025", _scaled_coeffs(maximin_order5_mm, cfg, 0.25)),
        ("hist_maximin_o5_050", _scaled_coeffs(maximin_order5_mm, cfg, 0.50)),
        ("hist_maximin_o5_075", _scaled_coeffs(maximin_order5_mm, cfg, 0.75)),
        ("hist_maximin_o5_100", _scaled_coeffs(maximin_order5_mm, cfg, 1.00)),
        ("hist_frontier_o10_050", _scaled_coeffs(frontier_order10_mm, cfg, 0.50)),
        ("hist_frontier_o10_075", _scaled_coeffs(frontier_order10_mm, cfg, 0.75)),
        ("hist_frontier_o10_100", _scaled_coeffs(frontier_order10_mm, cfg, 1.00)),
    ]

    ripple_sets = [
        (0, 0.00, 0, 0.00, 0.00, 0.00, "axisym"),
        (3, 0.04, 0, 0.00, 0.12, 0.10, "tri_low"),
        (4, 0.06, 8, 0.010, 0.16, 0.14, "quad_bal"),
        (5, 0.07, 10, 0.012, 0.18, 0.16, "penta_bal"),
        (6, 0.08, 12, 0.014, 0.18, 0.18, "hex_bal"),
        (8, 0.06, 16, 0.010, 0.12, 0.12, "fine_low_shadow"),
        (10, 0.045, 20, 0.006, 0.08, 0.08, "fine_tiny"),
    ]

    for axial_name, coeffs in axial_sets:
        for order1, amp1, order2, amp2, bias, twist, ripple_name in ripple_sets:
            if order1 > cfg.max_theta_fourier_order or order2 > cfg.max_theta_fourier_order:
                continue
            neck_like = "neck" in axial_name or "hist_" in axial_name
            if neck_like and ripple_name not in {"axisym", "tri_low", "quad_bal"}:
                continue
            rows.append(
                Fourier2DCandidate(
                    axial_coeffs=_trim_coeffs(coeffs, cfg.max_axial_fourier_order),
                    theta_order_1=order1,
                    theta_amp_1=amp1,
                    theta_order_2=order2,
                    theta_amp_2=amp2,
                    theta_phase_twist=twist,
                    theta_axial_bias=bias,
                    name=f"structured_{idx:04d}_{axial_name}_{ripple_name}",
                )
            )
            idx += 1
    return rows



def random_candidates(cfg: Fourier2DEmitterConfig, count: int, seed: int) -> List[Fourier2DCandidate]:
    rng = np.random.default_rng(int(seed))
    rows: List[Fourier2DCandidate] = []
    theta_orders = np.asarray([0, 3, 4, 5, 6, 8, 10, 12, 16, 20], dtype=int)
    theta_orders = theta_orders[theta_orders <= int(cfg.max_theta_fourier_order)]
    historical_dirs = [
        np.asarray(_scaled_coeffs((0.6672148034259657, 0.18802844534295296, 0.03461240091090061, -1.8993349832858748, -0.3286913750544788), cfg, 1.0), dtype=np.float64),
        np.asarray(_scaled_coeffs((0.6995950823705357, 0.18754095047379066, 0.03083622328302394, -1.8862143068851815, -0.3407214573715987, 0.010125482585268767, -0.0002770516110738552, -0.004111860410806274, 0.0, 0.0), cfg, 1.0), dtype=np.float64),
    ]
    for i in range(max(int(count), 0)):
        mode = float(rng.random())
        if mode < 0.55:
            order = int(rng.integers(1, max(cfg.max_axial_fourier_order, 2) + 1))
            coeffs = [float(rng.uniform(0.02, 0.38))]
            for n in range(2, order + 1):
                coeffs.append(float(rng.normal(0.0, 0.055 / math.sqrt(n))))
        elif mode < 0.86:
            order = int(rng.integers(2, max(cfg.max_axial_fourier_order, 3) + 1))
            a1_upper = 0.9995 if rng.random() < 0.20 else 0.94
            coeffs = [float(rng.uniform(0.42, a1_upper)), float(rng.uniform(0.02, 0.18))]
            for n in range(3, order + 1):
                mean = -0.30 if n == 4 else 0.0
                sigma = 0.12 / math.sqrt(n)
                coeffs.append(float(rng.normal(mean, sigma)))
        else:
            base = historical_dirs[int(rng.integers(0, len(historical_dirs)))]
            scale = float(rng.uniform(0.45, 1.06))
            noise = rng.normal(0.0, 0.018, size=base.size)
            coeffs = [float(x) for x in scale * base + noise]

        order1 = int(rng.choice(theta_orders))
        order2 = 0
        if order1 > 0 and rng.random() < 0.45:
            order2 = int(min(cfg.max_theta_fourier_order, order1 * 2 if rng.random() < 0.70 else order1 + 2))
        if order1 <= 0:
            amp1 = 0.0
        else:
            amp_limit = min(0.16, 0.58 / max(float(order1), 1.0))
            amp1 = float(rng.uniform(0.01, amp_limit))
        amp2 = 0.0 if order2 <= 0 else float(rng.uniform(-0.20 * amp1, 0.20 * amp1))
        rows.append(
            Fourier2DCandidate(
                axial_coeffs=_trim_coeffs(coeffs, cfg.max_axial_fourier_order),
                theta_order_1=order1,
                theta_amp_1=amp1,
                theta_order_2=order2,
                theta_amp_2=amp2,
                theta_phase_twist=float(rng.uniform(-0.35, 0.35)),
                theta_axial_bias=float(rng.uniform(-0.04, 0.28)),
                name=f"random_{i:05d}",
            )
        )
    return rows

def metric_scalar(row: Dict[str, Any], key: str, default: float = float("nan")) -> float:
    value = row.get(key, default)
    try:
        return float(value)
    except Exception:
        return float(default)


def compact_metrics(row: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "candidate",
        "requested_voltage_v",
        "voltage_v",
        "applied_voltage_v",
        "fixed_maximin_voltage_v",
        "fixed_maximin_axial_order",
        "fixed_maximin_theta_variant",
        "fixed_maximin_generation_stage",
        "fixed_maximin_temperature_band_ok",
        "fixed_maximin_target_ok",
        "fixed_maximin_life50_ok",
        "fixed_maximin_manufacturable_0p1mm_ok",
        "fixed_maximin_scoring_ready_ok",
        "auto_voltage_search",
        "voltage_capped_by_limit",
        "voltage_search_status",
        "voltage_target_error_c",
        "target_temp_abs_error_c",
        "target_temp_band_ok",
        "voltage_anchor_50_60_ok",
        "score",
        "objective_score",
        "constraint_violation_score",
        "hard_gate_passed",
        "radiation_0_3um_w",
        "radiation_total_w",
        "eta_0_3um",
        "lifecycle_avg_0_3um_w",
        "radiation_ratio_vs_initial_safe_baseline",
        "lifecycle_radiation_ratio_vs_initial_safe_baseline",
        "life_ratio_vs_initial_safe_baseline",
        "radiation_ratio_vs_initial_same_voltage",
        "total_radiation_ratio_vs_initial_same_voltage",
        "lifecycle_radiation_ratio_vs_initial_same_voltage",
        "eta_ratio_vs_initial_same_voltage",
        "life_ratio_vs_initial_same_voltage",
        "temperature_max_c",
        "temperature_mean_area_weighted_c",
        "surface_temp_sigma_c",
        "life_h",
        "resistance_ohm",
        "current_a",
        "joule_power_w",
        "surface_area_ratio_vs_cylinder",
        "visible_area_ratio_vs_cylinder",
        "average_visibility_proxy",
        "self_shadowing_loss_fraction",
        "min_boundary_radius_mm",
        "min_feature_mm",
        "max_outer_diameter_mm",
        "volume_ratio",
        "volume_abs_error",
        "temperature_excess_c",
        "target_temp_band_excess_c",
        "life_ratio_deficit",
        "feature_deficit_mm",
        "boundary_radius_deficit_mm",
        "visibility_deficit",
        "failure_feature_mm",
        "max_theta_order_active",
    ]
    return {key: json_safe(row[key]) for key in keys if key in row}


def evaluate_baselines(cfg: Fourier2DEmitterConfig, voltages: Sequence[float]) -> Dict[float, Dict[str, Any]]:
    base = cylinder_candidate()
    baselines: Dict[float, Dict[str, Any]] = {}
    for voltage in voltages:
        row = evaluate_candidate(base, float(voltage), cfg, baseline_metrics=None)
        if float(voltage) <= 0.0:
            row["candidate"]["name"] = "initial_cylinder_auto_safe_baseline"
        else:
            row["candidate"]["name"] = "initial_cylinder_fixed_voltage_baseline"
        baselines[float(voltage)] = row
    return baselines

def baseline_voltage_diagnostics(cfg: Fourier2DEmitterConfig, baselines: Dict[float, Dict[str, Any]], voltages: Sequence[float]) -> List[Dict[str, Any]]:
    diagnostics: List[Dict[str, Any]] = []
    for voltage in voltages:
        row = baselines[float(voltage)]
        requested = float(voltage)
        applied = metric_scalar(row, "applied_voltage_v")
        temp_c = metric_scalar(row, "temperature_max_c")
        hard = metric_scalar(row, "hard_gate_passed", 0.0) >= 0.5
        if requested <= 0.0:
            note = "initial cylinder auto-safe operating point; this is only the baseline for ratios, not a same-voltage constraint on optimized candidates"
        elif temp_c >= cfg.max_temp_c:
            note = "initial cylinder exceeds 3000C in this proxy; fixed voltage is infeasible unless a higher-fidelity solver proves otherwise"
            if requested >= 10.0:
                note += "; 50-60V needs a much higher resistance Fourier neck path, so the anchor diagnostic separately reports its minimum-radius/life cost"
        elif not hard:
            note = "initial cylinder is below temperature cap but fails at least one non-temperature hard gate in this proxy"
        else:
            note = "initial cylinder fixed-voltage baseline is physically closed in this proxy; candidate ranking still uses feasible-first 0-3um radiation"
        diagnostics.append(
            {
                "requested_voltage_v": requested,
                "applied_voltage_v": applied,
                "auto_voltage_search": bool(metric_scalar(row, "auto_voltage_search", 0.0) >= 0.5),
                "baseline_temperature_max_c": temp_c,
                "baseline_target_temp_abs_error_c": metric_scalar(row, "target_temp_abs_error_c"),
                "baseline_hard_gate_passed": bool(hard),
                "baseline_radiation_0_3um_w": metric_scalar(row, "radiation_0_3um_w"),
                "baseline_life_h": metric_scalar(row, "life_h"),
                "note": note,
            }
        )
    return diagnostics



def voltage_band_distance(voltage_v: float, cfg: Fourier2DEmitterConfig) -> float:
    return max(cfg.target_voltage_min_v - float(voltage_v), float(voltage_v) - cfg.target_voltage_max_v, 0.0)



def historical_voltage_anchor_reference() -> Dict[str, Any]:
    """Old v1.8 Fourier anchor facts kept as immutable diagnostic context."""
    return {
        "source": "codex coding/outputs_v1_8 voltage-anchor summaries",
        "meaning": "these old one-dimensional Fourier anchors explain how 50-100V was reached: by very small neck radii and therefore unacceptable life/current-density concentration",
        "a1_only_50_60v_anchor": {
            "applied_voltage_v": 61.68636389747605,
            "target_max_temp_c": 2945.350226158224,
            "min_radius_mm": 0.002,
            "max_radius_mm": 4.0628,
            "resistance_ohm": 24.8386,
            "net_radiation_w": 115.218,
            "radiation_ratio": 0.2526,
            "life_ratio": 0.0007956,
            "final_gate_passed": False,
        },
        "a1_a2_high_voltage_anchor": {
            "applied_voltage_v": 87.62770128521264,
            "target_max_temp_c": 2944.779,
            "min_radius_mm": 0.002,
            "max_radius_mm": 4.72847,
            "resistance_ohm": 39.5107,
            "net_radiation_w": 144.772,
            "radiation_ratio": 0.317,
            "life_ratio": 0.000818,
            "final_gate_passed": False,
        },
        "order10_frontier_anchor": {
            "applied_voltage_v": 98.37925061010557,
            "target_max_temp_c": 2944.785823858701,
            "min_radius_mm": 0.0030299172805081024,
            "near_floor_length_mm": 1.9148936170212767,
            "local_minima_count": 5,
            "resistance_ohm": 30.02578589819704,
            "radiation_ratio": 0.5431073266738836,
            "life_ratio": 0.0013574492143785723,
            "anchor_reaches_target": True,
        },
        "order20_frontier_final_anchor": {
            "applied_voltage_v": 100.0,
            "raw_estimated_voltage_v": 100.49611064226085,
            "target_max_temp_c": 2939.7415701834025,
            "min_radius_mm": 0.003455574862097591,
            "near_floor_length_mm": 3.1914893617021276,
            "local_minima_count": 4,
            "resistance_ohm": 54.4836050697009,
            "radiation_ratio": 0.24057212502264028,
            "life_ratio": 0.0014545974492722875,
            "anchor_reaches_target": True,
        },
        "order5_maximin_radius_anchor": {
            "applied_voltage_v": 100.0,
            "target_max_temp_c": 2944.7786541170185,
            "min_radius_mm": 0.002883953238886626,
            "max_radius_mm": 4.653785923001218,
            "near_min_length_mm": 1.9148936170212767,
            "resistance_ohm": 31.64560153589938,
            "net_radiation_w": 242.4738275639482,
            "radiation_ratio": 0.5315375356936961,
            "life_ratio": 0.0011536682956213423,
            "final_gate_passed": False,
        },
    }



def run_voltage_anchor_diagnostic(cfg: Fourier2DEmitterConfig, samples: int | None = None) -> Dict[str, Any]:
    anchor_min = max(float(cfg.anchor_min_boundary_radius_mm), 1.0e-6)
    anchor_cfg = Fourier2DEmitterConfig(
        **{
            **asdict(cfg),
            "min_boundary_radius_mm": anchor_min,
            "min_resolvable_feature_mm": anchor_min,
            "voltage_candidates_v": (0.0,),
            "random_samples": int(cfg.anchor_diagnostic_random_samples if samples is None else samples),
        }
    )
    baseline = evaluate_candidate(cylinder_candidate(), 0.0, anchor_cfg, baseline_metrics=None)
    baseline["candidate"]["name"] = "anchor_relaxed_initial_cylinder_auto_safe_baseline"
    anchor_structured = structured_candidates(anchor_cfg)
    if anchor_cfg.structured_candidate_limit > 0:
        anchor_structured = anchor_structured[: int(anchor_cfg.structured_candidate_limit)]
    candidates = anchor_structured + random_candidates(anchor_cfg, anchor_cfg.random_samples, anchor_cfg.rng_seed + 7919)
    rows = [evaluate_candidate(cand, 0.0, anchor_cfg, baseline) for cand in candidates]

    in_band = [
        row
        for row in rows
        if voltage_band_distance(metric_scalar(row, "applied_voltage_v"), cfg) <= 1.0e-9
        and metric_scalar(row, "target_temp_band_ok", 0.0) >= 0.5
        and metric_scalar(row, "temperature_ok", 0.0) >= 0.5
    ]
    manufacturable = [
        row
        for row in rows
        if metric_scalar(row, "min_boundary_radius_mm") >= cfg.min_boundary_radius_mm - 1.0e-9
        and metric_scalar(row, "min_feature_mm") >= cfg.min_resolvable_feature_mm - 1.0e-9
        and metric_scalar(row, "target_temp_band_ok", 0.0) >= 0.5
        and metric_scalar(row, "temperature_ok", 0.0) >= 0.5
    ]
    closest = min(
        rows,
        key=lambda r: (
            voltage_band_distance(metric_scalar(r, "applied_voltage_v"), cfg),
            metric_scalar(r, "target_temp_abs_error_c", 1.0e99),
            -metric_scalar(r, "min_boundary_radius_mm", -1.0e99),
        ),
    )
    best_in_band = None
    if in_band:
        best_in_band = max(
            in_band,
            key=lambda r: (
                metric_scalar(r, "min_boundary_radius_mm"),
                metric_scalar(r, "min_feature_mm"),
                metric_scalar(r, "life_ratio_vs_initial_safe_baseline"),
                metric_scalar(r, "radiation_0_3um_w"),
            ),
        )
    best_manufacturable = None
    if manufacturable:
        best_manufacturable = max(
            manufacturable,
            key=lambda r: (
                metric_scalar(r, "applied_voltage_v"),
                metric_scalar(r, "radiation_0_3um_w"),
                metric_scalar(r, "life_ratio_vs_initial_safe_baseline"),
            ),
        )
    top_anchor_rows = sorted(
        rows,
        key=lambda r: (
            -voltage_band_distance(metric_scalar(r, "applied_voltage_v"), cfg),
            metric_scalar(r, "min_boundary_radius_mm"),
            metric_scalar(r, "radiation_0_3um_w"),
        ),
        reverse=True,
    )[:12]
    return {
        "purpose": "relaxed-min-radius auto-voltage search to expose the 50-60V Fourier neck tradeoff without changing the main 0.1mm manufacturable gate",
        "historical_reference": historical_voltage_anchor_reference(),
        "target_voltage_band_v": [float(cfg.target_voltage_min_v), float(cfg.target_voltage_max_v)],
        "target_temperature_c": float(cfg.target_max_temp_c),
        "target_temperature_tolerance_c": float(cfg.target_temp_tolerance_c),
        "relaxed_min_boundary_radius_mm": anchor_min,
        "candidate_count": len(candidates),
        "evaluation_count": len(rows),
        "in_50_60v_band_count": len(in_band),
        "manufacturable_0p1mm_candidate_count": len(manufacturable),
        "closest_to_50_60v_band": compact_metrics(closest),
        "best_50_60v_by_maximin_radius": compact_metrics(best_in_band) if best_in_band is not None else None,
        "best_manufacturable_0p1mm_by_voltage": compact_metrics(best_manufacturable) if best_manufacturable is not None else None,
        "top_anchor_candidates": [compact_metrics(row) for row in top_anchor_rows],
        "interpretation": "if the best 50-60V row has min radius far below 0.1mm or life ratio far below 0.5, the voltage anchor is only a diagnostic direction, not a final manufacturable design",
    }



def run_scan(cfg: Fourier2DEmitterConfig, samples: int | None = None, voltages: Sequence[float] | None = None) -> Dict[str, Any]:
    scan_voltages = tuple(float(v) for v in (voltages if voltages is not None else cfg.voltage_candidates_v))
    baselines = evaluate_baselines(cfg, scan_voltages)
    voltage_diagnostics = baseline_voltage_diagnostics(cfg, baselines, scan_voltages)
    structured = structured_candidates(cfg)
    if cfg.structured_candidate_limit > 0:
        structured = structured[: int(cfg.structured_candidate_limit)]
    candidates = structured + random_candidates(cfg, int(cfg.random_samples if samples is None else samples), cfg.rng_seed)
    rows: List[Dict[str, Any]] = []
    for cand in candidates:
        for voltage in scan_voltages:
            baseline = baselines[float(voltage)]
            rows.append(evaluate_candidate(cand, float(voltage), cfg, baseline))

    hard = [row for row in rows if bool(metric_scalar(row, "hard_gate_passed", 0.0) >= 0.5)]
    if hard:
        best = max(hard, key=lambda r: (metric_scalar(r, "radiation_0_3um_w"), metric_scalar(r, "score")))
        selection_reason = "selected_highest_0_3um_net_radiation_among_life50_target2940_temp_volume_feature_visibility_passed_candidates"
    else:
        best = max(rows, key=lambda r: (-metric_scalar(r, "constraint_violation_score", 1.0e99), metric_scalar(r, "score")))
        selection_reason = "no_hard_gate_candidate_found_selected_lowest_constraint_violation_for_diagnosis"
    rows_sorted = sorted(
        rows,
        key=lambda r: (
            metric_scalar(r, "hard_gate_passed", 0.0),
            -metric_scalar(r, "constraint_violation_score", 1.0e99),
            metric_scalar(r, "radiation_0_3um_w"),
            metric_scalar(r, "score"),
        ),
        reverse=True,
    )
    anchor_diagnostic = run_voltage_anchor_diagnostic(cfg, cfg.anchor_diagnostic_random_samples)
    return {
        "config": asdict(cfg),
        "voltages_v": list(scan_voltages),
        "baseline_by_voltage": {str(k): compact_metrics(v) for k, v in baselines.items()},
        "voltage_diagnostics": voltage_diagnostics,
        "voltage_anchor_diagnostic": anchor_diagnostic,
        "candidate_count": len(candidates),
        "evaluation_count": len(rows),
        "hard_gate_count": len(hard),
        "selection_reason": selection_reason,
        "best": best,
        "top_candidates": [compact_metrics(row) for row in rows_sorted[:20]],
        "all_rows": rows,
    }


# ---------------------------------------------------------------------------
# Fixed-voltage maximin-radius scan
# ---------------------------------------------------------------------------


LEGACY_ORDER20_FRONTIER_COEFFS_MM: Tuple[float, ...] = (
    2.0684916140075695,
    -0.46824750182576896,
    -0.8932254167579146,
    -0.20887982341809486,
    0.043473862906575754,
    0.012952366459893803,
    0.012176564704280517,
    0.0077118224050017215,
    0.0017269444043838276,
    0.00027266996414814903,
    -0.0010840143967581228,
    0.00014404922354485872,
)


def legacy_pure_fourier_b_mm(coeffs_mm: Sequence[float], cfg: Fourier2DEmitterConfig) -> float:
    coeffs = np.asarray(coeffs_mm, dtype=np.float64)
    radicand = float(cfg.initial_radius_mm) ** 2 - 0.5 * float(np.sum(coeffs * coeffs))
    return math.sqrt(max(radicand, 1.0e-12))


def legacy_mm_coeffs_to_shape_factor_coeffs(coeffs_mm: Sequence[float], cfg: Fourier2DEmitterConfig) -> Tuple[float, ...]:
    b_mm = legacy_pure_fourier_b_mm(coeffs_mm, cfg)
    return _trim_coeffs(tuple(float(x) / max(b_mm, 1.0e-12) for x in coeffs_mm), cfg.max_axial_fourier_order)


def _row_candidate_name(row: Dict[str, Any]) -> str:
    cand = row.get("candidate", {}) if isinstance(row.get("candidate"), dict) else {}
    return str(cand.get("name", ""))



def candidate_from_row(row: Dict[str, Any]) -> Fourier2DCandidate:
    cand = row.get("candidate", {}) if isinstance(row.get("candidate"), dict) else {}
    return Fourier2DCandidate(
        axial_coeffs=tuple(float(x) for x in cand.get("axial_coeffs", [])),
        theta_order_1=int(cand.get("theta_order_1", 0)),
        theta_amp_1=float(cand.get("theta_amp_1", 0.0)),
        theta_order_2=int(cand.get("theta_order_2", 0)),
        theta_amp_2=float(cand.get("theta_amp_2", 0.0)),
        theta_phase_twist=float(cand.get("theta_phase_twist", 0.0)),
        theta_axial_bias=float(cand.get("theta_axial_bias", 0.0)),
        name=str(cand.get("name", "candidate")),
    )



def _radius_label(radius_mm: float) -> str:
    return f"{float(radius_mm):.4g}".replace(".", "p").replace("-", "m")



def _pad_or_trim_direction(direction: Sequence[float], order: int) -> Tuple[float, ...]:
    limit = max(int(order), 1)
    vals = [float(x) for x in direction[:limit]]
    vals.extend([0.0] * (limit - len(vals)))
    max_abs = max((abs(x) for x in vals), default=0.0)
    if max_abs <= 1.0e-12:
        vals[0] = 1.0
        max_abs = 1.0
    return tuple(x / max_abs for x in vals)



def _direction_min_radius_mm(coeffs: Sequence[float], cfg: Fourier2DEmitterConfig) -> float:
    try:
        z, _theta = grids(cfg)
        u = z / max(cfg.height_mm, 1.0e-12)
        free = end_free_weight(z, cfg)
        axial = np.ones_like(z)
        for idx, coeff in enumerate(_trim_coeffs(coeffs, cfg.max_axial_fourier_order), start=1):
            axial += free * float(coeff) * np.cos(2.0 * math.pi * float(idx) * u)
        axial = np.maximum(axial, cfg.raw_axial_floor)
        fixed = 1.0 - free

        def volume_for_scale(scale_mm: float) -> float:
            r = fixed * cfg.initial_radius_mm + free * float(scale_mm) * axial
            return trapz(math.pi * r * r, z)

        lo = 0.0
        hi = max(cfg.initial_radius_mm * 2.0, 1.0)
        while volume_for_scale(hi) < cfg.target_volume_mm3 and hi < 100.0:
            hi *= 1.7
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if volume_for_scale(mid) < cfg.target_volume_mm3:
                lo = mid
            else:
                hi = mid
        scale = 0.5 * (lo + hi)
        r = fixed * cfg.initial_radius_mm + free * scale * axial
        return float(np.min(r))
    except Exception:
        return float("inf")



def _scale_direction_to_target_min_radius(
    direction: Sequence[float],
    target_radius_mm: float,
    cfg: Fourier2DEmitterConfig,
) -> Tuple[float, ...] | None:
    target = max(float(target_radius_mm), 1.0e-6)
    unit = np.asarray(_pad_or_trim_direction(direction, len(direction)), dtype=np.float64)
    lo = 0.0
    hi = 1.0
    min_hi = _direction_min_radius_mm(hi * unit, cfg)
    for _ in range(18):
        if min_hi <= target:
            break
        hi *= 1.45
        min_hi = _direction_min_radius_mm(hi * unit, cfg)
    if not math.isfinite(min_hi) or min_hi > target:
        return None
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        min_mid = _direction_min_radius_mm(mid * unit, cfg)
        if min_mid > target:
            lo = mid
        else:
            hi = mid
    coeffs = tuple(float(x) for x in hi * unit)
    if _direction_min_radius_mm(coeffs, cfg) > 1.08 * target + 1.0e-6:
        return None
    return _trim_coeffs(coeffs, cfg.max_axial_fourier_order)



def _add_unique_candidate(rows: List[Fourier2DCandidate], seen: set[str], cand: Fourier2DCandidate) -> None:
    if cand.name in seen:
        return
    seen.add(cand.name)
    rows.append(cand)



def fixed_voltage_seed_directions(cfg: Fourier2DEmitterConfig, order: int, rng: np.random.Generator) -> List[Tuple[str, Tuple[float, ...]]]:
    maximin_order5 = legacy_mm_coeffs_to_shape_factor_coeffs((0.6672148034259657, 0.18802844534295296, 0.03461240091090061, -1.8993349832858748, -0.3286913750544788), cfg)
    frontier_order10 = legacy_mm_coeffs_to_shape_factor_coeffs((0.6995950823705357, 0.18754095047379066, 0.03083622328302394, -1.8862143068851815, -0.3407214573715987, 0.010125482585268767, -0.0002770516110738552, -0.004111860410806274, 0.0, 0.0), cfg)
    high_order10_005 = legacy_mm_coeffs_to_shape_factor_coeffs((0.151754434405119, 0.6409789617436673, -0.4328888584272183, -0.44673733430287915, 0.5227210735654447, -0.5905269239599045, 0.5258520514059372, 0.8107753065665866, 0.06736708958558707, 0.6310340245125919), cfg)
    final_order20 = legacy_mm_coeffs_to_shape_factor_coeffs(LEGACY_ORDER20_FRONTIER_COEFFS_MM, cfg)
    seeds: List[Tuple[str, Sequence[float]]] = [
        ("a1_center_neck", (1.0,)),
        ("a1_a2_soft_neck", (0.88, 0.16)),
        ("o3_broad_valley", (1.0, -0.42, -0.38)),
        ("o4_compensated_valley", (0.95, 0.18, -0.16, -0.72)),
        ("o6_split_plateau", (0.72, 0.18, -0.10, -1.0, -0.20, 0.06)),
        ("hist_maximin_o5_mm_over_B", maximin_order5),
        ("hist_frontier_o10_mm_over_B", frontier_order10),
        ("hist_high_order10_r005_mm_over_B", high_order10_005),
        ("hist_final_order20_mm_over_B", final_order20),
    ]
    rows: List[Tuple[str, Tuple[float, ...]]] = []
    seen: set[Tuple[float, ...]] = set()
    for name, direction in seeds:
        if name == "hist_final_order20_mm_over_B":
            coeffs = _trim_coeffs(_pad_or_trim_direction(direction, order), order)
        else:
            coeffs = _pad_or_trim_direction(direction, order)
        key = tuple(round(x, 8) for x in coeffs)
        if key not in seen:
            seen.add(key)
            rows.append((name, coeffs))

    for i in range(max(int(cfg.fixed_maximin_directions_per_order), 0)):
        coeffs = [float(rng.uniform(0.45, 1.05))]
        for n in range(2, max(int(order), 1) + 1):
            coeffs.append(float(rng.normal(0.0, 0.30 / math.sqrt(n))))
        if order >= 4:
            coeffs[3] -= float(rng.uniform(0.20, 0.95))
        rows.append((f"randdir_{i:02d}", _pad_or_trim_direction(coeffs, order)))
    return rows



def fixed_voltage_maximin_candidates(cfg: Fourier2DEmitterConfig, random_count: int, seed: int) -> List[Fourier2DCandidate]:
    rows: List[Fourier2DCandidate] = []
    seen: set[str] = set()
    rng = np.random.default_rng(int(seed))
    orders = [int(o) for o in cfg.fixed_maximin_axial_orders if 1 <= int(o) <= int(cfg.max_axial_fourier_order)]
    if not orders:
        orders = [int(cfg.max_axial_fourier_order)]
    targets = [float(x) for x in cfg.fixed_maximin_radius_targets_mm]

    for order in orders:
        for direction_name, direction in fixed_voltage_seed_directions(cfg, order, rng):
            for target_radius in targets:
                coeffs = _scale_direction_to_target_min_radius(direction, target_radius, cfg)
                if coeffs is None:
                    continue
                name = f"fixedV_o{order:02d}_r{_radius_label(target_radius)}_{direction_name}_axisym"
                _add_unique_candidate(rows, seen, Fourier2DCandidate(axial_coeffs=coeffs, name=name))

    for i in range(max(int(random_count), 0)):
        order = int(rng.choice(orders))
        direction = [float(rng.uniform(0.40, 1.08))]
        for n in range(2, order + 1):
            direction.append(float(rng.normal(0.0, 0.34 / math.sqrt(n))))
        if order >= 4:
            direction[3] -= float(rng.uniform(0.25, 1.05))
        target_radius = float(rng.choice(targets))
        coeffs = _scale_direction_to_target_min_radius(direction, target_radius, cfg)
        if coeffs is None:
            continue
        name = f"fixedV_random_{i:04d}_o{order:02d}_r{_radius_label(target_radius)}_axisym"
        _add_unique_candidate(rows, seen, Fourier2DCandidate(axial_coeffs=coeffs, name=name))
    return rows



def _fixed_voltage_probe_for_coeffs(coeffs: Sequence[float], voltage: float, cfg: Fourier2DEmitterConfig) -> Tuple[float, float, float, float]:
    cand = Fourier2DCandidate(axial_coeffs=_trim_coeffs(coeffs, cfg.max_axial_fourier_order), name="_fixed_voltage_probe")
    try:
        boundary = build_boundary(cand, cfg)
        geom = geometry_terms(boundary, cand, cfg)
        thermal = solve_temperature_field(geom, float(voltage), cfg)
        return (
            float(thermal["max_temp_c"]),
            float(geom["min_boundary_radius_mm"]),
            float(thermal["resistance_ohm"]),
            float(geom["average_visibility_proxy"]),
        )
    except Exception:
        return float("inf"), 0.0, 0.0, 0.0


def _fixed_voltage_temp_for_coeffs(coeffs: Sequence[float], voltage: float, cfg: Fourier2DEmitterConfig) -> float:
    return _fixed_voltage_probe_for_coeffs(coeffs, voltage, cfg)[0]



def _scale_direction_to_fixed_voltage_target_temperature(
    direction: Sequence[float],
    voltage: float,
    cfg: Fourier2DEmitterConfig,
) -> Tuple[float, ...] | None:
    unit = np.asarray(_pad_or_trim_direction(direction, len(direction)), dtype=np.float64)
    target = float(cfg.target_max_temp_c)
    best_scale: float | None = None
    best_error = float("inf")
    best_radius = -float("inf")
    previous_scale = 0.0
    previous_temp = _fixed_voltage_temp_for_coeffs(previous_scale * unit, voltage, cfg)
    if not math.isfinite(previous_temp) or previous_temp < target:
        return None
    scale = 1.0
    for _ in range(15):
        temp, radius, _resistance, _visibility = _fixed_voltage_probe_for_coeffs(scale * unit, voltage, cfg)
        if math.isfinite(temp):
            error = abs(temp - target)
            if error < best_error or (abs(error - best_error) <= 1.0e-6 and radius > best_radius):
                best_scale = scale
                best_error = error
                best_radius = radius
            if temp <= target:
                lo = previous_scale
                hi = scale
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    temp_mid, radius_mid, _resistance_mid, _visibility_mid = _fixed_voltage_probe_for_coeffs(mid * unit, voltage, cfg)
                    if not math.isfinite(temp_mid):
                        lo = mid
                        continue
                    error_mid = abs(temp_mid - target)
                    if error_mid < best_error or (abs(error_mid - best_error) <= 1.0e-6 and radius_mid > best_radius):
                        best_scale = mid
                        best_error = error_mid
                        best_radius = radius_mid
                    if temp_mid > target:
                        lo = mid
                    else:
                        hi = mid
                break
            previous_scale = scale
            previous_temp = temp
        scale *= 1.55
    if best_scale is None:
        return None
    coeffs = tuple(float(x) for x in best_scale * unit)
    if _direction_min_radius_mm(coeffs, cfg) <= 0.0:
        return None
    return _trim_coeffs(coeffs, cfg.max_axial_fourier_order)



def fixed_voltage_temperature_refine_candidates(cfg: Fourier2DEmitterConfig, voltage: float, seed: int) -> List[Fourier2DCandidate]:
    rows: List[Fourier2DCandidate] = []
    seen: set[str] = set()
    rng = np.random.default_rng(int(seed))
    orders = [int(o) for o in cfg.fixed_maximin_axial_orders if 1 <= int(o) <= int(cfg.max_axial_fourier_order)]
    if not orders:
        orders = [int(cfg.max_axial_fourier_order)]
    for order in orders:
        for direction_name, direction in fixed_voltage_seed_directions(cfg, order, rng):
            coeffs = _scale_direction_to_fixed_voltage_target_temperature(direction, float(voltage), cfg)
            if coeffs is None:
                continue
            min_radius = _direction_min_radius_mm(coeffs, cfg)
            name = f"fixedV{_radius_label(voltage)}_o{order:02d}_temp2940_r{_radius_label(min_radius)}_{direction_name}_axisym"
            _add_unique_candidate(rows, seen, Fourier2DCandidate(axial_coeffs=coeffs, name=name))
    return rows



def fixed_voltage_historical_crosscheck(
    cfg: Fourier2DEmitterConfig,
    voltages: Sequence[float],
    safe_baseline: Dict[str, Any],
    same_voltage_baselines: Dict[float, Dict[str, Any]],
) -> Dict[str, Any]:
    converted_coeffs = legacy_mm_coeffs_to_shape_factor_coeffs(LEGACY_ORDER20_FRONTIER_COEFFS_MM, cfg)
    direct_candidate = Fourier2DCandidate(
        axial_coeffs=converted_coeffs,
        name="historical_order20_100v_anchor_mm_coeffs_converted_to_shape_factor",
    )
    rows: List[Dict[str, Any]] = []
    probe_voltages = list(dict.fromkeys([float(v) for v in voltages] + [100.0, 0.0]))
    for voltage in probe_voltages:
        same_baseline = same_voltage_baselines.get(float(voltage), safe_baseline)
        row = evaluate_candidate(direct_candidate, float(voltage), cfg, baseline_metrics=safe_baseline, same_voltage_baseline_metrics=same_baseline)
        annotate_fixed_voltage_row(row, direct_candidate, float(voltage), "historical_order20_converted_direct", cfg)
        rows.append(row)
        if voltage > 0.0:
            scaled_coeffs = _scale_direction_to_fixed_voltage_target_temperature(converted_coeffs, float(voltage), cfg)
            if scaled_coeffs is not None:
                scaled_candidate = Fourier2DCandidate(
                    axial_coeffs=scaled_coeffs,
                    name=f"historical_order20_converted_scaled_to_{_radius_label(voltage)}v_target_temp",
                )
                scaled_row = evaluate_candidate(scaled_candidate, float(voltage), cfg, baseline_metrics=safe_baseline, same_voltage_baseline_metrics=same_baseline)
                annotate_fixed_voltage_row(scaled_row, scaled_candidate, float(voltage), "historical_order20_converted_temperature_target_scale", cfg)
                rows.append(scaled_row)
    return {
        "legacy_source_coefficients_mm": [float(x) for x in LEGACY_ORDER20_FRONTIER_COEFFS_MM],
        "legacy_volume_b_mm": legacy_pure_fourier_b_mm(LEGACY_ORDER20_FRONTIER_COEFFS_MM, cfg),
        "converted_shape_factor_coefficients": [float(x) for x in converted_coeffs],
        "rows": [compact_metrics(row) for row in rows],
        "interpretation": "historical mm coefficients must be converted to the current dimensionless axial shape-factor basis by dividing by the legacy Fourier B term; treating mm coefficients as raw shape factors exaggerates necking and corrupts the fixed-voltage maximin result",
    }



def fixed_voltage_theta_variants(base: Fourier2DCandidate, max_theta_order: int) -> List[Fourier2DCandidate]:
    ripple_sets = [
        (3, 0.010, 0, 0.0, 0.015, 0.02, "tri_area_low_shadow"),
        (4, 0.014, 8, 0.0015, 0.020, 0.02, "quad_area_low_shadow"),
        (6, 0.012, 12, 0.0012, 0.018, 0.015, "hex_area_low_shadow"),
        (8, 0.008, 16, 0.0008, 0.012, 0.010, "fine_area_tiny_shadow"),
    ]
    rows: List[Fourier2DCandidate] = []
    for order1, amp1, order2, amp2, bias, twist, label in ripple_sets:
        if order1 > max_theta_order or order2 > max_theta_order:
            continue
        rows.append(
            Fourier2DCandidate(
                axial_coeffs=base.axial_coeffs,
                theta_order_1=order1,
                theta_amp_1=amp1,
                theta_order_2=order2,
                theta_amp_2=amp2,
                theta_phase_twist=twist,
                theta_axial_bias=bias,
                name=f"{base.name}_theta_{label}",
            )
        )
    return rows



def fixed_voltage_maximin_quality(row: Dict[str, Any], cfg: Fourier2DEmitterConfig) -> Tuple[float, float, float, float]:
    temp_c = metric_scalar(row, "temperature_max_c")
    target_error = abs(temp_c - cfg.target_max_temp_c)
    over_3000 = max(temp_c - cfg.max_temp_c, 0.0)
    return (
        over_3000,
        max(target_error - cfg.target_temp_tolerance_c, 0.0),
        -metric_scalar(row, "min_boundary_radius_mm"),
        -metric_scalar(row, "min_feature_mm"),
    )



def fixed_voltage_row_sort_key(row: Dict[str, Any], cfg: Fourier2DEmitterConfig) -> Tuple[float, ...]:
    target_ok = metric_scalar(row, "fixed_maximin_target_ok", 0.0)
    scoring_ok = metric_scalar(row, "fixed_maximin_scoring_ready_ok", 0.0)
    life_ok = metric_scalar(row, "fixed_maximin_life50_ok", 0.0)
    manufacturable = metric_scalar(row, "fixed_maximin_manufacturable_0p1mm_ok", 0.0)
    temp_ok = metric_scalar(row, "temperature_ok", 0.0)
    target_error = metric_scalar(row, "target_temp_abs_error_c", 1.0e99)
    if target_ok >= 0.5:
        return (
            1.0,
            scoring_ok,
            life_ok,
            manufacturable,
            metric_scalar(row, "min_boundary_radius_mm"),
            metric_scalar(row, "min_feature_mm"),
            metric_scalar(row, "radiation_0_3um_w"),
            -metric_scalar(row, "self_shadowing_loss_fraction"),
            -target_error,
        )
    return (
        0.0,
        temp_ok,
        -max(metric_scalar(row, "temperature_excess_c", 0.0), 0.0),
        -target_error,
        metric_scalar(row, "min_boundary_radius_mm"),
        metric_scalar(row, "radiation_0_3um_w"),
        -metric_scalar(row, "self_shadowing_loss_fraction"),
        0.0,
        0.0,
    )



def annotate_fixed_voltage_row(row: Dict[str, Any], cand: Fourier2DCandidate, voltage: float, stage: str, cfg: Fourier2DEmitterConfig) -> None:
    row["fixed_maximin_voltage_v"] = float(voltage)
    row["fixed_maximin_axial_order"] = float(len(cand.axial_coeffs))
    row["fixed_maximin_theta_variant"] = float(int(cand.theta_order_1) > 0 or int(cand.theta_order_2) > 0)
    row["fixed_maximin_generation_stage"] = str(stage)
    row["fixed_maximin_temperature_band_ok"] = float(
        metric_scalar(row, "temperature_ok", 0.0) >= 0.5
        and metric_scalar(row, "target_temp_band_ok", 0.0) >= 0.5
        and metric_scalar(row, "volume_ok", 0.0) >= 0.5
        and metric_scalar(row, "outer_diameter_ok", 0.0) >= 0.5
    )
    row["fixed_maximin_life50_ok"] = float(metric_scalar(row, "life_ratio_vs_initial_safe_baseline", 0.0) >= cfg.min_life_ratio_full_score)
    row["fixed_maximin_target_ok"] = float(
        metric_scalar(row, "fixed_maximin_temperature_band_ok", 0.0) >= 0.5
        and metric_scalar(row, "visibility_ok", 0.0) >= 0.5
    )
    row["fixed_maximin_manufacturable_0p1mm_ok"] = float(
        metric_scalar(row, "min_boundary_radius_mm") >= cfg.min_boundary_radius_mm - 1.0e-9
        and metric_scalar(row, "min_feature_mm") >= cfg.min_resolvable_feature_mm - 1.0e-9
    )
    row["fixed_maximin_scoring_ready_ok"] = float(
        metric_scalar(row, "fixed_maximin_target_ok", 0.0) >= 0.5
        and metric_scalar(row, "fixed_maximin_life50_ok", 0.0) >= 0.5
        and metric_scalar(row, "fixed_maximin_manufacturable_0p1mm_ok", 0.0) >= 0.5
    )



def select_theta_seed_rows(v_rows: Sequence[Dict[str, Any]], cfg: Fourier2DEmitterConfig, limit: int) -> List[Dict[str, Any]]:
    selected: Dict[str, Dict[str, Any]] = {}

    def add_many(rows_in: Sequence[Dict[str, Any]]) -> None:
        for row in rows_in:
            name = _row_candidate_name(row)
            if name and name not in selected:
                selected[name] = row
            if len(selected) >= limit:
                return

    target_rows = [row for row in v_rows if metric_scalar(row, "fixed_maximin_target_ok", 0.0) >= 0.5]
    below_cap_rows = [row for row in v_rows if metric_scalar(row, "temperature_ok", 0.0) >= 0.5]
    add_many(sorted(target_rows, key=lambda r: fixed_voltage_row_sort_key(r, cfg), reverse=True)[:limit])
    add_many(sorted(v_rows, key=lambda r: fixed_voltage_maximin_quality(r, cfg))[: max(12, limit // 3)])
    add_many(sorted(below_cap_rows, key=lambda r: (metric_scalar(r, "min_boundary_radius_mm"), -metric_scalar(r, "target_temp_abs_error_c", 1.0e99)), reverse=True)[: max(12, limit // 3)])

    orders = sorted({int(metric_scalar(row, "fixed_maximin_axial_order", 0.0)) for row in v_rows})
    for order in orders:
        order_rows = [row for row in v_rows if int(metric_scalar(row, "fixed_maximin_axial_order", 0.0)) == order]
        order_target = [row for row in order_rows if metric_scalar(row, "fixed_maximin_target_ok", 0.0) >= 0.5]
        if order_target:
            add_many([max(order_target, key=lambda r: (metric_scalar(r, "min_boundary_radius_mm"), metric_scalar(r, "radiation_0_3um_w")))])
        if order_rows:
            add_many([min(order_rows, key=lambda r: fixed_voltage_maximin_quality(r, cfg))])
    return list(selected.values())[:limit]



def _best_maximin_row(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any] | None:
    if not rows:
        return None
    return max(
        rows,
        key=lambda r: (
            metric_scalar(r, "min_boundary_radius_mm"),
            metric_scalar(r, "min_feature_mm"),
            metric_scalar(r, "life_ratio_vs_initial_safe_baseline"),
            metric_scalar(r, "radiation_0_3um_w"),
            -metric_scalar(r, "self_shadowing_loss_fraction"),
            -metric_scalar(r, "target_temp_abs_error_c", 1.0e99),
        ),
    )



def run_fixed_voltage_maximin_scan(
    cfg: Fourier2DEmitterConfig,
    voltages: Sequence[float],
    samples: int | None = None,
) -> Dict[str, Any]:
    fixed_voltages = tuple(float(v) for v in voltages)
    radius_ladder_candidates = fixed_voltage_maximin_candidates(cfg, int(cfg.random_samples if samples is None else samples), cfg.rng_seed + 31337)
    safe_baseline = evaluate_candidate(cylinder_candidate(), 0.0, cfg, baseline_metrics=None)
    safe_baseline["candidate"]["name"] = "initial_cylinder_auto_safe_baseline_for_fixed_maximin_ratios"
    same_voltage_baselines: Dict[float, Dict[str, Any]] = {}
    for voltage in fixed_voltages:
        same = evaluate_candidate(cylinder_candidate(), voltage, cfg, baseline_metrics=safe_baseline)
        same["candidate"]["name"] = "initial_cylinder_same_fixed_voltage_diagnostic_only"
        same_voltage_baselines[float(voltage)] = same

    rows: List[Dict[str, Any]] = []
    axisym_rows: List[Dict[str, Any]] = []
    historical_crosscheck = fixed_voltage_historical_crosscheck(cfg, fixed_voltages, safe_baseline, same_voltage_baselines)
    temperature_refine_candidate_count = 0
    for voltage in fixed_voltages:
        same_baseline = same_voltage_baselines[float(voltage)]
        temperature_refined = fixed_voltage_temperature_refine_candidates(cfg, voltage, cfg.rng_seed + 424242 + int(round(100.0 * voltage)))
        temperature_refine_candidate_count += len(temperature_refined)
        for cand in list(radius_ladder_candidates) + temperature_refined:
            stage = "axisym_temperature_target_refine" if cand.name.startswith("fixedV") and "_temp2940_" in cand.name else "axisym_radius_ladder"
            row = evaluate_candidate(cand, voltage, cfg, baseline_metrics=safe_baseline, same_voltage_baseline_metrics=same_baseline)
            annotate_fixed_voltage_row(row, cand, voltage, stage, cfg)
            rows.append(row)
            axisym_rows.append(row)

    theta_seed_limit = max(24, min(96, 5 * len(cfg.fixed_maximin_axial_orders)))
    evaluated_theta_names: set[Tuple[float, str]] = set()
    for voltage in fixed_voltages:
        v_axisym_rows = [row for row in axisym_rows if abs(metric_scalar(row, "fixed_maximin_voltage_v") - voltage) <= 1.0e-9]
        same_baseline = same_voltage_baselines[float(voltage)]
        for seed_row in select_theta_seed_rows(v_axisym_rows, cfg, theta_seed_limit):
            base = candidate_from_row(seed_row)
            for theta_cand in fixed_voltage_theta_variants(base, cfg.max_theta_fourier_order):
                key = (float(voltage), theta_cand.name)
                if key in evaluated_theta_names:
                    continue
                evaluated_theta_names.add(key)
                row = evaluate_candidate(theta_cand, voltage, cfg, baseline_metrics=safe_baseline, same_voltage_baseline_metrics=same_baseline)
                annotate_fixed_voltage_row(row, theta_cand, voltage, "theta_fourier_low_shadow_refine", cfg)
                rows.append(row)

    voltage_summaries: List[Dict[str, Any]] = []
    best_by_voltage: List[Dict[str, Any]] = []
    for voltage in fixed_voltages:
        v_rows = [row for row in rows if abs(metric_scalar(row, "fixed_maximin_voltage_v") - voltage) <= 1.0e-9]
        target_rows = [row for row in v_rows if metric_scalar(row, "fixed_maximin_target_ok", 0.0) >= 0.5]
        temperature_band_rows = [row for row in v_rows if metric_scalar(row, "fixed_maximin_temperature_band_ok", 0.0) >= 0.5]
        life50_target_rows = [row for row in target_rows if metric_scalar(row, "fixed_maximin_life50_ok", 0.0) >= 0.5]
        manufacturable_target_rows = [row for row in target_rows if metric_scalar(row, "fixed_maximin_manufacturable_0p1mm_ok", 0.0) >= 0.5]
        scoring_ready_rows = [row for row in target_rows if metric_scalar(row, "fixed_maximin_scoring_ready_ok", 0.0) >= 0.5]
        below_cap_rows = [row for row in v_rows if metric_scalar(row, "temperature_ok", 0.0) >= 0.5]
        overheated_rows = [row for row in v_rows if metric_scalar(row, "temperature_ok", 0.0) < 0.5]
        best_target = _best_maximin_row(target_rows)
        best_temperature_band = _best_maximin_row(temperature_band_rows)
        best_life50_target = _best_maximin_row(life50_target_rows)
        best_manufacturable_target = _best_maximin_row(manufacturable_target_rows)
        best_scoring_ready = _best_maximin_row(scoring_ready_rows)
        best_below_cap = _best_maximin_row(below_cap_rows)
        best_overheated_radius = _best_maximin_row(overheated_rows)
        closest_temperature = min(v_rows, key=lambda r: fixed_voltage_maximin_quality(r, cfg)) if v_rows else None
        best_for_voltage = best_target if best_target is not None else closest_temperature
        if best_for_voltage is not None:
            best_by_voltage.append(best_for_voltage)

        order_summaries: List[Dict[str, Any]] = []
        orders = sorted({int(metric_scalar(row, "fixed_maximin_axial_order", 0.0)) for row in v_rows})
        for order in orders:
            order_rows = [row for row in v_rows if int(metric_scalar(row, "fixed_maximin_axial_order", 0.0)) == order]
            order_temperature_band = [row for row in order_rows if metric_scalar(row, "fixed_maximin_temperature_band_ok", 0.0) >= 0.5]
            order_target = [row for row in order_rows if metric_scalar(row, "fixed_maximin_target_ok", 0.0) >= 0.5]
            order_scoring = [row for row in order_rows if metric_scalar(row, "fixed_maximin_scoring_ready_ok", 0.0) >= 0.5]
            order_closest = min(order_rows, key=lambda r: fixed_voltage_maximin_quality(r, cfg)) if order_rows else None
            order_summaries.append(
                {
                    "axial_order": int(order),
                    "candidate_count": len(order_rows),
                    "temperature_band_count": len(order_temperature_band),
                    "target_ok_count": len(order_target),
                    "scoring_ready_target_ok_count": len(order_scoring),
                    "best_temperature_band_maximin_radius": compact_metrics(_best_maximin_row(order_temperature_band)) if order_temperature_band else None,
                    "best_target_band_maximin_radius": compact_metrics(_best_maximin_row(order_target)) if order_target else None,
                    "best_scoring_ready_target": compact_metrics(_best_maximin_row(order_scoring)) if order_scoring else None,
                    "closest_temperature_candidate": compact_metrics(order_closest) if order_closest is not None else None,
                }
            )

        voltage_summaries.append(
            {
                "fixed_voltage_v": float(voltage),
                "candidate_count": len(v_rows),
                "axisym_candidate_count": len([row for row in v_rows if metric_scalar(row, "fixed_maximin_theta_variant", 0.0) < 0.5]),
                "theta_refine_candidate_count": len([row for row in v_rows if metric_scalar(row, "fixed_maximin_theta_variant", 0.0) >= 0.5]),
                "temperature_band_count": len(temperature_band_rows),
                "target_ok_count": len(target_rows),
                "life50_target_ok_count": len(life50_target_rows),
                "manufacturable_0p1mm_target_ok_count": len(manufacturable_target_rows),
                "scoring_ready_target_ok_count": len(scoring_ready_rows),
                "best_temperature_band_maximin_radius": compact_metrics(best_temperature_band) if best_temperature_band is not None else None,
                "best_target_band_maximin_radius": compact_metrics(best_target) if best_target is not None else None,
                "best_life50_target_band": compact_metrics(best_life50_target) if best_life50_target is not None else None,
                "best_manufacturable_0p1mm_target_band": compact_metrics(best_manufacturable_target) if best_manufacturable_target is not None else None,
                "best_scoring_ready_target": compact_metrics(best_scoring_ready) if best_scoring_ready is not None else None,
                "best_below_3000c_maximin_radius": compact_metrics(best_below_cap) if best_below_cap is not None else None,
                "largest_radius_overheated_diagnostic": compact_metrics(best_overheated_radius) if best_overheated_radius is not None else None,
                "closest_temperature_candidate": compact_metrics(closest_temperature) if closest_temperature is not None else None,
                "order_summaries": order_summaries,
            }
        )

    overall_best: Dict[str, Any] | None = None
    for voltage in fixed_voltages:
        candidates_at_voltage = [row for row in best_by_voltage if abs(metric_scalar(row, "fixed_maximin_voltage_v") - voltage) <= 1.0e-9]
        target_candidates = [row for row in candidates_at_voltage if metric_scalar(row, "fixed_maximin_target_ok", 0.0) >= 0.5]
        if target_candidates:
            overall_best = _best_maximin_row(target_candidates)
            break
    if overall_best is None and rows:
        overall_best = min(rows, key=lambda r: fixed_voltage_maximin_quality(r, cfg))

    rows_sorted = sorted(rows, key=lambda r: fixed_voltage_row_sort_key(r, cfg), reverse=True)
    return {
        "config": asdict(cfg),
        "mode": "fixed_voltage_maximin_radius",
        "fixed_voltages_v": list(fixed_voltages),
        "candidate_count": len(radius_ladder_candidates) + temperature_refine_candidate_count,
        "radius_ladder_candidate_count": len(radius_ladder_candidates),
        "temperature_refine_candidate_count": temperature_refine_candidate_count,
        "axisym_candidate_count": len(radius_ladder_candidates) + temperature_refine_candidate_count,
        "theta_refine_evaluation_count": len(rows) - len(axisym_rows),
        "evaluation_count": len(rows),
        "selection_rule": "scan fixed voltages in the user-specified order; scan axial Fourier orders low-to-high from cfg.fixed_maximin_axial_orders; combine radius-ladder candidates with direct fixed-voltage temperature-target refinement; if 60V has a target-band candidate choose it before any lower-voltage candidate, then maximize min_boundary_radius_mm; initial cylinder voltage is diagnostic-only and not a constraint",
        "baseline_initial_auto_safe": compact_metrics(safe_baseline),
        "baseline_initial_same_fixed_voltage": {str(k): compact_metrics(v) for k, v in same_voltage_baselines.items()},
        "historical_reference": historical_voltage_anchor_reference(),
        "historical_crosscheck": historical_crosscheck,
        "voltage_summaries": voltage_summaries,
        "best": overall_best,
        "top_candidates": [compact_metrics(row) for row in rows_sorted[:40]],
        "all_rows": rows,
    }



def export_fixed_maximin_result(scan: Dict[str, Any], cfg: Fourier2DEmitterConfig, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = scan["all_rows"]
    rows_sorted = sorted(rows, key=lambda r: fixed_voltage_row_sort_key(r, cfg), reverse=True)
    write_scan_csv(out_dir / "fixed_voltage_maximin_scan.csv", rows_sorted)
    best = scan.get("best")
    files = ["fixed_voltage_maximin_scan.csv", "fixed_voltage_maximin_summary.json"]
    if isinstance(best, dict):
        write_profile_csv(out_dir / "best_fixed_voltage_profile.csv", best)
        write_boundary_sample_csv(out_dir / "best_fixed_voltage_boundary_sample.csv", best)
        write_boundary_stl(out_dir / "best_fixed_voltage_design.stl", best)
        write_preview_svg(out_dir / "best_fixed_voltage_preview.svg", best, cfg)
        files.extend(
            [
                "best_fixed_voltage_profile.csv",
                "best_fixed_voltage_boundary_sample.csv",
                "best_fixed_voltage_design.stl",
                "best_fixed_voltage_preview.svg",
            ]
        )
    payload = {
        "config": scan["config"],
        "mode": scan["mode"],
        "fixed_voltages_v": scan["fixed_voltages_v"],
        "candidate_count": scan["candidate_count"],
        "radius_ladder_candidate_count": scan.get("radius_ladder_candidate_count"),
        "temperature_refine_candidate_count": scan.get("temperature_refine_candidate_count"),
        "axisym_candidate_count": scan.get("axisym_candidate_count", scan["candidate_count"]),
        "theta_refine_evaluation_count": scan.get("theta_refine_evaluation_count", 0),
        "evaluation_count": scan["evaluation_count"],
        "selection_rule": scan["selection_rule"],
        "baseline_initial_auto_safe": scan.get("baseline_initial_auto_safe"),
        "baseline_initial_same_fixed_voltage": scan.get("baseline_initial_same_fixed_voltage"),
        "historical_reference": scan["historical_reference"],
        "historical_crosscheck": scan.get("historical_crosscheck"),
        "voltage_summaries": scan["voltage_summaries"],
        "best": compact_metrics(best) if isinstance(best, dict) else None,
        "top_candidates": scan["top_candidates"],
        "notes": {
            "important": "fixed-voltage maximin scan is independent of the initial cylinder voltage; same-voltage cylinder values are exported only as diagnostics, not constraints",
            "first_step": "scan 60V carefully in the requested voltage order; only inspect lower voltages if 60V lacks a target-temperature maximin-radius candidate",
            "objective": "within each fixed voltage, maximize actual generated min_boundary_radius_mm after satisfying target temperature band, 3000C cap and low self-shadowing; direct temperature-target refinement is added so 60V is not judged from a coarse radius ladder alone; life/manufacturability are reported separately for scoring readiness",
            "historical_conversion": "old v1.8 Fourier coefficients are millimeter A_n values for r(z)=B+sum(A_n cos); current candidates use dimensionless multipliers in r(z)=scale*(1+sum(c_n cos)), so the order20 anchor is converted by c_n=A_n/B before reuse",
            "theta_fourier": "small circumferential Fourier ripples are evaluated only on selected axisymmetric seeds, using low amplitudes to seek visible-area gains without returning to coil/open-cage self-shadowing",
        },
    }
    (out_dir / "fixed_voltage_maximin_summary.json").write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return {"output_dir": str(out_dir), "files": files}


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def write_scan_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "name",
        "requested_voltage_v",
        "voltage_v",
        "applied_voltage_v",
        "fixed_maximin_voltage_v",
        "fixed_maximin_axial_order",
        "fixed_maximin_theta_variant",
        "fixed_maximin_generation_stage",
        "fixed_maximin_temperature_band_ok",
        "fixed_maximin_target_ok",
        "fixed_maximin_life50_ok",
        "fixed_maximin_manufacturable_0p1mm_ok",
        "fixed_maximin_scoring_ready_ok",
        "auto_voltage_search",
        "voltage_capped_by_limit",
        "voltage_search_status",
        "voltage_target_error_c",
        "target_temp_abs_error_c",
        "target_temp_band_ok",
        "voltage_anchor_50_60_ok",
        "score",
        "objective_score",
        "constraint_violation_score",
        "hard_gate_passed",
        "radiation_0_3um_w",
        "radiation_total_w",
        "eta_0_3um",
        "lifecycle_avg_0_3um_w",
        "radiation_ratio_vs_initial_safe_baseline",
        "lifecycle_radiation_ratio_vs_initial_safe_baseline",
        "life_ratio_vs_initial_safe_baseline",
        "radiation_ratio_vs_initial_same_voltage",
        "total_radiation_ratio_vs_initial_same_voltage",
        "lifecycle_radiation_ratio_vs_initial_same_voltage",
        "eta_ratio_vs_initial_same_voltage",
        "life_ratio_vs_initial_same_voltage",
        "temperature_max_c",
        "temperature_mean_area_weighted_c",
        "surface_temp_sigma_c",
        "life_h",
        "resistance_ohm",
        "current_a",
        "joule_power_w",
        "surface_area_ratio_vs_cylinder",
        "visible_area_ratio_vs_cylinder",
        "average_visibility_proxy",
        "self_shadowing_loss_fraction",
        "min_boundary_radius_mm",
        "min_feature_mm",
        "max_outer_diameter_mm",
        "volume_ratio",
        "volume_abs_error",
        "temperature_excess_c",
        "target_temp_band_excess_c",
        "life_ratio_deficit",
        "feature_deficit_mm",
        "boundary_radius_deficit_mm",
        "visibility_deficit",
        "failure_feature_mm",
        "max_theta_order_active",
        "theta_order_1",
        "theta_amp_1",
        "theta_order_2",
        "theta_amp_2",
        "theta_phase_twist",
        "theta_axial_bias",
        "axial_coeffs",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            cand = row.get("candidate", {}) if isinstance(row.get("candidate"), dict) else {}
            out = {key: row.get(key, "") for key in keys}
            out["name"] = cand.get("name", "")
            out["theta_order_1"] = cand.get("theta_order_1", "")
            out["theta_amp_1"] = cand.get("theta_amp_1", "")
            out["theta_order_2"] = cand.get("theta_order_2", "")
            out["theta_amp_2"] = cand.get("theta_amp_2", "")
            out["theta_phase_twist"] = cand.get("theta_phase_twist", "")
            out["theta_axial_bias"] = cand.get("theta_axial_bias", "")
            out["axial_coeffs"] = json.dumps(cand.get("axial_coeffs", []), ensure_ascii=False)
            writer.writerow(json_safe(out))


def write_profile_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "z_mm",
        "equiv_radius_mm",
        "min_radius_by_z_mm",
        "max_radius_by_z_mm",
        "local_feature_mm",
        "surface_line_mm",
        "visible_line_mm",
        "temperature_c",
        "local_life_s",
    ]
    arrays = {key: np.asarray(row[key], dtype=np.float64) for key in keys}
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for values in zip(*(arrays[key] for key in keys)):
            writer.writerow([float(v) for v in values])


def write_boundary_sample_csv(path: Path, row: Dict[str, Any], theta_stride: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.asarray(row["z_mm"], dtype=np.float64)
    theta = np.asarray(row["theta_rad"], dtype=np.float64)
    r = np.asarray(row["boundary_r_mm"], dtype=np.float64)
    stride = max(int(theta_stride), 1)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["z_mm", "theta_rad", "radius_mm", "x_mm", "y_mm"])
        for i, zi in enumerate(z):
            for j in range(0, theta.size, stride):
                rr = float(r[i, j])
                th = float(theta[j])
                writer.writerow([float(zi), th, rr, rr * math.cos(th), rr * math.sin(th)])


def triangle_normal(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = np.cross(b - a, c - a)
    norm = float(np.linalg.norm(n))
    if norm <= 1.0e-30:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return n / norm


def write_boundary_stl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.asarray(row["z_mm"], dtype=np.float64)
    theta = np.asarray(row["theta_rad"], dtype=np.float64)
    r = np.asarray(row["boundary_r_mm"], dtype=np.float64)
    n_z, n_theta = r.shape
    vertices: List[np.ndarray] = []
    for i in range(n_z):
        for j in range(n_theta):
            rr = float(r[i, j])
            th = float(theta[j])
            vertices.append(np.array([rr * math.cos(th), rr * math.sin(th), float(z[i])], dtype=float))
    center0_idx = len(vertices)
    vertices.append(np.array([0.0, 0.0, float(z[0])], dtype=float))
    center1_idx = len(vertices)
    vertices.append(np.array([0.0, 0.0, float(z[-1])], dtype=float))

    faces: List[Tuple[int, int, int]] = []
    for i in range(n_z - 1):
        for j in range(n_theta):
            j2 = (j + 1) % n_theta
            a = i * n_theta + j
            b = i * n_theta + j2
            c = (i + 1) * n_theta + j2
            d = (i + 1) * n_theta + j
            faces.append((a, b, c))
            faces.append((a, c, d))
    for j in range(n_theta):
        j2 = (j + 1) % n_theta
        faces.append((center0_idx, j2, j))
        faces.append((center1_idx, (n_z - 1) * n_theta + j, (n_z - 1) * n_theta + j2))

    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write("solid fourier_1d_2d_tungsten_emitter\n")
        for i0, i1, i2 in faces:
            a, b, c = vertices[i0], vertices[i1], vertices[i2]
            n = triangle_normal(a, b, c)
            f.write(f"  facet normal {n[0]:.8e} {n[1]:.8e} {n[2]:.8e}\n")
            f.write("    outer loop\n")
            for p in (a, b, c):
                f.write(f"      vertex {p[0]:.8e} {p[1]:.8e} {p[2]:.8e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid fourier_1d_2d_tungsten_emitter\n")


def points_attr(points: Iterable[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def write_preview_svg(path: Path, row: Dict[str, Any], cfg: Fourier2DEmitterConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.asarray(row["z_mm"], dtype=np.float64)
    rmin = np.asarray(row["min_radius_by_z_mm"], dtype=np.float64)
    rmax = np.asarray(row["max_radius_by_z_mm"], dtype=np.float64)
    temp = np.asarray(row["temperature_c"], dtype=np.float64)
    width, height = 1320, 820
    panel_w, panel_h = 540, 260
    x0, y0 = 70.0, 110.0
    x1, y1 = 70.0, 470.0
    x2, y2 = 720.0, 110.0
    x3, y3 = 720.0, 470.0
    r_plot = max(float(np.max(rmax)), cfg.initial_radius_mm, 1.0e-9)
    t_min, t_max = float(np.min(temp)), float(np.max(temp))

    def sx(zz: float, px0: float) -> float:
        return px0 + zz / max(cfg.height_mm, 1.0e-12) * panel_w

    def sy_radius(rr: float, py0: float) -> float:
        return py0 + panel_h / 2.0 - rr / r_plot * panel_h / 2.0

    upper_max = [(sx(float(zz), x0), sy_radius(float(rr), y0)) for zz, rr in zip(z, rmax)]
    lower_max = [(sx(float(zz), x0), y0 + panel_h / 2.0 + float(rr) / r_plot * panel_h / 2.0) for zz, rr in zip(reversed(z), reversed(rmax))]
    upper_min = [(sx(float(zz), x0), sy_radius(float(rr), y0)) for zz, rr in zip(z, rmin)]
    lower_min = [(sx(float(zz), x0), y0 + panel_h / 2.0 + float(rr) / r_plot * panel_h / 2.0) for zz, rr in zip(reversed(z), reversed(rmin))]

    theta = np.asarray(row["theta_rad"], dtype=np.float64)
    mid_i = int(np.argmin(np.abs(z - 0.5 * cfg.height_mm)))
    cross_r = np.asarray(row["boundary_r_mm"], dtype=np.float64)[mid_i]
    cross_points = [
        (x1 + panel_w / 2.0 + float(rr * math.cos(th)) / r_plot * panel_h / 2.0, y1 + panel_h / 2.0 - float(rr * math.sin(th)) / r_plot * panel_h / 2.0)
        for rr, th in zip(cross_r, theta)
    ]

    def sy_temp(tv: float) -> float:
        return y3 + panel_h - (tv - t_min) / max(t_max - t_min, 1.0e-12) * panel_h

    temp_line = [(sx(float(zz), x3), sy_temp(float(tv))) for zz, tv in zip(z, temp)]
    limit_y = sy_temp(cfg.max_temp_c)
    target_y = sy_temp(cfg.target_max_temp_c)
    target_lo_y = sy_temp(cfg.target_max_temp_c - cfg.target_temp_tolerance_c)
    target_hi_y = sy_temp(cfg.target_max_temp_c + cfg.target_temp_tolerance_c)
    m = row
    voltage_mode = "自动安全电压" if metric_scalar(m, "auto_voltage_search", 0.0) >= 0.5 else "固定电压"
    life_ratio = metric_scalar(m, "life_ratio_vs_initial_safe_baseline")
    radiation_ratio = metric_scalar(m, "radiation_ratio_vs_initial_safe_baseline")
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <style>text {{ font-family: Arial, 'Microsoft YaHei', sans-serif; fill: #172554; }} .panel {{ fill: #fff; stroke: #cbd5e1; stroke-width: 1.2; }}</style>
  <text x="64" y="46" font-size="26" font-weight="700">一维 Fourier 升阶 + 受控周向 Fourier 边界钨发射体</text>
  <text x="64" y="75" font-size="15">{voltage_mode} {m['applied_voltage_v']:.3g} V；目标 Tmax={cfg.target_max_temp_c:.0f}±{cfg.target_temp_tolerance_c:.0f} ℃；主目标为 0-3μm 净辐射，兼顾寿命与低自遮挡。</text>

  <rect x="{x0-22}" y="{y0-42}" width="{panel_w+44}" height="{panel_h+72}" rx="16" class="panel"/>
  <text x="{x0}" y="{y0-16}" font-size="18" font-weight="700">轴向包络：最大/最小半径</text>
  <polygon points="{points_attr(upper_max + lower_max)}" fill="#fed7aa" stroke="#ea580c" stroke-width="1.2" opacity="0.70"/>
  <polygon points="{points_attr(upper_min + lower_min)}" fill="#bfdbfe" stroke="#2563eb" stroke-width="1.0" opacity="0.55"/>
  <line x1="{x0}" y1="{y0+panel_h/2:.2f}" x2="{x0+panel_w}" y2="{y0+panel_h/2:.2f}" stroke="#64748b" stroke-dasharray="6 5"/>

  <rect x="{x1-22}" y="{y1-42}" width="{panel_w+44}" height="{panel_h+72}" rx="16" class="panel"/>
  <text x="{x1}" y="{y1-16}" font-size="18" font-weight="700">中截面周向 Fourier 边界</text>
  <polygon points="{points_attr(cross_points)}" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.2" opacity="0.78"/>

  <rect x="{x2-22}" y="{y2-42}" width="{panel_w+44}" height="{panel_h+72}" rx="16" class="panel"/>
  <text x="{x2}" y="{y2-16}" font-size="18" font-weight="700">评分相关关键指标</text>
  <text x="{x2}" y="{y2+24}" font-size="15">P0-3μm={m['radiation_0_3um_w']:.2f} W；η0-3={m['eta_0_3um']:.3f}；life_ratio={life_ratio:.3g}</text>
  <text x="{x2}" y="{y2+56}" font-size="15">Tmax={m['temperature_max_c']:.1f} ℃；ΔTtarget={m['target_temp_abs_error_c']:.1f} ℃；R={m['resistance_ohm']:.4g} Ω；P={m['joule_power_w']:.1f} W</text>
  <text x="{x2}" y="{y2+88}" font-size="15">外径={m['max_outer_diameter_mm']:.2f} mm；minR={m['min_boundary_radius_mm']:.3f} mm；minFeature={m['min_feature_mm']:.3f} mm</text>
  <text x="{x2}" y="{y2+120}" font-size="15">可见率={m['average_visibility_proxy']:.3f}；自遮挡损失={m['self_shadowing_loss_fraction']:.3f}；0-3μm比={radiation_ratio:.3g}×；hard={int(m['hard_gate_passed'])}</text>

  <rect x="{x3-22}" y="{y3-42}" width="{panel_w+44}" height="{panel_h+72}" rx="16" class="panel"/>
  <text x="{x3}" y="{y3-16}" font-size="18" font-weight="700">轴向温度代理</text>
  <rect x="{x3}" y="{target_hi_y:.2f}" width="{panel_w}" height="{max(target_lo_y-target_hi_y, 0.0):.2f}" fill="#bbf7d0" opacity="0.35"/>
  <polyline points="{points_attr(temp_line)}" fill="none" stroke="#dc2626" stroke-width="1.6"/>
  <line x1="{x3}" y1="{target_y:.2f}" x2="{x3+panel_w}" y2="{target_y:.2f}" stroke="#16a34a" stroke-width="1.1" stroke-dasharray="5 4"/>
  <line x1="{x3}" y1="{limit_y:.2f}" x2="{x3+panel_w}" y2="{limit_y:.2f}" stroke="#991b1b" stroke-width="1.1" stroke-dasharray="7 5"/>
  <text x="{x3+8}" y="{target_y-8:.2f}" font-size="13" fill="#166534">目标 {cfg.target_max_temp_c:.0f} ℃</text>
  <text x="{x3+8}" y="{limit_y-8:.2f}" font-size="13" fill="#991b1b">3000 ℃</text>
</svg>
'''
    path.write_text(svg, encoding="utf-8")


def export_result(scan: Dict[str, Any], cfg: Fourier2DEmitterConfig, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(
        scan["all_rows"],
        key=lambda r: (
            metric_scalar(r, "hard_gate_passed", 0.0),
            -metric_scalar(r, "constraint_violation_score", 1.0e99),
            metric_scalar(r, "radiation_0_3um_w"),
            metric_scalar(r, "score"),
        ),
        reverse=True,
    )
    best = scan["best"]
    write_scan_csv(out_dir / "candidate_scan.csv", rows)
    write_profile_csv(out_dir / "best_profile.csv", best)
    write_boundary_sample_csv(out_dir / "best_boundary_sample.csv", best)
    write_boundary_stl(out_dir / "best_design.stl", best)
    write_preview_svg(out_dir / "best_preview.svg", best, cfg)
    payload = {
        "config": scan["config"],
        "selection_reason": scan["selection_reason"],
        "candidate_count": scan["candidate_count"],
        "evaluation_count": scan["evaluation_count"],
        "hard_gate_count": scan["hard_gate_count"],
        "baseline_by_voltage": scan["baseline_by_voltage"],
        "voltage_diagnostics": scan.get("voltage_diagnostics", []),
        "voltage_anchor_diagnostic": scan.get("voltage_anchor_diagnostic", {}),
        "best": compact_metrics(best),
        "top_candidates": scan["top_candidates"],
        "notes": {
            "primary_objective": "maximize escaping net 0-3um radiation power at each candidate's own auto-safe operating voltage, not same-voltage comparison and not voltage alone",
            "temperature_target": "default auto voltage solves Tmax near 2940±40C under a 100V cap; requested voltage <=0 means auto-safe search",
            "scoring_rank": "feasible candidates are ranked before infeasible ones; hard gate includes 3000C cap, 2940±40C target band, life>=50%, equal volume, 0.1mm feature, visibility and outer diameter",
            "voltage_anchor_50_60v": "a relaxed-min-radius diagnostic is exported to show the maximum-minimum-radius tradeoff for 50-60V; historical one-dimensional Fourier anchors reached that band only through micrometer-scale necks with poor life",
            "life_proxy": "20% local feature recession from tungsten evaporation flux gamma=A exp(-B/T), same first-order idea used by earlier RL/FirstOrder proxy",
            "geometry": "solid continuous emitter with z-axis Fourier radius profile and controlled circumferential Fourier boundary ripples; end contact radius is fixed by guard blending",
            "self_shadowing": "average_visibility_proxy and self_shadowing_loss_fraction penalize deep valleys, high theta slope and high axial slope; some self-shadowing is allowed but hard gate requires visibility above config.min_average_visibility",
            "feature_scale": "main scan checks min boundary radius and circumferential pitch-derived feature against 0.1 mm; anchor diagnostic may relax this only to expose voltage feasibility cost",
            "validation_boundary": "proxy only; final STL must be re-solved by FirstOrder/ANSYS/COMSOL for scoring-quality temperature/radiation/life predictions",
        },
    }
    (out_dir / "best_metrics.json").write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "output_dir": str(out_dir),
        "files": [
            "candidate_scan.csv",
            "best_profile.csv",
            "best_boundary_sample.csv",
            "best_design.stl",
            "best_preview.svg",
            "best_metrics.json",
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fourier 1D + circumferential Fourier tungsten emitter optimizer with auto-safe and fixed-voltage maximin scans")
    parser.add_argument("--samples", type=int, default=None, help="random candidate count; default uses config.random_samples")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument("--out", type=str, default=None, help="output directory")
    parser.add_argument("--voltages", type=float, nargs="*", default=None, help="requested voltages; use 0 or omit for auto-safe Tmax≈2940C, or pass fixed voltages such as 50 55 60 for explicit diagnostics")
    parser.add_argument("--fixed-maximin", action="store_true", help="run fixed-voltage maximin-radius scan; independent of initial cylinder voltage")
    parser.add_argument("--fixed-voltages", type=float, nargs="*", default=None, help="fixed voltages for maximin scan, default 60; try 60 first, then lower only if needed")
    parser.add_argument("--n-z", type=int, default=None, help="z samples; default 151 means 0.1mm spacing over 15mm")
    parser.add_argument("--n-theta", type=int, default=None, help="theta samples for cross-section boundary")
    parser.add_argument("--min-feature-mm", type=float, default=None, help="minimum feature scale gate, default 0.1mm")
    parser.add_argument("--max-outer-diameter-mm", type=float, default=None, help="outer diameter gate, default 15mm")
    parser.add_argument("--anchor-samples", type=int, default=None, help="random samples for relaxed 50-60V voltage-anchor diagnostic")
    parser.add_argument("--structured-limit", type=int, default=None, help="limit deterministic structured candidates for smoke tests; 0 means full ladder")
    parser.add_argument("--fixed-orders", type=int, nargs="*", default=None, help="axial Fourier orders for fixed-voltage maximin scan")
    parser.add_argument("--fixed-radius-targets", type=float, nargs="*", default=None, help="target actual minimum radii in mm for fixed-voltage maximin direction scaling")
    parser.add_argument("--fixed-directions-per-order", type=int, default=None, help="extra random Fourier directions per order for fixed-voltage maximin scan")
    parser.add_argument("--target-temp-c", type=float, default=None, help="auto-safe voltage target max temperature in Celsius, default 2940")
    parser.add_argument("--target-temp-tol-c", type=float, default=None, help="hard target-temperature tolerance in Celsius, default 40")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Fourier2DEmitterConfig()
    if args.seed is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "rng_seed": int(args.seed)})
    if args.out is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "output_dir": str(args.out)})
    if args.n_z is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "n_z": int(args.n_z)})
    if args.n_theta is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "n_theta": int(args.n_theta)})
    if args.min_feature_mm is not None:
        cfg = Fourier2DEmitterConfig(
            **{
                **asdict(cfg),
                "min_resolvable_feature_mm": float(args.min_feature_mm),
                "min_boundary_radius_mm": max(float(args.min_feature_mm), cfg.min_boundary_radius_mm),
            }
        )
    if args.max_outer_diameter_mm is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "max_outer_diameter_mm": float(args.max_outer_diameter_mm)})
    if args.anchor_samples is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "anchor_diagnostic_random_samples": int(args.anchor_samples)})
    if args.structured_limit is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "structured_candidate_limit": int(args.structured_limit)})
    if args.fixed_orders is not None and len(args.fixed_orders) > 0:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "fixed_maximin_axial_orders": tuple(int(x) for x in args.fixed_orders)})
    if args.fixed_radius_targets is not None and len(args.fixed_radius_targets) > 0:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "fixed_maximin_radius_targets_mm": tuple(float(x) for x in args.fixed_radius_targets)})
    if args.fixed_directions_per_order is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "fixed_maximin_directions_per_order": int(args.fixed_directions_per_order)})
    if args.target_temp_c is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "target_max_temp_c": float(args.target_temp_c)})
    if args.target_temp_tol_c is not None:
        cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "target_temp_tolerance_c": float(args.target_temp_tol_c)})
    voltages = tuple(args.voltages) if args.voltages else cfg.voltage_candidates_v
    cfg = Fourier2DEmitterConfig(**{**asdict(cfg), "voltage_candidates_v": tuple(float(v) for v in voltages)})

    if args.fixed_maximin:
        fixed_voltages = tuple(args.fixed_voltages) if args.fixed_voltages else (60.0,)
        scan = run_fixed_voltage_maximin_scan(cfg, fixed_voltages, samples=args.samples)
        export = export_fixed_maximin_result(scan, cfg, Path(cfg.output_dir))
        best = compact_metrics(scan["best"]) if isinstance(scan.get("best"), dict) else None
        print(
            json.dumps(
                json_safe(
                    {
                        "export": export,
                        "summary": {k: scan[k] for k in ["mode", "fixed_voltages_v", "candidate_count", "radius_ladder_candidate_count", "temperature_refine_candidate_count", "axisym_candidate_count", "theta_refine_evaluation_count", "evaluation_count", "selection_rule"]},
                        "baseline_initial_auto_safe": scan.get("baseline_initial_auto_safe"),
                        "baseline_initial_same_fixed_voltage": scan.get("baseline_initial_same_fixed_voltage"),
                        "voltage_summaries": scan["voltage_summaries"],
                        "best": best,
                    }
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    scan = run_scan(cfg, samples=args.samples, voltages=voltages)
    export = export_result(scan, cfg, Path(cfg.output_dir))
    best = compact_metrics(scan["best"])
    print(
        json.dumps(
            json_safe(
                {
                    "export": export,
                    "summary": {k: scan[k] for k in ["selection_reason", "candidate_count", "evaluation_count", "hard_gate_count"]},
                    "voltage_diagnostics": scan.get("voltage_diagnostics", []),
                    "voltage_anchor_diagnostic": scan.get("voltage_anchor_diagnostic", {}),
                    "best": best,
                }
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
