#!/usr/bin/env python
"""Pure Fourier maximin-radius voltage-anchor search.

Goal: among pure axisymmetric Fourier radius profiles, find the largest actual
minimum radius that can still operate near the 100 V / 2950 C anchor. This is
not a fixed min-radius ladder. The script searches coefficient space directly,
then ranks feasible anchors by the generated profile's actual min(radius).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from rl_topology_ppo_v1_8 import (
    Config,
    VoxelThermalTopologyEnv,
    final_export_gate_status,
    json_safe,
    save_profile_png,
    save_radii_csv,
)


ORDERS: Tuple[int, ...] = (3, 4, 5, 6, 8)
ABSOLUTE_RADIUS_FLOOR_MM: float = 0.002
RANDOM_DIRECTIONS_PER_ORDER: int = 2600
TARGET_MIN_RADIUS_SAMPLES: Tuple[float, ...] = (
    0.002,
    0.003,
    0.004,
    0.005,
    0.007,
    0.010,
    0.015,
    0.020,
    0.030,
    0.050,
    0.080,
    0.120,
)
EVOLUTION_GENERATIONS: int = 4
PARENTS_PER_GENERATION: int = 72
MUTATIONS_PER_PARENT: int = 3
FULL_EVAL_LIMIT_PER_ORDER: int = 240
LOCAL_REFINE_FULL_EVAL_LIMIT: int = 120
LOCAL_FULL_SEED_COUNT: int = 32
RNG_SEED: int = 20260502


# Known proxy anchors are only used as warm starts. The final accepted geometry
# is still generated and evaluated by r(z)=B+sum(A_n*cos(2*pi*n*z/L)).
KNOWN_THIRD_ORDER_WARM_STARTS: Tuple[Tuple[float, float, float], ...] = (
    (1.1204147476973416, -1.200444372532866, -1.6005924967104879),
    (1.1343075507301181, -1.7014613260951774, -0.9007736432268586),
)


def finite_value(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    return out if math.isfinite(out) else float(default)


def finite_stats(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Optional[float]]:
    values = [finite_value(row.get(key)) for row in rows]
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return {"min": None, "max": None, "mean": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"min": float(np.min(arr)), "max": float(np.max(arr)), "mean": float(np.mean(arr))}


def best_min(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    items = [row for row in rows if math.isfinite(finite_value(row.get(key)))]
    if not items:
        return None
    return min(items, key=lambda row: finite_value(row.get(key)))


def best_max(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    items = [row for row in rows if math.isfinite(finite_value(row.get(key)))]
    if not items:
        return None
    return max(items, key=lambda row: finite_value(row.get(key)))


def compact_row(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    keys = [
        "order",
        "scan_index",
        "stage",
        "requested_coefficients_mm",
        "scaled_coefficients_mm",
        "fourier_b_mm",
        "applied_voltage_v",
        "raw_estimated_voltage_v",
        "safe_estimated_voltage_v",
        "voltage_error_v",
        "max_temp_c",
        "temperature_target_abs_error_c",
        "min_radius_mm",
        "max_radius_mm",
        "near_min_length_mm",
        "local_minima_count",
        "resistance_ohm",
        "resistance_gain_initial",
        "joule_power_w",
        "net_radiation_w",
        "radiation_ratio",
        "life_ratio",
        "hot_effective_area_ratio",
        "surface_temp_sigma_c",
        "tg_ratio_initial",
        "j_nonuniformity",
        "anchor_reaches_target",
        "final_gate_passed",
    ]
    return {key: json_safe(row.get(key)) for key in keys}


def make_scan_cfg(base_cfg: Config, order: int) -> Config:
    return replace(
        base_cfg,
        total_action_dims=int(order),
        fourier_order=int(order),
        min_radius_mm=max(float(ABSOLUTE_RADIUS_FLOOR_MM), 1e-6),
        fourier_min_radius_margin_mm=0.0,
        structured_seed_enabled=False,
        candidate_pool_size=0,
        voltage_anchor_scan_enabled=False,
        voltage_anchor_scan_only=False,
    )


def normalize_coefficients(coeffs: Sequence[float], order: int, coeff_max: float) -> np.ndarray:
    out = np.zeros(int(order), dtype=np.float64)
    src = np.asarray(coeffs, dtype=np.float64).reshape(-1)
    out[: min(src.size, out.size)] = src[: min(src.size, out.size)]
    if out.size:
        out[0] = abs(float(out[0]))
        out[0] = float(np.clip(out[0], 0.0, coeff_max))
    if out.size > 1:
        out[1:] = np.clip(out[1:], -coeff_max, coeff_max)
    return out


def coefficient_signature(scaled_coeffs: np.ndarray, b_mm: float, order: int) -> Tuple[float, ...]:
    vals = list(np.asarray(scaled_coeffs, dtype=np.float64).reshape(-1))[: int(order)]
    while len(vals) < int(order):
        vals.append(0.0)
    vals.append(float(b_mm))
    return tuple(round(float(x), 7) for x in vals)


def near_min_length_mm(radii: np.ndarray, cfg: Config) -> float:
    r = np.asarray(radii, dtype=np.float64)
    min_r = float(np.min(r))
    threshold = min_r + max(0.10 * max(min_r, 1e-9), 0.003)
    return float(np.sum(r <= threshold) * cfg.height_mm / max(r.size - 1, 1))


def local_minima_count(radii: np.ndarray) -> int:
    r = np.asarray(radii, dtype=np.float64)
    if r.size < 3:
        return 0
    count = 0
    for idx in range(1, r.size - 1):
        if r[idx] <= r[idx - 1] and r[idx] <= r[idx + 1] and (r[idx] < r[idx - 1] or r[idx] < r[idx + 1]):
            count += 1
    if r[0] < r[1]:
        count += 1
    if r[-1] < r[-2]:
        count += 1
    return int(count)


def estimate_rank_score(row: Dict[str, Any], target_v: float) -> float:
    raw_v = finite_value(row.get("raw_estimated_voltage_v"), 0.0)
    min_r = finite_value(row.get("min_radius_estimate_mm"), 0.0)
    near_len = finite_value(row.get("near_min_length_estimate_mm"), 0.0)
    voltage_error = abs(raw_v - float(target_v))
    deficit = max(float(target_v) - raw_v, 0.0)
    excess = max(raw_v - float(target_v), 0.0)
    score = min_r
    score += 0.0008 * min(near_len, 15.0)
    score -= 0.0018 * voltage_error
    score -= 0.0060 * deficit
    score -= 0.0008 * excess
    if raw_v >= 0.98 * float(target_v):
        score += 0.015
    return float(score)


def evaluate_estimate(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    coeffs: Sequence[float],
    target_v: float,
    stage: str,
    coeff_max: float,
) -> Optional[Dict[str, Any]]:
    requested = normalize_coefficients(coeffs, cfg.fourier_order, coeff_max)
    radii, b_mm, scaled_coeffs = env.fourier_profile_from_coefficients(requested)
    radii = env.enforce_constraints(radii)
    estimate = env.estimate_voltage_for_target_temperature(radii, cfg.target_max_temp_c)
    raw_v = finite_value(estimate.get("estimated_voltage_v"))
    safe_v = finite_value(estimate.get("safe_voltage_v"), raw_v)
    if not (math.isfinite(raw_v) and math.isfinite(safe_v)):
        return None
    sig = coefficient_signature(np.asarray(scaled_coeffs, dtype=np.float64), float(b_mm), cfg.fourier_order)
    row: Dict[str, Any] = {
        "stage": stage,
        "requested_coefficients_mm": [float(x) for x in requested.tolist()],
        "scaled_coefficients_mm": [float(x) for x in np.asarray(scaled_coeffs, dtype=np.float64).tolist()],
        "fourier_b_mm": float(b_mm),
        "raw_estimated_voltage_v": raw_v,
        "safe_estimated_voltage_v": safe_v,
        "estimated_voltage_error_v": abs(raw_v - float(target_v)),
        "estimated_safe_voltage_error_v": abs(safe_v - float(target_v)),
        "target_resistance_ohm": finite_value(estimate.get("target_resistance_ohm")),
        "target_radiating_area_m2": finite_value(estimate.get("target_radiating_area_m2")),
        "target_radiation_balance_w": finite_value(estimate.get("target_radiation_balance_w")),
        "min_radius_estimate_mm": float(np.min(radii)),
        "max_radius_estimate_mm": float(np.max(radii)),
        "near_min_length_estimate_mm": near_min_length_mm(radii, cfg),
        "local_minima_count_estimate": local_minima_count(radii),
        "signature": sig,
    }
    row["estimated_maximin_score"] = estimate_rank_score(row, target_v)
    return row


def add_estimate_unique(
    items: List[Dict[str, Any]],
    seen: set[Tuple[float, ...]],
    item: Optional[Dict[str, Any]],
) -> bool:
    if item is None:
        return False
    sig = tuple(item["signature"])
    if sig in seen:
        return False
    seen.add(sig)
    items.append(item)
    return True


def relax_to_estimated_voltage_boundary(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    coeffs: Sequence[float],
    target_v: float,
    coeff_max: float,
    stage: str,
) -> Optional[Dict[str, Any]]:
    base = normalize_coefficients(coeffs, cfg.fourier_order, coeff_max)
    high_row = evaluate_estimate(env, cfg, base, target_v, stage + "_pre_relax", coeff_max)
    if high_row is None or finite_value(high_row.get("raw_estimated_voltage_v"), 0.0) < float(target_v):
        return None
    low = 0.0
    high = 1.0
    best: Optional[Dict[str, Any]] = high_row
    for _ in range(36):
        mid = 0.5 * (low + high)
        trial = base * mid
        row = evaluate_estimate(env, cfg, trial, target_v, stage, coeff_max)
        if row is None:
            low = mid
            continue
        if finite_value(row.get("raw_estimated_voltage_v"), 0.0) >= float(target_v):
            high = mid
            best = row
        else:
            low = mid
    return best


def random_direction(order: int, rng: np.random.Generator) -> np.ndarray:
    harmonics = np.arange(1, int(order) + 1, dtype=np.float64)
    decay = float(rng.choice(np.array([0.0, 0.25, 0.50, 0.75, 1.0, 1.25], dtype=np.float64)))
    direction = rng.normal(0.0, 1.0, int(order)) / np.power(harmonics, decay)
    if direction.size:
        direction[0] = abs(direction[0]) + 0.05
    norm = max(float(np.linalg.norm(direction)), 1e-12)
    return direction / norm


def scaled_direction_to_target_min(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    direction: Sequence[float],
    target_min_radius_mm: float,
    coeff_max: float,
) -> np.ndarray:
    d = normalize_coefficients(direction, cfg.fourier_order, coeff_max)
    max_abs = max(float(np.max(np.abs(d))), 1e-12)
    d = d / max_abs * coeff_max
    full_radii, _, _ = env.fourier_profile_from_coefficients(d)
    full_radii = env.enforce_constraints(full_radii)
    if float(np.min(full_radii)) > float(target_min_radius_mm):
        return d
    low = 0.0
    high = 1.0
    best = d.copy()
    for _ in range(34):
        mid = 0.5 * (low + high)
        trial = d * mid
        radii, _, _ = env.fourier_profile_from_coefficients(trial)
        radii = env.enforce_constraints(radii)
        if float(np.min(radii)) >= float(target_min_radius_mm):
            low = mid
            best = trial
        else:
            high = mid
    return best


def structured_coefficients(order: int, coeff_max: float) -> List[np.ndarray]:
    patterns: List[np.ndarray] = []
    harmonics = np.arange(1, int(order) + 1, dtype=np.float64)
    sign_patterns = [
        np.ones(int(order), dtype=np.float64),
        np.array([1.0 if i % 2 == 0 else -1.0 for i in range(int(order))], dtype=np.float64),
        np.array([1.0 if i % 3 == 0 else -1.0 for i in range(int(order))], dtype=np.float64),
        np.array([1.0 if i in (0, int(order) - 1) else -1.0 for i in range(int(order))], dtype=np.float64),
    ]
    for decay in (0.0, 0.35, 0.70, 1.0, 1.35):
        weights = 1.0 / np.power(harmonics, decay)
        for signs in sign_patterns:
            for scale in (0.8, 1.2, 1.8, 2.6, 3.6, 4.8):
                coeffs = signs * weights
                if coeffs[0] < 0.0:
                    coeffs = -coeffs
                coeffs = coeffs / max(float(np.linalg.norm(coeffs)), 1e-12) * float(scale)
                patterns.append(normalize_coefficients(coeffs, int(order), coeff_max))
    return patterns


def template_fit_coefficients(cfg: Config, order: int, valley_count: int, depth: float, width_frac: float) -> np.ndarray:
    z = np.linspace(0.0, cfg.height_mm, int(cfg.n_control), dtype=np.float64)
    phase = 2.0 * math.pi * z / max(float(cfg.height_mm), 1e-12)
    centers = np.linspace(0.12 * cfg.height_mm, 0.88 * cfg.height_mm, int(valley_count), dtype=np.float64)
    width = max(float(width_frac) * cfg.height_mm, 1e-6)
    template = np.zeros_like(z)
    for center in centers:
        template -= np.exp(-0.5 * ((z - float(center)) / width) ** 2)
    template -= float(np.mean(template))
    basis = np.stack([np.cos(float(n) * phase) for n in range(1, int(order) + 1)], axis=1)
    coeffs, *_ = np.linalg.lstsq(basis, template, rcond=None)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    if coeffs.size and coeffs[0] < 0.0:
        coeffs = -coeffs
    coeffs = coeffs / max(float(np.linalg.norm(coeffs)), 1e-12) * float(depth)
    return coeffs


def template_seed_coefficients(cfg: Config, order: int, coeff_max: float) -> List[np.ndarray]:
    seeds: List[np.ndarray] = []
    for valleys in range(1, min(int(order), 8) + 1):
        for width_frac in (0.020, 0.035, 0.055, 0.080):
            for depth in (0.8, 1.4, 2.0, 3.0, 4.2):
                seeds.append(normalize_coefficients(template_fit_coefficients(cfg, int(order), valleys, depth, width_frac), int(order), coeff_max))
    return seeds


def mutate_coefficients(base: Sequence[float], order: int, coeff_max: float, rng: np.random.Generator, sigma: float) -> np.ndarray:
    coeffs = normalize_coefficients(base, int(order), coeff_max)
    harmonics = np.arange(1, int(order) + 1, dtype=np.float64)
    noise = rng.normal(0.0, float(sigma), int(order)) / np.sqrt(harmonics)
    out = coeffs + noise
    return normalize_coefficients(out, int(order), coeff_max)


def select_parent_estimates(estimates: Sequence[Dict[str, Any]], target_v: float, count: int) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen: set[Tuple[float, ...]] = set()

    def add_many(items: Iterable[Dict[str, Any]], stop_at: int) -> None:
        for item in items:
            sig = tuple(item["signature"])
            if sig in seen:
                continue
            seen.add(sig)
            selected.append(item)
            if len(selected) >= int(stop_at):
                return

    near_or_above = [row for row in estimates if finite_value(row.get("raw_estimated_voltage_v"), 0.0) >= 0.94 * float(target_v)]
    add_many(sorted(near_or_above, key=lambda row: (-finite_value(row.get("min_radius_estimate_mm"), 0.0), finite_value(row.get("estimated_voltage_error_v"), 1e9))), max(int(count * 0.45), 1))
    add_many(sorted(estimates, key=lambda row: finite_value(row.get("estimated_voltage_error_v"), 1e9)), max(int(count * 0.70), 1))
    add_many(sorted(estimates, key=lambda row: finite_value(row.get("estimated_maximin_score"), -1e9), reverse=True), int(count))
    return selected[: int(count)]


def select_for_full_eval(candidates: Sequence[Dict[str, Any]], target_v: float, limit: int) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen: set[Tuple[float, ...]] = set()

    def add_many(items: Iterable[Dict[str, Any]], stop_at: int) -> None:
        for item in items:
            sig = tuple(item["signature"])
            if sig in seen:
                continue
            seen.add(sig)
            selected.append(item)
            if len(selected) >= int(stop_at):
                return

    near = [row for row in candidates if finite_value(row.get("raw_estimated_voltage_v"), 0.0) >= 0.94 * float(target_v)]
    above = [row for row in candidates if finite_value(row.get("raw_estimated_voltage_v"), 0.0) >= float(target_v)]
    add_many(sorted(above, key=lambda row: (-finite_value(row.get("min_radius_estimate_mm"), 0.0), finite_value(row.get("estimated_voltage_error_v"), 1e9))), max(int(limit * 0.35), 1))
    add_many(sorted(near, key=lambda row: (-finite_value(row.get("min_radius_estimate_mm"), 0.0), finite_value(row.get("estimated_voltage_error_v"), 1e9))), max(int(limit * 0.55), 1))
    add_many(sorted(candidates, key=lambda row: finite_value(row.get("estimated_voltage_error_v"), 1e9)), max(int(limit * 0.75), 1))
    add_many(sorted(candidates, key=lambda row: finite_value(row.get("estimated_maximin_score"), -1e9), reverse=True), int(limit))
    if len(selected) < int(limit):
        add_many(sorted(candidates, key=lambda row: finite_value(row.get("raw_estimated_voltage_v"), 0.0), reverse=True), int(limit))
    return selected[: int(limit)]


def evaluate_full_candidate(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    base_cfg: Config,
    estimate_row: Dict[str, Any],
    scan_index: int,
    stage: str,
) -> Tuple[Dict[str, Any], np.ndarray, Tuple[float, ...]]:
    requested = normalize_coefficients(estimate_row["requested_coefficients_mm"], cfg.fourier_order, max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0))
    radii, b_mm, scaled_coeffs = env.fourier_profile_from_coefficients(requested)
    radii = env.enforce_constraints(radii)
    metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
    gate = final_export_gate_status(metrics, cfg)
    target_v = float(base_cfg.voltage_anchor_target_v)
    applied_v = finite_value(metrics.get("applied_voltage_v"))
    max_temp_c = finite_value(metrics.get("max_temp_c"))
    min_r = float(np.min(radii))
    voltage_error = abs(applied_v - target_v)
    temp_error = abs(max_temp_c - float(cfg.target_max_temp_c))
    row: Dict[str, Any] = {
        "order": int(cfg.fourier_order),
        "scan_index": int(scan_index),
        "stage": stage,
        "requested_coefficients_mm": [float(x) for x in requested.tolist()],
        "scaled_coefficients_mm": [float(x) for x in np.asarray(scaled_coeffs, dtype=np.float64).tolist()],
        "fourier_b_mm": float(b_mm),
        "raw_estimated_voltage_v": finite_value(estimate_row.get("raw_estimated_voltage_v")),
        "safe_estimated_voltage_v": finite_value(estimate_row.get("safe_estimated_voltage_v")),
        "estimated_voltage_error_v": finite_value(estimate_row.get("estimated_voltage_error_v")),
        "estimated_maximin_score": finite_value(estimate_row.get("estimated_maximin_score")),
        "estimate_min_radius_mm": finite_value(estimate_row.get("min_radius_estimate_mm")),
        "estimate_near_min_length_mm": finite_value(estimate_row.get("near_min_length_estimate_mm")),
        "target_resistance_ohm": finite_value(estimate_row.get("target_resistance_ohm")),
        "target_radiating_area_m2": finite_value(estimate_row.get("target_radiating_area_m2")),
        "target_radiation_balance_w": finite_value(estimate_row.get("target_radiation_balance_w")),
        "final_gate_passed": bool(gate.get("passed", False)),
        "voltage_error_v": voltage_error,
        "temperature_target_abs_error_c": temp_error,
        "anchor_within_voltage_tolerance": bool(voltage_error <= float(base_cfg.voltage_anchor_tolerance_v)),
        "anchor_within_temperature_tolerance": bool(temp_error <= float(cfg.export_temperature_target_abs_tol_c)),
        "near_min_length_mm": near_min_length_mm(radii, cfg),
        "local_minima_count": local_minima_count(radii),
    }
    for key in [
        "applied_voltage_v",
        "max_temp_c",
        "min_radius_mm",
        "max_radius_mm",
        "resistance_ohm",
        "resistance_gain_initial",
        "joule_power_w",
        "power_ratio_initial",
        "net_radiation_w",
        "radiation_ratio",
        "lifecycle_radiation_ratio",
        "life_ratio",
        "effective_area_ratio",
        "hot_effective_area_ratio",
        "cold_effective_area_growth_ratio",
        "shape_change_l2_mm",
        "surface_temp_sigma_c",
        "tg_ratio_initial",
        "j_nonuniformity",
    ]:
        row[key] = metrics.get(key)
    row["anchor_reaches_target"] = bool(row["anchor_within_voltage_tolerance"] and row["anchor_within_temperature_tolerance"])
    row["full_maximin_score"] = float(
        min_r
        - 0.004 * voltage_error
        - 0.0008 * temp_error
        + (0.05 if row["anchor_within_voltage_tolerance"] else 0.0)
        + (0.05 if row["anchor_within_temperature_tolerance"] else 0.0)
    )
    sig = coefficient_signature(np.asarray(scaled_coeffs, dtype=np.float64), float(b_mm), cfg.fourier_order)
    return row, radii, sig


def save_axisymmetric_svg(path: Path, radii: np.ndarray, cfg: Config, title: str, subtitle: str) -> None:
    z = np.linspace(0.0, cfg.height_mm, int(cfg.n_control))
    r = np.asarray(radii, dtype=np.float64)
    pad_x = 1.2
    pad_y = 1.2
    width = cfg.height_mm + 2 * pad_x
    half_h = max(float(np.max(r)) + pad_y, 5.2)
    top = " ".join(f"{float(zz):.8g},{-float(rr):.8g}" for zz, rr in zip(z, r))
    bottom = " ".join(f"{float(zz):.8g},{float(rr):.8g}" for zz, rr in zip(z[::-1], r[::-1]))
    min_i = int(np.argmin(r))
    threshold = float(np.min(r)) + max(0.10 * float(np.min(r)), 0.003)
    neck_indices = np.where(r <= threshold)[0]
    neck_marks = "".join(
        f'<circle cx="{float(z[int(idx)]):.8g}" cy="0" r="0.16" fill="none" stroke="#e02020" stroke-width="0.055"/>'
        for idx in neck_indices
    )
    content = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="620" viewBox="{-pad_x} {-half_h} {width} {2 * half_h}">
  <title>{title}</title>
  <style>
    .title {{ font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; font-size: 0.34px; font-weight: 700; fill: #111; }}
    .small {{ font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; font-size: 0.18px; fill: #333; }}
    .axis {{ stroke: #333; stroke-width: 0.025; stroke-dasharray: 0.12 0.08; }}
    .grid {{ stroke: #ddd; stroke-width: 0.012; }}
    .body {{ fill: #c9c9c9; stroke: #222; stroke-width: 0.025; }}
  </style>
  <rect x="{-pad_x}" y="{-half_h}" width="{width}" height="{2 * half_h}" fill="#fff"/>
  <text class="title" x="0" y="{-half_h + 0.45}">{title}</text>
  <text class="small" x="0" y="{-half_h + 0.78}">{subtitle}</text>
  <line class="axis" x1="0" y1="0" x2="{cfg.height_mm}" y2="0"/>
  <line class="grid" x1="0" y1="{-float(np.max(r))}" x2="{cfg.height_mm}" y2="{-float(np.max(r))}"/>
  <line class="grid" x1="0" y1="{float(np.max(r))}" x2="{cfg.height_mm}" y2="{float(np.max(r))}"/>
  <polygon class="body" points="{top} {bottom}"/>
  {neck_marks}
  <text class="small" x="0" y="{half_h - 0.65}">actual min r = {float(r[min_i]):.6g} mm at z = {float(z[min_i]):.4g} mm；near-min length ≈ {near_min_length_mm(r, cfg):.4g} mm。</text>
  <text class="small" x="0" y="{half_h - 0.35}">纯 Fourier maximin 搜索：先满足 100V/温度锚点，再最大化实际最小半径。</text>
</svg>
'''
    path.write_text(content, encoding="utf-8")


def estimate_all_candidates_for_order(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    base_cfg: Config,
    rng: np.random.Generator,
    inherited_coeffs: Optional[np.ndarray],
) -> List[Dict[str, Any]]:
    target_v = float(base_cfg.voltage_anchor_target_v)
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
    estimates: List[Dict[str, Any]] = []
    seen: set[Tuple[float, ...]] = set()

    def add_coeffs(coeffs: Sequence[float], stage: str, try_relax: bool = True) -> None:
        item = evaluate_estimate(env, cfg, coeffs, target_v, stage, coeff_max)
        add_estimate_unique(estimates, seen, item)
        if try_relax:
            relaxed = relax_to_estimated_voltage_boundary(env, cfg, coeffs, target_v, coeff_max, stage + "_relaxed_to_raw100")
            add_estimate_unique(estimates, seen, relaxed)

    for warm in KNOWN_THIRD_ORDER_WARM_STARTS:
        add_coeffs(normalize_coefficients(warm, cfg.fourier_order, coeff_max), "known_third_order_padded")

    if inherited_coeffs is not None:
        inherited = normalize_coefficients(inherited_coeffs, cfg.fourier_order, coeff_max)
        add_coeffs(inherited, "inherited_previous_order")
        for sigma in (0.04, 0.08, 0.16, 0.32):
            for _ in range(48):
                add_coeffs(mutate_coefficients(inherited, cfg.fourier_order, coeff_max, rng, sigma), "inherited_mutation")

    for coeffs in structured_coefficients(cfg.fourier_order, coeff_max):
        add_coeffs(coeffs, "structured_sign_decay")

    for coeffs in template_seed_coefficients(cfg, cfg.fourier_order, coeff_max):
        add_coeffs(coeffs, "cosine_fit_multineck_seed")

    for _ in range(int(RANDOM_DIRECTIONS_PER_ORDER)):
        direction = random_direction(cfg.fourier_order, rng)
        if rng.random() < 0.70:
            target_min = float(rng.choice(np.asarray(TARGET_MIN_RADIUS_SAMPLES, dtype=np.float64)))
            coeffs = scaled_direction_to_target_min(env, cfg, direction, target_min, coeff_max)
            add_coeffs(coeffs, "random_direction_target_actual_min")
        else:
            scale = float(rng.uniform(0.45, 5.2))
            add_coeffs(direction * scale, "random_direction_free_scale")

    for generation in range(int(EVOLUTION_GENERATIONS)):
        parents = select_parent_estimates(estimates, target_v, int(PARENTS_PER_GENERATION))
        sigma = float([0.55, 0.32, 0.18, 0.09, 0.05][min(generation, 4)])
        for parent in parents:
            base = np.asarray(parent["requested_coefficients_mm"], dtype=np.float64)
            for _ in range(int(MUTATIONS_PER_PARENT)):
                add_coeffs(mutate_coefficients(base, cfg.fourier_order, coeff_max, rng, sigma), f"evolution_g{generation}")
            if finite_value(parent.get("raw_estimated_voltage_v"), 0.0) >= target_v:
                shrink = float(rng.uniform(0.84, 0.98))
                add_coeffs(base * shrink, f"evolution_g{generation}_shrink_high_v")

    return estimates


def full_evaluate_selected(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    base_cfg: Config,
    selected: Sequence[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    radii_by_sig: Dict[Tuple[float, ...], np.ndarray],
    evaluated_seen: set[Tuple[float, ...]],
    stage: str,
) -> None:
    for item in selected:
        row, radii, sig = evaluate_full_candidate(env, cfg, base_cfg, item, len(rows), stage)
        if sig in evaluated_seen:
            continue
        evaluated_seen.add(sig)
        rows.append(row)
        radii_by_sig[sig] = radii.copy()


def search_order(
    base_cfg: Config,
    order: int,
    rng: np.random.Generator,
    out: Path,
    inherited_coeffs: Optional[np.ndarray],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[np.ndarray], Optional[np.ndarray], Config]:
    cfg = make_scan_cfg(base_cfg, int(order))
    env = VoxelThermalTopologyEnv(cfg)
    target_v = float(base_cfg.voltage_anchor_target_v)
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)

    estimates = estimate_all_candidates_for_order(env, cfg, base_cfg, rng, inherited_coeffs)
    selected = select_for_full_eval(estimates, target_v, int(FULL_EVAL_LIMIT_PER_ORDER))
    rows: List[Dict[str, Any]] = []
    radii_by_sig: Dict[Tuple[float, ...], np.ndarray] = {}
    evaluated_seen: set[Tuple[float, ...]] = set()
    full_evaluate_selected(env, cfg, base_cfg, selected, rows, radii_by_sig, evaluated_seen, "estimate_selected_full_eval")

    # Local full-eval refinement uses the actual full-model best/tradeoff rows,
    # not only the estimate ranking. This is where maximin truly takes priority.
    refine_estimates: List[Dict[str, Any]] = []
    refine_seen: set[Tuple[float, ...]] = set()
    anchor_rows = [row for row in rows if bool(row.get("anchor_reaches_target"))]
    voltage_rows = [row for row in rows if bool(row.get("anchor_within_voltage_tolerance"))]
    seed_rows: List[Dict[str, Any]] = []
    seed_rows.extend(sorted(anchor_rows, key=lambda row: finite_value(row.get("min_radius_mm"), 0.0), reverse=True)[:LOCAL_FULL_SEED_COUNT])
    seed_rows.extend(sorted(voltage_rows, key=lambda row: finite_value(row.get("min_radius_mm"), 0.0), reverse=True)[:LOCAL_FULL_SEED_COUNT])
    seed_rows.extend(sorted(rows, key=lambda row: finite_value(row.get("full_maximin_score"), -1e9), reverse=True)[:LOCAL_FULL_SEED_COUNT])
    seed_rows.extend(sorted(rows, key=lambda row: (finite_value(row.get("voltage_error_v"), 1e9) / max(target_v, 1e-9) + finite_value(row.get("temperature_target_abs_error_c"), 1e9) / max(float(cfg.export_temperature_target_abs_tol_c), 1e-9)))[:LOCAL_FULL_SEED_COUNT])

    for seed in seed_rows:
        base = np.asarray(seed["scaled_coefficients_mm"], dtype=np.float64)
        for sigma in (0.035, 0.070, 0.140, 0.260):
            for _ in range(8):
                coeffs = mutate_coefficients(base, cfg.fourier_order, coeff_max, rng, sigma)
                item = evaluate_estimate(env, cfg, coeffs, target_v, "full_local_mutation", coeff_max)
                add_estimate_unique(refine_estimates, refine_seen, item)
                relaxed = relax_to_estimated_voltage_boundary(env, cfg, coeffs, target_v, coeff_max, "full_local_mutation_relaxed_to_raw100")
                add_estimate_unique(refine_estimates, refine_seen, relaxed)
        if finite_value(seed.get("raw_estimated_voltage_v"), 0.0) >= target_v:
            for shrink in np.linspace(0.88, 1.02, 8, dtype=np.float64):
                item = evaluate_estimate(env, cfg, base * float(shrink), target_v, "full_local_scale_probe", coeff_max)
                add_estimate_unique(refine_estimates, refine_seen, item)

    if refine_estimates:
        selected_refine = select_for_full_eval(refine_estimates, target_v, int(LOCAL_REFINE_FULL_EVAL_LIMIT))
        full_evaluate_selected(env, cfg, base_cfg, selected_refine, rows, radii_by_sig, evaluated_seen, "local_refined_full_eval")

    within_v = [row for row in rows if bool(row.get("anchor_within_voltage_tolerance"))]
    within_vt = [row for row in rows if bool(row.get("anchor_reaches_target"))]
    gate_passed = [row for row in rows if bool(row.get("final_gate_passed"))]
    best_anchor_maximin = best_max(within_vt, "min_radius_mm")
    best_voltage_only_maximin = best_max(within_v, "min_radius_mm")
    closest_voltage = best_min(rows, "voltage_error_v")
    closest_combined = min(
        rows,
        key=lambda row: finite_value(row.get("voltage_error_v"), 1e9) / max(target_v, 1e-9)
        + finite_value(row.get("temperature_target_abs_error_c"), 1e9) / max(float(cfg.export_temperature_target_abs_tol_c), 1e-9),
    ) if rows else None
    best_tradeoff = best_max(rows, "full_maximin_score")
    max_actual_min_any = best_max(rows, "min_radius_mm")

    chosen_for_export = best_anchor_maximin or best_voltage_only_maximin or closest_combined or best_tradeoff
    chosen_radii: Optional[np.ndarray] = None
    inherited_next: Optional[np.ndarray] = None
    if chosen_for_export is not None:
        chosen_coeffs = np.asarray(chosen_for_export["scaled_coefficients_mm"], dtype=np.float64)
        radii, b_mm, scaled = env.fourier_profile_from_coefficients(chosen_coeffs)
        radii = env.enforce_constraints(radii)
        sig = coefficient_signature(np.asarray(scaled, dtype=np.float64), float(b_mm), cfg.fourier_order)
        chosen_radii = radii_by_sig.get(sig, radii.copy())
        inherited_next = np.asarray(chosen_for_export["scaled_coefficients_mm"], dtype=np.float64)
        tag = f"order{int(order)}"
        save_radii_csv(out / f"fourier_maximin_anchor_{tag}_radii.csv", chosen_radii, cfg)
        save_profile_png(out / f"fourier_maximin_anchor_{tag}_profile.png", chosen_radii, cfg, f"Fourier maximin anchor {tag}")

    summary: Dict[str, Any] = {
        "order": int(order),
        "absolute_radius_floor_mm": float(cfg.min_radius_mm),
        "estimate_candidates": len(estimates),
        "full_evaluated_rows": len(rows),
        "counts": {
            "within_voltage_tolerance": len(within_v),
            "within_voltage_and_temperature_tolerance": len(within_vt),
            "final_gate_passed": len(gate_passed),
        },
        "stats": {
            key: finite_stats(rows, key)
            for key in [
                "applied_voltage_v",
                "raw_estimated_voltage_v",
                "min_radius_mm",
                "near_min_length_mm",
                "local_minima_count",
                "resistance_ohm",
                "net_radiation_w",
                "radiation_ratio",
                "hot_effective_area_ratio",
                "life_ratio",
                "j_nonuniformity",
                "tg_ratio_initial",
            ]
        },
        "best_by": {
            "maximin_radius_within_voltage_and_temperature_tolerance": compact_row(best_anchor_maximin),
            "maximin_radius_within_voltage_tolerance": compact_row(best_voltage_only_maximin),
            "closest_applied_voltage": compact_row(closest_voltage),
            "closest_combined_voltage_temperature": compact_row(closest_combined),
            "best_full_maximin_tradeoff": compact_row(best_tradeoff),
            "max_actual_min_radius_any_voltage": compact_row(max_actual_min_any),
        },
        "best_files": {
            "radii_csv": None if chosen_for_export is None else str(out / f"fourier_maximin_anchor_order{int(order)}_radii.csv"),
            "profile_png": None if chosen_for_export is None else str(out / f"fourier_maximin_anchor_order{int(order)}_profile.png"),
        },
    }
    return summary, rows, chosen_radii, inherited_next, cfg


def run_search() -> Dict[str, Any]:
    base_cfg = Config()
    out = Path(base_cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(RNG_SEED))

    order_summaries: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    inherited_coeffs: Optional[np.ndarray] = None
    global_best_anchor: Optional[Dict[str, Any]] = None
    global_best_radii: Optional[np.ndarray] = None
    global_best_cfg: Optional[Config] = None

    for order in ORDERS:
        summary, rows, chosen_radii, inherited_next, cfg = search_order(base_cfg, int(order), rng, out, inherited_coeffs)
        order_summaries.append(summary)
        all_rows.extend(rows)
        inherited_coeffs = inherited_next
        best_anchor = summary.get("best_by", {}).get("maximin_radius_within_voltage_and_temperature_tolerance")
        if best_anchor is not None:
            if global_best_anchor is None or finite_value(best_anchor.get("min_radius_mm"), 0.0) > finite_value(global_best_anchor.get("min_radius_mm"), 0.0):
                global_best_anchor = best_anchor
                global_best_radii = chosen_radii.copy() if chosen_radii is not None else None
                global_best_cfg = cfg
        print(json.dumps(json_safe({
            "order": int(order),
            "estimate_candidates": summary["estimate_candidates"],
            "full_evaluated_rows": summary["full_evaluated_rows"],
            "within_vt": summary["counts"]["within_voltage_and_temperature_tolerance"],
            "best_anchor_min_radius_mm": None if best_anchor is None else best_anchor.get("min_radius_mm"),
            "best_anchor_voltage_v": None if best_anchor is None else best_anchor.get("applied_voltage_v"),
            "best_anchor_temp_c": None if best_anchor is None else best_anchor.get("max_temp_c"),
        }), ensure_ascii=False))

    candidate_csv = out / "fourier_maximin_radius_anchor_candidates.csv"
    if all_rows:
        with candidate_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    summary_rows: List[Dict[str, Any]] = []
    for summary in order_summaries:
        best_anchor = summary.get("best_by", {}).get("maximin_radius_within_voltage_and_temperature_tolerance") or {}
        best_v = summary.get("best_by", {}).get("maximin_radius_within_voltage_tolerance") or {}
        closest = summary.get("best_by", {}).get("closest_combined_voltage_temperature") or {}
        tradeoff = summary.get("best_by", {}).get("best_full_maximin_tradeoff") or {}
        summary_rows.append({
            "order": summary["order"],
            "absolute_radius_floor_mm": summary["absolute_radius_floor_mm"],
            "estimate_candidates": summary["estimate_candidates"],
            "full_evaluated_rows": summary["full_evaluated_rows"],
            "within_voltage_tolerance": summary["counts"]["within_voltage_tolerance"],
            "within_voltage_and_temperature_tolerance": summary["counts"]["within_voltage_and_temperature_tolerance"],
            "best_anchor_min_radius_mm": best_anchor.get("min_radius_mm"),
            "best_anchor_applied_voltage_v": best_anchor.get("applied_voltage_v"),
            "best_anchor_max_temp_c": best_anchor.get("max_temp_c"),
            "best_anchor_near_min_length_mm": best_anchor.get("near_min_length_mm"),
            "best_anchor_local_minima_count": best_anchor.get("local_minima_count"),
            "best_anchor_resistance_ohm": best_anchor.get("resistance_ohm"),
            "best_anchor_radiation_ratio": best_anchor.get("radiation_ratio"),
            "best_voltage_only_min_radius_mm": best_v.get("min_radius_mm"),
            "best_voltage_only_max_temp_c": best_v.get("max_temp_c"),
            "closest_combined_min_radius_mm": closest.get("min_radius_mm"),
            "closest_combined_applied_voltage_v": closest.get("applied_voltage_v"),
            "closest_combined_max_temp_c": closest.get("max_temp_c"),
            "tradeoff_min_radius_mm": tradeoff.get("min_radius_mm"),
            "tradeoff_applied_voltage_v": tradeoff.get("applied_voltage_v"),
            "tradeoff_max_temp_c": tradeoff.get("max_temp_c"),
        })
    table_csv = out / "fourier_maximin_radius_anchor_summary_table.csv"
    with table_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        writer.writeheader()
        writer.writerows(summary_rows)

    if global_best_anchor is not None and global_best_radii is not None and global_best_cfg is not None:
        save_radii_csv(out / "fourier_maximin_radius_anchor_global_best_radii.csv", global_best_radii, global_best_cfg)
        save_profile_png(out / "fourier_maximin_radius_anchor_global_best_profile.png", global_best_radii, global_best_cfg, "Fourier maximin-radius voltage anchor global best")
        save_axisymmetric_svg(
            Path("fourier_maximin_radius_anchor_global_best.svg"),
            global_best_radii,
            global_best_cfg,
            "纯 Fourier maximin 半径 100V 锚点：全局最佳",
            "按实际最小半径最大化；只在满足 100V 与 2950℃ 容差的候选中排序。",
        )

    summary: Dict[str, Any] = {
        "purpose": "pure_fourier_maximin_actual_min_radius_voltage_anchor_search",
        "interpretation": "Search pure Fourier coefficient space directly. A 0.002 mm floor is only an absolute safety floor; selection maximizes the generated actual min_radius among candidates satisfying the 100 V / temperature anchor.",
        "scan_config": {
            "orders": list(ORDERS),
            "absolute_radius_floor_mm": ABSOLUTE_RADIUS_FLOOR_MM,
            "random_directions_per_order": RANDOM_DIRECTIONS_PER_ORDER,
            "target_min_radius_samples_mm_for_direction_scaling": list(TARGET_MIN_RADIUS_SAMPLES),
            "evolution_generations": EVOLUTION_GENERATIONS,
            "parents_per_generation": PARENTS_PER_GENERATION,
            "mutations_per_parent": MUTATIONS_PER_PARENT,
            "full_eval_limit_per_order": FULL_EVAL_LIMIT_PER_ORDER,
            "local_refine_full_eval_limit": LOCAL_REFINE_FULL_EVAL_LIMIT,
            "rng_seed": RNG_SEED,
            "target_voltage_v": base_cfg.voltage_anchor_target_v,
            "voltage_tolerance_v": base_cfg.voltage_anchor_tolerance_v,
            "target_max_temp_c": base_cfg.target_max_temp_c,
            "temperature_abs_tolerance_c": base_cfg.export_temperature_target_abs_tol_c,
            "coeff_max_mm": base_cfg.voltage_anchor_a1_max_mm,
        },
        "counts": {
            "orders": len(order_summaries),
            "candidate_rows": len(all_rows),
            "orders_with_voltage_and_temperature_anchor": sum(1 for summary in order_summaries if int(summary["counts"]["within_voltage_and_temperature_tolerance"]) > 0),
        },
        "global_best_maximin_anchor": global_best_anchor,
        "order_summaries": order_summaries,
        "output_files": {
            "summary_json": str(out / "fourier_maximin_radius_anchor_summary.json"),
            "summary_table_csv": str(table_csv),
            "candidate_csv": str(candidate_csv),
            "global_best_radii_csv": str(out / "fourier_maximin_radius_anchor_global_best_radii.csv"),
            "global_best_profile_png": str(out / "fourier_maximin_radius_anchor_global_best_profile.png"),
            "global_best_svg_current_dir": "fourier_maximin_radius_anchor_global_best.svg",
        },
    }
    with (out / "fourier_maximin_radius_anchor_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    summary = run_search()
    print("=== 纯 Fourier maximin 实际最小半径 100V 锚点搜索完成 ===")
    print(json.dumps(json_safe(summary["counts"]), ensure_ascii=False, indent=2))
    print("global_best_maximin_anchor")
    print(json.dumps(json_safe(summary["global_best_maximin_anchor"]), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe(summary["output_files"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
