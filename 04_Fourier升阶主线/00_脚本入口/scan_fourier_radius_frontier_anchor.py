#!/usr/bin/env python
"""Pure Fourier radius-frontier voltage-anchor search.

This script is stricter than the previous maximin script. It does not ask only
"which sampled point has the largest min radius". Instead, for each Fourier
order and each actual-radius floor, it asks a feasibility/frontier question:

    under r(z) >= radius_floor, how high can the 2950 C operating voltage go?

A floor is considered feasible only after full proxy evaluation finds a pure
Fourier profile within the voltage and temperature anchor tolerances. The next
order inherits a Pareto-like pool from many floors, not one best point.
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


ORDERS: Tuple[int, ...] = (3, 4, 5, 6, 8, 10, 12)
RADIUS_FLOORS_MM: Tuple[float, ...] = (
    0.0020,
    0.00225,
    0.00250,
    0.00275,
    0.00280,
    0.002825,
    0.00285,
    0.00286,
    0.002875,
    0.00288,
    0.002883,
    0.002885,
    0.00289,
    0.00290,
    0.002925,
    0.00295,
    0.002975,
    0.0030,
    0.00325,
    0.00350,
    0.0040,
    0.00450,
    0.0050,
    0.0060,
    0.0075,
    0.0100,
    0.0125,
    0.0150,
)
DUTY_FRACTIONS: Tuple[float, ...] = (0.04, 0.06, 0.08, 0.11, 0.15, 0.20, 0.28, 0.38, 0.52, 0.66, 0.72)
SMOOTH_PASSES: Tuple[int, ...] = (0, 1, 3, 6)
TEMPLATE_MULTIPLIERS: Tuple[float, ...] = (0.70, 0.90, 1.10, 1.40, 1.90, 2.60)
FULL_EVAL_PER_FLOOR: int = 64
LOCAL_PARENT_COUNT: int = 40
LOCAL_MUTATIONS_PER_PARENT: int = 6
NEXT_ORDER_FRONTIER_SIZE: int = 160
RNG_SEED: int = 20260503


WARM_STARTS: Tuple[Tuple[float, ...], ...] = (
    (1.1204147476973416, -1.200444372532866, -1.6005924967104879),
    (1.1343075507301181, -1.7014613260951774, -0.9007736432268586),
    (0.6672148034259657, 0.18802844534295296, 0.03461240091090061, -1.8993349832858748, -0.3286913750544788),
)


def finite_value(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    return out if math.isfinite(out) else float(default)


def best_max(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    items = [row for row in rows if math.isfinite(finite_value(row.get(key)))]
    if not items:
        return None
    return max(items, key=lambda row: finite_value(row.get(key)))


def best_min(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    items = [row for row in rows if math.isfinite(finite_value(row.get(key)))]
    if not items:
        return None
    return min(items, key=lambda row: finite_value(row.get(key)))


def finite_stats(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Optional[float]]:
    vals = [finite_value(row.get(key)) for row in rows]
    vals = [val for val in vals if math.isfinite(val)]
    if not vals:
        return {"min": None, "max": None, "mean": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {"min": float(np.min(arr)), "max": float(np.max(arr)), "mean": float(np.mean(arr))}


def make_floor_cfg(base_cfg: Config, order: int, radius_floor_mm: float) -> Config:
    return replace(
        base_cfg,
        total_action_dims=int(order),
        fourier_order=int(order),
        min_radius_mm=max(float(radius_floor_mm), 1e-6),
        fourier_min_radius_margin_mm=0.0,
        structured_seed_enabled=False,
        candidate_pool_size=0,
        voltage_anchor_scan_enabled=False,
        voltage_anchor_scan_only=False,
    )


def normalize_coefficients(coeffs: Sequence[float], order: int, coeff_max: float) -> np.ndarray:
    out = np.zeros(int(order), dtype=np.float64)
    src = np.asarray(coeffs, dtype=np.float64).reshape(-1)
    out[: min(out.size, src.size)] = src[: min(out.size, src.size)]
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


def near_floor_length_mm(radii: np.ndarray, cfg: Config) -> float:
    r = np.asarray(radii, dtype=np.float64)
    floor = float(cfg.min_radius_mm)
    threshold = floor + max(0.25 * floor, 0.002)
    return float(np.sum(r <= threshold) * cfg.height_mm / max(r.size - 1, 1))


def smooth_periodic(values: np.ndarray, passes: int) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    for _ in range(max(int(passes), 0)):
        out = 0.25 * np.roll(out, 1) + 0.50 * out + 0.25 * np.roll(out, -1)
    return out


def cosine_basis(cfg: Config, order: int) -> Tuple[np.ndarray, np.ndarray]:
    z = np.linspace(0.0, cfg.height_mm, int(cfg.n_control), dtype=np.float64)
    phase = 2.0 * math.pi * z / max(float(cfg.height_mm), 1e-12)
    basis = np.stack([np.cos(float(n) * phase) for n in range(1, int(order) + 1)], axis=1)
    return z, basis


def max_duty_for_floor(cfg: Config, floor_mm: float) -> float:
    r0_sq = float(cfg.radius0_mm) ** 2
    max_sq = float(cfg.max_radius_mm) ** 2
    floor_sq = float(floor_mm) ** 2
    if max_sq <= floor_sq:
        return 0.01
    return float(np.clip((max_sq - r0_sq) / max(max_sq - floor_sq, 1e-12), 0.01, 0.78))


def high_radius_for_duty(cfg: Config, floor_mm: float, duty: float) -> float:
    duty = float(np.clip(duty, 1e-4, 0.95))
    r0_sq = float(cfg.radius0_mm) ** 2
    floor_sq = float(floor_mm) ** 2
    high_sq = (r0_sq - duty * floor_sq) / max(1.0 - duty, 1e-12)
    return float(np.sqrt(max(high_sq, floor_sq)))


def fit_template_coefficients(cfg: Config, order: int, target_radius: np.ndarray, multiplier: float, coeff_max: float) -> np.ndarray:
    _, basis = cosine_basis(cfg, int(order))
    target = np.asarray(target_radius, dtype=np.float64)
    y = target - float(np.mean(target))
    coeffs, *_ = np.linalg.lstsq(basis, y, rcond=None)
    coeffs = np.asarray(coeffs, dtype=np.float64) * float(multiplier)
    return normalize_coefficients(coeffs, int(order), coeff_max)


def comb_template(cfg: Config, order: int, floor_mm: float, valleys: int, duty: float, smooth_passes: int, multiplier: float, coeff_max: float) -> Optional[np.ndarray]:
    duty = min(float(duty), 0.985 * max_duty_for_floor(cfg, floor_mm))
    if duty <= 0.005:
        return None
    high = high_radius_for_duty(cfg, floor_mm, duty)
    if high > float(cfg.max_radius_mm) * 1.002:
        return None
    z, _ = cosine_basis(cfg, int(order))
    phase = 2.0 * math.pi * z / max(float(cfg.height_mm), 1e-12)
    threshold = math.cos(math.pi * (1.0 - duty))
    low_mask = np.cos(float(valleys) * phase) <= threshold
    target = np.where(low_mask, float(floor_mm), high)
    target = smooth_periodic(target, int(smooth_passes))
    return fit_template_coefficients(cfg, int(order), target, float(multiplier), coeff_max)


def gaussian_valley_template(cfg: Config, order: int, floor_mm: float, valleys: int, width_frac: float, depth_scale: float, coeff_max: float) -> np.ndarray:
    z, _ = cosine_basis(cfg, int(order))
    centers = np.linspace(0.0, cfg.height_mm, int(valleys), endpoint=False, dtype=np.float64)
    width = max(float(width_frac) * cfg.height_mm, 1e-6)
    valley = np.zeros_like(z)
    for center in centers:
        dist = np.abs(z - float(center))
        dist = np.minimum(dist, cfg.height_mm - dist)
        valley += np.exp(-0.5 * (dist / width) ** 2)
    valley /= max(float(np.max(valley)), 1e-12)
    duty_guess = min(max(0.10 * valleys, 0.06), 0.985 * max_duty_for_floor(cfg, floor_mm))
    high = high_radius_for_duty(cfg, floor_mm, duty_guess)
    target = high - (high - float(floor_mm)) * valley
    return fit_template_coefficients(cfg, int(order), target, float(depth_scale), coeff_max)


def evaluate_estimate(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    coeffs: Sequence[float],
    base_cfg: Config,
    stage: str,
) -> Optional[Dict[str, Any]]:
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
    requested = normalize_coefficients(coeffs, cfg.fourier_order, coeff_max)
    radii, b_mm, scaled = env.fourier_profile_from_coefficients(requested)
    radii = env.enforce_constraints(radii)
    estimate = env.estimate_voltage_for_target_temperature(radii, cfg.target_max_temp_c)
    raw_v = finite_value(estimate.get("estimated_voltage_v"))
    safe_v = finite_value(estimate.get("safe_voltage_v"), raw_v)
    if not (math.isfinite(raw_v) and math.isfinite(safe_v)):
        return None
    min_r = float(np.min(radii))
    near_len = near_floor_length_mm(radii, cfg)
    minima = local_minima_count(radii)
    floor_gap = max(min_r - float(cfg.min_radius_mm), 0.0)
    score = raw_v + 0.80 * near_len + 0.25 * minima + 8.0 * min_r - 5.0 * floor_gap
    sig = coefficient_signature(np.asarray(scaled, dtype=np.float64), float(b_mm), cfg.fourier_order)
    return {
        "stage": stage,
        "requested_coefficients_mm": [float(x) for x in requested.tolist()],
        "scaled_coefficients_mm": [float(x) for x in np.asarray(scaled, dtype=np.float64).tolist()],
        "fourier_b_mm": float(b_mm),
        "raw_estimated_voltage_v": raw_v,
        "safe_estimated_voltage_v": safe_v,
        "estimated_voltage_error_v": abs(raw_v - float(base_cfg.voltage_anchor_target_v)),
        "target_resistance_ohm": finite_value(estimate.get("target_resistance_ohm")),
        "target_radiation_balance_w": finite_value(estimate.get("target_radiation_balance_w")),
        "target_radiating_area_m2": finite_value(estimate.get("target_radiating_area_m2")),
        "min_radius_estimate_mm": min_r,
        "max_radius_estimate_mm": float(np.max(radii)),
        "near_floor_length_estimate_mm": near_len,
        "local_minima_count_estimate": minima,
        "frontier_estimate_score": float(score),
        "signature": sig,
    }


def add_unique(items: List[Dict[str, Any]], seen: set[Tuple[float, ...]], item: Optional[Dict[str, Any]]) -> bool:
    if item is None:
        return False
    sig = tuple(item["signature"])
    if sig in seen:
        return False
    seen.add(sig)
    items.append(item)
    return True


def mutate_coefficients(base: Sequence[float], order: int, coeff_max: float, rng: np.random.Generator, sigma: float) -> np.ndarray:
    coeffs = normalize_coefficients(base, int(order), coeff_max)
    harmonics = np.arange(1, int(order) + 1, dtype=np.float64)
    noise = rng.normal(0.0, float(sigma), int(order)) / np.sqrt(harmonics)
    return normalize_coefficients(coeffs + noise, int(order), coeff_max)


def select_estimates_for_full_eval(estimates: Sequence[Dict[str, Any]], target_v: float, limit: int) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen: set[Tuple[float, ...]] = set()

    def add_many(rows: Iterable[Dict[str, Any]], stop_at: int) -> None:
        for row in rows:
            sig = tuple(row["signature"])
            if sig in seen:
                continue
            seen.add(sig)
            selected.append(row)
            if len(selected) >= int(stop_at):
                return

    near_target = [row for row in estimates if finite_value(row.get("raw_estimated_voltage_v"), 0.0) >= 0.92 * float(target_v)]
    add_many(sorted(near_target, key=lambda row: (-finite_value(row.get("min_radius_estimate_mm"), 0.0), abs(finite_value(row.get("raw_estimated_voltage_v"), 0.0) - float(target_v)), -finite_value(row.get("near_floor_length_estimate_mm"), 0.0))), max(int(limit * 0.25), 1))
    add_many(sorted(estimates, key=lambda row: (finite_value(row.get("raw_estimated_voltage_v"), 0.0), finite_value(row.get("min_radius_estimate_mm"), 0.0)), reverse=True), max(int(limit * 0.45), 1))
    add_many(sorted(estimates, key=lambda row: finite_value(row.get("frontier_estimate_score"), -1e9), reverse=True), max(int(limit * 0.70), 1))
    add_many(sorted(estimates, key=lambda row: (abs(finite_value(row.get("raw_estimated_voltage_v"), 0.0) - float(target_v)), -finite_value(row.get("min_radius_estimate_mm"), 0.0), -finite_value(row.get("near_floor_length_estimate_mm"), 0.0))), max(int(limit * 0.90), 1))
    add_many(sorted(estimates, key=lambda row: finite_value(row.get("target_resistance_ohm"), 0.0), reverse=True), int(limit))
    return selected[: int(limit)]


def evaluate_full(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    base_cfg: Config,
    estimate_row: Dict[str, Any],
    order: int,
    floor_mm: float,
    scan_index: int,
) -> Tuple[Dict[str, Any], np.ndarray, Tuple[float, ...]]:
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
    requested = normalize_coefficients(estimate_row["requested_coefficients_mm"], int(order), coeff_max)
    radii, b_mm, scaled = env.fourier_profile_from_coefficients(requested)
    radii = env.enforce_constraints(radii)
    metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
    gate = final_export_gate_status(metrics, cfg)
    target_v = float(base_cfg.voltage_anchor_target_v)
    applied_v = finite_value(metrics.get("applied_voltage_v"))
    max_temp_c = finite_value(metrics.get("max_temp_c"))
    voltage_error = abs(applied_v - target_v)
    temp_error = abs(max_temp_c - float(cfg.target_max_temp_c))
    row: Dict[str, Any] = {
        "order": int(order),
        "radius_floor_mm": float(floor_mm),
        "scan_index": int(scan_index),
        "stage": estimate_row.get("stage"),
        "requested_coefficients_mm": [float(x) for x in requested.tolist()],
        "scaled_coefficients_mm": [float(x) for x in np.asarray(scaled, dtype=np.float64).tolist()],
        "fourier_b_mm": float(b_mm),
        "raw_estimated_voltage_v": finite_value(estimate_row.get("raw_estimated_voltage_v")),
        "safe_estimated_voltage_v": finite_value(estimate_row.get("safe_estimated_voltage_v")),
        "estimate_min_radius_mm": finite_value(estimate_row.get("min_radius_estimate_mm")),
        "estimate_near_floor_length_mm": finite_value(estimate_row.get("near_floor_length_estimate_mm")),
        "target_resistance_ohm": finite_value(estimate_row.get("target_resistance_ohm")),
        "target_radiation_balance_w": finite_value(estimate_row.get("target_radiation_balance_w")),
        "target_radiating_area_m2": finite_value(estimate_row.get("target_radiating_area_m2")),
        "voltage_error_v": voltage_error,
        "temperature_target_abs_error_c": temp_error,
        "anchor_within_voltage_tolerance": bool(voltage_error <= float(base_cfg.voltage_anchor_tolerance_v)),
        "anchor_within_temperature_tolerance": bool(temp_error <= float(cfg.export_temperature_target_abs_tol_c)),
        "near_floor_length_mm": near_floor_length_mm(radii, cfg),
        "local_minima_count": local_minima_count(radii),
        "final_gate_passed": bool(gate.get("passed", False)),
    }
    for key in [
        "applied_voltage_v",
        "max_temp_c",
        "min_radius_mm",
        "max_radius_mm",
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
    ]:
        row[key] = metrics.get(key)
    row["anchor_reaches_target"] = bool(row["anchor_within_voltage_tolerance"] and row["anchor_within_temperature_tolerance"])
    row["frontier_full_score"] = float(
        20.0 * finite_value(row.get("min_radius_mm"), 0.0)
        + 5.0 * float(floor_mm)
        + min(applied_v, 120.0) / 100.0
        + 0.01 * row["near_floor_length_mm"]
        - 0.002 * row["temperature_target_abs_error_c"]
        + (1.0 if row["anchor_reaches_target"] else 0.0)
    )
    sig = coefficient_signature(np.asarray(scaled, dtype=np.float64), float(b_mm), int(order))
    return row, radii, sig


def generate_estimates_for_floor(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    base_cfg: Config,
    floor_mm: float,
    inherited_pool: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    order = int(cfg.fourier_order)
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
    estimates: List[Dict[str, Any]] = []
    seen: set[Tuple[float, ...]] = set()

    def add(coeffs: Sequence[float], stage: str) -> None:
        add_unique(estimates, seen, evaluate_estimate(env, cfg, coeffs, base_cfg, stage))

    for warm in WARM_STARTS:
        add(normalize_coefficients(warm, order, coeff_max), "warm_start_padded")
    for coeffs in inherited_pool:
        base = normalize_coefficients(coeffs, order, coeff_max)
        add(base, "inherited_frontier")
        for sigma in (0.035, 0.075, 0.16):
            for _ in range(5):
                add(mutate_coefficients(base, order, coeff_max, rng, sigma), "inherited_frontier_mutation")

    max_valleys = max(1, min(order, 10))
    for valleys in range(1, max_valleys + 1):
        for duty in DUTY_FRACTIONS:
            for passes in SMOOTH_PASSES:
                for mult in TEMPLATE_MULTIPLIERS:
                    coeffs = comb_template(cfg, order, floor_mm, valleys, duty, passes, mult, coeff_max)
                    if coeffs is not None:
                        add(coeffs, "comb_plateau_template")
        for width_frac in (0.010, 0.018, 0.030, 0.050, 0.080):
            for depth_scale in (0.8, 1.1, 1.5, 2.1, 3.0):
                add(gaussian_valley_template(cfg, order, floor_mm, valleys, width_frac, depth_scale, coeff_max), "gaussian_multivalley_template")

    parents = select_estimates_for_full_eval(estimates, float(base_cfg.voltage_anchor_target_v), int(LOCAL_PARENT_COUNT))
    for parent in parents:
        base = np.asarray(parent["scaled_coefficients_mm"], dtype=np.float64)
        for sigma in (0.025, 0.055, 0.12, 0.25):
            for _ in range(int(LOCAL_MUTATIONS_PER_PARENT)):
                add(mutate_coefficients(base, order, coeff_max, rng, sigma), "estimate_local_mutation")
        for scale in (0.92, 0.97, 1.03, 1.08):
            add(base * float(scale), "estimate_local_scale_probe")

    return estimates


def compact_row(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    keys = [
        "order",
        "radius_floor_mm",
        "stage",
        "scaled_coefficients_mm",
        "applied_voltage_v",
        "raw_estimated_voltage_v",
        "voltage_error_v",
        "max_temp_c",
        "temperature_target_abs_error_c",
        "min_radius_mm",
        "near_floor_length_mm",
        "local_minima_count",
        "resistance_ohm",
        "radiation_ratio",
        "life_ratio",
        "j_nonuniformity",
        "anchor_reaches_target",
    ]
    return {key: json_safe(row.get(key)) for key in keys}


def search_floor(
    base_cfg: Config,
    order: int,
    floor_mm: float,
    inherited_pool: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[np.ndarray]]:
    cfg = make_floor_cfg(base_cfg, int(order), float(floor_mm))
    env = VoxelThermalTopologyEnv(cfg)
    estimates = generate_estimates_for_floor(env, cfg, base_cfg, float(floor_mm), inherited_pool, rng)
    selected = select_estimates_for_full_eval(estimates, float(base_cfg.voltage_anchor_target_v), int(FULL_EVAL_PER_FLOOR))

    rows: List[Dict[str, Any]] = []
    best_radii: Optional[np.ndarray] = None
    best_radii_score = -float("inf")
    seen_full: set[Tuple[float, ...]] = set()
    for item in selected:
        row, radii, sig = evaluate_full(env, cfg, base_cfg, item, int(order), float(floor_mm), len(rows))
        if sig in seen_full:
            continue
        seen_full.add(sig)
        rows.append(row)
        score = finite_value(row.get("frontier_full_score"), -1e9)
        if score > best_radii_score:
            best_radii_score = score
            best_radii = radii.copy()

    within_v = [row for row in rows if bool(row.get("anchor_within_voltage_tolerance"))]
    within_vt = [row for row in rows if bool(row.get("anchor_reaches_target"))]
    max_raw = best_max(rows, "raw_estimated_voltage_v")
    max_applied = best_max(rows, "applied_voltage_v")
    best_anchor = max(
        within_vt,
        key=lambda row: (
            finite_value(row.get("min_radius_mm"), 0.0),
            finite_value(row.get("radius_floor_mm"), 0.0),
            finite_value(row.get("near_floor_length_mm"), 0.0),
            -finite_value(row.get("temperature_target_abs_error_c"), 1e9),
        ),
    ) if within_vt else None
    closest = best_min(rows, "voltage_error_v")

    chosen_radii_row = best_anchor or max_raw or closest
    if chosen_radii_row is not None:
        coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
        coeffs = normalize_coefficients(chosen_radii_row.get("scaled_coefficients_mm", []), int(order), coeff_max)
        chosen_radii, _, _ = env.fourier_profile_from_coefficients(coeffs)
        best_radii = env.enforce_constraints(chosen_radii).copy()
    summary = {
        "order": int(order),
        "radius_floor_mm": float(floor_mm),
        "estimate_candidates": len(estimates),
        "full_evaluated_rows": len(rows),
        "counts": {
            "within_voltage_tolerance": len(within_v),
            "within_voltage_and_temperature_tolerance": len(within_vt),
        },
        "stats": {
            key: finite_stats(rows, key)
            for key in ["applied_voltage_v", "raw_estimated_voltage_v", "min_radius_mm", "near_floor_length_mm", "local_minima_count", "resistance_ohm", "radiation_ratio", "j_nonuniformity"]
        },
        "best_by": {
            "max_raw_estimated_voltage": compact_row(max_raw),
            "max_applied_voltage": compact_row(max_applied),
            "best_anchor_within_voltage_and_temperature": compact_row(best_anchor),
            "closest_applied_voltage": compact_row(closest),
        },
    }
    return summary, rows, best_radii


def select_next_order_frontier(rows: Sequence[Dict[str, Any]], order: int, coeff_max: float) -> List[np.ndarray]:
    selected: List[np.ndarray] = []
    seen: set[Tuple[float, ...]] = set()

    def add_row(row: Dict[str, Any]) -> None:
        coeffs = normalize_coefficients(row.get("scaled_coefficients_mm", []), int(order), coeff_max)
        sig = tuple(round(float(x), 7) for x in coeffs.tolist())
        if sig in seen:
            return
        seen.add(sig)
        selected.append(coeffs)

    anchors = [row for row in rows if bool(row.get("anchor_reaches_target"))]
    for row in sorted(anchors, key=lambda r: (finite_value(r.get("min_radius_mm"), 0.0), finite_value(r.get("radius_floor_mm"), 0.0), finite_value(r.get("near_floor_length_mm"), 0.0)), reverse=True):
        add_row(row)
    for row in sorted(rows, key=lambda r: (finite_value(r.get("min_radius_mm"), 0.0), finite_value(r.get("raw_estimated_voltage_v"), 0.0), finite_value(r.get("near_floor_length_mm"), 0.0)), reverse=True):
        add_row(row)
    for row in sorted(rows, key=lambda r: (finite_value(r.get("radius_floor_mm"), 0.0), finite_value(r.get("raw_estimated_voltage_v"), 0.0)), reverse=True):
        add_row(row)
    for row in sorted(rows, key=lambda r: finite_value(r.get("frontier_full_score"), -1e9), reverse=True):
        add_row(row)
    return selected[: int(NEXT_ORDER_FRONTIER_SIZE)]


def run_search() -> Dict[str, Any]:
    base_cfg = Config()
    out = Path(base_cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(RNG_SEED))
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)

    inherited_pool: List[np.ndarray] = []
    floor_summaries: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    global_best_anchor: Optional[Dict[str, Any]] = None
    global_best_radii: Optional[np.ndarray] = None
    global_best_cfg: Optional[Config] = None

    for order in ORDERS:
        order_rows: List[Dict[str, Any]] = []
        for floor in RADIUS_FLOORS_MM:
            summary, rows, best_radii = search_floor(base_cfg, int(order), float(floor), inherited_pool, rng)
            floor_summaries.append(summary)
            order_rows.extend(rows)
            all_rows.extend(rows)
            anchor = summary.get("best_by", {}).get("best_anchor_within_voltage_and_temperature")
            if anchor is not None:
                if global_best_anchor is None or (
                    finite_value(anchor.get("min_radius_mm"), 0.0),
                    finite_value(anchor.get("radius_floor_mm"), 0.0),
                    finite_value(anchor.get("near_floor_length_mm"), 0.0),
                ) > (
                    finite_value(global_best_anchor.get("min_radius_mm"), 0.0),
                    finite_value(global_best_anchor.get("radius_floor_mm"), 0.0),
                    finite_value(global_best_anchor.get("near_floor_length_mm"), 0.0),
                ):
                    global_best_anchor = anchor
                    global_best_radii = best_radii.copy() if best_radii is not None else None
                    global_best_cfg = make_floor_cfg(base_cfg, int(order), float(floor))
            max_raw = summary.get("best_by", {}).get("max_raw_estimated_voltage") or {}
            print(json.dumps(json_safe({
                "order": int(order),
                "floor_mm": float(floor),
                "max_raw_estimated_v": max_raw.get("raw_estimated_voltage_v"),
                "max_applied_v": max_raw.get("applied_voltage_v"),
                "anchors": summary["counts"]["within_voltage_and_temperature_tolerance"],
            }), ensure_ascii=False))
        inherited_pool = select_next_order_frontier(order_rows, int(order), coeff_max)

    candidate_csv = out / "fourier_radius_frontier_anchor_candidates.csv"
    if all_rows:
        with candidate_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    table_rows: List[Dict[str, Any]] = []
    for summary in floor_summaries:
        max_raw = summary.get("best_by", {}).get("max_raw_estimated_voltage") or {}
        anchor = summary.get("best_by", {}).get("best_anchor_within_voltage_and_temperature") or {}
        closest = summary.get("best_by", {}).get("closest_applied_voltage") or {}
        table_rows.append({
            "order": summary["order"],
            "radius_floor_mm": summary["radius_floor_mm"],
            "estimate_candidates": summary["estimate_candidates"],
            "full_evaluated_rows": summary["full_evaluated_rows"],
            "within_voltage_tolerance": summary["counts"]["within_voltage_tolerance"],
            "within_voltage_and_temperature_tolerance": summary["counts"]["within_voltage_and_temperature_tolerance"],
            "max_raw_estimated_voltage_v": max_raw.get("raw_estimated_voltage_v"),
            "max_raw_applied_voltage_v": max_raw.get("applied_voltage_v"),
            "max_raw_temp_c": max_raw.get("max_temp_c"),
            "max_raw_near_floor_length_mm": max_raw.get("near_floor_length_mm"),
            "max_raw_local_minima_count": max_raw.get("local_minima_count"),
            "anchor_applied_voltage_v": anchor.get("applied_voltage_v"),
            "anchor_max_temp_c": anchor.get("max_temp_c"),
            "anchor_min_radius_mm": anchor.get("min_radius_mm"),
            "anchor_near_floor_length_mm": anchor.get("near_floor_length_mm"),
            "anchor_local_minima_count": anchor.get("local_minima_count"),
            "closest_applied_voltage_v": closest.get("applied_voltage_v"),
            "closest_max_temp_c": closest.get("max_temp_c"),
            "closest_min_radius_mm": closest.get("min_radius_mm"),
        })
    table_csv = out / "fourier_radius_frontier_anchor_summary_table.csv"
    with table_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()) if table_rows else [])
        writer.writeheader()
        writer.writerows(table_rows)

    if global_best_anchor is not None and global_best_radii is not None and global_best_cfg is not None:
        save_radii_csv(out / "fourier_radius_frontier_anchor_global_best_radii.csv", global_best_radii, global_best_cfg)
        save_profile_png(out / "fourier_radius_frontier_anchor_global_best_profile.png", global_best_radii, global_best_cfg, "Pure Fourier radius-frontier global best anchor")

    summary: Dict[str, Any] = {
        "purpose": "pure_fourier_radius_floor_frontier_voltage_anchor_search",
        "interpretation": "For each order and radius floor, maximize attainable voltage under r(z)>=floor, then full-evaluate promising pure Fourier candidates. Feasible anchors are ranked by actual min_radius_mm first, not by the floor label. The next order inherits a frontier pool, not one best coefficient vector.",
        "scan_config": {
            "orders": list(ORDERS),
            "radius_floors_mm": list(RADIUS_FLOORS_MM),
            "duty_fractions": list(DUTY_FRACTIONS),
            "smooth_passes": list(SMOOTH_PASSES),
            "template_multipliers": list(TEMPLATE_MULTIPLIERS),
            "full_eval_per_floor": FULL_EVAL_PER_FLOOR,
            "local_parent_count": LOCAL_PARENT_COUNT,
            "local_mutations_per_parent": LOCAL_MUTATIONS_PER_PARENT,
            "next_order_frontier_size": NEXT_ORDER_FRONTIER_SIZE,
            "rng_seed": RNG_SEED,
            "target_voltage_v": base_cfg.voltage_anchor_target_v,
            "voltage_tolerance_v": base_cfg.voltage_anchor_tolerance_v,
            "target_max_temp_c": base_cfg.target_max_temp_c,
            "temperature_abs_tolerance_c": base_cfg.export_temperature_target_abs_tol_c,
        },
        "counts": {
            "floor_combos": len(floor_summaries),
            "candidate_rows": len(all_rows),
            "feasible_floor_combos": sum(1 for item in floor_summaries if int(item["counts"]["within_voltage_and_temperature_tolerance"]) > 0),
        },
        "global_best_anchor_by_actual_min_radius": global_best_anchor,
        "global_best_anchor_by_radius_floor": global_best_anchor,
        "floor_summaries": floor_summaries,
        "output_files": {
            "summary_json": str(out / "fourier_radius_frontier_anchor_summary.json"),
            "summary_table_csv": str(table_csv),
            "candidate_csv": str(candidate_csv),
            "global_best_radii_csv": str(out / "fourier_radius_frontier_anchor_global_best_radii.csv"),
            "global_best_profile_png": str(out / "fourier_radius_frontier_anchor_global_best_profile.png"),
        },
    }
    with (out / "fourier_radius_frontier_anchor_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    summary = run_search()
    print("=== Pure Fourier radius-frontier anchor search done ===")
    print(json.dumps(json_safe(summary["counts"]), ensure_ascii=False, indent=2))
    print("global_best_anchor_by_actual_min_radius")
    print(json.dumps(json_safe(summary["global_best_anchor_by_actual_min_radius"]), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe(summary["output_files"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
