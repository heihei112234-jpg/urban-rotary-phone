#!/usr/bin/env python
"""High-order pure Fourier finite-radius voltage-anchor search.

This is the next step after the order/min-radius ladder scan. It still uses
only the Fourier axisymmetric radius family, but searches higher orders more
aggressively with random directions and local mutation. The goal is to test
whether 100 V can be recovered after raising the minimum radius above the
0.002 mm singular-neck anchor.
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


ORDERS: Tuple[int, ...] = (8, 10, 12)
MIN_RADIUS_LADDER_MM: Tuple[float, ...] = (0.005, 0.01)
RANDOM_SAMPLES_PER_COMBO: int = 7000
LOCAL_SEED_COUNT: int = 48
MUTATIONS_PER_SEED: int = 36
FULL_EVAL_LIMIT_PER_COMBO: int = 220
TARGET_HIGH_VOLTAGE_KEEP: int = 80
RNG_SEED: int = 20260501


def finite_stats(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Optional[float]]:
    values: List[float] = []
    for row in rows:
        try:
            value = float(row.get(key))
        except Exception:
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        return {"min": None, "max": None, "mean": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"min": float(np.min(arr)), "max": float(np.max(arr)), "mean": float(np.mean(arr))}


def compact_row(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    keys = [
        "combo_index",
        "scan_index",
        "order",
        "min_radius_constraint_mm",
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
        "resistance_ohm",
        "resistance_gain_initial",
        "joule_power_w",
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
        "final_gate_passed",
    ]
    return {key: json_safe(row.get(key)) for key in keys}


def best_min(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    items = [row for row in rows if row.get(key) is not None and math.isfinite(float(row[key]))]
    if not items:
        return None
    return min(items, key=lambda item: float(item[key]))


def best_max(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    items = [row for row in rows if row.get(key) is not None and math.isfinite(float(row[key]))]
    if not items:
        return None
    return max(items, key=lambda item: float(item[key]))


def make_scan_cfg(base_cfg: Config, order: int, min_radius_mm: float) -> Config:
    return replace(
        base_cfg,
        total_action_dims=int(order),
        fourier_order=int(order),
        min_radius_mm=max(float(min_radius_mm), 1e-6),
        fourier_min_radius_margin_mm=0.0,
        structured_seed_enabled=False,
        candidate_pool_size=0,
        voltage_anchor_scan_enabled=False,
        voltage_anchor_scan_only=False,
    )


def coefficient_signature(scaled_coeffs: np.ndarray, b_mm: float, order: int) -> Tuple[float, ...]:
    vals = list(np.asarray(scaled_coeffs, dtype=np.float64).reshape(-1))[: int(order)]
    while len(vals) < int(order):
        vals.append(0.0)
    vals.append(float(b_mm))
    return tuple(round(float(x), 7) for x in vals)


def random_coefficients(order: int, coeff_max: float, rng: np.random.Generator) -> np.ndarray:
    harmonics = np.arange(1, int(order) + 1, dtype=np.float64)
    decay = float(rng.choice(np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)))
    coeffs = rng.normal(0.0, 1.0, int(order)) / np.power(harmonics, decay)
    coeffs[0] = abs(coeffs[0])
    norm = max(float(np.linalg.norm(coeffs)), 1e-12)
    scale = float(rng.uniform(1.0, 5.2))
    coeffs = coeffs / norm * scale
    coeffs[0] = float(np.clip(coeffs[0], 0.0, coeff_max))
    coeffs[1:] = np.clip(coeffs[1:], -coeff_max, coeff_max)
    return coeffs.astype(np.float64)


def structured_coefficients(order: int, coeff_max: float) -> List[np.ndarray]:
    patterns: List[np.ndarray] = []
    harmonics = np.arange(1, int(order) + 1, dtype=np.float64)
    base_signs = [
        np.ones(int(order), dtype=np.float64),
        np.array([1.0 if i % 2 == 0 else -1.0 for i in range(int(order))], dtype=np.float64),
        np.array([1.0 if i % 3 == 0 else -1.0 for i in range(int(order))], dtype=np.float64),
    ]
    for decay in (0.0, 0.35, 0.70, 1.0):
        weights = 1.0 / np.power(harmonics, decay)
        for signs in base_signs:
            for scale in (1.2, 1.8, 2.2, 3.2, 4.4):
                coeffs = signs * weights
                coeffs[0] = abs(coeffs[0])
                coeffs = coeffs / max(float(np.linalg.norm(coeffs)), 1e-12) * float(scale)
                coeffs[0] = float(np.clip(coeffs[0], 0.0, coeff_max))
                coeffs[1:] = np.clip(coeffs[1:], -coeff_max, coeff_max)
                patterns.append(coeffs.astype(np.float64))
    return patterns


def mutate_coefficients(base: Sequence[float], coeff_max: float, rng: np.random.Generator, sigma: float) -> np.ndarray:
    coeffs = np.asarray(base, dtype=np.float64).copy()
    noise = rng.normal(0.0, float(sigma), coeffs.size)
    coeffs = coeffs + noise
    coeffs[0] = float(np.clip(abs(coeffs[0]), 0.0, coeff_max))
    coeffs[1:] = np.clip(coeffs[1:], -coeff_max, coeff_max)
    return coeffs


def near_min_length_mm(radii: np.ndarray, cfg: Config) -> float:
    r = np.asarray(radii, dtype=np.float64)
    threshold = float(cfg.min_radius_mm) * 1.5
    return float(np.sum(r <= threshold) * cfg.height_mm / max(r.size - 1, 1))


def estimate_candidate(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    coeffs: Sequence[float],
    target_v: float,
) -> Optional[Dict[str, Any]]:
    radii, b_mm, scaled_coeffs = env.fourier_profile_from_coefficients(np.asarray(coeffs, dtype=np.float64))
    radii = env.enforce_constraints(radii)
    estimate = env.estimate_voltage_for_target_temperature(radii, cfg.target_max_temp_c)
    raw_v = float(estimate.get("estimated_voltage_v", float("nan")))
    safe_v = float(estimate.get("safe_voltage_v", raw_v))
    if not (math.isfinite(raw_v) and math.isfinite(safe_v)):
        return None
    sig = coefficient_signature(np.asarray(scaled_coeffs, dtype=np.float64), float(b_mm), cfg.fourier_order)
    return {
        "requested_coefficients_mm": [float(x) for x in np.asarray(coeffs, dtype=np.float64).tolist()],
        "scaled_coefficients_mm": [float(x) for x in np.asarray(scaled_coeffs, dtype=np.float64).tolist()],
        "fourier_b_mm": float(b_mm),
        "raw_estimated_voltage_v": raw_v,
        "safe_estimated_voltage_v": safe_v,
        "estimated_voltage_error_v": abs(safe_v - float(target_v)),
        "target_resistance_ohm": float(estimate.get("target_resistance_ohm", float("nan"))),
        "target_radiating_area_m2": float(estimate.get("target_radiating_area_m2", float("nan"))),
        "target_radiation_balance_w": float(estimate.get("target_radiation_balance_w", float("nan"))),
        "min_radius_estimate_mm": float(np.min(radii)),
        "max_radius_estimate_mm": float(np.max(radii)),
        "near_min_length_estimate_mm": near_min_length_mm(radii, cfg),
        "signature": sig,
    }


def add_estimate_unique(
    items: List[Dict[str, Any]],
    seen: set[Tuple[float, ...]],
    item: Optional[Dict[str, Any]],
) -> None:
    if item is None:
        return
    sig = tuple(item["signature"])
    if sig in seen:
        return
    seen.add(sig)
    items.append(item)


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
            if len(selected) >= stop_at:
                return

    by_close = sorted(candidates, key=lambda x: (float(x["estimated_voltage_error_v"]), -float(x["safe_estimated_voltage_v"]), -float(x["raw_estimated_voltage_v"])))
    by_high_raw = sorted(candidates, key=lambda x: float(x["raw_estimated_voltage_v"]), reverse=True)
    by_high_resistance = sorted(candidates, key=lambda x: float(x.get("target_resistance_ohm", 0.0)), reverse=True)
    by_near_min_length = sorted(candidates, key=lambda x: (abs(float(x["safe_estimated_voltage_v"]) - target_v), -float(x.get("near_min_length_estimate_mm", 0.0))))

    add_many(by_close, max(int(limit * 0.55), 1))
    add_many(by_high_raw, max(int(limit * 0.75), 1))
    add_many(by_high_resistance, max(int(limit * 0.90), 1))
    add_many(by_near_min_length, int(limit))
    if len(selected) < int(limit):
        add_many(by_close, int(limit))
    return selected[: int(limit)]


def evaluate_full_candidate(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    base_cfg: Config,
    estimate_row: Dict[str, Any],
    combo_index: int,
    scan_index: int,
    stage: str,
) -> Tuple[Dict[str, Any], np.ndarray]:
    requested = [float(x) for x in estimate_row["requested_coefficients_mm"]]
    radii, b_mm, scaled_coeffs = env.fourier_profile_from_coefficients(np.asarray(requested, dtype=np.float64))
    radii = env.enforce_constraints(radii)
    metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
    gate = final_export_gate_status(metrics, cfg)
    applied_v = float(metrics.get("applied_voltage_v", float("nan")))
    max_temp_c = float(metrics.get("max_temp_c", float("nan")))
    target_v = float(base_cfg.voltage_anchor_target_v)
    row: Dict[str, Any] = {
        "combo_index": int(combo_index),
        "scan_index": int(scan_index),
        "order": int(cfg.fourier_order),
        "min_radius_constraint_mm": float(cfg.min_radius_mm),
        "stage": stage,
        "requested_coefficients_mm": requested,
        "scaled_coefficients_mm": [float(x) for x in np.asarray(scaled_coeffs, dtype=np.float64).tolist()],
        "fourier_b_mm": float(b_mm),
        "raw_estimated_voltage_v": float(estimate_row.get("raw_estimated_voltage_v", float("nan"))),
        "safe_estimated_voltage_v": float(estimate_row.get("safe_estimated_voltage_v", float("nan"))),
        "target_resistance_ohm": float(estimate_row.get("target_resistance_ohm", float("nan"))),
        "target_radiating_area_m2": float(estimate_row.get("target_radiating_area_m2", float("nan"))),
        "target_radiation_balance_w": float(estimate_row.get("target_radiation_balance_w", float("nan"))),
        "near_min_length_mm": near_min_length_mm(radii, cfg),
        "final_gate_passed": bool(gate.get("passed", False)),
        "voltage_error_v": abs(applied_v - target_v),
        "temperature_target_abs_error_c": abs(max_temp_c - float(cfg.target_max_temp_c)),
        "anchor_within_voltage_tolerance": bool(abs(applied_v - target_v) <= float(base_cfg.voltage_anchor_tolerance_v)),
        "anchor_within_temperature_tolerance": bool(abs(max_temp_c - float(cfg.target_max_temp_c)) <= float(cfg.export_temperature_target_abs_tol_c)),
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
    return row, radii


def save_axisymmetric_svg(path: Path, radii: np.ndarray, cfg: Config, title: str, subtitle: str) -> None:
    z = np.linspace(0.0, cfg.height_mm, int(cfg.n_control))
    r = np.asarray(radii, dtype=np.float64)
    pad_x = 1.2
    pad_y = 1.2
    width = cfg.height_mm + 2 * pad_x
    half_h = max(float(np.max(r)) + pad_y, 5.2)
    top = " ".join(f"{float(zz):.8g},{-float(rr):.8g}" for zz, rr in zip(z, r))
    bottom = " ".join(f"{float(zz):.8g},{float(rr):.8g}" for zz, rr in zip(z[::-1], r[::-1]))
    neck_indices = np.argsort(r)[: min(10, r.size)]
    neck_marks = "".join(
        f'<circle cx="{float(z[int(idx)]):.8g}" cy="0" r="0.16" fill="none" stroke="#e02020" stroke-width="0.055"/>'
        for idx in sorted(int(i) for i in neck_indices)
    )
    min_i = int(np.argmin(r))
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
  <text class="small" x="0" y="{half_h - 0.65}">min r = {float(r[min_i]):.6g} mm at z = {float(z[min_i]):.4g} mm；near-min length ≈ {near_min_length_mm(r, cfg):.4g} mm。</text>
  <text class="small" x="0" y="{half_h - 0.35}">高阶纯 Fourier 有限半径搜索全局最接近 100V 候选。</text>
</svg>
'''
    path.write_text(content, encoding="utf-8")


def sanitize_radius_label(value: float) -> str:
    return f"{float(value):.6g}".replace(".", "p").replace("-", "m")


def search_combo(
    base_cfg: Config,
    order: int,
    min_radius_mm: float,
    combo_index: int,
    out: Path,
    rng: np.random.Generator,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[np.ndarray], Optional[Config]]:
    cfg = make_scan_cfg(base_cfg, int(order), float(min_radius_mm))
    env = VoxelThermalTopologyEnv(cfg)
    target_v = float(base_cfg.voltage_anchor_target_v)
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)

    estimates: List[Dict[str, Any]] = []
    seen: set[Tuple[float, ...]] = set()
    for coeffs in structured_coefficients(int(order), coeff_max):
        add_estimate_unique(estimates, seen, estimate_candidate(env, cfg, coeffs, target_v))
    for _ in range(int(RANDOM_SAMPLES_PER_COMBO)):
        add_estimate_unique(estimates, seen, estimate_candidate(env, cfg, random_coefficients(int(order), coeff_max, rng), target_v))

    seed_estimates = sorted(estimates, key=lambda item: (float(item["estimated_voltage_error_v"]), -float(item["raw_estimated_voltage_v"])))[: int(LOCAL_SEED_COUNT)]
    for seed in seed_estimates:
        base = np.asarray(seed["requested_coefficients_mm"], dtype=np.float64)
        for sigma in (0.18, 0.35, 0.70):
            for _ in range(max(int(MUTATIONS_PER_SEED // 3), 1)):
                add_estimate_unique(estimates, seen, estimate_candidate(env, cfg, mutate_coefficients(base, coeff_max, rng, sigma), target_v))

    selected = select_for_full_eval(estimates, target_v, FULL_EVAL_LIMIT_PER_COMBO)
    rows: List[Dict[str, Any]] = []
    best_row: Optional[Dict[str, Any]] = None
    best_radii: Optional[np.ndarray] = None
    for scan_index, estimate_row in enumerate(selected):
        row, radii = evaluate_full_candidate(env, cfg, base_cfg, estimate_row, combo_index, scan_index, "random_local_full_eval")
        rows.append(row)
        if best_row is None or float(row["voltage_error_v"]) < float(best_row["voltage_error_v"]):
            best_row = row
            best_radii = radii.copy()

    within_v = [row for row in rows if bool(row.get("anchor_within_voltage_tolerance"))]
    within_vt = [row for row in rows if bool(row.get("anchor_reaches_target"))]
    gate_passed = [row for row in rows if bool(row.get("final_gate_passed"))]
    closest = best_min(rows, "voltage_error_v")
    max_v = best_max(rows, "applied_voltage_v")
    best_vt_rad = best_max(within_vt, "radiation_ratio")
    best_v_rad = best_max(within_v, "radiation_ratio")

    combo_summary: Dict[str, Any] = {
        "combo_index": int(combo_index),
        "order": int(order),
        "min_radius_constraint_mm": float(min_radius_mm),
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
                "safe_estimated_voltage_v",
                "min_radius_mm",
                "near_min_length_mm",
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
            "closest_applied_voltage": compact_row(closest),
            "max_applied_voltage": compact_row(max_v),
            "best_radiation_within_voltage_and_temperature_tolerance": compact_row(best_vt_rad),
            "best_radiation_within_voltage_tolerance": compact_row(best_v_rad),
        },
    }

    if best_radii is not None and closest is not None:
        tag = f"order{int(order)}_rmin{sanitize_radius_label(float(min_radius_mm))}"
        save_radii_csv(out / f"fourier_high_order_best_{tag}_radii.csv", best_radii, cfg)
        save_profile_png(out / f"fourier_high_order_best_{tag}_profile.png", best_radii, cfg, f"High-order Fourier {tag}: closest to 100V")
        combo_summary["best_files"] = {
            "radii_csv": str(out / f"fourier_high_order_best_{tag}_radii.csv"),
            "profile_png": str(out / f"fourier_high_order_best_{tag}_profile.png"),
        }
    return combo_summary, rows, best_radii, cfg


def run_search() -> Dict[str, Any]:
    base_cfg = Config()
    out = Path(base_cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(RNG_SEED))

    combo_summaries: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    global_best_row: Optional[Dict[str, Any]] = None
    global_best_radii: Optional[np.ndarray] = None
    global_best_cfg: Optional[Config] = None

    combo_index = 0
    for order in ORDERS:
        for min_radius in MIN_RADIUS_LADDER_MM:
            combo_summary, rows, best_radii, cfg = search_combo(base_cfg, int(order), float(min_radius), combo_index, out, rng)
            combo_summaries.append(combo_summary)
            all_rows.extend(rows)
            closest = combo_summary.get("best_by", {}).get("closest_applied_voltage")
            if closest is not None:
                if global_best_row is None or float(closest["voltage_error_v"]) < float(global_best_row["voltage_error_v"]):
                    global_best_row = closest
                    global_best_radii = best_radii.copy() if best_radii is not None else None
                    global_best_cfg = cfg
            print(json.dumps(json_safe({
                "combo_index": combo_index,
                "order": order,
                "min_radius_mm": min_radius,
                "estimate_candidates": combo_summary["estimate_candidates"],
                "closest_v": None if closest is None else closest.get("applied_voltage_v"),
                "voltage_error_v": None if closest is None else closest.get("voltage_error_v"),
                "within_vt": combo_summary["counts"]["within_voltage_and_temperature_tolerance"],
            }), ensure_ascii=False))
            combo_index += 1

    candidate_csv = out / "fourier_high_order_radius_search_candidates.csv"
    if all_rows:
        with candidate_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    summary_rows: List[Dict[str, Any]] = []
    for combo in combo_summaries:
        closest = combo.get("best_by", {}).get("closest_applied_voltage") or {}
        max_v = combo.get("best_by", {}).get("max_applied_voltage") or {}
        summary_rows.append({
            "combo_index": combo["combo_index"],
            "order": combo["order"],
            "min_radius_constraint_mm": combo["min_radius_constraint_mm"],
            "estimate_candidates": combo["estimate_candidates"],
            "full_evaluated_rows": combo["full_evaluated_rows"],
            "within_voltage_tolerance": combo["counts"]["within_voltage_tolerance"],
            "within_voltage_and_temperature_tolerance": combo["counts"]["within_voltage_and_temperature_tolerance"],
            "closest_applied_voltage_v": closest.get("applied_voltage_v"),
            "closest_voltage_error_v": closest.get("voltage_error_v"),
            "closest_max_temp_c": closest.get("max_temp_c"),
            "closest_min_radius_mm": closest.get("min_radius_mm"),
            "closest_near_min_length_mm": closest.get("near_min_length_mm"),
            "closest_radiation_ratio": closest.get("radiation_ratio"),
            "closest_life_ratio": closest.get("life_ratio"),
            "closest_j_nonuniformity": closest.get("j_nonuniformity"),
            "closest_tg_ratio_initial": closest.get("tg_ratio_initial"),
            "max_applied_voltage_v": max_v.get("applied_voltage_v"),
            "max_voltage_min_radius_mm": max_v.get("min_radius_mm"),
            "max_voltage_radiation_ratio": max_v.get("radiation_ratio"),
        })
    table_csv = out / "fourier_high_order_radius_search_summary_table.csv"
    with table_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        writer.writeheader()
        writer.writerows(summary_rows)

    if global_best_radii is not None and global_best_cfg is not None:
        save_radii_csv(out / "fourier_high_order_radius_search_global_best_radii.csv", global_best_radii, global_best_cfg)
        save_profile_png(out / "fourier_high_order_radius_search_global_best_profile.png", global_best_radii, global_best_cfg, "High-order pure Fourier finite-radius global closest to 100V")
        save_axisymmetric_svg(
            Path("fourier_high_order_radius_search_global_best.svg"),
            global_best_radii,
            global_best_cfg,
            "高阶纯 Fourier 有限半径搜索：全局最接近 100V 候选",
            "只使用 Fourier 半径函数；重点测试 min_radius=0.005/0.01 mm 时升阶能否恢复 100V。",
        )

    summary: Dict[str, Any] = {
        "purpose": "high_order_pure_fourier_finite_radius_voltage_anchor_search",
        "interpretation": "Keep the geometry family as pure Fourier. Random direction plus local mutation search for higher orders under finite minimum radius constraints.",
        "scan_config": {
            "orders": list(ORDERS),
            "min_radius_ladder_mm": list(MIN_RADIUS_LADDER_MM),
            "random_samples_per_combo": RANDOM_SAMPLES_PER_COMBO,
            "local_seed_count": LOCAL_SEED_COUNT,
            "mutations_per_seed": MUTATIONS_PER_SEED,
            "full_eval_limit_per_combo": FULL_EVAL_LIMIT_PER_COMBO,
            "target_high_voltage_keep": TARGET_HIGH_VOLTAGE_KEEP,
            "rng_seed": RNG_SEED,
            "target_voltage_v": base_cfg.voltage_anchor_target_v,
            "voltage_tolerance_v": base_cfg.voltage_anchor_tolerance_v,
            "target_max_temp_c": base_cfg.target_max_temp_c,
            "temperature_abs_tolerance_c": base_cfg.export_temperature_target_abs_tol_c,
            "coeff_max_mm": base_cfg.voltage_anchor_a1_max_mm,
        },
        "counts": {
            "combos": len(combo_summaries),
            "candidate_rows": len(all_rows),
            "combos_with_voltage_and_temperature_anchor": sum(1 for combo in combo_summaries if int(combo["counts"]["within_voltage_and_temperature_tolerance"]) > 0),
        },
        "global_best_by_closest_voltage": global_best_row,
        "combo_summaries": combo_summaries,
        "output_files": {
            "summary_json": str(out / "fourier_high_order_radius_search_summary.json"),
            "summary_table_csv": str(table_csv),
            "candidate_csv": str(candidate_csv),
            "global_best_radii_csv": str(out / "fourier_high_order_radius_search_global_best_radii.csv"),
            "global_best_profile_png": str(out / "fourier_high_order_radius_search_global_best_profile.png"),
            "global_best_svg_current_dir": "fourier_high_order_radius_search_global_best.svg",
        },
    }
    with (out / "fourier_high_order_radius_search_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    summary = run_search()
    print("=== 高阶纯 Fourier 有限半径搜索完成 ===")
    print(json.dumps(json_safe(summary["counts"]), ensure_ascii=False, indent=2))
    print("global_best_by_closest_voltage")
    print(json.dumps(json_safe(summary["global_best_by_closest_voltage"]), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe(summary["output_files"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
