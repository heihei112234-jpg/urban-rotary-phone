#!/usr/bin/env python
"""Third-order A1/A2/A3 voltage-anchor scan for rl_topology_ppo_v1_8.

The full 3D grid is expensive, so this script uses a deterministic two-stage
procedure:
1. broad proxy-estimate grid over A1/A2/A3;
2. full physics re-evaluation of the most promising candidates plus local
   refinement around them.

It does not train PPO and does not overwrite final_design.*.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from rl_topology_ppo_v1_8 import (
    Config,
    VoxelThermalTopologyEnv,
    final_export_gate_status,
    json_safe,
    save_profile_png,
    save_radii_csv,
)


def finite_stats(rows: List[Dict[str, Any]], key: str) -> Dict[str, Optional[float]]:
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
        "scan_index",
        "stage",
        "requested_a1_mm",
        "requested_a2_mm",
        "requested_a3_mm",
        "scaled_a1_mm",
        "scaled_a2_mm",
        "scaled_a3_mm",
        "fourier_b_mm",
        "applied_voltage_v",
        "estimated_voltage_v",
        "voltage_error_v",
        "max_temp_c",
        "temperature_target_abs_error_c",
        "min_radius_mm",
        "max_radius_mm",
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
    return {k: row.get(k) for k in keys}


def best_min(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    items = [r for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    if not items:
        return None
    return min(items, key=lambda item: float(item[key]))


def best_max(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    items = [r for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    if not items:
        return None
    return max(items, key=lambda item: float(item[key]))


def write_axisymmetric_svg(path: Path, radii: np.ndarray, cfg: Config, title: str, subtitle: str) -> None:
    z = np.linspace(0.0, cfg.height_mm, int(cfg.n_control))
    r = np.asarray(radii, dtype=np.float64)
    pad_x = 1.2
    pad_y = 1.2
    width = cfg.height_mm + 2 * pad_x
    half_h = max(float(np.max(r)) + pad_y, 5.2)
    top = " ".join(f"{float(zz):.8g},{-float(rr):.8g}" for zz, rr in zip(z, r))
    bottom = " ".join(f"{float(zz):.8g},{float(rr):.8g}" for zz, rr in zip(z[::-1], r[::-1]))
    neck_indices = np.argsort(r)[: min(8, r.size)]
    neck_marks = []
    for idx in sorted(int(i) for i in neck_indices):
        neck_marks.append(f'<circle cx="{float(z[idx]):.8g}" cy="0" r="0.16" fill="none" stroke="#e02020" stroke-width="0.055"/>')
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
  {''.join(neck_marks)}
  <text class="small" x="0" y="{half_h - 0.65}">min r = {float(r[min_i]):.6g} mm at z = {float(z[min_i]):.4g} mm；红圈标出最细区域。</text>
  <text class="small" x="0" y="{half_h - 0.35}">z / mm, radius mirrored for side-view visualization</text>
</svg>
'''
    path.write_text(content, encoding="utf-8")


def make_scan_cfg(base_cfg: Config) -> Config:
    return replace(
        base_cfg,
        total_action_dims=3,
        fourier_order=3,
        min_radius_mm=max(float(base_cfg.voltage_anchor_min_radius_mm), 1e-6),
        fourier_min_radius_margin_mm=max(float(base_cfg.voltage_anchor_min_radius_margin_mm), 0.0),
        structured_seed_enabled=False,
        candidate_pool_size=0,
        voltage_anchor_scan_enabled=False,
        voltage_anchor_scan_only=False,
    )


def coeff_signature(scaled_coeffs: np.ndarray, b_mm: float) -> Tuple[float, float, float, float]:
    vals = list(np.asarray(scaled_coeffs, dtype=np.float64).reshape(-1))[:3]
    while len(vals) < 3:
        vals.append(0.0)
    return (round(float(vals[0]), 7), round(float(vals[1]), 7), round(float(vals[2]), 7), round(float(b_mm), 7))


def evaluate_coeffs(
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    base_cfg: Config,
    requested: Tuple[float, float, float],
    stage: str,
    scan_index: int,
) -> Tuple[Dict[str, Any], np.ndarray, Tuple[float, float, float, float]]:
    radii, b_mm, scaled_coeffs = env.fourier_profile_from_coefficients(np.array(requested, dtype=np.float64))
    radii = env.enforce_constraints(radii)
    sig = coeff_signature(scaled_coeffs, b_mm)
    estimate = env.estimate_voltage_for_target_temperature(radii, cfg.target_max_temp_c)
    metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
    gate = final_export_gate_status(metrics, cfg)
    applied_v = float(metrics.get("applied_voltage_v", float("nan")))
    max_temp_c = float(metrics.get("max_temp_c", float("nan")))
    row: Dict[str, Any] = {
        "scan_index": int(scan_index),
        "stage": stage,
        "requested_a1_mm": float(requested[0]),
        "requested_a2_mm": float(requested[1]),
        "requested_a3_mm": float(requested[2]),
        "scaled_a1_mm": float(scaled_coeffs[0]) if len(scaled_coeffs) > 0 else 0.0,
        "scaled_a2_mm": float(scaled_coeffs[1]) if len(scaled_coeffs) > 1 else 0.0,
        "scaled_a3_mm": float(scaled_coeffs[2]) if len(scaled_coeffs) > 2 else 0.0,
        "fourier_b_mm": float(b_mm),
        "estimated_voltage_v": float(estimate.get("estimated_voltage_v", float("nan"))),
        "safe_estimated_voltage_v": float(estimate.get("safe_voltage_v", float("nan"))),
        "target_radiating_area_m2": float(estimate.get("target_radiating_area_m2", float("nan"))),
        "target_resistance_ohm": float(estimate.get("target_resistance_ohm", float("nan"))),
        "target_radiation_balance_w": float(estimate.get("target_radiation_balance_w", float("nan"))),
        "final_gate_passed": bool(gate.get("passed", False)),
        "voltage_error_v": abs(applied_v - float(base_cfg.voltage_anchor_target_v)),
        "estimated_voltage_error_v": abs(float(estimate.get("safe_voltage_v", applied_v)) - float(base_cfg.voltage_anchor_target_v)),
        "temperature_target_abs_error_c": abs(max_temp_c - float(cfg.target_max_temp_c)),
        "anchor_within_voltage_tolerance": bool(abs(applied_v - float(base_cfg.voltage_anchor_target_v)) <= float(base_cfg.voltage_anchor_tolerance_v)),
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
    return row, radii, sig


def run_scan(n_a1: int = 31, n_a2: int = 41, n_a3: int = 41, keep_estimate: int = 1200, refine_top: int = 24) -> Dict[str, Any]:
    base_cfg = Config()
    cfg = make_scan_cfg(base_cfg)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = VoxelThermalTopologyEnv(cfg)

    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
    target_v = float(base_cfg.voltage_anchor_target_v)
    a1_values = np.linspace(0.0, coeff_max, int(n_a1), dtype=np.float64)
    a2_values = np.linspace(-coeff_max, coeff_max, int(n_a2), dtype=np.float64)
    a3_values = np.linspace(-coeff_max, coeff_max, int(n_a3), dtype=np.float64)

    estimate_candidates: List[Dict[str, Any]] = []
    estimate_seen: set[Tuple[float, float, float, float]] = set()
    estimate_count = 0
    for a1 in a1_values:
        for a2 in a2_values:
            for a3 in a3_values:
                requested = (float(a1), float(a2), float(a3))
                radii, b_mm, scaled = env.fourier_profile_from_coefficients(np.array(requested, dtype=np.float64))
                radii = env.enforce_constraints(radii)
                sig = coeff_signature(scaled, b_mm)
                if sig in estimate_seen:
                    continue
                estimate_seen.add(sig)
                estimate = env.estimate_voltage_for_target_temperature(radii, cfg.target_max_temp_c)
                safe_v = float(estimate.get("safe_voltage_v", float("nan")))
                raw_v = float(estimate.get("estimated_voltage_v", safe_v))
                if not math.isfinite(safe_v):
                    continue
                estimate_candidates.append({
                    "requested": requested,
                    "scaled_signature": sig,
                    "safe_estimated_voltage_v": safe_v,
                    "raw_estimated_voltage_v": raw_v,
                    "estimated_voltage_error_v": abs(safe_v - target_v),
                })
                estimate_count += 1

    estimate_candidates.sort(key=lambda item: (float(item["estimated_voltage_error_v"]), -float(item["safe_estimated_voltage_v"])))
    top_by_close = estimate_candidates[: int(keep_estimate)]
    top_by_high = sorted(estimate_candidates, key=lambda item: float(item["safe_estimated_voltage_v"]), reverse=True)[: int(max(keep_estimate // 3, 100))]
    selected_requests: List[Tuple[str, Tuple[float, float, float]]] = []
    selected_seen: set[Tuple[float, float, float]] = set()
    for stage, items in (("coarse_close", top_by_close), ("coarse_high_voltage", top_by_high)):
        for item in items:
            req = tuple(float(x) for x in item["requested"])
            key = (round(req[0], 8), round(req[1], 8), round(req[2], 8))
            if key not in selected_seen:
                selected_seen.add(key)
                selected_requests.append((stage, req))

    rows: List[Dict[str, Any]] = []
    evaluated_seen: set[Tuple[float, float, float, float]] = set()
    best_radii: Optional[np.ndarray] = None
    scan_index = 0

    def add_eval(stage: str, req: Tuple[float, float, float]) -> None:
        nonlocal scan_index, best_radii
        row, radii, sig = evaluate_coeffs(env, cfg, base_cfg, req, stage, scan_index)
        if sig in evaluated_seen:
            return
        evaluated_seen.add(sig)
        rows.append(row)
        if best_radii is None or float(row["voltage_error_v"]) < float(best_min(rows[:-1], "voltage_error_v")["voltage_error_v"]) if rows[:-1] else True:
            best_radii = radii.copy()
        scan_index += 1

    for stage, req in selected_requests:
        add_eval(stage, req)

    seed_rows = sorted(rows, key=lambda r: (float(r["voltage_error_v"]), -float(r["applied_voltage_v"])))[: int(refine_top)]
    seed_rows += sorted(rows, key=lambda r: float(r["applied_voltage_v"]), reverse=True)[: int(refine_top)]
    refine_seen: set[Tuple[float, float, float]] = set()
    deltas = np.linspace(-0.18, 0.18, 7, dtype=np.float64)
    for seed in seed_rows:
        center = (
            float(seed["requested_a1_mm"]),
            float(seed["requested_a2_mm"]),
            float(seed["requested_a3_mm"]),
        )
        for da1 in deltas:
            for da2 in deltas:
                for da3 in deltas:
                    req = (
                        float(np.clip(center[0] + da1, 0.0, coeff_max)),
                        float(np.clip(center[1] + da2, -coeff_max, coeff_max)),
                        float(np.clip(center[2] + da3, -coeff_max, coeff_max)),
                    )
                    key = (round(req[0], 8), round(req[1], 8), round(req[2], 8))
                    if key in refine_seen:
                        continue
                    refine_seen.add(key)
                    add_eval("local_refine", req)

    rows.sort(key=lambda r: int(r["scan_index"]))
    csv_path = out / "voltage_anchor_scan_a1_a2_a3.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    within_v = [r for r in rows if bool(r["anchor_within_voltage_tolerance"])]
    within_vt = [r for r in rows if bool(r["anchor_reaches_target"])]
    gate_passed = [r for r in rows if bool(r["final_gate_passed"])]
    closest_v = best_min(rows, "voltage_error_v")
    max_v = best_max(rows, "applied_voltage_v")
    best_combined = min(
        rows,
        key=lambda r: float(r["voltage_error_v"]) / max(target_v, 1e-9)
        + float(r["temperature_target_abs_error_c"]) / max(float(cfg.export_temperature_target_abs_tol_c), 1e-9),
    )
    best_vt_radiation = best_max(within_vt, "radiation_ratio")
    best_v_radiation = best_max(within_v, "radiation_ratio")

    if closest_v is not None:
        best_radii, _, _ = env.fourier_profile_from_coefficients(np.array([
            float(closest_v["requested_a1_mm"]),
            float(closest_v["requested_a2_mm"]),
            float(closest_v["requested_a3_mm"]),
        ], dtype=np.float64))
        best_radii = env.enforce_constraints(best_radii)
        save_radii_csv(out / "voltage_anchor_a1_a2_a3_best_radii.csv", best_radii, cfg)
        save_profile_png(out / "voltage_anchor_a1_a2_a3_best_profile.png", best_radii, cfg, "Third-order A1/A2/A3 voltage anchor closest to 100V")
        write_axisymmetric_svg(
            Path("voltage_anchor_a1_a2_a3_best_structure.svg"),
            best_radii,
            cfg,
            "三阶 A1/A2/A3 电压锚点扫描：最接近 100V 的结构",
            "先粗扫估计，再对候选做完整代理物理复评；当前 SVG 放在工作区根目录。",
        )

    summary: Dict[str, Any] = {
        "purpose": "stage0_third_order_voltage_anchor_scan_before_reward_tightening",
        "interpretation": "Broad estimated A1/A2/A3 scan plus full proxy re-evaluation/refinement. This is still a proxy-model diagnostic, not a final feasible design gate.",
        "scan_config": {
            "fourier_order": 3,
            "coarse_n_a1": int(n_a1),
            "coarse_n_a2": int(n_a2),
            "coarse_n_a3": int(n_a3),
            "coarse_unique_estimated_candidates": len(estimate_candidates),
            "full_evaluated_rows": len(rows),
            "a1_min_mm": float(np.min(a1_values)),
            "a1_max_mm": float(np.max(a1_values)),
            "a2_min_mm": float(np.min(a2_values)),
            "a2_max_mm": float(np.max(a2_values)),
            "a3_min_mm": float(np.min(a3_values)),
            "a3_max_mm": float(np.max(a3_values)),
            "min_radius_mm": cfg.min_radius_mm,
            "target_voltage_v": target_v,
            "voltage_tolerance_v": base_cfg.voltage_anchor_tolerance_v,
            "target_max_temp_c": cfg.target_max_temp_c,
            "temperature_abs_tolerance_c": cfg.export_temperature_target_abs_tol_c,
        },
        "counts": {
            "full_evaluated_rows": len(rows),
            "within_voltage_tolerance": len(within_v),
            "within_voltage_and_temperature_tolerance": len(within_vt),
            "final_gate_passed": len(gate_passed),
        },
        "stats": {
            key: finite_stats(rows, key)
            for key in [
                "applied_voltage_v",
                "estimated_voltage_v",
                "min_radius_mm",
                "resistance_ohm",
                "resistance_gain_initial",
                "net_radiation_w",
                "radiation_ratio",
                "hot_effective_area_ratio",
                "life_ratio",
                "j_nonuniformity",
                "tg_ratio_initial",
            ]
        },
        "best_by": {
            "closest_applied_voltage": compact_row(closest_v),
            "closest_combined_voltage_temperature": compact_row(best_combined),
            "max_applied_voltage": compact_row(max_v),
            "best_radiation_within_voltage_and_temperature_tolerance": compact_row(best_vt_radiation),
            "best_radiation_within_voltage_tolerance": compact_row(best_v_radiation),
        },
        "output_files": {
            "csv": str(csv_path),
            "json": str(out / "voltage_anchor_scan_a1_a2_a3_summary.json"),
            "best_radii_csv": str(out / "voltage_anchor_a1_a2_a3_best_radii.csv"),
            "best_profile_png": str(out / "voltage_anchor_a1_a2_a3_best_profile.png"),
            "best_structure_svg_current_dir": "voltage_anchor_a1_a2_a3_best_structure.svg",
        },
    }
    with (out / "voltage_anchor_scan_a1_a2_a3_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    summary = run_scan()
    print("=== 三阶 A1/A2/A3 100V 电压可达性扫描 ===")
    print(json.dumps(json_safe(summary["counts"]), ensure_ascii=False, indent=2))
    print("best_by.closest_applied_voltage")
    print(json.dumps(json_safe(summary["best_by"]["closest_applied_voltage"]), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe(summary["output_files"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
