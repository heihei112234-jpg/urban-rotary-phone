#!/usr/bin/env python
"""Second-order A1/A2 voltage-anchor scan for rl_topology_ppo_v1_8.

This diagnostic tries the user's proposed next step: keep the same Fourier
axisymmetric idea, but scan A1/A2 directly with the relaxed voltage-anchor
minimum radius. It does not train PPO and does not overwrite final_design.*.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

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
        value = row.get(key)
        try:
            f = float(value)
        except Exception:
            continue
        if math.isfinite(f):
            values.append(f)
    if not values:
        return {"min": None, "max": None, "mean": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"min": float(np.min(arr)), "max": float(np.max(arr)), "mean": float(np.mean(arr))}


def compact_row(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    keys = [
        "scan_index",
        "requested_a1_mm",
        "requested_a2_mm",
        "scaled_a1_mm",
        "scaled_a2_mm",
        "fourier_b_mm",
        "applied_voltage_v",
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


def write_axisymmetric_svg(path: Path, radii: np.ndarray, cfg: Config, title: str, subtitle: str) -> None:
    z = np.linspace(0.0, cfg.height_mm, int(cfg.n_control))
    r = np.asarray(radii, dtype=np.float64)
    pad_x = 1.2
    pad_y = 1.2
    width = cfg.height_mm + 2 * pad_x
    half_h = max(float(np.max(r)) + pad_y, 5.0)
    top_points = " ".join(f"{float(zz):.8g},{-float(rr):.8g}" for zz, rr in zip(z, r))
    bottom_points = " ".join(f"{float(zz):.8g},{float(rr):.8g}" for zz, rr in zip(z[::-1], r[::-1]))
    neck_i = int(np.argmin(r))
    neck_z = float(z[neck_i])
    neck_r = float(r[neck_i])
    content = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="620" viewBox="{-pad_x} {-half_h} {width} {2 * half_h}">
  <title>{title}</title>
  <style>
    .title {{ font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; font-size: 0.34px; font-weight: 700; fill: #111; }}
    .small {{ font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; font-size: 0.18px; fill: #333; }}
    .axis {{ stroke: #333; stroke-width: 0.025; stroke-dasharray: 0.12 0.08; }}
    .grid {{ stroke: #ddd; stroke-width: 0.012; }}
    .body {{ fill: #c9c9c9; stroke: #222; stroke-width: 0.025; }}
    .neck {{ fill: none; stroke: #e02020; stroke-width: 0.055; }}
  </style>
  <rect x="{-pad_x}" y="{-half_h}" width="{width}" height="{2 * half_h}" fill="#fff"/>
  <text class="title" x="0" y="{-half_h + 0.45}">{title}</text>
  <text class="small" x="0" y="{-half_h + 0.78}">{subtitle}</text>
  <line class="axis" x1="0" y1="0" x2="{cfg.height_mm}" y2="0"/>
  <line class="grid" x1="0" y1="{-float(np.max(r))}" x2="{cfg.height_mm}" y2="{-float(np.max(r))}"/>
  <line class="grid" x1="0" y1="{float(np.max(r))}" x2="{cfg.height_mm}" y2="{float(np.max(r))}"/>
  <polygon class="body" points="{top_points} {bottom_points}"/>
  <circle class="neck" cx="{neck_z}" cy="0" r="0.28"/>
  <text class="small" x="{max(neck_z - 2.0, 0.0)}" y="{-max(neck_r + 0.45, 0.55)}">min r = {neck_r:.6g} mm</text>
  <text class="small" x="0" y="{half_h - 0.35}">z / mm, radius mirrored for side-view visualization</text>
</svg>
'''
    path.write_text(content, encoding="utf-8")


def best_min(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    candidates = [r for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    if not candidates:
        return None
    return min(candidates, key=lambda item: float(item[key]))


def best_max(rows: Iterable[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    candidates = [r for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    if not candidates:
        return None
    return max(candidates, key=lambda item: float(item[key]))


def run_scan(n_a1: int = 121, n_a2: int = 181) -> Dict[str, Any]:
    base_cfg = Config()
    cfg = replace(
        base_cfg,
        total_action_dims=2,
        fourier_order=2,
        min_radius_mm=max(float(base_cfg.voltage_anchor_min_radius_mm), 1e-6),
        fourier_min_radius_margin_mm=max(float(base_cfg.voltage_anchor_min_radius_margin_mm), 0.0),
        structured_seed_enabled=False,
        candidate_pool_size=0,
        voltage_anchor_scan_enabled=False,
        voltage_anchor_scan_only=False,
    )
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = VoxelThermalTopologyEnv(cfg)

    a1_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
    a2_max = a1_max
    a1_values = np.linspace(0.0, a1_max, int(n_a1), dtype=np.float64)
    a2_values = np.linspace(-a2_max, a2_max, int(n_a2), dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    best_radii: Optional[np.ndarray] = None
    scan_index = 0

    for a1 in a1_values:
        for a2 in a2_values:
            radii, b_mm, scaled_coeffs = env.fourier_profile_from_coefficients(np.array([float(a1), float(a2)], dtype=np.float64))
            radii = env.enforce_constraints(radii)
            metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
            gate = final_export_gate_status(metrics, cfg)
            applied_v = float(metrics.get("applied_voltage_v", float("nan")))
            max_temp_c = float(metrics.get("max_temp_c", float("nan")))
            row: Dict[str, Any] = {
                "scan_index": scan_index,
                "requested_a1_mm": float(a1),
                "requested_a2_mm": float(a2),
                "scaled_a1_mm": float(scaled_coeffs[0]) if len(scaled_coeffs) > 0 else 0.0,
                "scaled_a2_mm": float(scaled_coeffs[1]) if len(scaled_coeffs) > 1 else 0.0,
                "fourier_b_mm": float(b_mm),
                "final_gate_passed": bool(gate.get("passed", False)),
                "voltage_error_v": abs(applied_v - float(base_cfg.voltage_anchor_target_v)),
                "estimated_voltage_error_v": abs(float(metrics.get("estimated_voltage_v", applied_v)) - float(base_cfg.voltage_anchor_target_v)),
                "temperature_target_abs_error_c": abs(max_temp_c - float(cfg.target_max_temp_c)),
                "anchor_within_voltage_tolerance": bool(abs(applied_v - float(base_cfg.voltage_anchor_target_v)) <= float(base_cfg.voltage_anchor_tolerance_v)),
                "anchor_within_temperature_tolerance": bool(abs(max_temp_c - float(cfg.target_max_temp_c)) <= float(cfg.export_temperature_target_abs_tol_c)),
            }
            for key in [
                "applied_voltage_v",
                "estimated_voltage_v",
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
            rows.append(row)
            current_best = best_min(rows, "voltage_error_v")
            if current_best is row:
                best_radii = radii.copy()
            scan_index += 1

    csv_path = out / "voltage_anchor_scan_a1_a2.csv"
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
        key=lambda r: float(r["voltage_error_v"]) / max(float(base_cfg.voltage_anchor_target_v), 1e-9)
        + float(r["temperature_target_abs_error_c"]) / max(float(cfg.export_temperature_target_abs_tol_c), 1e-9),
    )
    best_vt_radiation = best_max(within_vt, "radiation_ratio")
    best_v_radiation = best_max(within_v, "radiation_ratio")

    if best_radii is None and closest_v is not None:
        best_radii, _, _ = env.fourier_profile_from_coefficients(np.array([float(closest_v["requested_a1_mm"]), float(closest_v["requested_a2_mm"])], dtype=np.float64))
        best_radii = env.enforce_constraints(best_radii)
    if best_radii is not None:
        save_radii_csv(out / "voltage_anchor_a1_a2_best_radii.csv", best_radii, cfg)
        save_profile_png(out / "voltage_anchor_a1_a2_best_profile.png", best_radii, cfg, "Second-order A1/A2 voltage anchor closest to 100V")
        write_axisymmetric_svg(
            Path("voltage_anchor_a1_a2_best_structure.svg"),
            best_radii,
            cfg,
            "二阶 A1/A2 电压锚点扫描：最接近 100V 的结构",
            "数据来自 codex coding/outputs_v1_8/voltage_anchor_scan_a1_a2.csv；当前 SVG 放在工作区根目录。",
        )

    summary: Dict[str, Any] = {
        "purpose": "stage0_second_order_voltage_anchor_scan_before_reward_tightening",
        "interpretation": "Direct A1/A2 Fourier scan with relaxed voltage-anchor min radius. This is still a proxy-model diagnostic, not a final feasible design gate.",
        "scan_config": {
            "fourier_order": 2,
            "a1_min_mm": float(np.min(a1_values)),
            "a1_max_mm": float(np.max(a1_values)),
            "a2_min_mm": float(np.min(a2_values)),
            "a2_max_mm": float(np.max(a2_values)),
            "n_a1": int(n_a1),
            "n_a2": int(n_a2),
            "rows": len(rows),
            "min_radius_mm": cfg.min_radius_mm,
            "target_voltage_v": base_cfg.voltage_anchor_target_v,
            "voltage_tolerance_v": base_cfg.voltage_anchor_tolerance_v,
            "target_max_temp_c": cfg.target_max_temp_c,
            "temperature_abs_tolerance_c": cfg.export_temperature_target_abs_tol_c,
        },
        "counts": {
            "rows": len(rows),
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
            "json": str(out / "voltage_anchor_scan_a1_a2_summary.json"),
            "best_radii_csv": str(out / "voltage_anchor_a1_a2_best_radii.csv"),
            "best_profile_png": str(out / "voltage_anchor_a1_a2_best_profile.png"),
            "best_structure_svg_current_dir": "voltage_anchor_a1_a2_best_structure.svg",
        },
    }
    with (out / "voltage_anchor_scan_a1_a2_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    summary = run_scan()
    print("=== 二阶 A1/A2 100V 电压可达性扫描 ===")
    print(json.dumps(json_safe(summary["counts"]), ensure_ascii=False, indent=2))
    print("best_by.closest_applied_voltage")
    print(json.dumps(json_safe(summary["best_by"]["closest_applied_voltage"]), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe(summary["output_files"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
