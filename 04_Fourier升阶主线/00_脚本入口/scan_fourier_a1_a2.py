#!/usr/bin/env python
"""Deterministic A1/A2 Fourier scan for rl_topology_ppo_v1_8.

This is a diagnostic utility: it does not train PPO and does not overwrite
final_design.*. It evaluates the current second-order Fourier coefficient
space with the same proxy physics/final gate used by the main script.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

from rl_topology_ppo_v1_8 import (
    Config,
    VoxelThermalTopologyEnv,
    design_selection_score,
    feasible_metrics,
    final_export_gate_status,
)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def compact_row(row: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "a1_mm",
        "a2_mm",
        "a2_norm",
        "fourier_b_mm",
        "shape_change_l2_mm",
        "radiation_ratio",
        "lifecycle_radiation_ratio",
        "life_ratio",
        "hot_effective_area_ratio",
        "effective_area_ratio",
        "cold_effective_area_growth_ratio",
        "hidden_area_growth_ratio",
        "power_ratio_initial",
        "max_temp_c",
        "temperature_target_abs_error_c",
        "applied_voltage_v",
        "surface_temp_sigma_c",
        "tg_ratio_initial",
        "j_nonuniformity",
        "net_radiation_w",
        "lifecycle_avg_0_3um_radiation_w",
        "design_score",
        "progress_score",
        "reward",
        "feasible",
        "final_gate_passed",
    ]
    return {k: row.get(k) for k in keys}


def finite_stats(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    values = np.array([float(r[key]) for r in rows if r.get(key) is not None and np.isfinite(float(r[key]))], dtype=np.float64)
    if values.size == 0:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan")}
    return {"min": float(np.min(values)), "max": float(np.max(values)), "mean": float(np.mean(values))}


def evaluate_grid(n_a1: int = 81, n_a2_norm: int = 81) -> Dict[str, Any]:
    base_cfg = Config()
    cfg = replace(base_cfg, structured_seed_enabled=False)
    env = VoxelThermalTopologyEnv(cfg)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    a1_values = np.linspace(0.0, float(cfg.fourier_a1_max_mm), int(n_a1), dtype=np.float64)
    a2_norm_values = np.linspace(-1.0, 1.0, int(n_a2_norm), dtype=np.float64)
    rows: List[Dict[str, Any]] = []

    rel_limit = max(float(cfg.fourier_higher_order_rel_limit), 0.0)
    independent_a2 = max(float(cfg.fourier_a2_independent_max_mm), 0.0)

    for a1 in a1_values:
        a2_limit = max(abs(float(a1)) * rel_limit, independent_a2)
        for a2_norm in a2_norm_values:
            a2 = float(a2_norm) * a2_limit
            radii, b_mm, scaled_coeffs = env.fourier_profile_from_coefficients(np.array([float(a1), a2], dtype=np.float64))
            radii = env.enforce_constraints(radii)
            metrics = env.evaluate_physics(radii, voltage_v=cfg.final_eval_voltage_v, update_thermal_memory=False)
            feasible = feasible_metrics(metrics, cfg)
            gate = final_export_gate_status(metrics, cfg)
            row: Dict[str, Any] = {
                "a1_mm": float(scaled_coeffs[0]) if len(scaled_coeffs) > 0 else 0.0,
                "a2_mm": float(scaled_coeffs[1]) if len(scaled_coeffs) > 1 else 0.0,
                "a2_norm": float(a2_norm),
                "a2_limit_mm": float(a2_limit),
                "fourier_b_mm": float(b_mm),
                "feasible": bool(feasible),
                "final_gate_passed": bool(gate.get("passed", False)),
                "design_score": float(design_selection_score(metrics, cfg)),
                "progress_score": float(env.progress_selection_score(metrics)),
                "reward": float(env.compute_topology_reward_v2(metrics)),
            }
            for key in [
                "shape_change_l2_mm",
                "radiation_ratio",
                "lifecycle_radiation_ratio",
                "life_ratio",
                "hot_effective_area_ratio",
                "effective_area_ratio",
                "cold_effective_area_growth_ratio",
                "hidden_area_growth_ratio",
                "power_ratio_initial",
                "max_temp_c",
                "temperature_target_abs_error_c",
                "applied_voltage_v",
                "surface_temp_sigma_c",
                "tg_ratio_initial",
                "j_nonuniformity",
                "net_radiation_w",
                "lifecycle_avg_0_3um_radiation_w",
                "volume_error",
                "min_radius_mm",
                "max_radius_mm",
                "surface_area_ratio",
                "area_visibility_efficiency",
                "area_usefulness_ratio",
            ]:
                row[key] = metrics.get(key)
            rows.append(row)

    csv_path = out_dir / "fourier_a1_a2_scan.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    non_stagnant = [r for r in rows if float(r["shape_change_l2_mm"]) >= float(cfg.min_shape_change_mm)]
    exploration_scale = [r for r in rows if float(r["shape_change_l2_mm"]) >= float(cfg.fourier_stagnation_shape_mm)]
    target_shape = [r for r in rows if float(r["shape_change_l2_mm"]) >= float(cfg.fourier_exploration_shape_target_mm)]
    gate_passed = [r for r in rows if bool(r["final_gate_passed"])]
    feasible_rows = [r for r in rows if bool(r["feasible"])]

    def best(rows_in: Iterable[Dict[str, Any]], key: str) -> Dict[str, Any] | None:
        rows_list = list(rows_in)
        if not rows_list:
            return None
        return compact_row(max(rows_list, key=lambda item: float(item[key])))

    summary: Dict[str, Any] = {
        "scan_type": "current_second_order_fourier_a1_a2_grid",
        "grid": {
            "n_a1": int(n_a1),
            "n_a2_norm": int(n_a2_norm),
            "count": len(rows),
            "a1_min_mm": float(np.min(a1_values)),
            "a1_max_mm": float(np.max(a1_values)),
            "a2_norm_min": float(np.min(a2_norm_values)),
            "a2_norm_max": float(np.max(a2_norm_values)),
            "a2_limit_rule": "max(abs(A1)*fourier_higher_order_rel_limit, fourier_a2_independent_max_mm)",
        },
        "config_thresholds": {
            "min_shape_change_mm": cfg.min_shape_change_mm,
            "fourier_stagnation_shape_mm": cfg.fourier_stagnation_shape_mm,
            "fourier_exploration_shape_target_mm": cfg.fourier_exploration_shape_target_mm,
            "min_export_radiation_ratio": cfg.min_export_radiation_ratio,
            "min_export_lifecycle_radiation_ratio": cfg.min_export_lifecycle_radiation_ratio,
            "min_export_hot_effective_area_ratio": cfg.min_export_hot_effective_area_ratio,
            "max_export_cold_effective_area_growth": cfg.max_export_cold_effective_area_growth,
        },
        "counts": {
            "final_gate_passed": len(gate_passed),
            "feasible_reward_candidates": len(feasible_rows),
            "radiation_ratio_gt_1": sum(1 for r in rows if float(r["radiation_ratio"]) > 1.0),
            "radiation_ratio_ge_export": sum(1 for r in rows if float(r["radiation_ratio"]) >= float(cfg.min_export_radiation_ratio)),
            "lifecycle_radiation_ratio_ge_1": sum(1 for r in rows if float(r["lifecycle_radiation_ratio"]) >= 1.0),
            "hot_effective_area_ratio_ge_export": sum(1 for r in rows if float(r["hot_effective_area_ratio"]) >= float(cfg.min_export_hot_effective_area_ratio)),
            "cold_effective_area_growth_le_export": sum(1 for r in rows if float(r["cold_effective_area_growth_ratio"]) <= float(cfg.max_export_cold_effective_area_growth)),
            "non_stagnant_min_shape": len(non_stagnant),
            "exploration_scale_shape": len(exploration_scale),
            "target_shape_scale": len(target_shape),
        },
        "stats": {
            key: finite_stats(rows, key)
            for key in [
                "radiation_ratio",
                "lifecycle_radiation_ratio",
                "life_ratio",
                "hot_effective_area_ratio",
                "effective_area_ratio",
                "cold_effective_area_growth_ratio",
                "shape_change_l2_mm",
                "net_radiation_w",
                "applied_voltage_v",
                "design_score",
                "progress_score",
                "reward",
            ]
        },
        "best_by": {
            "radiation_ratio": best(rows, "radiation_ratio"),
            "radiation_ratio_non_stagnant": best(non_stagnant, "radiation_ratio"),
            "radiation_ratio_exploration_scale": best(exploration_scale, "radiation_ratio"),
            "radiation_ratio_target_shape_scale": best(target_shape, "radiation_ratio"),
            "lifecycle_radiation_ratio": best(rows, "lifecycle_radiation_ratio"),
            "life_ratio": best(rows, "life_ratio"),
            "hot_effective_area_ratio": best(rows, "hot_effective_area_ratio"),
            "design_score": best(rows, "design_score"),
            "progress_score": best(rows, "progress_score"),
            "reward": best(rows, "reward"),
        },
        "output_files": {
            "csv": str(csv_path),
            "json": str(out_dir / "fourier_a1_a2_scan_summary.json"),
        },
    }

    json_path = out_dir / "fourier_a1_a2_scan_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    summary = evaluate_grid()
    print(json.dumps(json_safe(summary["grid"]), ensure_ascii=False, indent=2))
    print(json.dumps(json_safe(summary["counts"]), ensure_ascii=False, indent=2))
    print("best_by.radiation_ratio")
    print(json.dumps(json_safe(summary["best_by"]["radiation_ratio"]), ensure_ascii=False, indent=2))
    print("best_by.radiation_ratio_non_stagnant")
    print(json.dumps(json_safe(summary["best_by"]["radiation_ratio_non_stagnant"]), ensure_ascii=False, indent=2))
    print("best_by.progress_score")
    print(json.dumps(json_safe(summary["best_by"]["progress_score"]), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe(summary["output_files"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
