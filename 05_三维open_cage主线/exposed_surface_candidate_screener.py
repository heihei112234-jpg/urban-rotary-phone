#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fast screened optimization for low-shadow, 0.1 mm-safe exposed emitters.

This script is intentionally a screening tool, not final MAPDL/RDSF truth.  It
uses the same centerline-ray escape idea and the same 1-D line-network thermal
balance as the current open-cage follow-up, but generates simpler single-layer
outer-surface serpentine tube candidates that avoid the multi-layer cage's heavy
self-shadowing.

Success criterion for this stage:
* obey volume equality to the 5 mm x 15 mm tungsten cylinder;
* obey minimum feature/gap >= 0.1 mm at the analytic centerline level;
* evaluate at the formal 100 V condition;
* rank candidates by feasible 0-3 um escaped radiation under Tmax < 3000 C and
  life_ratio >= 0.30, while still reporting infeasible candidates for diagnosis.

The physically useful family here is a high-resistance backbone plus passive
thin fins.  The backbone carries the series current; the remaining equal-volume
material is counted as 0.1 mm-or-thicker outward fins, adding radiating area in a
volume-conserving way instead of using a free area multiplier.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from centerline_ray_escape_probe import estimate_escape
from open_cage_line_network_solver import (
    BASELINE_CYLINDER_0_3UM_W,
    BASELINE_CYLINDER_SIDE_TEMP_C,
    TUNGSTEN_THERMAL_CONDUCTIVITY_W_MK,
    _json_safe,
    solve_line_network,
)


DEFAULT_OUTPUT_DIR = Path("3D/outputs_3d/exposed_surface_screen")
INITIAL_RADIUS_MM = 2.5
HEIGHT_MM = 15.0
INITIAL_VOLUME_MM3 = math.pi * INITIAL_RADIUS_MM**2 * HEIGHT_MM
MIN_FEATURE_MM = 0.1
MAX_OUTER_DIAMETER_MM = 15.0
TARGET_0_3UM_W = 1.30 * BASELINE_CYLINDER_0_3UM_W
TARGET_TOTAL_W = 1.30 * 467.9651754205


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def add_polyline(points: list[np.ndarray], kinds: list[str], polyline: np.ndarray, kind: str) -> None:
    arr = np.asarray(polyline, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != 3:
        return
    if not points:
        points.append(arr[0].copy())
    else:
        if np.linalg.norm(points[-1] - arr[0]) > 1.0e-9:
            points.append(arr[0].copy())
            kinds.append(kind)
    for p in arr[1:]:
        points.append(p.copy())
        kinds.append(kind)


def build_outer_serpentine_centerline(
    path_radius_mm: float,
    ring_count: int,
    points_per_ring: int,
    lead_radius_mm: float = INITIAL_RADIUS_MM,
) -> tuple[np.ndarray, list[str]]:
    """Build a continuous stack of exposed outer rings with short vertical risers.

    The current path starts on the bottom 5 mm electrode edge, moves radially to
    the outside, winds around the outer surface in alternating directions, and
    returns to the top 5 mm electrode edge.  This is a deliberately simple
    single-layer family for screening; no inner cage layers are generated.
    """
    ring_count = max(2, int(ring_count))
    points_per_ring = max(12, int(points_per_ring))
    path_radius_mm = float(path_radius_mm)
    z_values = np.linspace(0.0, HEIGHT_MM, ring_count)
    points: list[np.ndarray] = []
    kinds: list[str] = []

    start_inner = np.array([lead_radius_mm, 0.0, 0.0], dtype=float)
    start_outer = np.array([path_radius_mm, 0.0, 0.0], dtype=float)
    add_polyline(points, kinds, np.vstack([start_inner, start_outer]), "electrode_lead")

    theta_current = 0.0
    for k, z in enumerate(z_values):
        sign = 1.0 if k % 2 == 0 else -1.0
        theta_next = theta_current + sign * 2.0 * math.pi
        theta = np.linspace(theta_current, theta_next, points_per_ring + 1)
        ring = np.column_stack([
            path_radius_mm * np.cos(theta),
            path_radius_mm * np.sin(theta),
            np.full(theta.size, float(z)),
        ])
        add_polyline(points, kinds, ring, "outer_serpentine")
        theta_current = theta_next
        if k + 1 < ring_count:
            z_next = float(z_values[k + 1])
            riser = np.array([
                [path_radius_mm * math.cos(theta_current), path_radius_mm * math.sin(theta_current), float(z)],
                [path_radius_mm * math.cos(theta_current), path_radius_mm * math.sin(theta_current), z_next],
            ], dtype=float)
            add_polyline(points, kinds, riser, "outer_riser")

    end_outer = np.array([path_radius_mm * math.cos(theta_current), path_radius_mm * math.sin(theta_current), HEIGHT_MM], dtype=float)
    end_inner = np.array([lead_radius_mm * math.cos(theta_current), lead_radius_mm * math.sin(theta_current), HEIGHT_MM], dtype=float)
    add_polyline(points, kinds, np.vstack([end_outer, end_inner]), "electrode_lead")
    return np.asarray(points, dtype=float), kinds


def segment_lengths_mm(centerline_mm: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(np.asarray(centerline_mm, dtype=float), axis=0), axis=1)


def solve_uniform_tube_radius_mm(centerline_mm: np.ndarray, target_volume_mm3: float = INITIAL_VOLUME_MM3) -> float:
    length_mm = float(np.sum(segment_lengths_mm(centerline_mm)))
    if length_mm <= 0.0:
        return float("nan")
    return math.sqrt(float(target_volume_mm3) / (math.pi * length_mm))


def min_vertical_pitch_mm(ring_count: int) -> float:
    return HEIGHT_MM / max(1, int(ring_count) - 1)


def make_segment_dict(
    centerline_mm: np.ndarray,
    segment_kinds: list[str],
    radius_mm: float,
    escape_result: dict[str, Any],
    extra_active_area_m2: float = 0.0,
) -> dict[str, np.ndarray]:
    pts = np.asarray(centerline_mm, dtype=float)
    seg_vec = pts[1:] - pts[:-1]
    mids = 0.5 * (pts[:-1] + pts[1:])
    ds = np.linalg.norm(seg_vec, axis=1)
    n = int(ds.size)
    kinds = list(segment_kinds[:n])
    if len(kinds) < n:
        kinds.extend(["outer_serpentine"] * (n - len(kinds)))
    radiating = np.asarray([kind != "electrode_lead" for kind in kinds], dtype=bool)
    extra = np.zeros(n, dtype=float)
    if extra_active_area_m2 > 0.0 and np.any(radiating):
        weights = ds * radiating.astype(float)
        weight_sum = float(np.sum(weights))
        if weight_sum > 0.0:
            extra = float(extra_active_area_m2) * weights / weight_sum
    return {
        "segment_index": np.arange(n, dtype=float),
        "kind": np.asarray(kinds, dtype=object),
        "radiating": radiating,
        "x_mid_mm": mids[:, 0],
        "y_mid_mm": mids[:, 1],
        "z_mid_mm": mids[:, 2],
        "length_mm": ds,
        "tube_radius_mm": np.full(n, float(radius_mm), dtype=float),
        "escape_factor": np.asarray(escape_result["escape"], dtype=float),
        "blocked_fraction": np.asarray(escape_result["blocked"], dtype=float),
        "extra_side_area_m2": extra,
    }


def evaluate_candidate(
    path_radius_mm: float,
    ring_count: int,
    points_per_ring: int,
    direction_count: int,
    max_sample_segments: int,
    min_feature_mm: float,
    voltage_v: float,
    solve_mode: str,
    conductor_volume_fraction: float,
    fin_thickness_mm: float,
    fin_area_efficiency: float,
) -> dict[str, Any]:
    centerline, kinds = build_outer_serpentine_centerline(path_radius_mm, ring_count, points_per_ring)
    ds = segment_lengths_mm(centerline)
    total_length_mm = float(np.sum(ds))
    conductor_volume_fraction = float(np.clip(conductor_volume_fraction, 0.02, 1.0))
    conductor_volume_mm3 = INITIAL_VOLUME_MM3 * conductor_volume_fraction
    fin_volume_mm3 = INITIAL_VOLUME_MM3 - conductor_volume_mm3
    tube_radius_mm = solve_uniform_tube_radius_mm(centerline, conductor_volume_mm3)
    tube_diameter_mm = 2.0 * tube_radius_mm
    pitch_mm = min_vertical_pitch_mm(ring_count)
    ring_gap_mm = pitch_mm - tube_diameter_mm
    outer_diameter_mm = 2.0 * (float(path_radius_mm) + tube_radius_mm)
    fin_thickness_mm = max(float(fin_thickness_mm), min_feature_mm)
    extra_active_area_m2 = max(0.0, float(fin_area_efficiency)) * 2.0 * fin_volume_mm3 / fin_thickness_mm * 1.0e-6
    analytic_valid = True
    invalid_reasons: list[str] = []
    if not math.isfinite(tube_radius_mm) or tube_diameter_mm < min_feature_mm:
        analytic_valid = False
        invalid_reasons.append("tube_diameter_below_min_feature")
    if ring_gap_mm < min_feature_mm:
        analytic_valid = False
        invalid_reasons.append("adjacent_ring_gap_below_min_feature")
    if outer_diameter_mm > MAX_OUTER_DIAMETER_MM:
        analytic_valid = False
        invalid_reasons.append("outer_diameter_exceeds_15mm")
    if total_length_mm <= 0.0:
        analytic_valid = False
        invalid_reasons.append("zero_path_length")

    if not analytic_valid:
        return {
            "analytic_valid": False,
            "invalid_reasons": ";".join(invalid_reasons),
            "path_radius_mm": float(path_radius_mm),
            "ring_count": int(ring_count),
            "points_per_ring": int(points_per_ring),
            "total_length_mm": total_length_mm,
            "tube_radius_mm": tube_radius_mm,
            "tube_diameter_mm": tube_diameter_mm,
            "ring_pitch_mm": pitch_mm,
            "ring_gap_mm": ring_gap_mm,
            "outer_diameter_mm": outer_diameter_mm,
            "conductor_volume_fraction": conductor_volume_fraction,
            "conductor_volume_mm3": conductor_volume_mm3,
            "fin_volume_mm3": fin_volume_mm3,
            "fin_thickness_mm": fin_thickness_mm,
            "fin_area_efficiency": float(fin_area_efficiency),
            "extra_active_area_m2": extra_active_area_m2,
        }

    radius_node = np.full(centerline.shape[0], tube_radius_mm, dtype=float)
    escape = estimate_escape(
        centerline,
        radius_node,
        direction_count=int(direction_count),
        max_sample_segments=int(max_sample_segments),
        neighbor_skip_segments=6,
        radial_back_allowance=0.08,
        min_escape=0.03,
        segment_kinds=kinds,
        blocker_policy="active",
    )
    seg = make_segment_dict(centerline, kinds, tube_radius_mm, escape, extra_active_area_m2=extra_active_area_m2)
    result = solve_line_network(
        seg,
        {},
        voltage_v=float(voltage_v),
        thermal_k_w_mk=TUNGSTEN_THERMAL_CONDUCTIVITY_W_MK,
        eps_short_0_3um=0.35,
        eps_long_rest=0.15,
        max_iter=1200,
        tolerance_w=2.0,
        damping=0.45,
        neighbor_skip=8,
        max_exchange_partners=80,
        solve_mode=solve_mode,
    )
    summary = dict(result["summary"])
    feasible = bool(
        summary.get("converged")
        and float(summary.get("temperature_max_c", 1.0e9)) < 3000.0
        and float(summary.get("life_ratio_min", 0.0)) >= 0.30
    )
    target_pass = feasible and float(summary.get("external_radiation_0_3um_w", 0.0)) >= TARGET_0_3UM_W
    score = float(summary.get("external_radiation_0_3um_w", 0.0))
    if target_pass:
        score += 2.0e6
    elif feasible:
        score += 1.0e6
    else:
        # Infeasible candidates are useful diagnostics but must never outrank a
        # temperature/life-feasible design just because they overheated.
        score = -1.0e6 + score
        score -= 1.0e5 * max(0.0, float(summary.get("temperature_max_c", 3000.0)) - 3000.0) / 3000.0
        score -= 1.0e5 * max(0.0, 0.30 - float(summary.get("life_ratio_min", 0.0))) / 0.30
    return {
        "analytic_valid": True,
        "invalid_reasons": "",
        "feasible_under_temp_life": feasible,
        "target_30pct_pass": target_pass,
        "screen_score": score,
        "path_radius_mm": float(path_radius_mm),
        "ring_count": int(ring_count),
        "points_per_ring": int(points_per_ring),
        "total_length_mm": total_length_mm,
        "tube_radius_mm": tube_radius_mm,
        "tube_diameter_mm": tube_diameter_mm,
        "ring_pitch_mm": pitch_mm,
        "ring_gap_mm": ring_gap_mm,
        "outer_diameter_mm": outer_diameter_mm,
        "conductor_volume_fraction": conductor_volume_fraction,
        "conductor_volume_mm3": conductor_volume_mm3,
        "fin_volume_mm3": fin_volume_mm3,
        "fin_thickness_mm": fin_thickness_mm,
        "fin_area_efficiency": float(fin_area_efficiency),
        "extra_active_area_m2": extra_active_area_m2,
        "area_weighted_escape_factor": float(escape["area_weighted_escape"]),
        "escape_p10": float(escape["escape_p10"]),
        "escape_median": float(escape["escape_median"]),
        "series_resistance_ohm": float(summary.get("series_resistance_ohm", float("nan"))),
        "joule_power_w": float(summary.get("joule_power_w", float("nan"))),
        "temperature_max_c": float(summary.get("temperature_max_c", float("nan"))),
        "temperature_p95_c": float(summary.get("temperature_p95_c", float("nan"))),
        "temperature_mean_area_weighted_c": float(summary.get("temperature_mean_area_weighted_c", float("nan"))),
        "life_ratio_min": float(summary.get("life_ratio_min", float("nan"))),
        "external_radiation_total_w": float(summary.get("external_radiation_total_w", float("nan"))),
        "external_radiation_0_3um_w": float(summary.get("external_radiation_0_3um_w", float("nan"))),
        "external_radiation_0_3um_ratio_vs_baseline": float(summary.get("external_radiation_0_3um_ratio_vs_baseline", float("nan"))),
        "converged": bool(summary.get("converged", False)),
        "max_residual_w": float(summary.get("max_residual_w", float("nan"))),
        "centerline_mm": centerline,
        "segment_kinds": kinds,
        "escape_result": escape,
        "line_result": result,
    }


def row_for_csv(candidate: dict[str, Any]) -> dict[str, Any]:
    skip = {"centerline_mm", "segment_kinds", "escape_result", "line_result"}
    return {k: v for k, v in candidate.items() if k not in skip}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _json_safe(row.get(k, "")) for k in keys})


def write_best_geometry(output_dir: Path, candidate: dict[str, Any]) -> None:
    centerline = np.asarray(candidate["centerline_mm"], dtype=float)
    kinds = list(candidate["segment_kinds"])
    radius_mm = float(candidate["tube_radius_mm"])
    path = output_dir / "best_candidate_centerline.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_index", "x_mm", "y_mm", "z_mm", "tube_radius_mm"])
        for i, p in enumerate(centerline):
            writer.writerow([i, float(p[0]), float(p[1]), float(p[2]), radius_mm])
    seg_path = output_dir / "best_candidate_segments.csv"
    ds = segment_lengths_mm(centerline)
    mids = 0.5 * (centerline[:-1] + centerline[1:])
    escape = candidate["escape_result"]
    with seg_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["segment_index", "kind", "radiating", "x_mid_mm", "y_mid_mm", "z_mid_mm", "length_mm", "tube_radius_mm", "escape_factor", "blocked_fraction", "extra_side_area_m2"])
        for i in range(ds.size):
            kind = kinds[i] if i < len(kinds) else "outer_serpentine"
            writer.writerow([
                i,
                kind,
                int(kind != "electrode_lead"),
                float(mids[i, 0]),
                float(mids[i, 1]),
                float(mids[i, 2]),
                float(ds[i]),
                radius_mm,
                float(escape["escape"][i]),
                float(escape["blocked"][i]),
                float(candidate.get("line_result", {}).get("per_segment", {}).get("extra_side_area_m2", np.zeros(ds.size))[i]),
            ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Screen 0.1 mm-safe exposed-surface emitter candidates with ray escape + line-network proxy.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--voltage", type=float, default=100.0)
    parser.add_argument("--r-min", type=float, default=3.2)
    parser.add_argument("--r-max", type=float, default=7.2)
    parser.add_argument("--r-points", type=int, default=9)
    parser.add_argument("--ring-min", type=int, default=4)
    parser.add_argument("--ring-max", type=int, default=28)
    parser.add_argument("--ring-step", type=int, default=2)
    parser.add_argument("--points-per-ring", type=int, default=32)
    parser.add_argument("--direction-count", type=int, default=48)
    parser.add_argument("--max-sample-segments", type=int, default=80)
    parser.add_argument("--min-feature-mm", type=float, default=MIN_FEATURE_MM)
    parser.add_argument("--solve-mode", choices=("local", "network"), default="local")
    parser.add_argument("--conductor-volume-fractions", type=str, default="0.08,0.12,0.16,0.22,0.30,0.45,0.65,1.0")
    parser.add_argument("--fin-thickness-mm", type=float, default=0.10)
    parser.add_argument("--fin-area-efficiency", type=float, default=0.70)
    parser.add_argument("--top-k", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    full_candidates: list[dict[str, Any]] = []
    radii = np.linspace(float(args.r_min), float(args.r_max), max(2, int(args.r_points)))
    ring_values = range(int(args.ring_min), int(args.ring_max) + 1, max(1, int(args.ring_step)))
    conductor_fractions = [_safe_float(item.strip(), float("nan")) for item in str(args.conductor_volume_fractions).split(",") if item.strip()]
    conductor_fractions = [float(np.clip(v, 0.02, 1.0)) for v in conductor_fractions if math.isfinite(v)] or [1.0]
    for radius in radii:
        for rings in ring_values:
            for conductor_fraction in conductor_fractions:
                cand = evaluate_candidate(
                    path_radius_mm=float(radius),
                    ring_count=int(rings),
                    points_per_ring=int(args.points_per_ring),
                    direction_count=int(args.direction_count),
                    max_sample_segments=int(args.max_sample_segments),
                    min_feature_mm=float(args.min_feature_mm),
                    voltage_v=float(args.voltage),
                    solve_mode=str(args.solve_mode),
                    conductor_volume_fraction=float(conductor_fraction),
                    fin_thickness_mm=float(args.fin_thickness_mm),
                    fin_area_efficiency=float(args.fin_area_efficiency),
                )
                rows.append(row_for_csv(cand))
                if cand.get("analytic_valid"):
                    full_candidates.append(cand)

    valid_rows = [row_for_csv(c) for c in full_candidates]
    ranked = sorted(full_candidates, key=lambda c: float(c.get("screen_score", -1.0e99)), reverse=True)
    top = ranked[: max(1, int(args.top_k))]
    write_csv(output_dir / "outer_serpentine_all_candidates.csv", rows)
    write_csv(output_dir / "outer_serpentine_valid_candidates.csv", valid_rows)
    write_csv(output_dir / "outer_serpentine_top_candidates.csv", [row_for_csv(c) for c in top])
    if top:
        write_best_geometry(output_dir, top[0])
    best = row_for_csv(top[0]) if top else {}
    feasible_count = int(sum(1 for c in full_candidates if c.get("feasible_under_temp_life")))
    target_count = int(sum(1 for c in full_candidates if c.get("target_30pct_pass")))
    summary = {
        "model": "exposed_surface_outer_serpentine_screen_v1",
        "credibility_boundary": "screening proxy: centerline ray escape + 1-D line-network local balance; use to reject/rank, not as final MAPDL/RDSF truth",
        "voxel_or_feature_rule": {
            "minimum_feature_mm": float(args.min_feature_mm),
            "enforced_checks": ["tube_diameter >= min_feature", "adjacent_ring_gap >= min_feature", "outer_diameter <= 15mm"],
        },
        "targets": {
            "baseline_0_3um_w": BASELINE_CYLINDER_0_3UM_W,
            "baseline_side_temp_c": BASELINE_CYLINDER_SIDE_TEMP_C,
            "target_30pct_0_3um_w": TARGET_0_3UM_W,
            "target_30pct_total_w": TARGET_TOTAL_W,
            "temperature_limit_c": 3000.0,
            "life_ratio_minimum": 0.30,
            "voltage_v": float(args.voltage),
        },
        "scan": {
            "r_min": float(args.r_min),
            "r_max": float(args.r_max),
            "r_points": int(args.r_points),
            "ring_min": int(args.ring_min),
            "ring_max": int(args.ring_max),
            "ring_step": int(args.ring_step),
            "points_per_ring": int(args.points_per_ring),
            "direction_count": int(args.direction_count),
            "max_sample_segments": int(args.max_sample_segments),
            "solve_mode": str(args.solve_mode),
            "conductor_volume_fractions": conductor_fractions,
            "fin_thickness_mm": float(args.fin_thickness_mm),
            "fin_area_efficiency": float(args.fin_area_efficiency),
        },
        "counts": {
            "all_candidates": int(len(rows)),
            "analytic_valid_candidates": int(len(full_candidates)),
            "feasible_under_temp_life": feasible_count,
            "target_30pct_pass": target_count,
        },
        "best_candidate": best,
        "outputs": {
            "all_csv": str((output_dir / "outer_serpentine_all_candidates.csv").as_posix()),
            "valid_csv": str((output_dir / "outer_serpentine_valid_candidates.csv").as_posix()),
            "top_csv": str((output_dir / "outer_serpentine_top_candidates.csv").as_posix()),
            "best_centerline_csv": str((output_dir / "best_candidate_centerline.csv").as_posix()),
            "best_segments_csv": str((output_dir / "best_candidate_segments.csv").as_posix()),
        },
    }
    with (output_dir / "outer_serpentine_screen_summary.json").open("w", encoding="utf-8") as f:
        json.dump(_json_safe(summary), f, ensure_ascii=False, indent=2)
    print(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
