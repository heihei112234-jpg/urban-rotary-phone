#!/usr/bin/env python
"""Focused pure Fourier radius-frontier voltage-anchor search.

The broad frontier scan found the current best anchor at actual min_radius ~=
0.003029917 mm. This script does not repeat the full 0.002--0.015 mm sweep.
It focuses compute on the next boundary, 0.00300--0.00325 mm, and keeps the
final design strictly in the same Fourier axisymmetric coefficient basis.

Main differences from scan_fourier_radius_frontier_anchor.py:
- uses only orders 10/12/14/16;
- uses dense floors around the current boundary;
- seeds every order with the current order-10 best and previous frontier rows;
- spends more full evaluations per floor;
- prioritizes candidates with raw target voltage in or near the 98--102 V band
  while still keeping high-raw frontier candidates for harder floors.
"""

from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import scan_fourier_radius_frontier_anchor as frontier
from rl_topology_ppo_v1_8 import Config, VoxelThermalTopologyEnv, json_safe, save_profile_png, save_radii_csv


FOCUSED_ORDERS: Tuple[int, ...] = (10, 12, 14, 16)
FOCUSED_RADIUS_FLOORS_MM: Tuple[float, ...] = (
    0.003000,
    0.003020,
    0.003025,
    0.003030,
    0.003035,
    0.003040,
    0.003050,
    0.0030625,
    0.003075,
    0.003100,
    0.003125,
    0.003150,
    0.003175,
    0.003200,
    0.0032125,
    0.003225,
    0.0032375,
    0.003250,
)

FOCUSED_DUTY_FRACTIONS: Tuple[float, ...] = (0.035, 0.045, 0.060, 0.080, 0.105, 0.135, 0.170, 0.220, 0.300, 0.420, 0.560)
FOCUSED_SMOOTH_PASSES: Tuple[int, ...] = (1, 4, 7)
FOCUSED_TEMPLATE_MULTIPLIERS: Tuple[float, ...] = (0.70, 0.90, 1.10, 1.40, 1.80, 2.40)
FOCUSED_FULL_EVAL_PER_FLOOR: int = 96
FOCUSED_LOCAL_PARENT_COUNT: int = 36
FOCUSED_LOCAL_MUTATIONS_PER_PARENT: int = 4
FOCUSED_NEXT_ORDER_FRONTIER_SIZE: int = 140
FOCUSED_EXTERNAL_SEED_LIMIT: int = 48
FOCUSED_RNG_SEED: int = 20260504

CURRENT_BEST_ORDER10_COEFFS: Tuple[float, ...] = (
    0.6995950823705357,
    0.18754095047379066,
    0.03083622328302394,
    -1.8862143068851815,
    -0.3407214573715987,
    0.010125482585268767,
    -0.0002770516110738552,
    -0.004111860410806274,
    0.0,
    0.0,
)

CURRENT_BEST_ACTUAL_MIN_RADIUS_MM: float = 0.0030299172805081024
CURRENT_BEST_APPLIED_VOLTAGE_V: float = 98.37925061010557
CURRENT_BEST_MAX_TEMP_C: float = 2944.785823858701


OUTPUT_STEM = "fourier_radius_frontier_focused_anchor"
PREVIOUS_CANDIDATE_CSV = Path("codex coding/outputs_v1_8/fourier_radius_frontier_anchor_candidates.csv")


def apply_focused_constants() -> None:
    """Temporarily tune the imported frontier module for this focused run."""
    frontier.DUTY_FRACTIONS = FOCUSED_DUTY_FRACTIONS
    frontier.SMOOTH_PASSES = FOCUSED_SMOOTH_PASSES
    frontier.TEMPLATE_MULTIPLIERS = FOCUSED_TEMPLATE_MULTIPLIERS
    frontier.FULL_EVAL_PER_FLOOR = FOCUSED_FULL_EVAL_PER_FLOOR
    frontier.LOCAL_PARENT_COUNT = FOCUSED_LOCAL_PARENT_COUNT
    frontier.LOCAL_MUTATIONS_PER_PARENT = FOCUSED_LOCAL_MUTATIONS_PER_PARENT
    frontier.NEXT_ORDER_FRONTIER_SIZE = FOCUSED_NEXT_ORDER_FRONTIER_SIZE
    frontier.WARM_STARTS = tuple(frontier.WARM_STARTS) + (CURRENT_BEST_ORDER10_COEFFS,)


def parse_coefficients(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return None
    try:
        arr = np.asarray(parsed, dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr


def row_float(row: Dict[str, Any], key: str, default: float = float("nan")) -> float:
    return frontier.finite_value(row.get(key), default)


def candidate_seed_score(row: Dict[str, Any], target_v: float) -> float:
    min_r = row_float(row, "min_radius_mm", 0.0)
    floor = row_float(row, "radius_floor_mm", 0.0)
    raw_v = row_float(row, "raw_estimated_voltage_v", 0.0)
    applied_v = row_float(row, "applied_voltage_v", raw_v)
    temp_error = row_float(row, "temperature_target_abs_error_c", 999.0)
    near_len = row_float(row, "near_floor_length_mm", 0.0)
    anchor_bonus = 10.0 if str(row.get("anchor_reaches_target", "")).lower() == "true" else 0.0
    boundary_bonus = 2.0 if 0.002925 <= floor <= 0.00325 else 0.0
    target_band_bonus = 1.5 if abs(raw_v - target_v) <= 3.0 or abs(applied_v - target_v) <= 2.0 else 0.0
    return float(
        anchor_bonus
        + boundary_bonus
        + target_band_bonus
        + 800.0 * min_r
        + 80.0 * floor
        + 0.04 * near_len
        - 0.020 * abs(raw_v - target_v)
        - 0.001 * temp_error
    )


def add_coeff_seed(seeds: List[np.ndarray], seen: set[Tuple[float, ...]], coeffs: Sequence[float], order: int, coeff_max: float) -> None:
    normalized = frontier.normalize_coefficients(coeffs, int(order), coeff_max)
    sig = tuple(round(float(x), 7) for x in normalized.tolist())
    if sig in seen:
        return
    seen.add(sig)
    seeds.append(normalized)


def load_existing_seed_pool(base_cfg: Config, order: int, limit: int = FOCUSED_EXTERNAL_SEED_LIMIT) -> List[np.ndarray]:
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
    seeds: List[np.ndarray] = []
    seen: set[Tuple[float, ...]] = set()
    add_coeff_seed(seeds, seen, CURRENT_BEST_ORDER10_COEFFS, int(order), coeff_max)

    csv_path = PREVIOUS_CANDIDATE_CSV
    if not csv_path.exists():
        return seeds

    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            coeffs = parse_coefficients(row.get("scaled_coefficients_mm"))
            if coeffs is None:
                continue
            floor = row_float(row, "radius_floor_mm", 0.0)
            raw_v = row_float(row, "raw_estimated_voltage_v", 0.0)
            min_r = row_float(row, "min_radius_mm", 0.0)
            is_anchor = str(row.get("anchor_reaches_target", "")).lower() == "true"
            near_boundary = 0.00290 <= floor <= 0.00330
            near_target = raw_v >= 96.0
            high_min = min_r >= 0.00290
            if is_anchor or (near_boundary and (near_target or high_min)):
                row["_parsed_coefficients"] = coeffs
                rows.append(row)

    rows.sort(key=lambda item: candidate_seed_score(item, float(base_cfg.voltage_anchor_target_v)), reverse=True)
    for row in rows[: max(int(limit), 1)]:
        coeffs = row.get("_parsed_coefficients")
        if coeffs is not None:
            add_coeff_seed(seeds, seen, coeffs, int(order), coeff_max)
    return seeds


def add_estimate_unique(
    estimates: List[Dict[str, Any]],
    seen: set[Tuple[float, ...]],
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    coeffs: Sequence[float],
    base_cfg: Config,
    stage: str,
) -> None:
    frontier.add_unique(estimates, seen, frontier.evaluate_estimate(env, cfg, coeffs, base_cfg, stage))


def add_current_best_micro_refinement(
    estimates: List[Dict[str, Any]],
    seen: set[Tuple[float, ...]],
    env: VoxelThermalTopologyEnv,
    cfg: Config,
    base_cfg: Config,
    inherited_pool: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> None:
    order = int(cfg.fourier_order)
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
    base_seeds: List[np.ndarray] = [frontier.normalize_coefficients(CURRENT_BEST_ORDER10_COEFFS, order, coeff_max)]
    for coeffs in inherited_pool[: min(len(inherited_pool), 32)]:
        base_seeds.append(frontier.normalize_coefficients(coeffs, order, coeff_max))

    local_scales = (0.990, 0.995, 1.000, 1.005, 1.010)
    fine_sigmas = (0.0030, 0.0075, 0.015, 0.035, 0.070)
    high_mode_amps = (-0.070, -0.035, -0.018, 0.018, 0.035, 0.070)

    for seed_index, base in enumerate(base_seeds):
        stage_prefix = "current_best" if seed_index == 0 else "focused_seed"
        add_estimate_unique(estimates, seen, env, cfg, base, base_cfg, f"{stage_prefix}_direct")

        for scale in local_scales:
            add_estimate_unique(estimates, seen, env, cfg, base * float(scale), base_cfg, f"{stage_prefix}_scale_probe")

        for sigma in fine_sigmas:
            repeats = 14 if seed_index == 0 else 4
            for _ in range(repeats):
                add_estimate_unique(
                    estimates,
                    seen,
                    env,
                    cfg,
                    frontier.mutate_coefficients(base, order, coeff_max, rng, sigma),
                    base_cfg,
                    f"{stage_prefix}_micro_mutation",
                )

        for harmonic_idx in range(8, order):
            decay = math.sqrt(float(harmonic_idx + 1))
            for amp in high_mode_amps:
                trial = base.copy()
                trial[harmonic_idx] += float(amp) / decay
                add_estimate_unique(estimates, seen, env, cfg, trial, base_cfg, f"{stage_prefix}_high_mode_probe")

        if order >= 12:
            for harmonic_idx in range(9, order - 1):
                for amp_a in (-0.040, 0.040):
                    for amp_b in (-0.025, 0.025):
                        trial = base.copy()
                        trial[harmonic_idx] += amp_a / math.sqrt(float(harmonic_idx + 1))
                        trial[harmonic_idx + 1] += amp_b / math.sqrt(float(harmonic_idx + 2))
                        add_estimate_unique(estimates, seen, env, cfg, trial, base_cfg, f"{stage_prefix}_paired_high_mode_probe")


def generate_focused_estimates_for_floor(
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

    for warm in frontier.WARM_STARTS:
        add_estimate_unique(estimates, seen, env, cfg, warm, base_cfg, "warm_start_padded")

    for coeffs in inherited_pool[: min(len(inherited_pool), FOCUSED_EXTERNAL_SEED_LIMIT)]:
        base = frontier.normalize_coefficients(coeffs, order, coeff_max)
        add_estimate_unique(estimates, seen, env, cfg, base, base_cfg, "focused_inherited_direct")
        for scale in (0.990, 1.010):
            add_estimate_unique(estimates, seen, env, cfg, base * float(scale), base_cfg, "focused_inherited_scale_probe")
        for sigma in (0.006, 0.018, 0.050):
            for _ in range(2):
                add_estimate_unique(estimates, seen, env, cfg, frontier.mutate_coefficients(base, order, coeff_max, rng, sigma), base_cfg, "focused_inherited_mutation")

    min_valleys = 4 if order >= 8 else 1
    max_valleys = max(min_valleys, min(order, 8))
    for valleys in range(min_valleys, max_valleys + 1):
        for duty in FOCUSED_DUTY_FRACTIONS:
            for passes in FOCUSED_SMOOTH_PASSES:
                for mult in FOCUSED_TEMPLATE_MULTIPLIERS:
                    coeffs = frontier.comb_template(cfg, order, floor_mm, valleys, duty, passes, mult, coeff_max)
                    if coeffs is not None:
                        add_estimate_unique(estimates, seen, env, cfg, coeffs, base_cfg, "focused_comb_template")
        for width_frac in (0.012, 0.020, 0.035, 0.055):
            for depth_scale in (0.90, 1.20, 1.70, 2.40):
                add_estimate_unique(estimates, seen, env, cfg, frontier.gaussian_valley_template(cfg, order, floor_mm, valleys, width_frac, depth_scale, coeff_max), base_cfg, "focused_gaussian_template")

    add_current_best_micro_refinement(estimates, seen, env, cfg, base_cfg, inherited_pool, rng)

    parents = select_focused_estimates_for_full_eval(estimates, float(base_cfg.voltage_anchor_target_v), int(FOCUSED_LOCAL_PARENT_COUNT))
    for parent in parents:
        base = np.asarray(parent["scaled_coefficients_mm"], dtype=np.float64)
        for sigma in (0.004, 0.012, 0.035):
            for _ in range(int(FOCUSED_LOCAL_MUTATIONS_PER_PARENT)):
                add_estimate_unique(estimates, seen, env, cfg, frontier.mutate_coefficients(base, order, coeff_max, rng, sigma), base_cfg, "focused_parent_mutation")
        for scale in (0.995, 1.005):
            add_estimate_unique(estimates, seen, env, cfg, base * float(scale), base_cfg, "focused_parent_scale_probe")

    return estimates


def add_many_selected(
    selected: List[Dict[str, Any]],
    seen: set[Tuple[float, ...]],
    rows: Iterable[Dict[str, Any]],
    stop_at: int,
) -> None:
    for row in rows:
        sig = tuple(row["signature"])
        if sig in seen:
            continue
        seen.add(sig)
        selected.append(row)
        if len(selected) >= int(stop_at):
            return


def select_focused_estimates_for_full_eval(estimates: Sequence[Dict[str, Any]], target_v: float, limit: int) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen: set[Tuple[float, ...]] = set()
    limit = int(limit)
    target_v = float(target_v)

    def raw(row: Dict[str, Any]) -> float:
        return frontier.finite_value(row.get("raw_estimated_voltage_v"), 0.0)

    def min_r(row: Dict[str, Any]) -> float:
        return frontier.finite_value(row.get("min_radius_estimate_mm"), 0.0)

    def near_len(row: Dict[str, Any]) -> float:
        return frontier.finite_value(row.get("near_floor_length_estimate_mm"), 0.0)

    exact_band = [row for row in estimates if target_v - 2.0 <= raw(row) <= target_v + 2.0]
    add_many_selected(
        selected,
        seen,
        sorted(exact_band, key=lambda row: (-min_r(row), abs(raw(row) - target_v), -near_len(row))),
        max(int(limit * 0.35), 1),
    )

    near_band = [row for row in estimates if target_v - 3.0 <= raw(row) <= target_v + 4.0]
    add_many_selected(
        selected,
        seen,
        sorted(near_band, key=lambda row: (-min_r(row), abs(raw(row) - target_v), -frontier.finite_value(row.get("target_resistance_ohm"), 0.0))),
        max(int(limit * 0.55), 1),
    )

    lower_edge = [row for row in estimates if raw(row) >= target_v - 4.5]
    add_many_selected(
        selected,
        seen,
        sorted(lower_edge, key=lambda row: (-min_r(row), -raw(row), -near_len(row))),
        max(int(limit * 0.70), 1),
    )

    add_many_selected(
        selected,
        seen,
        sorted(estimates, key=lambda row: (raw(row), min_r(row), near_len(row)), reverse=True),
        max(int(limit * 0.86), 1),
    )

    add_many_selected(
        selected,
        seen,
        sorted(estimates, key=lambda row: frontier.finite_value(row.get("frontier_estimate_score"), -1e9), reverse=True),
        limit,
    )

    add_many_selected(
        selected,
        seen,
        sorted(estimates, key=lambda row: frontier.finite_value(row.get("target_resistance_ohm"), 0.0), reverse=True),
        limit,
    )
    return selected[:limit]


def search_floor_focused(
    base_cfg: Config,
    order: int,
    floor_mm: float,
    inherited_pool: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[np.ndarray]]:
    cfg = frontier.make_floor_cfg(base_cfg, int(order), float(floor_mm))
    env = VoxelThermalTopologyEnv(cfg)
    estimates = generate_focused_estimates_for_floor(env, cfg, base_cfg, float(floor_mm), inherited_pool, rng)
    selected = select_focused_estimates_for_full_eval(estimates, float(base_cfg.voltage_anchor_target_v), FOCUSED_FULL_EVAL_PER_FLOOR)

    rows: List[Dict[str, Any]] = []
    best_radii: Optional[np.ndarray] = None
    best_radii_score = -float("inf")
    seen_full: set[Tuple[float, ...]] = set()
    for item in selected:
        row, radii, sig = frontier.evaluate_full(env, cfg, base_cfg, item, int(order), float(floor_mm), len(rows))
        if sig in seen_full:
            continue
        seen_full.add(sig)
        row["focused_boundary_run"] = True
        rows.append(row)
        score = frontier.finite_value(row.get("frontier_full_score"), -1e9)
        if score > best_radii_score:
            best_radii_score = score
            best_radii = radii.copy()

    within_v = [row for row in rows if bool(row.get("anchor_within_voltage_tolerance"))]
    within_vt = [row for row in rows if bool(row.get("anchor_reaches_target"))]
    max_raw = frontier.best_max(rows, "raw_estimated_voltage_v")
    max_applied = frontier.best_max(rows, "applied_voltage_v")
    best_anchor = max(
        within_vt,
        key=lambda row: (
            frontier.finite_value(row.get("min_radius_mm"), 0.0),
            frontier.finite_value(row.get("radius_floor_mm"), 0.0),
            frontier.finite_value(row.get("near_floor_length_mm"), 0.0),
            -frontier.finite_value(row.get("temperature_target_abs_error_c"), 1e9),
        ),
    ) if within_vt else None
    closest = frontier.best_min(rows, "voltage_error_v")

    chosen_radii_row = best_anchor or max_raw or closest
    if chosen_radii_row is not None:
        coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)
        coeffs = frontier.normalize_coefficients(chosen_radii_row.get("scaled_coefficients_mm", []), int(order), coeff_max)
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
            key: frontier.finite_stats(rows, key)
            for key in ["applied_voltage_v", "raw_estimated_voltage_v", "min_radius_mm", "near_floor_length_mm", "local_minima_count", "resistance_ohm", "radiation_ratio", "j_nonuniformity"]
        },
        "best_by": {
            "max_raw_estimated_voltage": frontier.compact_row(max_raw),
            "max_applied_voltage": frontier.compact_row(max_applied),
            "best_anchor_within_voltage_and_temperature": frontier.compact_row(best_anchor),
            "closest_applied_voltage": frontier.compact_row(closest),
        },
    }
    return summary, rows, best_radii


def compact_table_row(summary: Dict[str, Any]) -> Dict[str, Any]:
    max_raw = summary.get("best_by", {}).get("max_raw_estimated_voltage") or {}
    anchor = summary.get("best_by", {}).get("best_anchor_within_voltage_and_temperature") or {}
    closest = summary.get("best_by", {}).get("closest_applied_voltage") or {}
    return {
        "order": summary["order"],
        "radius_floor_mm": summary["radius_floor_mm"],
        "estimate_candidates": summary["estimate_candidates"],
        "full_evaluated_rows": summary["full_evaluated_rows"],
        "within_voltage_tolerance": summary["counts"]["within_voltage_tolerance"],
        "within_voltage_and_temperature_tolerance": summary["counts"]["within_voltage_and_temperature_tolerance"],
        "max_raw_estimated_voltage_v": max_raw.get("raw_estimated_voltage_v"),
        "max_raw_applied_voltage_v": max_raw.get("applied_voltage_v"),
        "max_raw_temp_c": max_raw.get("max_temp_c"),
        "max_raw_min_radius_mm": max_raw.get("min_radius_mm"),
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
    }


def update_global_best(
    current_anchor: Optional[Dict[str, Any]],
    current_radii: Optional[np.ndarray],
    current_cfg: Optional[Config],
    candidate_anchor: Optional[Dict[str, Any]],
    candidate_radii: Optional[np.ndarray],
    candidate_cfg: Config,
) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray], Optional[Config]]:
    if candidate_anchor is None:
        return current_anchor, current_radii, current_cfg
    if current_anchor is None or (
        frontier.finite_value(candidate_anchor.get("min_radius_mm"), 0.0),
        frontier.finite_value(candidate_anchor.get("radius_floor_mm"), 0.0),
        frontier.finite_value(candidate_anchor.get("near_floor_length_mm"), 0.0),
    ) > (
        frontier.finite_value(current_anchor.get("min_radius_mm"), 0.0),
        frontier.finite_value(current_anchor.get("radius_floor_mm"), 0.0),
        frontier.finite_value(current_anchor.get("near_floor_length_mm"), 0.0),
    ):
        return candidate_anchor, candidate_radii.copy() if candidate_radii is not None else None, candidate_cfg
    return current_anchor, current_radii, current_cfg


def run_focused_search() -> Dict[str, Any]:
    apply_focused_constants()
    base_cfg = Config()
    out = Path(base_cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(FOCUSED_RNG_SEED))
    coeff_max = max(float(base_cfg.voltage_anchor_a1_max_mm), 0.0)

    inherited_pool: List[np.ndarray] = load_existing_seed_pool(base_cfg, int(FOCUSED_ORDERS[0]))
    floor_summaries: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    global_best_anchor: Optional[Dict[str, Any]] = None
    global_best_radii: Optional[np.ndarray] = None
    global_best_cfg: Optional[Config] = None

    for order in FOCUSED_ORDERS:
        seed_pool = load_existing_seed_pool(base_cfg, int(order))
        order_pool = inherited_pool + seed_pool
        order_rows: List[Dict[str, Any]] = []
        for floor in FOCUSED_RADIUS_FLOORS_MM:
            print(json.dumps(json_safe({"event": "start_floor", "order": int(order), "floor_mm": float(floor), "seed_pool": len(order_pool)}), ensure_ascii=False), flush=True)
            summary, rows, best_radii = search_floor_focused(base_cfg, int(order), float(floor), order_pool, rng)
            floor_summaries.append(summary)
            order_rows.extend(rows)
            all_rows.extend(rows)

            anchor = summary.get("best_by", {}).get("best_anchor_within_voltage_and_temperature")
            global_best_anchor, global_best_radii, global_best_cfg = update_global_best(
                global_best_anchor,
                global_best_radii,
                global_best_cfg,
                anchor,
                best_radii,
                frontier.make_floor_cfg(base_cfg, int(order), float(floor)),
            )
            max_raw = summary.get("best_by", {}).get("max_raw_estimated_voltage") or {}
            print(json.dumps(json_safe({
                "event": "done_floor",
                "order": int(order),
                "floor_mm": float(floor),
                "estimate_candidates": summary.get("estimate_candidates"),
                "full_evaluated_rows": summary.get("full_evaluated_rows"),
                "max_raw_estimated_v": max_raw.get("raw_estimated_voltage_v"),
                "max_raw_min_radius_mm": max_raw.get("min_radius_mm"),
                "anchors": summary["counts"]["within_voltage_and_temperature_tolerance"],
                "best_anchor_min_radius_mm": anchor.get("min_radius_mm") if anchor else None,
                "best_anchor_voltage_v": anchor.get("applied_voltage_v") if anchor else None,
            }), ensure_ascii=False), flush=True)

        inherited_pool = frontier.select_next_order_frontier(order_rows, int(order), coeff_max)

    candidate_csv = out / f"{OUTPUT_STEM}_candidates.csv"
    if all_rows:
        with candidate_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    table_rows = [compact_table_row(summary) for summary in floor_summaries]
    table_csv = out / f"{OUTPUT_STEM}_summary_table.csv"
    with table_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()) if table_rows else [])
        writer.writeheader()
        writer.writerows(table_rows)

    if global_best_anchor is not None and global_best_radii is not None and global_best_cfg is not None:
        save_radii_csv(out / f"{OUTPUT_STEM}_global_best_radii.csv", global_best_radii, global_best_cfg)
        save_profile_png(out / f"{OUTPUT_STEM}_global_best_profile.png", global_best_radii, global_best_cfg, "Focused pure Fourier radius-frontier global best anchor")

    summary: Dict[str, Any] = {
        "purpose": "focused_pure_fourier_radius_floor_frontier_voltage_anchor_search",
        "interpretation": "Focused follow-up of the broad pure Fourier frontier. It only searches the 0.00300--0.00325 mm boundary, ranks feasible anchors by actual min_radius_mm first, and keeps the final profile in the original Fourier axisymmetric basis.",
        "previous_global_best": {
            "actual_min_radius_mm": CURRENT_BEST_ACTUAL_MIN_RADIUS_MM,
            "applied_voltage_v": CURRENT_BEST_APPLIED_VOLTAGE_V,
            "max_temp_c": CURRENT_BEST_MAX_TEMP_C,
            "scaled_coefficients_mm": list(CURRENT_BEST_ORDER10_COEFFS),
        },
        "scan_config": {
            "orders": list(FOCUSED_ORDERS),
            "radius_floors_mm": list(FOCUSED_RADIUS_FLOORS_MM),
            "duty_fractions": list(FOCUSED_DUTY_FRACTIONS),
            "smooth_passes": list(FOCUSED_SMOOTH_PASSES),
            "template_multipliers": list(FOCUSED_TEMPLATE_MULTIPLIERS),
            "full_eval_per_floor": FOCUSED_FULL_EVAL_PER_FLOOR,
            "local_parent_count": FOCUSED_LOCAL_PARENT_COUNT,
            "local_mutations_per_parent": FOCUSED_LOCAL_MUTATIONS_PER_PARENT,
            "next_order_frontier_size": FOCUSED_NEXT_ORDER_FRONTIER_SIZE,
            "external_seed_limit": FOCUSED_EXTERNAL_SEED_LIMIT,
            "rng_seed": FOCUSED_RNG_SEED,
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
        "improved_over_previous_global_best": bool(
            global_best_anchor is not None
            and frontier.finite_value(global_best_anchor.get("min_radius_mm"), 0.0) > CURRENT_BEST_ACTUAL_MIN_RADIUS_MM
        ),
        "floor_summaries": floor_summaries,
        "output_files": {
            "summary_json": str(out / f"{OUTPUT_STEM}_summary.json"),
            "summary_table_csv": str(table_csv),
            "candidate_csv": str(candidate_csv),
            "global_best_radii_csv": str(out / f"{OUTPUT_STEM}_global_best_radii.csv"),
            "global_best_profile_png": str(out / f"{OUTPUT_STEM}_global_best_profile.png"),
        },
    }
    with (out / f"{OUTPUT_STEM}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    summary = run_focused_search()
    print("=== Focused pure Fourier radius-frontier anchor search done ===")
    print(json.dumps(json_safe(summary["counts"]), ensure_ascii=False, indent=2))
    print("global_best_anchor_by_actual_min_radius")
    print(json.dumps(json_safe(summary["global_best_anchor_by_actual_min_radius"]), ensure_ascii=False, indent=2))
    print("improved_over_previous_global_best")
    print(json.dumps(json_safe(summary["improved_over_previous_global_best"]), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe(summary["output_files"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
