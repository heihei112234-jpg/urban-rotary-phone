#!/usr/bin/env python
"""Tiny local pure-Fourier confirmation after the order18/20 final check.

This is the last allowed max-min-radius frontier pass before switching to
reward/PPO.  It deliberately does not restart a broad search.  It only checks the
0.00345--0.00355 mm boundary around the order20 final-check anchor, with order20
as the main model and order22 only as a saturation check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import scan_fourier_radius_frontier_focused_anchor as focused
from rl_topology_ppo_v1_8 import Config, json_safe


TINY_OUTPUT_STEM = "fourier_radius_frontier_tiny_local_confirm"
TINY_PREVIOUS_CANDIDATE_CSV = Path("codex coding/outputs_v1_8/fourier_radius_frontier_final_order_check_candidates.csv")

FOCUSED_BEST_MIN_RADIUS_MM = 0.0033256293287648314
FINAL_CHECK_BEST_MIN_RADIUS_MM = 0.003455574862097591
FINAL_CHECK_BEST_COEFFS = (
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
FINAL_CHECK_BEST_APPLIED_VOLTAGE_V = 100.0
FINAL_CHECK_BEST_MAX_TEMP_C = 2939.7415701834025

TINY_ORDERS = (20, 22)
TINY_RADIUS_FLOORS_MM = (
    0.0034500,
    0.0034625,
    0.0034750,
    0.0034875,
    0.0035000,
    0.0035125,
    0.0035250,
    0.0035375,
    0.0035500,
)

# Keep candidate generation intentionally small enough for a final confirmation.
TINY_DUTY_FRACTIONS = (0.045, 0.060, 0.080, 0.105, 0.135, 0.170, 0.220, 0.300, 0.420)
TINY_SMOOTH_PASSES = (1, 4, 7)
TINY_TEMPLATE_MULTIPLIERS = (0.75, 0.95, 1.15, 1.45, 1.85, 2.35)
TINY_FULL_EVAL_PER_FLOOR = 96
TINY_LOCAL_PARENT_COUNT = 36
TINY_LOCAL_MUTATIONS_PER_PARENT = 4
TINY_NEXT_ORDER_FRONTIER_SIZE = 160
TINY_EXTERNAL_SEED_LIMIT = 72
TINY_RNG_SEED = 20260506
TINY_SUCCESS_MIN_RADIUS_MM = 0.00349


def configure_focused_module_for_tiny_confirm() -> None:
    """Patch focused frontier constants for the tiny final confirmation pass."""
    focused.OUTPUT_STEM = TINY_OUTPUT_STEM
    focused.PREVIOUS_CANDIDATE_CSV = TINY_PREVIOUS_CANDIDATE_CSV

    focused.CURRENT_BEST_ORDER10_COEFFS = FINAL_CHECK_BEST_COEFFS
    focused.CURRENT_BEST_ACTUAL_MIN_RADIUS_MM = FINAL_CHECK_BEST_MIN_RADIUS_MM
    focused.CURRENT_BEST_APPLIED_VOLTAGE_V = FINAL_CHECK_BEST_APPLIED_VOLTAGE_V
    focused.CURRENT_BEST_MAX_TEMP_C = FINAL_CHECK_BEST_MAX_TEMP_C

    focused.FOCUSED_ORDERS = TINY_ORDERS
    focused.FOCUSED_RADIUS_FLOORS_MM = TINY_RADIUS_FLOORS_MM
    focused.FOCUSED_DUTY_FRACTIONS = TINY_DUTY_FRACTIONS
    focused.FOCUSED_SMOOTH_PASSES = TINY_SMOOTH_PASSES
    focused.FOCUSED_TEMPLATE_MULTIPLIERS = TINY_TEMPLATE_MULTIPLIERS
    focused.FOCUSED_FULL_EVAL_PER_FLOOR = TINY_FULL_EVAL_PER_FLOOR
    focused.FOCUSED_LOCAL_PARENT_COUNT = TINY_LOCAL_PARENT_COUNT
    focused.FOCUSED_LOCAL_MUTATIONS_PER_PARENT = TINY_LOCAL_MUTATIONS_PER_PARENT
    focused.FOCUSED_NEXT_ORDER_FRONTIER_SIZE = TINY_NEXT_ORDER_FRONTIER_SIZE
    focused.FOCUSED_EXTERNAL_SEED_LIMIT = TINY_EXTERNAL_SEED_LIMIT
    focused.FOCUSED_RNG_SEED = TINY_RNG_SEED


def make_tiny_decision_report(summary: Dict[str, Any]) -> Dict[str, Any]:
    best = summary.get("global_best_anchor_by_actual_min_radius") or {}
    best_min_radius = float(best.get("min_radius_mm") or 0.0)
    gain_from_final = best_min_radius - FINAL_CHECK_BEST_MIN_RADIUS_MM
    gain_from_focused = best_min_radius - FOCUSED_BEST_MIN_RADIUS_MM
    relative_gain_from_final = gain_from_final / max(FINAL_CHECK_BEST_MIN_RADIUS_MM, 1e-12)
    relative_gain_from_focused = gain_from_focused / max(FOCUSED_BEST_MIN_RADIUS_MM, 1e-12)

    best_order = int(best.get("order") or TINY_ORDERS[0]) if best else None
    best_floor = float(best.get("radius_floor_mm") or 0.0) if best else None
    best_voltage = float(best.get("applied_voltage_v") or 0.0) if best else None
    best_temp = float(best.get("max_temp_c") or 0.0) if best else None

    order22_rows = [item for item in summary.get("floor_summaries", []) if int(item.get("order", -1)) == 22]
    order22_best = 0.0
    for item in order22_rows:
        anchor = (item.get("best_by") or {}).get("best_anchor_within_voltage_and_temperature") or {}
        order22_best = max(order22_best, float(anchor.get("min_radius_mm") or 0.0))
    order22_materially_better = bool(order22_best > best_min_radius + 1e-8)

    if best_min_radius <= 0.0:
        decision = "no_valid_anchor_found_use_final_check_seed_for_reward"
        reason = "No valid tiny-local voltage-temperature anchor was found; use the order20 final-check seed."
        stop_frontier = True
    elif best_min_radius < FINAL_CHECK_BEST_MIN_RADIUS_MM:
        decision = "tiny_local_regressed_use_final_check_seed_for_reward"
        reason = "Tiny local pass did not preserve the final-check min-radius frontier; use the final-check seed."
        stop_frontier = True
    elif best_min_radius >= TINY_SUCCESS_MIN_RADIUS_MM and not order22_materially_better:
        decision = "tiny_local_confirmed_stop_frontier_start_reward"
        reason = "Tiny local pass exceeded the 0.00349 mm success threshold and order22 did not materially beat order20; stop radius-frontier searching and start reward/PPO."
        stop_frontier = True
    elif relative_gain_from_final < 0.01:
        decision = "tiny_local_marginal_gain_stop_frontier_start_reward"
        reason = "Tiny local gain is below 1%; further max-min-radius search is not worth delaying reward/PPO."
        stop_frontier = True
    else:
        decision = "tiny_local_gain_found_but_start_reward_without_broad_scan"
        reason = "Tiny local improved the seed; keep it, but do not restart a broad frontier scan."
        stop_frontier = True

    return {
        "purpose": "final_tiny_local_confirmation_before_reward_ppo",
        "focused_best_min_radius_mm": FOCUSED_BEST_MIN_RADIUS_MM,
        "final_check_best_min_radius_mm": FINAL_CHECK_BEST_MIN_RADIUS_MM,
        "tiny_best_min_radius_mm": best_min_radius if best_min_radius > 0.0 else None,
        "absolute_gain_from_final_check_mm": gain_from_final if best_min_radius > 0.0 else None,
        "relative_gain_from_final_check_percent": 100.0 * relative_gain_from_final if best_min_radius > 0.0 else None,
        "relative_gain_from_focused_percent": 100.0 * relative_gain_from_focused if best_min_radius > 0.0 else None,
        "best_order": best_order,
        "best_radius_floor_mm": best_floor,
        "best_applied_voltage_v": best_voltage,
        "best_max_temp_c": best_temp,
        "order22_best_anchor_min_radius_mm": order22_best if order22_best > 0.0 else None,
        "order22_materially_better_than_global_best": order22_materially_better,
        "decision": decision,
        "reason": reason,
        "stop_radius_frontier_now": stop_frontier,
        "best_anchor": best or None,
        "recommended_next_stage": {
            "action": "start_reward_ppo_from_tiny_local_seed",
            "geometry_parameterization": "fourier_axisymmetric",
            "fourier_order": int(best_order or 20),
            "voltage_anchor_scan_enabled": False,
            "voltage_anchor_scan_only": False,
            "final_eval_voltage_v": 0.0,
            "voltage_curriculum_start_v": 0.0,
            "target_max_temp_c": Config().target_max_temp_c,
            "seed_coefficients_mm": best.get("scaled_coefficients_mm") or list(FINAL_CHECK_BEST_COEFFS),
            "reward_priority": [
                "raise_0_to_3um_radiation_ratio",
                "raise_lifecycle_0_to_3um_radiation_ratio",
                "raise_life_ratio",
                "reduce_j_tg_temperature_nonuniformity",
                "avoid_rewarding_more_necking_or_smaller_min_radius",
            ],
        },
    }


def main() -> None:
    configure_focused_module_for_tiny_confirm()
    summary = focused.run_focused_search()
    decision = make_tiny_decision_report(summary)

    out = Path(Config().output_dir)
    decision_path = out / f"{TINY_OUTPUT_STEM}_decision.json"
    with decision_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(decision), f, ensure_ascii=False, indent=2)

    print("=== Tiny local pure Fourier confirmation done ===")
    print("counts")
    print(json.dumps(json_safe(summary.get("counts")), ensure_ascii=False, indent=2))
    print("global_best_anchor_by_actual_min_radius")
    print(json.dumps(json_safe(summary.get("global_best_anchor_by_actual_min_radius")), ensure_ascii=False, indent=2))
    print("decision")
    print(json.dumps(json_safe(decision), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe({
        "summary_json": str(out / f"{TINY_OUTPUT_STEM}_summary.json"),
        "summary_table_csv": str(out / f"{TINY_OUTPUT_STEM}_summary_table.csv"),
        "candidate_csv": str(out / f"{TINY_OUTPUT_STEM}_candidates.csv"),
        "global_best_radii_csv": str(out / f"{TINY_OUTPUT_STEM}_global_best_radii.csv"),
        "global_best_profile_png": str(out / f"{TINY_OUTPUT_STEM}_global_best_profile.png"),
        "decision_json": str(decision_path),
    }), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
