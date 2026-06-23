#!/usr/bin/env python
"""Final narrow pure-Fourier order check before switching to reward/PPO.

This script intentionally reuses the focused frontier machinery instead of adding a
new geometry family.  It only answers one question: can orders 18/20 materially
raise the actual 100 V / ~2950 C anchor min_radius beyond the current focused
best, or are we only reproducing the same Fourier plateau shape?

Stopping rule for interpretation:
- <1% gain: treat frontier as saturated and start reward/PPO.
- 1--2% gain: keep the new seed, then start reward/PPO.
- >2% gain: optionally do one tiny local pass, but do not restart a broad scan.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import scan_fourier_radius_frontier_focused_anchor as focused
from rl_topology_ppo_v1_8 import Config, json_safe


FINAL_CHECK_OUTPUT_STEM = "fourier_radius_frontier_final_order_check"
FINAL_CHECK_PREVIOUS_CANDIDATE_CSV = Path("codex coding/outputs_v1_8/fourier_radius_frontier_focused_anchor_candidates.csv")

CURRENT_FOCUSED_BEST_COEFFS = (
    2.0878309703525093,
    -0.4235939568765306,
    -0.8459979086755137,
    -0.20149498077633107,
    0.03770239740898148,
    0.02108247383612953,
    0.0059759938169830235,
    -0.011326069283816199,
    -0.0016824607353659973,
    0.00561798207578422,
    0.0005354752781798636,
    -0.0004327817211638225,
)
CURRENT_FOCUSED_BEST_MIN_RADIUS_MM = 0.0033256293287648314
CURRENT_FOCUSED_BEST_APPLIED_VOLTAGE_V = 100.0
CURRENT_FOCUSED_BEST_MAX_TEMP_C = 2942.7144142126394

FINAL_CHECK_ORDERS = (18, 20)
FINAL_CHECK_RADIUS_FLOORS_MM = (
    0.003250,
    0.003275,
    0.003300,
    0.003325,
    0.003350,
    0.003375,
    0.003400,
    0.003425,
    0.003450,
)

# Keep this narrower than the previous focused run: it is a saturation check,
# not a fresh global search.
FINAL_CHECK_DUTY_FRACTIONS = (0.045, 0.060, 0.080, 0.105, 0.135, 0.170, 0.220, 0.300, 0.420)
FINAL_CHECK_SMOOTH_PASSES = (1, 4, 7)
FINAL_CHECK_TEMPLATE_MULTIPLIERS = (0.75, 0.95, 1.15, 1.45, 1.85, 2.35)
FINAL_CHECK_FULL_EVAL_PER_FLOOR = 112
FINAL_CHECK_LOCAL_PARENT_COUNT = 42
FINAL_CHECK_LOCAL_MUTATIONS_PER_PARENT = 4
FINAL_CHECK_NEXT_ORDER_FRONTIER_SIZE = 160
FINAL_CHECK_EXTERNAL_SEED_LIMIT = 72
FINAL_CHECK_RNG_SEED = 20260505


def configure_focused_module_for_final_check() -> None:
    """Patch the focused frontier module constants for this one final check."""
    focused.OUTPUT_STEM = FINAL_CHECK_OUTPUT_STEM
    focused.PREVIOUS_CANDIDATE_CSV = FINAL_CHECK_PREVIOUS_CANDIDATE_CSV

    focused.CURRENT_BEST_ORDER10_COEFFS = CURRENT_FOCUSED_BEST_COEFFS
    focused.CURRENT_BEST_ACTUAL_MIN_RADIUS_MM = CURRENT_FOCUSED_BEST_MIN_RADIUS_MM
    focused.CURRENT_BEST_APPLIED_VOLTAGE_V = CURRENT_FOCUSED_BEST_APPLIED_VOLTAGE_V
    focused.CURRENT_BEST_MAX_TEMP_C = CURRENT_FOCUSED_BEST_MAX_TEMP_C

    focused.FOCUSED_ORDERS = FINAL_CHECK_ORDERS
    focused.FOCUSED_RADIUS_FLOORS_MM = FINAL_CHECK_RADIUS_FLOORS_MM
    focused.FOCUSED_DUTY_FRACTIONS = FINAL_CHECK_DUTY_FRACTIONS
    focused.FOCUSED_SMOOTH_PASSES = FINAL_CHECK_SMOOTH_PASSES
    focused.FOCUSED_TEMPLATE_MULTIPLIERS = FINAL_CHECK_TEMPLATE_MULTIPLIERS
    focused.FOCUSED_FULL_EVAL_PER_FLOOR = FINAL_CHECK_FULL_EVAL_PER_FLOOR
    focused.FOCUSED_LOCAL_PARENT_COUNT = FINAL_CHECK_LOCAL_PARENT_COUNT
    focused.FOCUSED_LOCAL_MUTATIONS_PER_PARENT = FINAL_CHECK_LOCAL_MUTATIONS_PER_PARENT
    focused.FOCUSED_NEXT_ORDER_FRONTIER_SIZE = FINAL_CHECK_NEXT_ORDER_FRONTIER_SIZE
    focused.FOCUSED_EXTERNAL_SEED_LIMIT = FINAL_CHECK_EXTERNAL_SEED_LIMIT
    focused.FOCUSED_RNG_SEED = FINAL_CHECK_RNG_SEED


def make_decision_report(summary: Dict[str, Any]) -> Dict[str, Any]:
    best = summary.get("global_best_anchor_by_actual_min_radius") or {}
    best_min_radius = float(best.get("min_radius_mm") or 0.0)
    gain_mm = best_min_radius - CURRENT_FOCUSED_BEST_MIN_RADIUS_MM
    relative_gain = gain_mm / max(CURRENT_FOCUSED_BEST_MIN_RADIUS_MM, 1e-12)

    if best_min_radius <= 0.0:
        decision = "no_valid_anchor_found_start_reward_from_current_focused_best"
        reason = "No valid order18/20 voltage-temperature anchor was found."
    elif relative_gain < 0.01:
        decision = "frontier_saturated_start_reward"
        reason = "Best actual min_radius gain is below 1%, so further max-min-radius searching is not worth delaying reward/PPO."
    elif relative_gain < 0.02:
        decision = "use_new_seed_then_start_reward"
        reason = "Best actual min_radius gain is between 1% and 2%; keep the new seed, then switch to reward/PPO."
    else:
        decision = "material_gain_allow_one_tiny_local_pass_before_reward"
        reason = "Best actual min_radius gain exceeds 2%; one tiny local confirmation pass is acceptable, but a broad scan is still not recommended."

    return {
        "purpose": "decide_whether_to_stop_fourier_order_frontier_before_reward",
        "previous_focused_best_min_radius_mm": CURRENT_FOCUSED_BEST_MIN_RADIUS_MM,
        "best_final_check_min_radius_mm": best_min_radius if best_min_radius > 0.0 else None,
        "absolute_gain_mm": gain_mm if best_min_radius > 0.0 else None,
        "relative_gain_percent": 100.0 * relative_gain if best_min_radius > 0.0 else None,
        "decision": decision,
        "reason": reason,
        "best_anchor": best or None,
        "recommended_next_reward_config": {
            "geometry_parameterization": "fourier_axisymmetric",
            "fourier_order": int(best.get("order") or FINAL_CHECK_ORDERS[-1]),
            "voltage_anchor_scan_enabled": False,
            "voltage_anchor_scan_only": False,
            "final_eval_voltage_v": 0.0,
            "voltage_curriculum_start_v": 0.0,
            "target_max_temp_c": Config().target_max_temp_c,
            "seed_coefficients_mm": best.get("scaled_coefficients_mm") or list(CURRENT_FOCUSED_BEST_COEFFS),
        },
    }


def main() -> None:
    configure_focused_module_for_final_check()
    summary = focused.run_focused_search()
    decision = make_decision_report(summary)

    out = Path(Config().output_dir)
    decision_path = out / f"{FINAL_CHECK_OUTPUT_STEM}_decision.json"
    with decision_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(decision), f, ensure_ascii=False, indent=2)

    print("=== Final order18/20 pure Fourier check done ===")
    print("counts")
    print(json.dumps(json_safe(summary.get("counts")), ensure_ascii=False, indent=2))
    print("global_best_anchor_by_actual_min_radius")
    print(json.dumps(json_safe(summary.get("global_best_anchor_by_actual_min_radius")), ensure_ascii=False, indent=2))
    print("decision")
    print(json.dumps(json_safe(decision), ensure_ascii=False, indent=2))
    print("outputs")
    print(json.dumps(json_safe({
        "summary_json": str(out / f"{FINAL_CHECK_OUTPUT_STEM}_summary.json"),
        "summary_table_csv": str(out / f"{FINAL_CHECK_OUTPUT_STEM}_summary_table.csv"),
        "candidate_csv": str(out / f"{FINAL_CHECK_OUTPUT_STEM}_candidates.csv"),
        "global_best_radii_csv": str(out / f"{FINAL_CHECK_OUTPUT_STEM}_global_best_radii.csv"),
        "global_best_profile_png": str(out / f"{FINAL_CHECK_OUTPUT_STEM}_global_best_profile.png"),
        "decision_json": str(decision_path),
    }), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
