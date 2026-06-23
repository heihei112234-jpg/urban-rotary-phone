#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Line-network electro-thermal solver for Fourier open-cage emitters.

This is the first long-term-model step after the RDSF ladder and centerline
ray-tracing probe.  It treats the open-cage as a 1-D tube network along the
exported centerline instead of a union-SDF solid:

* electrical resistance and Joule heat are distributed along tube segments;
* axial conduction couples adjacent centerline segments;
* external radiation uses the ray-traced segment escape factor;
* blocked radiation is represented by a conservative segment-to-segment
  view-factor-style exchange matrix built from centerline distances.

The model is still a proxy, but it avoids the most important union-SDF failure:
nearby tubes fusing into artificial electrical/thermal shortcuts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_BEST_DIR = Path("3D/outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl")
DEFAULT_SEGMENTS = DEFAULT_BEST_DIR / "centerline_ray_escape_segments.csv"
DEFAULT_METRICS = DEFAULT_BEST_DIR / "fourier_open_cage_rl_best_metrics.json"
DEFAULT_OUTPUT_SUMMARY = DEFAULT_BEST_DIR / "open_cage_line_network_summary.json"
DEFAULT_OUTPUT_SEGMENTS = DEFAULT_BEST_DIR / "open_cage_line_network_segments.csv"
DEFAULT_VOLTAGE_SCAN = DEFAULT_BEST_DIR / "open_cage_line_network_voltage_scan.csv"

SIGMA_SB = 5.670374419e-8
T_ENV_K = 298.15
TUNGSTEN_RHO_E_TARGET_OHM_M = 1.10e-6
TUNGSTEN_THERMAL_CONDUCTIVITY_W_MK = 120.0
BASELINE_CYLINDER_0_3UM_W = 447.9923230512
BASELINE_CYLINDER_SIDE_TEMP_C = 2933.898673
EVAP_A_KG_M2_S = 3.9e8 * 10.0
EVAP_B_K = 1.023e5


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def blackbody_fraction_0_3um(t_k: float) -> float:
    t_k = max(float(t_k), 1.0)
    h = 6.62607015e-34
    c = 299792458.0
    k = 1.380649e-23
    lam = np.geomspace(1.0e-9, 200.0e-6, 1800)
    x = h * c / np.maximum(lam * k * t_k, 1.0e-300)
    x = np.clip(x, 1.0e-9, 700.0)
    spectral = (2.0 * math.pi * h * c * c) / (lam**5 * np.expm1(x))
    total = _trapz(spectral, lam)
    mask = lam <= 3.0e-6
    short = _trapz(spectral[mask], lam[mask])
    return float(np.clip(short / max(total, 1.0e-300), 0.0, 1.0))


_BLACKBODY_LOOKUP_T_K: np.ndarray | None = None
_BLACKBODY_LOOKUP_FRAC: np.ndarray | None = None


def blackbody_fraction_0_3um_array(t_k: np.ndarray) -> np.ndarray:
    global _BLACKBODY_LOOKUP_T_K, _BLACKBODY_LOOKUP_FRAC
    arr = np.asarray(t_k, dtype=float)
    if _BLACKBODY_LOOKUP_T_K is None or _BLACKBODY_LOOKUP_FRAC is None:
        _BLACKBODY_LOOKUP_T_K = np.linspace(300.0, 6200.0, 237)
        _BLACKBODY_LOOKUP_FRAC = np.asarray([blackbody_fraction_0_3um(float(v)) for v in _BLACKBODY_LOOKUP_T_K], dtype=float)
    return np.interp(np.clip(arr, _BLACKBODY_LOOKUP_T_K[0], _BLACKBODY_LOOKUP_T_K[-1]), _BLACKBODY_LOOKUP_T_K, _BLACKBODY_LOOKUP_FRAC)


def eps_total_for_temp(t_k: np.ndarray, eps_short_0_3um: float, eps_long_rest: float) -> np.ndarray:
    frac = blackbody_fraction_0_3um_array(t_k)
    return eps_short_0_3um * frac + eps_long_rest * (1.0 - frac)


def tungsten_evaporation_flux_kg_m2_s(t_k: np.ndarray | float) -> np.ndarray | float:
    return EVAP_A_KG_M2_S * np.exp(-EVAP_B_K / np.maximum(t_k, 1.0))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metrics_dict(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("metrics", payload) if isinstance(payload, dict) else {}
    return metrics if isinstance(metrics, dict) else {}


def read_segment_csv(path: Path) -> dict[str, np.ndarray]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    if not rows:
        raise ValueError(f"empty segment csv: {path}")

    def col_float(name: str, default: float = float("nan")) -> np.ndarray:
        return np.asarray([_safe_float(row.get(name), default) for row in rows], dtype=float)

    kinds = np.asarray([str(row.get("kind", "unknown") or "unknown") for row in rows], dtype=object)
    radiating = np.asarray([bool(int(_safe_float(row.get("radiating"), 0.0))) for row in rows], dtype=bool)
    return {
        "segment_index": col_float("segment_index"),
        "kind": kinds,
        "radiating": radiating,
        "x_mid_mm": col_float("x_mid_mm"),
        "y_mid_mm": col_float("y_mid_mm"),
        "z_mid_mm": col_float("z_mid_mm"),
        "length_mm": col_float("length_mm"),
        "tube_radius_mm": col_float("tube_radius_mm"),
        "escape_factor": col_float("escape_factor", 1.0),
        "blocked_fraction": col_float("blocked_fraction", 0.0),
        "extra_side_area_m2": col_float("extra_side_area_m2", 0.0),
    }


def build_view_exchange_matrix(
    mids_m: np.ndarray,
    radiating: np.ndarray,
    escape: np.ndarray,
    neighbor_skip: int,
    max_exchange_partners: int,
) -> np.ndarray:
    n = int(mids_m.shape[0])
    exchange = np.zeros((n, n), dtype=np.float64)
    active_idx = np.where(radiating)[0]
    if active_idx.size <= 1:
        return exchange

    all_idx = np.arange(n, dtype=np.int64)
    for i in active_idx:
        blocked = float(np.clip(1.0 - escape[i], 0.0, 0.97))
        if blocked <= 0.0:
            continue
        candidates = active_idx[np.abs(active_idx - int(i)) > int(neighbor_skip)]
        candidates = candidates[candidates != int(i)]
        if candidates.size == 0:
            continue
        diff = mids_m[candidates] - mids_m[int(i)]
        dist2 = np.einsum("ij,ij->i", diff, diff)
        valid = np.isfinite(dist2) & (dist2 > 1.0e-12)
        candidates = candidates[valid]
        diff = diff[valid]
        dist2 = dist2[valid]
        if candidates.size == 0:
            continue
        dz = np.abs(diff[:, 2])
        if max_exchange_partners > 0 and candidates.size > int(max_exchange_partners):
            keep = np.argpartition(dist2, int(max_exchange_partners) - 1)[: int(max_exchange_partners)]
            candidates = candidates[keep]
            dist2 = dist2[keep]
            dz = dz[keep]
        axial_softening = 1.0 / (1.0 + dz / max(float(np.sqrt(np.median(dist2))), 1.0e-9))
        weights = axial_softening / np.maximum(dist2, 1.0e-12)
        weight_sum = float(np.sum(weights))
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            continue
        exchange[int(i), candidates] = blocked * weights / weight_sum
    exchange[all_idx, all_idx] = 0.0
    return exchange


def solve_line_network(
    seg: dict[str, np.ndarray],
    metrics: dict[str, Any],
    voltage_v: float,
    thermal_k_w_mk: float,
    eps_short_0_3um: float,
    eps_long_rest: float,
    max_iter: int,
    tolerance_w: float,
    damping: float,
    neighbor_skip: int,
    max_exchange_partners: int,
    solve_mode: str,
) -> dict[str, Any]:
    ds_m = np.maximum(np.asarray(seg["length_mm"], dtype=float) * 1.0e-3, 1.0e-9)
    r_m = np.maximum(np.asarray(seg["tube_radius_mm"], dtype=float) * 1.0e-3, 1.0e-9)
    mids_m = np.column_stack([
        np.asarray(seg["x_mid_mm"], dtype=float),
        np.asarray(seg["y_mid_mm"], dtype=float),
        np.asarray(seg["z_mid_mm"], dtype=float),
    ]) * 1.0e-3
    n = int(ds_m.size)
    radiating = np.asarray(seg["radiating"], dtype=bool)
    finite = np.isfinite(ds_m) & np.isfinite(r_m) & (ds_m > 0.0) & (r_m > 0.0)
    radiating &= finite
    area_cross_m2 = math.pi * r_m**2
    tube_side_area_m2 = 2.0 * math.pi * r_m * ds_m
    extra_side_area_m2 = np.maximum(np.asarray(seg.get("extra_side_area_m2", np.zeros(n)), dtype=float), 0.0)
    if extra_side_area_m2.size != n:
        extra_side_area_m2 = np.zeros(n, dtype=float)
    side_area_m2 = tube_side_area_m2 + np.where(radiating, extra_side_area_m2, 0.0)
    escape = np.clip(np.asarray(seg["escape_factor"], dtype=float), 0.03, 1.0)
    escape = np.where(radiating, escape, 0.0)

    series_r_sidecar = _safe_float(metrics.get("series_resistance_ohm"))
    raw_resistance = TUNGSTEN_RHO_E_TARGET_OHM_M * ds_m / np.maximum(area_cross_m2, 1.0e-30)
    raw_resistance = np.where(finite, raw_resistance, 0.0)
    if math.isfinite(series_r_sidecar) and series_r_sidecar > 0.0 and float(np.sum(raw_resistance)) > 0.0:
        resistance_seg = raw_resistance * (series_r_sidecar / float(np.sum(raw_resistance)))
        series_resistance = float(series_r_sidecar)
        resistance_source = "sidecar_total_resistance_scaled_by_segment_ds_over_area"
    else:
        resistance_seg = raw_resistance
        series_resistance = float(np.sum(resistance_seg))
        resistance_source = "rho_target_segment_ds_over_area"
    voltage = float(voltage_v)
    current_a = voltage / max(series_resistance, 1.0e-30)
    power_seg_w = current_a * current_a * resistance_seg

    # Adjacent axial conduction along the centerline.  Electrode end boundaries are adiabatic;
    # this follows the current rule that top/bottom contacts are electrical, not thermal sinks.
    g_edge = np.zeros(max(0, n - 1), dtype=float)
    for i in range(n - 1):
        l_edge = max(0.5 * (ds_m[i] + ds_m[i + 1]), 1.0e-9)
        a_edge = min(float(area_cross_m2[i]), float(area_cross_m2[i + 1]))
        if finite[i] and finite[i + 1]:
            g_edge[i] = thermal_k_w_mk * a_edge / l_edge

    row_exchange = build_view_exchange_matrix(mids_m, radiating, escape, neighbor_skip, max_exchange_partners)
    # Symmetric internal radiative area coupling, in m2.  This conserves pair exchange
    # better than using row-wise blocked fractions directly.
    a_row = side_area_m2[:, None] * row_exchange
    exchange_area_m2 = 0.5 * (a_row + a_row.T)
    exchange_area_m2[~np.isfinite(exchange_area_m2)] = 0.0

    # Initial temperature from local escaped radiation balance.  Non-radiating leads start
    # from the median active temperature and are then solved by conduction.
    active_area = np.maximum(side_area_m2 * np.maximum(escape, 0.03), 1.0e-30)
    q_density = np.maximum(power_seg_w / active_area, 0.0)
    t_init = np.power(q_density / max(eps_long_rest * SIGMA_SB, 1.0e-30) + T_ENV_K**4, 0.25)
    if np.any(radiating):
        fill = float(np.median(t_init[radiating]))
    else:
        fill = 1800.0
    temp_k = np.where(radiating, t_init, fill)
    temp_k = np.clip(temp_k, T_ENV_K, 5200.0)

    solve_mode = str(solve_mode or "local").strip().lower()
    if solve_mode not in {"local", "network"}:
        raise ValueError(f"unsupported solve_mode={solve_mode!r}")

    if solve_mode == "local":
        for _ in range(90):
            eps = eps_total_for_temp(temp_k, eps_short_0_3um, eps_long_rest)
            rad = eps * SIGMA_SB * np.maximum(temp_k**4 - T_ENV_K**4, 0.0) * np.maximum(side_area_m2 * np.maximum(escape, 0.03), 1.0e-30)
            temp_k = np.where(rad < power_seg_w, np.minimum(temp_k * 1.035 + 3.0, 5400.0), np.maximum(temp_k * 0.985 - 2.0, T_ENV_K))
        # Refine by direct bisection per segment: robust and fast for the first line-network release.
        lo = np.full(n, T_ENV_K, dtype=float)
        hi = np.full(n, 5400.0, dtype=float)
        area_eff = np.maximum(side_area_m2 * np.maximum(escape, 0.03), 1.0e-30)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            eps = eps_total_for_temp(mid, eps_short_0_3um, eps_long_rest)
            rad = eps * SIGMA_SB * np.maximum(mid**4 - T_ENV_K**4, 0.0) * area_eff
            lo = np.where(rad < power_seg_w, mid, lo)
            hi = np.where(rad >= power_seg_w, mid, hi)
        temp_k = np.where(finite, 0.5 * (lo + hi), T_ENV_K)
        converged = True
        iterations = 0

    residual = np.zeros(n, dtype=float)
    if solve_mode == "network":
        converged = False
        iterations = 0
        for it in range(max(1, int(max_iter))):
            iterations = it + 1
            eps = eps_total_for_temp(temp_k, eps_short_0_3um, eps_long_rest)
            t4 = temp_k**4
            env_loss_w = eps * SIGMA_SB * side_area_m2 * escape * np.maximum(t4 - T_ENV_K**4, 0.0)
            pair_eps = 0.5 * (eps[:, None] + eps[None, :])
            internal_loss_w = SIGMA_SB * np.sum(pair_eps * exchange_area_m2 * (t4[:, None] - t4[None, :]), axis=1)

            conduction_w = np.zeros(n, dtype=float)
            if n > 1:
                edge_flux = g_edge * (temp_k[1:] - temp_k[:-1])
                conduction_w[:-1] += edge_flux
                conduction_w[1:] -= edge_flux

            residual = power_seg_w + conduction_w - env_loss_w - internal_loss_w
            residual[~finite] = 0.0
            max_abs = float(np.max(np.abs(residual[finite]))) if np.any(finite) else 0.0
            if max_abs <= float(tolerance_w):
                converged = True
                break

            cond_diag = np.zeros(n, dtype=float)
            if n > 1:
                cond_diag[:-1] += g_edge
                cond_diag[1:] += g_edge
            exchange_diag_area = np.sum(exchange_area_m2, axis=1)
            rad_deriv = 4.0 * np.maximum(eps, 0.02) * SIGMA_SB * np.maximum(temp_k, T_ENV_K) ** 3 * (side_area_m2 * escape + exchange_diag_area)
            denom = np.maximum(cond_diag + rad_deriv, 1.0e-9)
            step = np.clip(float(damping) * residual / denom, -180.0, 180.0)
            temp_k = np.clip(temp_k + step, T_ENV_K, 5400.0)

    eps = eps_total_for_temp(temp_k, eps_short_0_3um, eps_long_rest)
    frac_short = blackbody_fraction_0_3um_array(temp_k)
    t4 = temp_k**4
    env_loss_w = eps * SIGMA_SB * side_area_m2 * escape * np.maximum(t4 - T_ENV_K**4, 0.0)
    short_0_3_w = eps_short_0_3um * frac_short * SIGMA_SB * side_area_m2 * escape * np.maximum(t4 - T_ENV_K**4, 0.0)
    pair_eps = 0.5 * (eps[:, None] + eps[None, :])
    internal_loss_w = SIGMA_SB * np.sum(pair_eps * exchange_area_m2 * (t4[:, None] - t4[None, :]), axis=1)
    conduction_w = np.zeros(n, dtype=float)
    if n > 1:
        edge_flux = g_edge * (temp_k[1:] - temp_k[:-1])
        conduction_w[:-1] += edge_flux
        conduction_w[1:] -= edge_flux
    residual = power_seg_w + conduction_w - env_loss_w - internal_loss_w
    if solve_mode == "local":
        # In local mode the solved equation is per-segment Joule heat = escaped
        # radiation.  Conduction/internal exchange are still reported as
        # diagnostics, but they are not part of the solved residual.
        residual = power_seg_w - env_loss_w

    baseline_gamma = float(tungsten_evaporation_flux_kg_m2_s(BASELINE_CYLINDER_SIDE_TEMP_C + 273.15))
    gamma_seg = tungsten_evaporation_flux_kg_m2_s(temp_k)
    life_ratio = (r_m / max(2.5e-3, 1.0e-12)) * baseline_gamma / np.maximum(gamma_seg, 1.0e-300)
    active_or_finite = radiating if np.any(radiating) else finite
    max_residual = float(np.max(np.abs(residual[finite]))) if np.any(finite) else 0.0
    rms_residual = float(np.sqrt(np.mean(residual[finite] ** 2))) if np.any(finite) else 0.0
    summary = {
        "model_name": "open_cage_line_network_electrothermal_v1",
        "solve_mode": solve_mode,
        "truth_boundary": "1-D centerline network with ray escape and approximate view-factor-style blocked exchange; not MAPDL RDSF truth. Default local mode is robust per-segment escaped-radiation equilibrium; network mode adds axial and blocked-radiation coupling but is more experimental.",
        "segment_count": n,
        "radiating_segment_count": int(np.sum(radiating)),
        "voltage_v": voltage,
        "series_resistance_ohm": series_resistance,
        "resistance_source": resistance_source,
        "current_a": float(current_a),
        "joule_power_w": float(np.sum(power_seg_w)),
        "thermal_conductivity_w_mk": float(thermal_k_w_mk),
        "neighbor_skip_for_view_exchange": int(neighbor_skip),
        "max_exchange_partners": int(max_exchange_partners),
        "mean_escape_factor_area_weighted": float(np.average(escape[radiating], weights=side_area_m2[radiating])) if np.any(radiating) else float("nan"),
        "blocked_exchange_area_sum_m2": float(np.sum(exchange_area_m2)),
        "external_radiation_total_w": float(np.sum(env_loss_w[radiating])),
        "external_radiation_0_3um_w": float(np.sum(short_0_3_w[radiating])),
        "external_radiation_0_3um_ratio_vs_baseline": float(np.sum(short_0_3_w[radiating]) / max(BASELINE_CYLINDER_0_3UM_W, 1.0e-30)),
        "internal_radiative_exchange_abs_sum_w": float(0.5 * np.sum(np.abs(internal_loss_w))),
        "temperature_max_c": float(np.max(temp_k[active_or_finite]) - 273.15),
        "temperature_mean_area_weighted_c": float(np.average(temp_k[radiating] - 273.15, weights=side_area_m2[radiating])) if np.any(radiating) else float(np.mean(temp_k) - 273.15),
        "temperature_p95_c": float(np.percentile(temp_k[active_or_finite] - 273.15, 95.0)),
        "life_ratio_min": float(np.min(life_ratio[radiating])) if np.any(radiating) else float(np.min(life_ratio[finite])),
        "converged": bool(converged),
        "iterations": int(iterations),
        "max_residual_w": max_residual,
        "rms_residual_w": rms_residual,
        "energy_balance_residual_w": float(np.sum(power_seg_w) - np.sum(env_loss_w[radiating])),
        "notes": {
            "end_boundary": "adiabatic thermal ends; electrodes are electrical contacts only, matching the no cap radiation / no electrode heat sink rule used in the current open-cage proxy.",
            "radiation": "external 0-3um counts only escaped-to-enclosure radiation; blocked fraction is treated as internal segment-to-segment exchange.",
        },
    }
    per_segment = {
        "temperature_k": temp_k,
        "temperature_c": temp_k - 273.15,
        "resistance_ohm": resistance_seg,
        "power_w": power_seg_w,
        "conduction_net_w": conduction_w,
        "external_radiation_w": env_loss_w,
        "internal_radiation_net_w": internal_loss_w,
        "radiation_0_3um_w": short_0_3_w,
        "residual_w": residual,
        "life_ratio": life_ratio,
        "side_area_m2": side_area_m2,
        "tube_side_area_m2": tube_side_area_m2,
        "extra_side_area_m2": extra_side_area_m2,
        "cross_area_m2": area_cross_m2,
        "exchange_row_sum": np.sum(row_exchange, axis=1),
    }
    return {"summary": summary, "per_segment": per_segment}


def write_segment_output(path: Path, seg: dict[str, np.ndarray], result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    per = result["per_segment"]
    n = int(len(seg["length_mm"]))
    header = [
        "segment_index", "kind", "radiating", "x_mid_mm", "y_mid_mm", "z_mid_mm", "length_mm", "tube_radius_mm",
        "escape_factor", "temperature_c", "resistance_ohm", "power_w", "conduction_net_w", "external_radiation_w",
        "internal_radiation_net_w", "radiation_0_3um_w", "residual_w", "life_ratio", "exchange_row_sum",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            writer.writerow([
                int(_safe_float(seg["segment_index"][i], i)),
                str(seg["kind"][i]),
                int(bool(seg["radiating"][i])),
                float(seg["x_mid_mm"][i]),
                float(seg["y_mid_mm"][i]),
                float(seg["z_mid_mm"][i]),
                float(seg["length_mm"][i]),
                float(seg["tube_radius_mm"][i]),
                float(seg["escape_factor"][i]),
                float(per["temperature_c"][i]),
                float(per["resistance_ohm"][i]),
                float(per["power_w"][i]),
                float(per["conduction_net_w"][i]),
                float(per["external_radiation_w"][i]),
                float(per["internal_radiation_net_w"][i]),
                float(per["radiation_0_3um_w"][i]),
                float(per["residual_w"][i]),
                float(per["life_ratio"][i]),
                float(per["exchange_row_sum"][i]),
            ])


def write_voltage_scan_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "voltage_v",
        "current_a",
        "joule_power_w",
        "temperature_max_c",
        "temperature_mean_area_weighted_c",
        "temperature_p95_c",
        "life_ratio_min",
        "external_radiation_total_w",
        "external_radiation_0_3um_w",
        "external_radiation_0_3um_ratio_vs_baseline",
        "mean_escape_factor_area_weighted",
        "converged",
        "iterations",
        "max_residual_w",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def estimate_voltage_for_temp(rows: list[dict[str, Any]], target_temp_c: float) -> float:
    if len(rows) < 2:
        return float("nan")
    ordered = sorted(rows, key=lambda item: float(item.get("voltage_v", float("nan"))))
    target = float(target_temp_c)
    prev = ordered[0]
    for cur in ordered[1:]:
        v0 = _safe_float(prev.get("voltage_v"))
        v1 = _safe_float(cur.get("voltage_v"))
        t0 = _safe_float(prev.get("temperature_max_c"))
        t1 = _safe_float(cur.get("temperature_max_c"))
        if not all(math.isfinite(v) for v in (v0, v1, t0, t1)):
            prev = cur
            continue
        if (t0 - target) == 0.0:
            return v0
        if (t0 - target) * (t1 - target) <= 0.0 and t1 != t0:
            return float(v0 + (target - t0) * (v1 - v0) / (t1 - t0))
        prev = cur
    return float("nan")


def run_voltage_scan(
    seg: dict[str, np.ndarray],
    metrics: dict[str, Any],
    voltages: np.ndarray,
    thermal_k_w_mk: float,
    eps_short_0_3um: float,
    eps_long_rest: float,
    max_iter: int,
    tolerance_w: float,
    damping: float,
    neighbor_skip: int,
    max_exchange_partners: int,
    solve_mode: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for voltage in voltages:
        result = solve_line_network(
            seg,
            metrics,
            voltage_v=float(voltage),
            thermal_k_w_mk=thermal_k_w_mk,
            eps_short_0_3um=eps_short_0_3um,
            eps_long_rest=eps_long_rest,
            max_iter=max_iter,
            tolerance_w=tolerance_w,
            damping=damping,
            neighbor_skip=neighbor_skip,
            max_exchange_partners=max_exchange_partners,
            solve_mode=solve_mode,
        )
        summary = result["summary"]
        rows.append({
            "voltage_v": float(summary["voltage_v"]),
            "current_a": float(summary["current_a"]),
            "joule_power_w": float(summary["joule_power_w"]),
            "temperature_max_c": float(summary["temperature_max_c"]),
            "temperature_mean_area_weighted_c": float(summary["temperature_mean_area_weighted_c"]),
            "temperature_p95_c": float(summary["temperature_p95_c"]),
            "life_ratio_min": float(summary["life_ratio_min"]),
            "external_radiation_total_w": float(summary["external_radiation_total_w"]),
            "external_radiation_0_3um_w": float(summary["external_radiation_0_3um_w"]),
            "external_radiation_0_3um_ratio_vs_baseline": float(summary["external_radiation_0_3um_ratio_vs_baseline"]),
            "mean_escape_factor_area_weighted": float(summary["mean_escape_factor_area_weighted"]),
            "converged": int(bool(summary["converged"])),
            "iterations": int(summary["iterations"]),
            "max_residual_w": float(summary["max_residual_w"]),
        })
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solve a 1-D open-cage line-network electrothermal proxy.")
    parser.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    parser.add_argument("--segment-output", type=Path, default=DEFAULT_OUTPUT_SEGMENTS)
    parser.add_argument("--voltage", type=float, default=None)
    parser.add_argument("--thermal-k", type=float, default=TUNGSTEN_THERMAL_CONDUCTIVITY_W_MK)
    parser.add_argument("--eps-short-0-3um", type=float, default=None)
    parser.add_argument("--eps-long-rest", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=1200)
    parser.add_argument("--tolerance-w", type=float, default=2.0)
    parser.add_argument("--damping", type=float, default=0.45)
    parser.add_argument("--neighbor-skip", type=int, default=8)
    parser.add_argument("--max-exchange-partners", type=int, default=80)
    parser.add_argument("--solve-mode", choices=("local", "network"), default="local")
    parser.add_argument("--scan-voltage", action="store_true")
    parser.add_argument("--scan-v-min", type=float, default=20.0)
    parser.add_argument("--scan-v-max", type=float, default=100.0)
    parser.add_argument("--scan-v-points", type=int, default=41)
    parser.add_argument("--scan-output", type=Path, default=DEFAULT_VOLTAGE_SCAN)
    parser.add_argument("--target-temp-c", type=float, default=2800.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = read_json(args.metrics)
    metrics = metrics_dict(payload)
    config = payload.get("config", {}) if isinstance(payload, dict) and isinstance(payload.get("config"), dict) else {}
    voltage = float(args.voltage if args.voltage is not None else _safe_float(metrics.get("fixed_voltage_v", config.get("fixed_voltage_v", 100.0)), 100.0))
    eps_short = float(args.eps_short_0_3um if args.eps_short_0_3um is not None else _safe_float(config.get("eps_short_0_3um"), 0.35))
    eps_long = float(args.eps_long_rest if args.eps_long_rest is not None else _safe_float(config.get("eps_long_rest"), 0.15))
    seg = read_segment_csv(args.segments)
    result = solve_line_network(
        seg,
        metrics,
        voltage_v=voltage,
        thermal_k_w_mk=float(args.thermal_k),
        eps_short_0_3um=eps_short,
        eps_long_rest=eps_long,
        max_iter=int(args.max_iter),
        tolerance_w=float(args.tolerance_w),
        damping=float(args.damping),
        neighbor_skip=int(args.neighbor_skip),
        max_exchange_partners=int(args.max_exchange_partners),
        solve_mode=str(args.solve_mode),
    )
    summary = dict(result["summary"])
    scan_rows: list[dict[str, Any]] = []
    if bool(args.scan_voltage):
        scan_points = max(2, int(args.scan_v_points))
        v_min = float(min(args.scan_v_min, args.scan_v_max))
        v_max = float(max(args.scan_v_min, args.scan_v_max))
        voltages = np.linspace(v_min, v_max, scan_points)
        scan_rows = run_voltage_scan(
            seg,
            metrics,
            voltages=voltages,
            thermal_k_w_mk=float(args.thermal_k),
            eps_short_0_3um=eps_short,
            eps_long_rest=eps_long,
            max_iter=int(args.max_iter),
            tolerance_w=float(args.tolerance_w),
            damping=float(args.damping),
            neighbor_skip=int(args.neighbor_skip),
            max_exchange_partners=int(args.max_exchange_partners),
            solve_mode=str(args.solve_mode),
        )
        write_voltage_scan_csv(args.scan_output, scan_rows)
        summary["voltage_scan"] = {
            "enabled": True,
            "csv": str(args.scan_output.as_posix()),
            "solve_mode": str(args.solve_mode),
            "v_min": v_min,
            "v_max": v_max,
            "points": scan_points,
            "target_temp_c": float(args.target_temp_c),
            "estimated_voltage_for_target_temp_v": estimate_voltage_for_temp(scan_rows, float(args.target_temp_c)),
        }
    else:
        summary["voltage_scan"] = {"enabled": False}
    summary["inputs"] = {
        "segments_csv": str(args.segments.as_posix()),
        "metrics_json": str(args.metrics.as_posix()) if args.metrics.exists() else None,
    }
    summary["outputs"] = {
        "summary_json": str(args.summary.as_posix()),
        "segment_csv": str(args.segment_output.as_posix()),
        "voltage_scan_csv": str(args.scan_output.as_posix()) if bool(args.scan_voltage) else None,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    write_segment_output(args.segment_output, seg, result)
    print(json.dumps(_json_safe({
        "summary_json": str(args.summary.as_posix()),
        "segment_csv": str(args.segment_output.as_posix()),
        "converged": summary["converged"],
        "iterations": summary["iterations"],
        "temperature_max_c": summary["temperature_max_c"],
        "external_radiation_0_3um_w": summary["external_radiation_0_3um_w"],
        "external_radiation_0_3um_ratio_vs_baseline": summary["external_radiation_0_3um_ratio_vs_baseline"],
        "max_residual_w": summary["max_residual_w"],
        "voltage_scan": summary.get("voltage_scan", {}),
    }), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
