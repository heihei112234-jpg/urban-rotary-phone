#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Centerline ray-tracing escape-factor probe for Fourier open-cage candidates.

This standalone diagnostic reads the exported open-cage centerline CSV and uses
finite-cylinder ray blocking to estimate segment-level escape / self-shadowing.
It is intentionally a mid-fidelity Python probe: more realistic than a single
visibility constant, but still not a replacement for MAPDL RDSF / ANSYS.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_BEST_DIR = Path("3D/outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl")
DEFAULT_CENTERLINE = DEFAULT_BEST_DIR / "fourier_open_cage_rl_best_centerline.csv"
DEFAULT_SEGMENTS = DEFAULT_BEST_DIR / "fourier_open_cage_rl_best_segments.csv"
DEFAULT_METRICS = DEFAULT_BEST_DIR / "fourier_open_cage_rl_best_metrics.json"
DEFAULT_FIRSTORDER = DEFAULT_BEST_DIR / "first_order_life_proxy.txt"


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


def normalize_rows(v: np.ndarray, fallback: tuple[float, float, float] = (1.0, 0.0, 0.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.divide(arr, norm, out=np.zeros_like(arr), where=norm > 1.0e-15)
    bad = ~np.isfinite(out).all(axis=1) | (norm[:, 0] <= 1.0e-15)
    if np.any(bad):
        out[bad] = np.asarray(fallback, dtype=float)
    return out


def fibonacci_sphere_directions(count: int) -> np.ndarray:
    count = max(int(count), 16)
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    dirs = []
    for i in range(count):
        z = 1.0 - 2.0 * (i + 0.5) / count
        theta = 2.0 * math.pi * i / phi
        r = math.sqrt(max(0.0, 1.0 - z * z))
        dirs.append((math.cos(theta) * r, math.sin(theta) * r, z))
    return np.asarray(dirs, dtype=float)


def read_centerline_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    radii: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append([
                _safe_float(row.get("x_mm")),
                _safe_float(row.get("y_mm")),
                _safe_float(row.get("z_mm")),
            ])
            radii.append(_safe_float(row.get("tube_radius_mm")))
    pts = np.asarray(rows, dtype=float)
    r = np.asarray(radii, dtype=float)
    valid = np.isfinite(pts).all(axis=1)
    pts = pts[valid]
    r = r[valid]
    if pts.shape[0] < 2:
        raise ValueError(f"centerline has too few valid points: {path}")
    finite_r = r[np.isfinite(r) & (r > 0.0)]
    fill = float(np.median(finite_r)) if finite_r.size else 0.3
    r = np.where(np.isfinite(r) & (r > 0.0), r, fill)
    return pts, r


def read_segment_kinds_csv(path: Path, expected_count: int) -> list[str]:
    if not path.exists():
        return ["unknown"] * max(0, int(expected_count))
    kinds: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kind = str(row.get("kind", "") or "").strip()
            kinds.append(kind or "unknown")
    expected_count = max(0, int(expected_count))
    if len(kinds) < expected_count:
        kinds.extend(["unknown"] * (expected_count - len(kinds)))
    return kinds[:expected_count]


def read_metrics_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_number_from_text(text: str) -> float:
    match = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
    return _safe_float(match.group(0)) if match else float("nan")


def read_firstorder_summary(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="ignore")
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        value = _parse_number_from_text(line.split(",", 1)[1] if "," in line else line)
        if not math.isfinite(value):
            continue
        key = line.split(",", 1)[0]
        if "电功率" in key and "W" in key:
            out.setdefault("P_elec_w", value)
        if "自由辐射" in key and ("0" not in key or "3" not in key):
            out.setdefault("P_rad_free_diag_w", value)
        if (("0" in key and "3" in key) or "0-3" in key or "0_3" in key) and "辐射" in key:
            out.setdefault("P_0_3um_free_diag_w", value)
        if "最高温" in key and "侧壁" in key:
            out.setdefault("side_tmax_c", value)
        if "全局最高温" in key or "最高温度" in key:
            out.setdefault("tmax_c", value)
    return out


def estimate_escape(
    centerline_mm: np.ndarray,
    radius_node_mm: np.ndarray,
    direction_count: int,
    max_sample_segments: int,
    neighbor_skip_segments: int,
    radial_back_allowance: float,
    min_escape: float,
    segment_kinds: list[str] | None = None,
    blocker_policy: str = "active",
) -> dict[str, Any]:
    pts = np.asarray(centerline_mm, dtype=float)
    radius_node = np.asarray(radius_node_mm, dtype=float)
    seg_vec = pts[1:] - pts[:-1]
    ds = np.linalg.norm(seg_vec, axis=1)
    mids = 0.5 * (pts[:-1] + pts[1:])
    r_seg = 0.5 * (radius_node[:-1] + radius_node[1:])
    n = int(ds.size)
    valid_seg = np.isfinite(ds) & (ds > 1.0e-12) & np.isfinite(r_seg) & (r_seg > 0.0)
    kinds = list(segment_kinds or [])
    if len(kinds) < n:
        kinds.extend(["unknown"] * (n - len(kinds)))
    kinds = kinds[:n]
    kind_arr = np.asarray(kinds, dtype=object)
    radiating_seg = np.asarray([str(kind).strip() != "electrode_lead" for kind in kinds], dtype=bool)
    active_mask = valid_seg & radiating_seg
    active_idx = np.where(active_mask)[0]
    if active_idx.size == 0:
        raise ValueError("no valid radiating centerline segments")
    if blocker_policy not in {"active", "all"}:
        raise ValueError(f"unsupported blocker_policy={blocker_policy!r}")

    stride = max(1, int(math.ceil(active_idx.size / max(1, int(max_sample_segments)))))
    sample_idx = active_idx[::stride]
    dirs_all = fibonacci_sphere_directions(direction_count)
    all_idx = np.arange(n, dtype=np.int64)
    seg_a = pts[:-1]
    seg_ba = seg_vec
    seg_len2 = np.einsum("ij,ij->i", seg_ba, seg_ba)

    escape_sample = np.ones(sample_idx.size, dtype=float)
    blocked_sample = np.zeros(sample_idx.size, dtype=float)
    used_dirs_sample = np.zeros(sample_idx.size, dtype=int)

    for out_i, ii in enumerate(sample_idx):
        mid = mids[ii]
        source_radius = float(r_seg[ii])
        radial = np.array([mid[0], mid[1], 0.0], dtype=float)
        radial_norm = float(np.linalg.norm(radial))
        if radial_norm > 1.0e-12:
            radial = radial / radial_norm
            # Use a radial-biased emitting hemisphere.  A small negative allowance
            # keeps grazing / slightly inward directions, but avoids treating the
            # whole inward half-space as useful external radiation.
            dirs = dirs_all[(dirs_all @ radial) > -abs(float(radial_back_allowance))]
            origin = mid + radial * source_radius * 1.01
        else:
            dirs = dirs_all
            origin = mid.copy()
        if dirs.size == 0:
            dirs = dirs_all
        dirs = normalize_rows(dirs)
        used_dirs_sample[out_i] = int(dirs.shape[0])

        blocker_mask = valid_seg.copy()
        if blocker_policy == "active":
            blocker_mask &= radiating_seg
        blocker_mask[np.abs(all_idx - int(ii)) <= int(neighbor_skip_segments)] = False
        blocker_idx = all_idx[blocker_mask]
        if blocker_idx.size == 0:
            continue

        a_block = seg_a[blocker_idx]
        ba_block = seg_ba[blocker_idx]
        ccoef = seg_len2[blocker_idx]
        blocker_radius = r_seg[blocker_idx]
        ap_block = origin[None, :] - a_block
        ecoef = -np.sum(ap_block * ba_block, axis=1)

        d = dirs[:, None, :]
        ba = ba_block[None, :, :]
        ap = ap_block[None, :, :]
        bcoef = -np.sum(d * ba, axis=2)
        dcoef = np.sum(d * ap, axis=2)
        den = ccoef[None, :] - bcoef * bcoef
        ok = np.abs(den) > 1.0e-12
        safe_den = np.where(ok, den, 1.0)
        t = np.where(ok, (bcoef * ecoef[None, :] - ccoef[None, :] * dcoef) / safe_den, 0.0)
        u = np.where(ok, (bcoef * dcoef - ecoef[None, :]) / safe_den, 0.0)
        t = np.maximum(t, 0.0)
        u = np.clip(u, 0.0, 1.0)
        closest_ray = origin[None, None, :] + t[:, :, None] * d
        closest_seg = a_block[None, :, :] + u[:, :, None] * ba
        dist_sq = np.einsum("mki,mki->mk", closest_ray - closest_seg, closest_ray - closest_seg)
        hit_radius_sq = (blocker_radius[None, :] * 1.02) ** 2
        blocked = np.any((t > source_radius * 0.25) & (dist_sq < hit_radius_sq), axis=1)
        blocked_frac = float(np.mean(blocked)) if blocked.size else 0.0
        blocked_sample[out_i] = blocked_frac
        escape_sample[out_i] = float(np.clip(1.0 - blocked_frac, min_escape, 1.0))

    escape = np.ones(n, dtype=float)
    blocked = np.zeros(n, dtype=float)
    sampled_flag = np.zeros(n, dtype=bool)
    sampled_flag[sample_idx] = True
    if sample_idx.size == 1:
        escape[active_mask] = escape_sample[0]
        blocked[active_mask] = blocked_sample[0]
    else:
        xi = np.where(active_mask)[0].astype(float)
        escape[active_mask] = np.interp(xi, sample_idx.astype(float), escape_sample)
        blocked[active_mask] = np.interp(xi, sample_idx.astype(float), blocked_sample)
    escape = np.clip(escape, min_escape, 1.0)
    blocked = np.clip(blocked, 0.0, 1.0)
    area_weight = 2.0 * math.pi * np.maximum(r_seg, 1.0e-12) * np.maximum(ds, 1.0e-12)
    aw_escape = float(np.average(escape[active_mask], weights=area_weight[active_mask]))
    aw_blocked = float(np.average(blocked[active_mask], weights=area_weight[active_mask]))
    kind_counts: dict[str, int] = {}
    for kind in kinds:
        kind_counts[str(kind)] = kind_counts.get(str(kind), 0) + 1
    return {
        "segment_count": n,
        "valid_segment_count": int(np.sum(valid_seg)),
        "radiating_segment_count": int(np.sum(active_mask)),
        "sampled_segment_count": int(sample_idx.size),
        "sample_stride": int(stride),
        "direction_count_requested": int(direction_count),
        "direction_count_mean_used": float(np.mean(used_dirs_sample)) if used_dirs_sample.size else 0.0,
        "area_weighted_escape": aw_escape,
        "area_weighted_blocked": aw_blocked,
        "escape_min": float(np.min(escape[active_mask])),
        "escape_p10": float(np.percentile(escape[active_mask], 10.0)),
        "escape_median": float(np.median(escape[active_mask])),
        "escape_p90": float(np.percentile(escape[active_mask], 90.0)),
        "escape": escape,
        "blocked": blocked,
        "sampled_flag": sampled_flag,
        "ds_mm": ds,
        "r_seg_mm": r_seg,
        "mids_mm": mids,
        "area_weight_mm2": area_weight,
        "valid_seg": valid_seg,
        "radiating_seg": active_mask,
        "segment_kind": kind_arr,
        "segment_kind_counts": kind_counts,
        "blocker_policy": blocker_policy,
        "radiating_policy": "exclude segment kind electrode_lead from sampled / area-weighted radiating surface",
    }


def write_segment_csv(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mids = np.asarray(result["mids_mm"], dtype=float)
    ds = np.asarray(result["ds_mm"], dtype=float)
    r_seg = np.asarray(result["r_seg_mm"], dtype=float)
    escape = np.asarray(result["escape"], dtype=float)
    blocked = np.asarray(result["blocked"], dtype=float)
    sampled = np.asarray(result["sampled_flag"], dtype=bool)
    radiating = np.asarray(result["radiating_seg"], dtype=bool)
    kinds = np.asarray(result["segment_kind"], dtype=object)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["segment_index", "kind", "radiating", "x_mid_mm", "y_mid_mm", "z_mid_mm", "length_mm", "tube_radius_mm", "escape_factor", "blocked_fraction", "sampled"])
        for i in range(len(ds)):
            writer.writerow([
                i,
                str(kinds[i]),
                int(bool(radiating[i])),
                float(mids[i, 0]),
                float(mids[i, 1]),
                float(mids[i, 2]),
                float(ds[i]),
                float(r_seg[i]),
                float(escape[i]),
                float(blocked[i]),
                int(bool(sampled[i])),
            ])


def build_summary(
    centerline_path: Path,
    segments_path: Path,
    metrics_path: Path,
    firstorder_path: Path,
    result: dict[str, Any],
    metrics_payload: dict[str, Any],
    firstorder_summary: dict[str, float],
) -> dict[str, Any]:
    metrics = metrics_payload.get("metrics", metrics_payload) if isinstance(metrics_payload, dict) else {}
    ray_escape = float(result["area_weighted_escape"])
    proxy_escape = _safe_float(metrics.get("radiosity_enclosure_escape_factor_area_weighted_proxy"))
    proxy_p0 = _safe_float(metrics.get("radiation_0_3um_w_proxy"))
    proxy_total = _safe_float(metrics.get("radiation_total_w_proxy"))
    rescale = ray_escape / proxy_escape if math.isfinite(proxy_escape) and proxy_escape > 0.0 else float("nan")
    corrected_p0 = proxy_p0 * rescale if math.isfinite(proxy_p0) and math.isfinite(rescale) else float("nan")
    corrected_total = proxy_total * rescale if math.isfinite(proxy_total) and math.isfinite(rescale) else float("nan")
    escape = np.asarray(result["escape"], dtype=float)
    radiating = np.asarray(result["radiating_seg"], dtype=bool)
    radiating_idx = np.where(radiating)[0]
    worst_idx = radiating_idx[np.argsort(escape[radiating])[:10]]
    return {
        "probe_name": "centerline_ray_escape_factor_probe",
        "truth_boundary": "Python centerline ray tracing only; use as mid-fidelity self-shadowing / escape-factor diagnostic, not as MAPDL RDSF truth.",
        "inputs": {
            "centerline_csv": str(centerline_path.as_posix()),
            "segments_csv": str(segments_path.as_posix()) if segments_path.exists() else None,
            "metrics_json": str(metrics_path.as_posix()) if metrics_path.exists() else None,
            "firstorder_txt": str(firstorder_path.as_posix()) if firstorder_path.exists() else None,
        },
        "ray_tracing": {
            "segment_count": int(result["segment_count"]),
            "valid_segment_count": int(result["valid_segment_count"]),
            "radiating_segment_count": int(result["radiating_segment_count"]),
            "segment_kind_counts": dict(result["segment_kind_counts"]),
            "radiating_policy": str(result["radiating_policy"]),
            "blocker_policy": str(result["blocker_policy"]),
            "sampled_segment_count": int(result["sampled_segment_count"]),
            "sample_stride": int(result["sample_stride"]),
            "direction_count_requested": int(result["direction_count_requested"]),
            "direction_count_mean_used": float(result["direction_count_mean_used"]),
            "area_weighted_escape_factor": ray_escape,
            "area_weighted_blocked_fraction": float(result["area_weighted_blocked"]),
            "escape_min": float(result["escape_min"]),
            "escape_p10": float(result["escape_p10"]),
            "escape_median": float(result["escape_median"]),
            "escape_p90": float(result["escape_p90"]),
            "worst_segments": [
                {
                    "segment_index": int(i),
                    "escape_factor": float(escape[i]),
                    "blocked_fraction": float(np.asarray(result["blocked"], dtype=float)[i]),
                    "z_mid_mm": float(np.asarray(result["mids_mm"], dtype=float)[i, 2]),
                }
                for i in worst_idx
            ],
        },
        "proxy_comparison": {
            "rl_radiosity_escape_factor": proxy_escape,
            "ray_to_rl_escape_ratio": rescale,
            "rl_proxy_radiation_0_3um_w": proxy_p0,
            "rl_proxy_radiation_total_w": proxy_total,
            "escape_rescaled_radiation_0_3um_w": corrected_p0,
            "escape_rescaled_radiation_total_w": corrected_total,
            "note": "Rescaled radiation only changes escape factor and keeps RL segment temperature / power assumptions; do not treat as closed thermal solution.",
        },
        "firstorder_reference_if_present": firstorder_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a centerline ray-tracing escape-factor probe for an open-cage candidate.")
    parser.add_argument("--centerline", type=Path, default=DEFAULT_CENTERLINE)
    parser.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--firstorder", type=Path, default=DEFAULT_FIRSTORDER)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--directions", type=int, default=768)
    parser.add_argument("--max-sample-segments", type=int, default=520)
    parser.add_argument("--neighbor-skip-segments", type=int, default=8)
    parser.add_argument("--radial-back-allowance", type=float, default=0.15)
    parser.add_argument("--min-escape", type=float, default=0.03)
    parser.add_argument("--blocker-policy", choices=("active", "all"), default="active")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    centerline_path = args.centerline
    segments_path = args.segments
    metrics_path = args.metrics
    firstorder_path = args.firstorder
    output_dir = args.output_dir or centerline_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    pts, radii = read_centerline_csv(centerline_path)
    segment_kinds = read_segment_kinds_csv(segments_path, max(0, pts.shape[0] - 1))
    metrics_payload = read_metrics_json(metrics_path)
    firstorder_summary = read_firstorder_summary(firstorder_path)
    result = estimate_escape(
        pts,
        radii,
        direction_count=args.directions,
        max_sample_segments=args.max_sample_segments,
        neighbor_skip_segments=args.neighbor_skip_segments,
        radial_back_allowance=args.radial_back_allowance,
        min_escape=args.min_escape,
        segment_kinds=segment_kinds,
        blocker_policy=args.blocker_policy,
    )

    segment_csv = output_dir / "centerline_ray_escape_segments.csv"
    summary_json = output_dir / "centerline_ray_escape_summary.json"
    write_segment_csv(segment_csv, result)
    summary = build_summary(centerline_path, segments_path, metrics_path, firstorder_path, result, metrics_payload, firstorder_summary)
    summary["outputs"] = {
        "segment_csv": str(segment_csv.as_posix()),
        "summary_json": str(summary_json.as_posix()),
    }
    summary_json.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(_json_safe({
        "summary_json": str(summary_json.as_posix()),
        "segment_csv": str(segment_csv.as_posix()),
        "segments_csv": str(segments_path.as_posix()) if segments_path.exists() else None,
        "radiating_segment_count": summary["ray_tracing"]["radiating_segment_count"],
        "blocker_policy": summary["ray_tracing"]["blocker_policy"],
        "area_weighted_escape_factor": summary["ray_tracing"]["area_weighted_escape_factor"],
        "area_weighted_blocked_fraction": summary["ray_tracing"]["area_weighted_blocked_fraction"],
        "escape_rescaled_radiation_0_3um_w": summary["proxy_comparison"]["escape_rescaled_radiation_0_3um_w"],
    }), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
