#!/usr/bin/env python
"""Generate final.svg for the latest tiny-local Fourier anchor.

The SVG contains:
1. Full axisymmetric silhouette from the final radius profile.
2. A local magnified view of the central near-straight / near-floor segment.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

INPUT_PATH = Path("codex coding/outputs_v1_8/fourier_radius_frontier_tiny_local_confirm_global_best_radii.csv")
OUTPUT_PATH = Path("final.svg")

SVG_W = 1400
SVG_H = 900

FULL_X0 = 80.0
FULL_Y0 = 115.0
FULL_W = 1240.0
FULL_H = 390.0

ZOOM_X0 = 120.0
ZOOM_Y0 = 585.0
ZOOM_W = 1160.0
ZOOM_H = 225.0
ZOOM_ZMIN = 5.8
ZOOM_ZMAX = 9.2


def load_radii(path: Path) -> List[Tuple[float, float]]:
    rows: List[Tuple[float, float]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((float(row["z_mm"]), float(row["radius_mm"])))
    if not rows:
        raise ValueError(f"No radius rows in {path}")
    return rows


def point_list(points: Iterable[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.3f},{y:.3f}" for x, y in points)


def tick_label(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:g}"


def build_svg(rows: Sequence[Tuple[float, float]]) -> str:
    z_min = min(z for z, _ in rows)
    z_max = max(z for z, _ in rows)
    r_min = min(r for _, r in rows)
    r_max = max(r for _, r in rows)

    full_axis_y = FULL_Y0 + FULL_H / 2.0
    full_sx = FULL_W / (z_max - z_min)
    full_sy = min((FULL_H * 0.44) / max(r_max, 1e-9), full_sx)

    def fx(z: float) -> float:
        return FULL_X0 + (z - z_min) * full_sx

    def fyt(r: float) -> float:
        return full_axis_y - r * full_sy

    def fyb(r: float) -> float:
        return full_axis_y + r * full_sy

    zoom_rows = [(z, r) for z, r in rows if ZOOM_ZMIN <= z <= ZOOM_ZMAX]
    if not zoom_rows:
        raise ValueError("No rows inside zoom range")
    zoom_r_min = min(r for _, r in zoom_rows)
    zoom_r_max = max(r for _, r in zoom_rows)
    zoom_pad = max((zoom_r_max - zoom_r_min) * 0.18, 0.00008)
    zoom_y_min = max(0.0, zoom_r_min - zoom_pad)
    zoom_y_max = zoom_r_max + zoom_pad
    zoom_sx = ZOOM_W / (ZOOM_ZMAX - ZOOM_ZMIN)

    def zx(z: float) -> float:
        return ZOOM_X0 + (z - ZOOM_ZMIN) * zoom_sx

    def zy(r: float) -> float:
        return ZOOM_Y0 + ZOOM_H - (r - zoom_y_min) / (zoom_y_max - zoom_y_min) * ZOOM_H

    top_points = [(fx(z), fyt(r)) for z, r in rows]
    bottom_points = [(fx(z), fyb(r)) for z, r in reversed(rows)]
    silhouette_path = "M " + point_list(top_points) + " L " + point_list(bottom_points) + " Z"
    top_poly = point_list(top_points)
    bottom_poly = point_list((fx(z), fyb(r)) for z, r in rows)
    zoom_poly = point_list((zx(z), zy(r)) for z, r in zoom_rows)

    plateau_rows = [(z, r) for z, r in rows if r <= 0.0042]
    plateau_x0 = fx(min(z for z, _ in plateau_rows))
    plateau_x1 = fx(max(z for z, _ in plateau_rows))

    left_peak = max((item for item in rows if item[0] < 7.5), key=lambda p: p[1])
    right_peak = max((item for item in rows if item[0] > 7.5), key=lambda p: p[1])

    z_ticks = [0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0]
    zoom_z_ticks = [6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0]
    zoom_r_ticks = [0.00355, 0.00365, 0.00380, 0.00400, 0.00420]

    parts: List[str] = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_W}" height="{SVG_H}" viewBox="0 0 {SVG_W} {SVG_H}">')
    parts.append("<defs>")
    parts.append('<linearGradient id="bodyGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#ffb36b"/><stop offset="42%" stop-color="#e85d2a"/><stop offset="58%" stop-color="#d9481c"/><stop offset="100%" stop-color="#7b1e12"/></linearGradient>')
    parts.append('<filter id="softShadow" x="-10%" y="-20%" width="120%" height="140%"><feDropShadow dx="0" dy="4" stdDeviation="5" flood-color="#000" flood-opacity="0.18"/></filter>')
    parts.append("</defs>")
    parts.append('<rect width="100%" height="100%" fill="#fbfbfd"/>')
    parts.append('<text x="70" y="48" font-family="Arial, Microsoft YaHei, sans-serif" font-size="28" font-weight="700" fill="#1f2937">Final pure-Fourier anchor silhouette + central near-line zoom</text>')
    parts.append('<text x="70" y="78" font-family="Arial, Microsoft YaHei, sans-serif" font-size="16" fill="#4b5563">order 22 · floor 0.00355 mm · min radius 0.003555770 mm · V=99.605 V · Tmax=2944.78 ℃</text>')

    # Full silhouette panel.
    parts.append(f'<rect x="{FULL_X0 - 20:.1f}" y="{FULL_Y0 - 35:.1f}" width="{FULL_W + 40:.1f}" height="{FULL_H + 70:.1f}" rx="18" fill="#ffffff" stroke="#d1d5db"/>')
    parts.append(f'<text x="{FULL_X0:.1f}" y="{FULL_Y0 - 10:.1f}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="18" font-weight="700" fill="#111827">Full axisymmetric silhouette, z=0–15 mm</text>')
    parts.append(f'<line x1="{FULL_X0:.3f}" y1="{full_axis_y:.3f}" x2="{FULL_X0 + FULL_W:.3f}" y2="{full_axis_y:.3f}" stroke="#374151" stroke-width="1" stroke-dasharray="6 6" opacity="0.55"/>')

    for tick in z_ticks:
        x = fx(tick)
        parts.append(f'<line x1="{x:.3f}" y1="{full_axis_y + FULL_H * 0.46:.3f}" x2="{x:.3f}" y2="{full_axis_y + FULL_H * 0.49:.3f}" stroke="#6b7280"/>')
        parts.append(f'<text x="{x:.3f}" y="{full_axis_y + FULL_H * 0.55:.3f}" text-anchor="middle" font-family="Arial" font-size="13" fill="#6b7280">{tick_label(tick)}</text>')
    parts.append(f'<text x="{FULL_X0 + FULL_W / 2.0:.3f}" y="{full_axis_y + FULL_H * 0.64:.3f}" text-anchor="middle" font-family="Arial, Microsoft YaHei, sans-serif" font-size="14" fill="#4b5563">z position (mm)</text>')

    parts.append(f'<path d="{silhouette_path}" fill="url(#bodyGrad)" stroke="#7c2d12" stroke-width="2.2" filter="url(#softShadow)"/>')
    parts.append(f'<polyline points="{top_poly}" fill="none" stroke="#111827" stroke-width="1.2" opacity="0.85"/>')
    parts.append(f'<polyline points="{bottom_poly}" fill="none" stroke="#111827" stroke-width="1.2" opacity="0.85"/>')

    parts.append(f'<rect x="{plateau_x0:.3f}" y="{full_axis_y - 12:.3f}" width="{plateau_x1 - plateau_x0:.3f}" height="24" fill="#38bdf8" opacity="0.26" stroke="#0284c7" stroke-width="1.4" stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{(plateau_x0 + plateau_x1) / 2.0:.3f}" y="{full_axis_y - 22:.3f}" text-anchor="middle" font-family="Arial, Microsoft YaHei, sans-serif" font-size="14" fill="#0369a1">central near-floor / near-line zone</text>')

    for z, r, label, align, dx in [
        (left_peak[0], left_peak[1], f"peak r={left_peak[1]:.3f} mm", "start", 20.0),
        (right_peak[0], right_peak[1], f"peak r={right_peak[1]:.3f} mm", "end", -20.0),
    ]:
        x = fx(z)
        y = fyt(r)
        parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="4" fill="#111827"/>')
        parts.append(f'<text x="{x + dx:.3f}" y="{y - 10:.3f}" text-anchor="{align}" font-family="Arial" font-size="13" fill="#111827">{label}</text>')

    # Zoom panel.
    parts.append(f'<rect x="{ZOOM_X0 - 20:.1f}" y="{ZOOM_Y0 - 55:.1f}" width="{ZOOM_W + 40:.1f}" height="{ZOOM_H + 100:.1f}" rx="18" fill="#ffffff" stroke="#d1d5db"/>')
    parts.append(f'<text x="{ZOOM_X0:.1f}" y="{ZOOM_Y0 - 25:.1f}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="18" font-weight="700" fill="#111827">Local magnification of the central near-straight segment</text>')
    parts.append(f'<text x="{ZOOM_X0:.1f}" y="{ZOOM_Y0 - 3:.1f}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="13" fill="#6b7280">z = {ZOOM_ZMIN:g}–{ZOOM_ZMAX:g} mm, radius axis heavily magnified; true min radius = {r_min:.12f} mm</text>')
    parts.append(f'<rect x="{ZOOM_X0:.1f}" y="{ZOOM_Y0:.1f}" width="{ZOOM_W:.1f}" height="{ZOOM_H:.1f}" fill="#f8fafc" stroke="#9ca3af"/>')

    for tick in zoom_z_ticks:
        x = zx(tick)
        parts.append(f'<line x1="{x:.3f}" y1="{ZOOM_Y0:.3f}" x2="{x:.3f}" y2="{ZOOM_Y0 + ZOOM_H:.3f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{x:.3f}" y="{ZOOM_Y0 + ZOOM_H + 20:.3f}" text-anchor="middle" font-family="Arial" font-size="12" fill="#6b7280">{tick_label(tick)}</text>')

    for tick in zoom_r_ticks:
        y = zy(tick)
        parts.append(f'<line x1="{ZOOM_X0:.3f}" y1="{y:.3f}" x2="{ZOOM_X0 + ZOOM_W:.3f}" y2="{y:.3f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{ZOOM_X0 - 10:.3f}" y="{y + 4:.3f}" text-anchor="end" font-family="Arial" font-size="12" fill="#6b7280">{tick:.5f}</text>')

    parts.append(f'<polyline points="{zoom_poly}" fill="none" stroke="#dc2626" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
    for z, r in rows:
        if abs(r - r_min) < 1e-12:
            parts.append(f'<circle cx="{zx(z):.3f}" cy="{zy(r):.3f}" r="5" fill="#1d4ed8" stroke="white" stroke-width="2"/>')
    parts.append(f'<text x="{zx(7.5):.3f}" y="{zy(r_min) - 18:.3f}" text-anchor="middle" font-family="Arial, Microsoft YaHei, sans-serif" font-size="14" font-weight="700" fill="#1d4ed8">flat minimum plateau: {r_min:.12f} mm</text>')
    parts.append(f'<text x="{ZOOM_X0 + ZOOM_W / 2.0:.3f}" y="{ZOOM_Y0 + ZOOM_H + 45:.3f}" text-anchor="middle" font-family="Arial, Microsoft YaHei, sans-serif" font-size="14" fill="#4b5563">z position (mm)</text>')
    parts.append(f'<text transform="translate({ZOOM_X0 - 70:.3f},{ZOOM_Y0 + ZOOM_H / 2.0:.3f}) rotate(-90)" text-anchor="middle" font-family="Arial, Microsoft YaHei, sans-serif" font-size="14" fill="#4b5563">radius (mm), magnified</text>')

    parts.append('<text x="70" y="870" font-family="Arial, Microsoft YaHei, sans-serif" font-size="13" fill="#6b7280">Source: codex coding/outputs_v1_8/fourier_radius_frontier_tiny_local_confirm_global_best_radii.csv · Generated final.svg</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    rows = load_radii(INPUT_PATH)
    OUTPUT_PATH.write_text(build_svg(rows), encoding="utf-8")
    r_min = min(r for _, r in rows)
    r_max = max(r for _, r in rows)
    print(f"Wrote {OUTPUT_PATH} from {INPUT_PATH}")
    print(f"rows={len(rows)} min_radius_mm={r_min:.12f} max_radius_mm={r_max:.6f}")


if __name__ == "__main__":
    main()
