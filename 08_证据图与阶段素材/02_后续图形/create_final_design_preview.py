from pathlib import Path
import math
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
stl_path = ROOT / "final_design.stl"
out_path = ROOT / "final_design_preview.svg"

text = stl_path.read_text(encoding="utf-8", errors="ignore")
vertices = np.array(
    [
        tuple(map(float, match.groups()))
        for match in re.finditer(
            r"(?m)^\s*vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)",
            text,
        )
    ],
    dtype=float,
)
if vertices.size == 0:
    raise RuntimeError("final_design.stl 中没有解析到 vertex 记录")

z_all = vertices[:, 2]
r_all = np.hypot(vertices[:, 0], vertices[:, 1])
z_keys = np.unique(np.round(z_all, 8))
profile = []
for key in z_keys:
    mask = np.isclose(z_all, key, atol=1.0e-8)
    if np.any(mask):
        profile.append((float(np.mean(z_all[mask])), float(np.max(r_all[mask]))))
profile = np.array(sorted(profile), dtype=float)
z = profile[:, 0]
r = profile[:, 1]

width, height = 1280, 820
left_x0, left_y0 = 80, 105
left_w, left_h = 470, 610
plot_x0, plot_y0 = 670, 105
plot_w, plot_h = 520, 610
z_min, z_max = float(np.min(z)), float(np.max(z))
r_min, r_max = float(np.min(r)), float(np.max(r))
r_axis_max = max(r_max, 2.75)


def sx(zz):
    return left_x0 + (float(zz) - z_min) / max(z_max - z_min, 1.0e-12) * left_w


def sy(rr):
    return left_y0 + left_h / 2.0 - float(rr) / r_axis_max * (left_h / 2.0 - 30.0)


def px(zz):
    return plot_x0 + (float(zz) - z_min) / max(z_max - z_min, 1.0e-12) * plot_w


def py(rr):
    return plot_y0 + plot_h - float(rr) / r_axis_max * plot_h


top_points = " ".join(f"{sx(zz):.2f},{sy(rr):.2f}" for zz, rr in zip(z, r))
bottom_points = " ".join(f"{sx(zz):.2f},{sy(-rr):.2f}" for zz, rr in zip(z[::-1], r[::-1]))
shape_points = top_points + " " + bottom_points
line_points = " ".join(f"{px(zz):.2f},{py(rr):.2f}" for zz, rr in zip(z, r))
ref_points = " ".join(f"{px(zz):.2f},{py(2.5):.2f}" for zz in (z_min, z_max))

ellipses = []
for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
    zz = z_min + frac * (z_max - z_min)
    rr = float(np.interp(zz, z, r))
    cx = sx(zz)
    rx = rr / r_axis_max * (left_h / 2.0 - 30.0)
    ellipses.append(
        f'<ellipse cx="{cx:.2f}" cy="{left_y0 + left_h / 2.0:.2f}" rx="{rx:.2f}" ry="{rx * 0.22:.2f}" fill="none" stroke="#537aa5" stroke-width="1.2" opacity="0.55"/>'
    )

grid_h = "\n".join(
    f'<line x1="{plot_x0}" y1="{plot_y0 + plot_h * i / 5.0:.2f}" x2="{plot_x0 + plot_w}" y2="{plot_y0 + plot_h * i / 5.0:.2f}" class="grid"/>'
    for i in range(6)
)
grid_v = "\n".join(
    f'<line x1="{plot_x0 + plot_w * i / 5.0:.2f}" y1="{plot_y0}" x2="{plot_x0 + plot_w * i / 5.0:.2f}" y2="{plot_y0 + plot_h}" class="grid"/>'
    for i in range(6)
)

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <style>
    text {{ font-family: Arial, 'Microsoft YaHei', sans-serif; fill: #1f2937; }}
    .grid {{ stroke: #e5e7eb; stroke-width: 1; }}
    .blue {{ stroke: #1d4ed8; stroke-width: 3; fill: none; }}
    .red {{ stroke: #dc2626; stroke-width: 2; fill: none; stroke-dasharray: 8 6; }}
  </style>

  <text x="80" y="42" font-size="25" font-weight="700">final_design.stl 构型预览</text>
  <text x="80" y="70" font-size="15">长度 {z_max - z_min:.3f} mm；半径范围 {r_min:.3f}–{r_max:.3f} mm；蓝色为 STL 提取轮廓，红虚线为原始 R=2.5 mm 圆柱参考</text>

  <text x="{left_x0}" y="{left_y0 - 28}" font-size="19" font-weight="700">旋转体侧视图</text>
  <polygon points="{shape_points}" fill="#bfdbfe" stroke="#1d4ed8" stroke-width="2.4" opacity="0.92"/>
  <line x1="{left_x0}" y1="{left_y0 + left_h / 2.0}" x2="{left_x0 + left_w}" y2="{left_y0 + left_h / 2.0}" stroke="#334155" stroke-width="1" stroke-dasharray="6 5"/>
  <line x1="{left_x0}" y1="{sy(2.5):.2f}" x2="{left_x0 + left_w}" y2="{sy(2.5):.2f}" class="red"/>
  <line x1="{left_x0}" y1="{sy(-2.5):.2f}" x2="{left_x0 + left_w}" y2="{sy(-2.5):.2f}" class="red"/>
  {''.join(ellipses)}
  <text x="{left_x0}" y="{left_y0 + left_h + 34}" font-size="14">z = 0 mm</text>
  <text x="{left_x0 + left_w - 78}" y="{left_y0 + left_h + 34}" font-size="14">z = 15 mm</text>

  <text x="{plot_x0}" y="{plot_y0 - 28}" font-size="19" font-weight="700">半径 r(z) 曲线</text>
  <rect x="{plot_x0}" y="{plot_y0}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>
  {grid_h}
  {grid_v}
  <polyline points="{line_points}" class="blue"/>
  <polyline points="{ref_points}" class="red"/>
  <text x="{plot_x0}" y="{plot_y0 + plot_h + 34}" font-size="14">0</text>
  <text x="{plot_x0 + plot_w - 30}" y="{plot_y0 + plot_h + 34}" font-size="14">15 mm</text>
  <text x="{plot_x0 - 65}" y="{py(2.5) + 5:.2f}" font-size="13">2.5 mm</text>
  <text x="{plot_x0 + plot_w - 178}" y="{plot_y0 + 32}" font-size="13" fill="#1d4ed8">r_max = {r_max:.3f} mm</text>
  <text x="{plot_x0 + plot_w - 178}" y="{plot_y0 + 55}" font-size="13" fill="#1d4ed8">r_min = {r_min:.3f} mm</text>

  <text x="80" y="785" font-size="13" fill="#475569">说明：该图直接从 final_design.stl 顶点抽取每个 z 截面的最大半径生成；计算导入时保持 15 mm 高度并做等体积匹配。</text>
</svg>
'''

out_path.write_text(svg, encoding="utf-8")
print(f"saved: {out_path}")
print(f"profile_points={len(profile)}, z_range_mm={z_min:.6f}-{z_max:.6f}, r_range_mm={r_min:.6f}-{r_max:.6f}")
