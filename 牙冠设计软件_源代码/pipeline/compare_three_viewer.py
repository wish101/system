# -*- coding: utf-8 -*-
"""三方权重生成冠对比: 交互 HTML(图例切换显隐) + 四联静态 PNG。

用法: python compare_three_viewer.py
输出: 项目根 compare_three.html / compare_three.png
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import trimesh
import plotly.graph_objects as go
import pyvista as pv

from export_html_viewer import add_mesh_fig
from teeth3ds_loader import load_sample, extract_tooth_context
from sdf_postprocess import sdf_to_mesh, crop_to_bounds, denormalize

P = Path(r"C:\Users\wisho\Downloads\system-main\system-main")
NPZ = P / "data/test_npz/C3TQ47Z0_lower/36.npz"
OBJ = P / "data/algo_data/train/lower/C3TQ47Z0/C3TQ47Z0_lower.obj"

CASES = [
    ("真值冠 GT", None, "royalblue", 0.30, 1.000),
    ("从零训 5000 步", P / "data/infer_my/crown/C3TQ47Z0_lower_f36_gen.stl", "tomato", 0.90, 0.830),
    ("开源 75 万步", P / "data/infer_out/crown/C3TQ47Z0_lower_f36_gen.stl", "darkorange", 0.90, 0.966),
    ("微调 2000 步", P / "data/infer_finetune/crown/C3TQ47Z0_lower_f36_gen.stl", "mediumseagreen", 0.90, 0.991),
]


def to_pv(m):
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def main():
    d = np.load(NPZ)
    fdi, bounds = int(d["fdi"]), np.asarray(d["bounds"])
    sample = load_sample(OBJ)
    sl = np.asarray(extract_tooth_context(sample, fdi)["context_mesh"].vertices)
    center = (sl.min(0) + sl.max(0)) * 0.5
    scale = 1.6 / (sl.max(0) - sl.min(0)).max()
    gt = denormalize(crop_to_bounds(sdf_to_mesh(d["gt"]), bounds), center, scale)

    fig = go.Figure()
    add_mesh_fig(fig, sample["mesh"], "下颌牙弓(空间参照)", "gainsboro", 0.30)
    add_mesh_fig(fig, gt, "真值冠 GT", "royalblue", 0.35)
    for name, stl, color, opacity, iou in CASES[1:]:
        add_mesh_fig(fig, trimesh.load(stl), f"{name} | IoU {iou:.3f}", color, opacity)
    fig.update_layout(
        title="C3TQ47Z0_lower FDI 36: 三方权重生成冠对比 | 图例点击切换显隐 | 拖动旋转 滚轮缩放",
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                   zaxis=dict(visible=False), aspectmode="data"),
        legend=dict(itemsizing="constant"), width=1500, height=900)
    out_html = P / "compare_three.html"
    fig.write_html(out_html, include_plotlyjs=True)
    print("已导出:", out_html)

    ascii_labels = ["GT crown", "From scratch 5000 | IoU 0.830",
                    "Open-source 750k | IoU 0.966", "Finetune 2000 | IoU 0.991"]
    focus = np.asarray(gt.centroid)
    extent = float((gt.bounds[1] - gt.bounds[0]).max())
    pl = pv.Plotter(off_screen=True, window_size=(2000, 560), shape=(1, 4))
    for i, (name, stl, color, opacity, iou) in enumerate(CASES):
        pl.subplot(0, i)
        if stl is None:
            pl.add_mesh(to_pv(gt), color=color, smooth_shading=True)
            label = ascii_labels[i] + "\n(blue = ground truth)"
        else:
            pl.add_mesh(to_pv(gt), color="royalblue", opacity=0.25, smooth_shading=True)
            pl.add_mesh(to_pv(trimesh.load(stl)), color=color, smooth_shading=True)
            label = ascii_labels[i] + "\n(blue = GT reference)"
        pl.add_text(label, font_size=11)
        pl.camera.focal_point = focus
        pl.camera.position = focus + np.array([2.2, -2.2, 1.6]) * extent
        pl.camera.up = (0, 0, 1)
        pl.camera.zoom(1.15)
    out_png = P / "compare_three.png"
    pl.screenshot(out_png)
    print("已导出:", out_png)


if __name__ == "__main__":
    main()
