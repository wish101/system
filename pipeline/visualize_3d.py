# -*- coding: utf-8 -*-
"""
3D 可视化: 口扫牙弓 + 残缺输入 + 生成牙冠 分色渲染(配对同一牙位)。
输出三联图 PNG。
用法:
    python visualize_3d.py <obj> <npz路径> <生成冠stl> <输出png> [交互]
交互参数任意值时打开交互窗口(阻塞)。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh


def trimesh_to_pv(m: trimesh.Trimesh) -> pv.PolyData:
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def main():
    obj, npz_path, gen_stl, out_png = sys.argv[1:5]
    interactive = len(sys.argv) > 5
    from teeth3ds_loader import load_sample, extract_tooth_context, normalize_context
    from sdf_postprocess import sdf_to_mesh, crop_to_bounds, denormalize

    d = np.load(npz_path)
    fdi, bounds = int(d["fdi"]), np.asarray(d["bounds"])
    sample = load_sample(obj)
    arch = sample["mesh"]
    tooth_mask = sample["labels"] == fdi

    # 归一化参数
    sl = np.asarray(extract_tooth_context(sample, fdi)["context_mesh"].vertices)
    center = (sl.min(0) + sl.max(0)) * 0.5
    scale = 1.6 / (sl.max(0) - sl.min(0)).max()

    # 真实目标牙
    face_mask = tooth_mask[np.asarray(arch.faces)].any(axis=1)
    faces_sel = np.asarray(arch.faces)[face_mask]
    vidx = np.unique(faces_sel)
    remap = -np.ones(len(arch.vertices), dtype=np.int64)
    remap[vidx] = np.arange(len(vidx))
    tooth_real = trimesh.Trimesh(np.asarray(arch.vertices)[vidx], remap[faces_sel],
                                 process=False)

    # cond / gt / gen (统一反归一化到口扫坐标)
    cond_real = denormalize(crop_to_bounds(sdf_to_mesh(d["cond"]), bounds), center, scale)
    gt_real = denormalize(crop_to_bounds(sdf_to_mesh(d["gt"]), bounds), center, scale)
    gen = trimesh.load(gen_stl)

    # 相机焦点: 目标牙中心
    focus = np.asarray(tooth_real.centroid)
    tooth_extent = float((tooth_real.bounds[1] - tooth_real.bounds[0]).max())

    pl = pv.Plotter(off_screen=not interactive, window_size=(1920, 720), shape=(1, 3))
    pl.subplot(0, 0)
    pl.add_mesh(trimesh_to_pv(arch), color="lightgray", smooth_shading=True)
    bnd = np.asarray(tooth_real.bounds).reshape(1, -1)
    pl.add_mesh(pv.Box(np.asarray(tooth_real.bounds).ravel()), color="gold",
                opacity=0.25)
    pl.add_text(f"Arch | target tooth FDI {fdi} (gold box)", font_size=12)
    pl.subplot(0, 1)
    pl.add_mesh(trimesh_to_pv(gt_real), color="royalblue", opacity=0.35, smooth_shading=True)
    pl.add_mesh(trimesh_to_pv(cond_real), color="tomato", smooth_shading=True)
    pl.add_text("Damaged input (red) vs GT (blue)", font_size=12)
    pl.subplot(0, 2)
    pl.add_mesh(trimesh_to_pv(gt_real), color="royalblue", opacity=0.35, smooth_shading=True)
    pl.add_mesh(trimesh_to_pv(gen), color="mediumseagreen", smooth_shading=True)
    pl.add_text("Generated crown (green) vs GT (blue)", font_size=12)
    for i in range(3):
        pl.subplot(0, i)
        pl.camera.focal_point = focus
        pl.camera.position = focus + np.array([2.2, -2.2, 1.6]) * tooth_extent
        pl.camera.up = (0, 0, 1)
        pl.camera.zoom(1.15)
    if interactive:
        pl.show()
    else:
        pl.screenshot(out_png)
        print(f"已输出: {out_png}")


if __name__ == "__main__":
    main()
