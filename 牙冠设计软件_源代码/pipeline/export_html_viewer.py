# -*- coding: utf-8 -*-
"""
Web 3D 查看器导出: 场景(牙弓+对颌+多候选冠+真值) -> 单个交互 HTML。
浏览器打开即可旋转/缩放, 图例点击切换各模型显隐(=候选切换)。

用法:
    python export_html_viewer.py <lower.obj> <npz> <out.html> [候选数=3] [upper.obj]
npz 里已有的推理 sample.npy 可直接用(跳过推理); 想要新候选需先跑 inference_toothcraft。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import trimesh
import pyvista as pv
import plotly.graph_objects as go

RES = 64


def add_mesh_fig(fig, m: trimesh.Trimesh, name, color, opacity=1.0,
                 max_faces=180000):
    m = m.copy()
    m.merge_vertices()
    if len(m.faces) > max_faces:
        # 大网格减面(pyvista decimate_pro), 保证浏览器流畅
        import pyvista
        pv_mesh = to_pv(m)
        ratio = max_faces / len(m.faces)
        try:
            m = pv_mesh.decimate_pro(ratio).extract_surface()
            faces = np.asarray(m.faces).reshape(-1, 4)[:, 1:]
            v = np.asarray(m.points)
            f = faces
        except Exception:
            v, f = np.asarray(m.vertices), np.asarray(m.faces)
    else:
        v, f = np.asarray(m.vertices), np.asarray(m.faces)
    fig.add_trace(go.Mesh3d(
        x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
        color=color, opacity=opacity, name=name, flatshading=False,
        lighting=dict(ambient=0.5, diffuse=0.8, specular=0.3)))


def to_pv(m: trimesh.Trimesh):
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def main():
    lower_p, npz_p, out_html = sys.argv[1], sys.argv[2], sys.argv[3]
    upper_p = sys.argv[5] if len(sys.argv) > 5 else None
    from teeth3ds_loader import load_sample
    from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, \
        norm_params_from_npz

    npz_p = Path(npz_p)
    d = np.load(npz_p)
    fdi = int(d["fdi"])
    obj_path = Path(lower_p).parent / (Path(lower_p).stem + ".obj")
    center, scale = norm_params_from_npz(npz_p, obj_path)
    sample = load_sample(obj_path)
    sid = sample["sample_id"]

    fig = go.Figure()
    add_mesh_fig(fig, sample["mesh"], "下颌牙弓", "gainsboro", 0.9)
    if upper_p:
        upper = trimesh.load(upper_p)
        overlap = upper.bounds[1][2] - sample["mesh"].bounds[0][2]
        if overlap > 2.0:
            upper.apply_translation([0, 0, overlap])
        add_mesh_fig(fig, upper, "上颌对颌(未配准)", "white", 0.25)

    # 真值冠
    gt_crown = repair(denormalize(
        semantic_crop(sdf_to_mesh(d["gt"]), fdi, obj_path, center, scale),
        center, scale))
    add_mesh_fig(fig, gt_crown, f"真值冠 f{fdi}", "royalblue", 0.55)

    # 推理产物 sample.npy -> 候选(已存在的都收进来)
    sdf_dir = Path(r"C:\Users\wisho\Downloads\system-main\system-main\data\infer_out\sdf")
    cands = sorted(sdf_dir.glob(f"{sid}_f{fdi}_sample.npy"))
    if not cands:
        cands = [None]
    for i, s in enumerate(cands):
        gen = np.load(s) if s is not None else None
        mesh = sdf_to_mesh(gen if gen is not None else d["cond"])
        crown = repair(denormalize(semantic_crop(mesh, fdi, obj_path, center, scale),
                                   center, scale))
        add_mesh_fig(fig, crown,
                     f"AI候选{i+1}" + ("" if s is not None else "(残缺输入)"),
                     "mediumseagreen" if s is not None else "tomato", 0.9)

    fig.update_layout(
        title=f"{sid} FDI {fdi}: 图例点击切换显隐(候选/真值/牙弓)   "
              f"拖动=旋转 滚轮=缩放",
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            zaxis=dict(visible=False), aspectmode="data"),
        legend=dict(itemsizing="constant"),
        width=1500, height=900)
    fig.write_html(out_html, include_plotlyjs=True)
    print(f"已导出: {out_html}  (浏览器打开, 图例可点击切换)")


if __name__ == "__main__":
    main()
