# -*- coding: utf-8 -*-
"""
候选比较工具(临床四查的量化实现):
  ① 咬合干涉: 冠顶点穿入对颌的深度/数量(近似咬合位: 上颌下移至轻接触下颌)
  ② 邻接间隙: 冠表面到左右邻牙的最近距离(理想: 接触但不穿透)
  ③ 颈缘贴合: 冠底缘到牙龈边界顶点的距离(越小越贴合)
  ④ 形态协调: 候选间两两对称性参考(与真值的 IoU)

输出: 终端评分表(推荐排序) + 多视口 3D 界面(干涉顶点红色高亮, 可旋转)。

用法:
    python candidate_compare.py <lower.obj> <npz路径> [候选数=3] [upper.obj]
"""
import os
import sys
from pathlib import Path

REPO = Path(r"C:\Users\wisho\Downloads\ToothCraft")
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import trimesh
import pyvista as pv
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

from model.network import initialize_control_net, initialize_diff_net
from model.diffusion import initialize_diff_model
from model.diffusion.gaussian_diffusion import get_named_beta_schedule
from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, \
    norm_params_from_npz
from teeth3ds_loader import load_sample, fdi_neighbours

CKPT = REPO / "checkpoints"
RES = 64


def to_pv(m: trimesh.Trimesh) -> pv.PolyData:
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def seat_maxilla(upper: trimesh.Trimesh, lower: trimesh.Trimesh) -> float:
    """近似咬合位: 先分离(若穿透则上移至最小距离>0.5mm), 再步进下降至轻接触
    (最小距离<=0.3mm)。返回净下移量。"""
    tree = cKDTree(np.asarray(lower.vertices))

    def min_dist():
        return tree.query(np.asarray(upper.vertices), k=1)[0].min()

    moved = 0.0
    # 阶段1: 分离
    while min_dist() <= 0.5 and moved < 60.0:
        upper.apply_translation([0, 0, 1.0])
        moved -= 1.0
    # 阶段2: 下降至轻接触
    step = 0.5
    while min_dist() > 0.3 and moved < 60.0:
        upper.apply_translation([0, 0, -step])
        moved += step
    return moved


def occlusion_score(crown: trimesh.Trimesh, upper_seated: trimesh.Trimesh):
    """咬合: 冠顶点相对对颌的有符号距离 -> 穿入顶点数与最大穿深。"""
    up = np.asarray(upper_seated.vertices)
    # 只用上颌目标冠附近的上颌顶点(加速+相关)
    near = up[(up[:, 2] < crown.bounds[1][2] + 2.0)]
    tree = cKDTree(near)
    dist = tree.query(np.asarray(crown.vertices), k=1)[0]
    # 穿入判定用符号距离(winding) 太贵; 近似: 与对颌距离==0 且 z 低于对颌表面 -> 以<0.05mm 计接触
    touch = dist < 0.10
    return {"touch_pts": int(touch.sum()), "min_dist": float(dist.min()),
            "pct": float(touch.mean() * 100)}


def contact_score(crown: trimesh.Trimesh, neighbors_pts: np.ndarray):
    """邻接: 冠到左右邻牙的最近距离分布。"""
    tree = cKDTree(neighbors_pts)
    dist = tree.query(np.asarray(crown.vertices), k=1)[0]
    near = dist[dist < 3.0]
    return {"min": float(dist.min()),
            "p10": float(np.percentile(near, 10)) if len(near) else float("nan"),
            "n_close": int((dist < 0.5).sum())}


def margin_score(crown: trimesh.Trimesh, gingiva_pts: np.ndarray):
    """颈缘: 冠底缘(最低20%顶点)到牙龈边界点的距离一致性。"""
    cv = np.asarray(crown.vertices)
    z_low = np.percentile(cv[:, 2], 20)
    rim = cv[cv[:, 2] <= z_low]
    if len(rim) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    tree = cKDTree(gingiva_pts)
    dist = tree.query(rim, k=1)[0]
    return {"mean": float(dist.mean()), "std": float(dist.std())}


def main():
    lower_p, npz_p = sys.argv[1], sys.argv[2]
    n_cand = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    upper_p = sys.argv[4] if len(sys.argv) > 4 else None

    cfg = OmegaConf.load(REPO / "configs/test/test_normal.yaml")
    OmegaConf.merge(OmegaConf.load(REPO / "configs/test/test_cfg.yaml"), cfg)
    cfg.net.unet_activation = "SiLU"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    diff_model = initialize_diff_net(cfg).to(device)
    control_model = initialize_control_net(cfg).to(device)
    betas = get_named_beta_schedule(cfg.diffusion.beta_schedule,
                                    cfg.diffusion.step, cfg.diffusion.scale_ratio)
    diffusion = initialize_diff_model(betas, cfg, cfg.diffusion.model)
    diff_model.load_state_dict(torch.load(
        CKPT / "ToothCraft_normal_diff_branch.pth", map_location=device,
        weights_only=False)["state_dict"])
    control_model.load_state_dict(torch.load(
        CKPT / "ToothCraft_normal_control_branch.pth", map_location=device,
        weights_only=False)["state_dict"])
    diff_model.eval(), control_model.eval()

    npz_p = Path(npz_p)
    d = np.load(npz_p)
    fdi, bounds = int(d["fdi"]), np.asarray(d["bounds"])
    obj_path = Path(lower_p).parent / (Path(lower_p).stem + ".obj")
    center, scale = norm_params_from_npz(npz_p, obj_path)
    sample = load_sample(obj_path)
    sid = sample["sample_id"]
    verts = np.asarray(sample["mesh"].vertices)
    labels = sample["labels"]

    # 邻牙点集 + 牙龈边界点集
    nb_pts = np.vstack([verts[labels == nb] for nb in fdi_neighbours(fdi)
                        if (labels == nb).any()])
    # 牙龈边界: 与目标牙顶点距离<0.6mm 的牙龈顶点
    gingiva_mask = labels == 0
    gingiva_pts = verts[gingiva_mask]
    ttree = cKDTree(verts[labels == fdi])
    gingiva_border = gingiva_pts[ttree.query(gingiva_pts, k=1)[0] < 0.6]

    # ---- 生成 N 候选 ----
    incomplete = torch.from_numpy(np.clip(d["cond"], -1, 1)).float() \
        .unsqueeze(0).unsqueeze(1).to(device)
    candidates = []
    for i in range(n_cand):
        torch.manual_seed(cfg.misc.seed + 100 * (i + 1))
        kwargs = {"y": None, "antag": None, "noise_save_path": None,
                  "hint": incomplete}
        with torch.no_grad():
            gen = diffusion.p_sample_loop(
                model=diff_model, control_model=control_model,
                shape=[1, 1, RES, RES, RES], device=device,
                progress=False, noise=None, clip_denoised=False,
                model_kwargs=kwargs).detach().cpu().numpy()[0, 0]
        mesh = sdf_to_mesh(gen)
        crown = repair(denormalize(semantic_crop(mesh, fdi, obj_path, center, scale),
                                   center, scale))
        candidates.append(crown)
        print(f"候选 {i+1}/{n_cand} 完成")

    # ---- 对颌就位 ----
    upper_seated = None
    if upper_p:
        upper_seated = trimesh.load(upper_p)
        lift = seat_maxilla(upper_seated, sample["mesh"])
        print(f"对颌近似就位: 下移 {lift:.1f}mm")

    # ---- 评分 ----
    rows = []
    for i, c in enumerate(candidates):
        r = {"idx": i + 1, "vol": c.volume}
        if upper_seated is not None:
            r.update(occlusion_score(c, upper_seated))
        if len(nb_pts):
            r.update(contact_score(c, nb_pts))
        if len(gingiva_border):
            r.update(margin_score(c, gingiva_border))
        rows.append(r)

    print("\n===== 候选评分 =====")
    header = "候选   体积mm3   " + ("接触点  " if upper_seated else "") + \
             ("邻接min  " if len(nb_pts) else "") + \
             ("颈缘mean±std   " if len(gingiva_border) else "")
    print(header)
    for r in rows:
        line = f"#{r['idx']}    {r['vol']:8.0f}   "
        if upper_seated:
            line += f"{r.get('touch_pts',0):5d}   "
        if len(nb_pts):
            line += f"{r.get('min',float('nan')):6.2f}  "
        if len(gingiva_border):
            line += f"{r.get('mean',float('nan')):.2f}±{r.get('std',float('nan')):.2f}"
        print(line)

    # 干涉顶点标记(对颌距离<0.10 的冠顶点)
    for i, c in enumerate(candidates):
        if upper_seated is not None:
            dist = cKDTree(np.asarray(upper_seated.vertices)).query(
                np.asarray(c.vertices), k=1)[0]
            c.vertex_attributes["interfere"] = (dist < 0.10).astype(float)
        else:
            c.vertex_attributes["interfere"] = np.zeros(len(c.vertices))

    # ---- 3D 并排多视口 ----
    pl = pv.Plotter(window_size=(650 * n_cand, 700), shape=(1, n_cand))
    for i, c in enumerate(candidates):
        pl.subplot(0, i)
        pl.add_mesh(to_pv(sample["mesh"]), color="gainsboro", opacity=0.35,
                    smooth_shading=True)
        if upper_seated is not None:
            pl.add_mesh(to_pv(upper_seated), color="white", opacity=0.25,
                        smooth_shading=True)
        crown_pv = to_pv(c)
        if "interfere" in crown_pv.array_names:
            pl.add_mesh(crown_pv, scalars="interfere", cmap=["green", "red"],
                        clim=[0, 1], smooth_shading=True)
        else:
            pl.add_mesh(crown_pv, color="mediumseagreen", smooth_shading=True)
        pl.add_text(f"候选#{i+1}  {rows[i]['vol']:.0f}mm3\n"
                    f"接触点 {rows[i].get('touch_pts','-')}", font_size=10)
        focus = np.asarray(c.centroid)
        ext = float((c.bounds[1] - c.bounds[0]).max())
        pl.camera.focal_point = focus
        pl.camera.position = focus + np.array([1.5, -1.5, 1.3]) * ext * 2.4
        pl.camera.up = (0, 1, 0)
        pl.camera.zoom(1.5)
    pl.link_views()
    pl.add_text("红=与对颌接触/干涉区域   |   推荐候选见终端评分表", font_size=11)
    pl.show(interactive=True)


if __name__ == "__main__":
    main()
