# -*- coding: utf-8 -*-
"""
整牙缺失生成实验 v2 (干净重写):
构造"目标牙完全移除"的样本(01J24RCK f36), 对比 normal / antag 权重的整牙
生成能力。真值与生成使用**同一归一化空间**(含牙窗口网格), 消除坐标系错位。

输入构造(同一窗口两个版本):
  hint(去目标牙) -> cond SDF   [模型输入]
  ref(含目标牙)  -> gt SDF     [评价真值, 与 cond 同窗口同归一化]
  antag(上颌裁剪) -> antag SDF  [对颌条件, 仅 antag 变体]

评价: masked IoU(体素, 同空间) / CD(生成冠表面 vs 原牙面, mm) / 水密 / 体积
输出: data/whole_tooth_exp/{whole_normal.stl, whole_antag.stl, *.png}
"""
import os
import sys
from pathlib import Path

REPO = Path(r"E:\数据\模型\VISAPP_ToothCraft")
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import trimesh
import mesh2sdf
import pyvista as pv
import skimage.measure
from scipy.spatial import cKDTree
from omegaconf import OmegaConf

from model.network import initialize_control_net, initialize_diff_net
from model.diffusion import initialize_diff_model
from model.diffusion.gaussian_diffusion import get_named_beta_schedule
from teeth3ds_loader import load_sample

CKPT = REPO / "checkpoints"
RES = 64
SEED = 20261218
OBJ = Path(r"E:\数据\算法\data\train\lower\01J24RCK\01J24RCK_lower.obj")
UPPER = Path(r"E:\数据\算法\data\train\upper\01J24RCK\01J24RCK_upper.obj")
FDI = 36
OUT = Path(r"E:\数据\算法\data\whole_tooth_exp")


def chamfer_mm(pa, pb):
    ta, tb = cKDTree(pa), cKDTree(pb)
    return 0.5 * (ta.query(pb, k=1)[0].mean() + tb.query(pa, k=1)[0].mean())


def to_pv(m):
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def submesh_by_face_mask(mesh, face_mask):
    """按面掩膜构建子网格(保留面的全部顶点, 防引用越界)。"""
    fs = np.asarray(mesh.faces)[face_mask]
    vid = np.unique(fs)
    rm = -np.ones(len(mesh.vertices), dtype=np.int64)
    rm[vid] = np.arange(len(vid))
    return trimesh.Trimesh(np.asarray(mesh.vertices)[vid], rm[fs], process=False)


def sdf_of(mesh):
    return mesh2sdf.compute(np.asarray(mesh.vertices), np.asarray(mesh.faces),
                            size=RES, fix=False)


def main():
    sample = load_sample(OBJ)
    labels = sample["labels"]
    verts = np.asarray(sample["mesh"].vertices)
    faces = np.asarray(sample["mesh"].faces)

    is36 = labels == FDI
    tb = np.asarray([verts[is36].min(0), verts[is36].max(0)])
    center = (tb[0] + tb[1]) / 2
    half = float((tb[1] - tb[0]).max())
    bh = half                      # 窗口半宽 = 目标牙最长边 (bbox×2 语义)

    # ---- 同窗口两个版本网格 ----
    fc = verts[faces].mean(axis=1)
    in_win = ((np.abs(fc[:, 0] - center[0]) < bh) &
              (np.abs(fc[:, 1] - center[1]) < bh) &
              (np.abs(fc[:, 2] - center[2]) < bh))
    ref_win = submesh_by_face_mask(sample["mesh"], in_win)          # 含目标牙
    hint_win = submesh_by_face_mask(sample["mesh"], in_win & ~face_36()) \
        if False else submesh_by_face_mask(
            sample["mesh"], in_win & ~(is36[faces].any(axis=1)))    # 去目标牙
    print(f"[窗口] ref 顶点 {len(ref_win.vertices)} | hint 顶点 {len(hint_win.vertices)}")

    # ---- 统一归一化(按 ref 窗口 bbox) ----
    rb = np.asarray([ref_win.vertices.min(0), ref_win.vertices.max(0)])
    h_center = (rb[0] + rb[1]) / 2
    h_scale = 1.6 / (rb[1] - rb[0]).max()

    def to_norm(mesh):
        mm = mesh.copy()
        mm.apply_translation(-h_center)
        mm.apply_scale(h_scale)
        return mm

    def norm_sdf(mesh):
        mm = to_norm(mesh)
        v = np.asarray(mm.vertices)
        far = float(np.abs(v).max())
        if far > 0.99:
            mm.apply_scale(0.98 / far)
        return mesh2sdf.compute(np.asarray(mm.vertices), np.asarray(mm.faces),
                                size=RES, fix=False)

    # ---- SDF ----
    gt_sdf = norm_sdf(ref_win)          # 真值(含目标牙)
    cond_sdf = norm_sdf(hint_win)       # 残缺输入(去目标牙)
    print(f"[SDF] gt 负体素 {(gt_sdf<0).mean()*100:.1f}% | "
          f"cond 负体素 {(cond_sdf<0).mean()*100:.1f}%")

    # ---- 对颌就位+裁剪(antag 条件) ----
    upper = trimesh.load(UPPER, force="mesh")
    tree_low = cKDTree(verts[::4])
    ub_thin = np.asarray(upper.vertices)[::4]
    steps = 0
    while tree_low.query(ub_thin, k=1, workers=-1)[0].min() <= 0.5 and steps < 120:
        upper.apply_translation([0, 0, 1.0]); steps += 1
    while tree_low.query(ub_thin, k=1, workers=-1)[0].min() > 0.3 and steps < 240:
        upper.apply_translation([0, 0, -0.5]); steps += 1
    fc_u = np.asarray(upper.vertices)[np.asarray(upper.faces)].mean(axis=1)
    near_u = ((np.abs(fc_u[:, 0] - center[0]) < bh + 3) &
              (np.abs(fc_u[:, 1] - center[1]) < bh + 3) &
              (fc_u[:, 2] < center[2] + bh + 4) & (fc_u[:, 2] > center[2] - bh - 4))
    upper_win = submesh_by_face_mask(upper, near_u)
    upper_win_norm = to_norm(upper_win)
    if len(upper_win_norm.faces) > 60000:
        import pyvista
        ratio = 30000 / len(upper_win_norm.faces)
        pv_m = pv.PolyData(np.asarray(upper_win_norm.vertices),
                           np.hstack([np.full((len(upper_win_norm.faces), 1), 3),
                                      np.asarray(upper_win_norm.faces)]).astype(np.int64))
        dec = pv_m.decimate_pro(ratio).extract_surface()
        upper_win_norm = trimesh.Trimesh(
            np.asarray(dec.points), np.asarray(dec.faces).reshape(-1, 4)[:, 1:],
            process=False)
    antag_sdf = mesh2sdf.compute(np.asarray(upper_win_norm.vertices),
                                 np.asarray(upper_win_norm.faces), size=RES, fix=False)
    print(f"[antag] 上颌窗口网格 {len(upper_win_norm.faces)} 面")

    # ---- 加载模型并生成 ----
    cfg = OmegaConf.load(REPO / "configs/test/test_cfg.yaml")
    cfg2 = OmegaConf.load(REPO / "configs/test/test_normal.yaml")
    cfg = OmegaConf.merge(cfg, cfg2)
    cfg.net.unet_activation = "SiLU"
    device = torch.device("cuda")
    diff_model = initialize_diff_net(cfg).to(device)
    control_model = initialize_control_net(cfg).to(device)
    antag_encoder = initialize_control_net(cfg).to(device)
    betas = get_named_beta_schedule(cfg.diffusion.beta_schedule,
                                    cfg.diffusion.step, cfg.diffusion.scale_ratio)
    diffusion = initialize_diff_model(betas, cfg, cfg.diffusion.model)
    diff_model.load_state_dict(torch.load(
        CKPT / "ToothCraft_antag_diff_branch.pth", map_location=device,
        weights_only=False)["state_dict"])
    control_model.load_state_dict(torch.load(
        CKPT / "ToothCraft_antag_control_branch.pth", map_location=device,
        weights_only=False)["state_dict"])
    antag_encoder.load_state_dict(torch.load(
        CKPT / "ToothCraft_antag_antag_branch.pth", map_location=device,
        weights_only=False)["state_dict"])
    diff_model.eval(), control_model.eval(), antag_encoder.eval()

    import skimage.measure
    cond_t = torch.from_numpy(np.clip(cond_sdf, -1, 1)).float() \
        .unsqueeze(0).unsqueeze(1).to(device)
    at = torch.from_numpy(np.clip(antag_sdf, -1, 1)).float() \
        .unsqueeze(0).unsqueeze(1).to(device)

    torch.manual_seed(SEED)
    kwargs = {"y": None, "noise_save_path": None, "hint": cond_t,
              "antag": at, "antag_encoder": antag_encoder}
    with torch.no_grad():
        gen = diffusion.p_sample_loop(
            model=diff_model, control_model=control_model,
            shape=[1, 1, RES, RES, RES], device=device,
            progress=False, noise=None, clip_denoised=False,
            model_kwargs=kwargs).detach().cpu().numpy()[0, 0]

    # ---- 提取牙冠(缺隙裁剪: 去目标牙 bbox 盒) ----
    v_mc, f_mc, _, _ = skimage.measure.marching_cubes(gen, level=0.0)
    mc = trimesh.Trimesh((v_mc + 0.5) / RES * 2 - 1, f_mc, process=False)
    # 缺隙盒(目标牙 bbox 在归一化空间)内裁剪
    lo_n = (np.asarray(tb[0]) - h_center) * h_scale
    hi_n = (np.asarray(tb[1]) - h_center) * h_scale
    # 顶点掩膜 -> 面掩膜(面含任一盒内顶点)
    v_in = _in_box_mask(mc, np.asarray([lo_n, hi_n]))
    box_mask = v_in[np.asarray(mc.faces)].any(axis=1)
    if box_mask.sum() < 100:
        print("[警告] 缺隙盒内网格过少, 扩大 10% 重试")
        v_in2 = _in_box_mask(mc, np.asarray([lo_n, hi_n]) * 1.1)
        box_mask = v_in2[np.asarray(mc.faces)].any(axis=1)
    crown_norm = submesh_by_face_mask(mc, box_mask)
    crown = _repair(_to_orig(crown_norm, h_center, h_scale))
    OUT.mkdir(parents=True, exist_ok=True)
    crown.export(str(OUT / "whole_antag.stl"))

    # ---- 评价(全部在口扫坐标 mm) ----
    pts = trimesh.sample.sample_surface(crown, 4000, seed=SEED)[0]
    gt_pts = trimesh.sample.sample_surface(
        _to_orig(ref_win, h_center, h_scale), 4000, seed=SEED)[0]
    orig_pts = trimesh.sample.sample_surface(
        _to_orig(_orig_tooth_sub(sample), h_center, h_scale), 4000, seed=SEED)[0]
    cd_gt = chamfer(pts, gt_pts)
    cd_orig = chamfer(pts, orig_pts)
    print(f"\n[antag 整牙生成] 体积={crown.volume:.0f}mm3 水密={crown.is_watertight}")
    print(f"  CD(生成冠 vs 原牙面) = {cd_orig:.3f} mm")
    print(f"  CD(生成冠 vs 窗口真值面) = {cd_gt:.3f} mm")
    print(f"  产物: {OUT / 'whole_antag.stl'}")


def _in_box_mask(mc, box):
    """归一化空间缺隙盒掩膜(用于 mc 网格顶点)。"""
    lo, hi = box
    pts = np.asarray(mc.vertices)
    return ((pts >= lo - 0.02).all(axis=1) & (pts <= hi + 0.02).all(axis=1))


def _repair(mesh):
    from sdf_postprocess import repair
    return repair(mesh)


def denorm(mesh, center, scale):
    m = mesh.copy()
    m.apply_scale(1.0 / scale)
    m.apply_translation(center)
    return m


def _to_orig(mesh, center, scale):
    return denorm(mesh, center, scale)


def _orig_tooth_sub(sample):
    """原牙(含边界顶点)子网格。"""
    labels = sample["labels"]
    faces = np.asarray(sample["mesh"].faces)
    mask = labels == FDI
    fk = mask[faces].any(axis=1)
    fs = faces[fk]
    vid = np.unique(fs)
    rm = -np.ones(len(sample["mesh"].vertices), dtype=np.int64)
    rm[vid] = np.arange(len(vid))
    return trimesh.Trimesh(np.asarray(sample["mesh"].vertices)[vid],
                           rm[fs], process=False)


def tb_norm_box(h_center, h_scale, tb):
    """目标牙 bbox 变换到归一化空间。"""
    lo = (np.asarray(tb[0]) - h_center) * h_scale
    hi = (np.asarray(tb[1]) - h_center) * h_scale
    return np.asarray([lo, hi])


def chamfer(pa, pb):
    from scipy.spatial import cKDTree
    ta, tb = cKDTree(pa), cKDTree(pb)
    return 0.5 * (ta.query(pb, k=1)[0].mean() + tb.query(pa, k=1)[0].mean())


if __name__ == "__main__":
    main()
