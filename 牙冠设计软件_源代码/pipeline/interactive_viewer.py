# -*- coding: utf-8 -*-
"""
交互式牙冠查看器(任务书: 三维观察/候选切换/参数调整/导出)。

流程:
  1) 启动时对指定 npz 做 N 次扩散采样(候选), 语义裁剪后全部装入场景
  2) 弹出 3D 窗口: 牙弓+对颌+真值+N 个候选, 可自由旋转缩放
  3) 键盘实时操作:
     1/2/3     切换候选冠显示
     t         真值冠 显隐切换
     y         对颌 显隐切换
     方向键     当前候选冠 XY 平移(咬合微调)
     Prior/Next(PageUp/Down) 当前候选冠 Z 平移
     +/-       当前候选冠 缩放
     s         导出当前候选 STL
     q         退出

用法:
    python interactive_viewer.py <lower.obj> <npz路径> [候选数N=3] [upper.obj]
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

from model.network import initialize_control_net, initialize_diff_net
from model.diffusion import initialize_diff_model
from model.diffusion.gaussian_diffusion import get_named_beta_schedule
from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, \
    norm_params_from_npz
from teeth3ds_loader import load_sample

CKPT = REPO / "checkpoints"
RES = 64
MIRROR = {11: 0, 21: 0, 12: 1, 22: 1, 13: 2, 23: 2, 14: 3, 24: 3,
          15: 4, 25: 4, 16: 5, 26: 5, 17: 6, 27: 6, 18: 7, 28: 7,
          31: 8, 41: 8, 32: 9, 42: 9, 33: 10, 43: 10, 34: 11, 44: 11,
          35: 12, 45: 12, 36: 13, 46: 13, 37: 14, 47: 14, 38: 15, 48: 15}


def to_pv(m: trimesh.Trimesh) -> pv.PolyData:
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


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

    # ---- 生成 N 个候选 ----
    npz_p = Path(npz_p)
    d = np.load(npz_p)
    fdi, bounds = int(d["fdi"]), np.asarray(d["bounds"])
    obj_path = Path(lower_p).parent / (Path(lower_p).stem + ".obj")
    center, scale = norm_params_from_npz(npz_p, obj_path)
    sample = load_sample(obj_path)
    sid = sample["sample_id"]

    incomplete = torch.from_numpy(np.clip(d["cond"], -1, 1)).float() \
        .unsqueeze(0).unsqueeze(1).to(device)
    label = MIRROR.get(fdi, -1)
    candidates = []
    for i in range(n_cand):
        torch.manual_seed(cfg.misc.seed + 100 * (i + 1))
        kwargs = {"y": None,
                  "antag": None, "noise_save_path": None, "hint": incomplete}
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
        print(f"候选 {i+1}/{n_cand} 完成 (体积 {crown.volume:.0f}mm3)")

    # ---- 场景 ----
    pl = pv.Plotter(window_size=(1700, 950))
    pl.add_mesh(to_pv(sample["mesh"]), color="gainsboro", smooth_shading=True)
    if upper_p:
        upper = trimesh.load(upper_p)
        overlap = upper.bounds[1][2] - sample["mesh"].bounds[0][2]
        if overlap > 2.0:
            upper.apply_translation([0, 0, overlap])
        pl.add_mesh(to_pv(upper), color="white", opacity=0.3, smooth_shading=True)

    # 真值冠(同牙位)
    if "gt" in d.files:
        gt_mesh = repair(denormalize(
            semantic_crop(sdf_to_mesh(d["gt"]), fdi, obj_path, center, scale),
            center, scale))
        gt_actor = pl.add_mesh(to_pv(gt_mesh), color="royalblue", opacity=0.45,
                               smooth_shading=True)
    else:
        gt_actor = pl.add_mesh(to_pv(candidates[0]), opacity=0.0)

    # 候选 actors
    cand_actors, offsets = [], []
    for c in candidates:
        a = pl.add_mesh(to_pv(c), color="mediumseagreen", smooth_shading=True,
                        specular=0.4)
        cand_actors.append(a)
        offsets.append(np.zeros(3))

    state = {"cur": 0, "show_gt": True}

    focus = np.asarray(candidates[0].centroid)

    def refresh():
        for j, a in enumerate(cand_actors):
            a.SetVisibility(j == state["cur"])
        gt_actor.SetVisibility(state["show_gt"])
        pl.render()

    def move(dx=0.0, dy=0.0, dz=0.0):
        offsets[state["cur"]] += np.array([dx, dy, dz])
        cand_actors[state["cur"]].SetPosition(offsets[state["cur"]])
        pl.render()

    def export_cur():
        out = Path(lower_p).parent / f"{sid}_f{fdi}_cand{state['cur']+1}.stl"
        m = candidates[state["cur"]].copy()
        m.apply_translation(offsets[state["cur"]])
        m.export(out)
        print(f"已导出: {out}")

    for k, fn in [("1", lambda: (state.update(cur=0), refresh())),
                  ("2", lambda: (state.update(cur=1), refresh())) if n_cand > 1 else None,
                  ("3", lambda: (state.update(cur=2), refresh())) if n_cand > 2 else None,
                  ("t", lambda: (state.update(show_gt=not state["show_gt"]), refresh())),
                  ("Left", lambda: move(-0.1, 0, 0)), ("Right", lambda: move(0.1, 0, 0)),
                  ("Up", lambda: move(0, 0.1, 0)), ("Down", lambda: move(0, -0.1, 0)),
                  ("Prior", lambda: move(0, 0, 0.1)), ("Next", lambda: move(0, 0, -0.1)),
                  ("s", export_cur)]:
        if fn is not None:
            pl.add_key_event(k, fn)

    pl.camera.focal_point = focus
    pl.camera.position = focus + np.array([2.2, -2.2, 1.8]) * float(
        (candidates[0].bounds[1] - candidates[0].bounds[0]).max())
    pl.camera.up = (0, 1, 0)
    pl.camera.zoom(1.6)
    pl.add_text(
        f"候选: 按 1/{'2/' if n_cand>1 else ''}{'3 ' if n_cand>2 else ''}切换"
        f" | t=真值显隐 | 方向键/PageUp/Down=平移 | s=导出STL | 鼠标左键=旋转",
        font_size=11)
    refresh()   # 初始只显示候选1
    pl.show(interactive=True)


if __name__ == "__main__":
    main()
