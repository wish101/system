# -*- coding: utf-8 -*-
"""
三态产出: 从 val 缺损样本生成 残缺态/复原态/原牙态 三个 STL + 定量评价。
用法:
  python produce_three_states.py <npz路径> <输出目录>
产出:
  <输出目录>/1_defect.stl   残缺态(缺损输入冠)
  <输出目录>/2_restored.stl AI 复原冠
  <输出目录>/3_original.stl 原牙真值冠
  <输出目录>/metrics.json   定量指标
"""
import os
import sys
from pathlib import Path

REPO = Path(r"E:\数据\模型\VISAPP_ToothCraft")
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import json
import numpy as np
import torch
import trimesh
import skimage.measure
from scipy.spatial import cKDTree
from omegaconf import OmegaConf

from model.network import initialize_control_net, initialize_diff_net
from model.diffusion import initialize_diff_model
from model.diffusion.gaussian_diffusion import get_named_beta_schedule
from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, \
    norm_params_from_npz
from teeth3ds_loader import load_sample
from common import coord_to_idx

CKPT = REPO / "checkpoints"
RES = 64
SEED = 20261218


def mc_to_crown(sdf, fdi, obj_path, h_center, h_scale, extra_scale=1.0):
    mc_v, mc_f, _, _ = skimage.measure.marching_cubes(np.clip(sdf, -1, 1), level=0.0)
    mc = trimesh.Trimesh((mc_v + 0.5) / RES * 2 - 1, mc_f, process=False)
    crown_norm = semantic_crop(mc, fdi, obj_path, h_center, h_scale)
    crown = repair(denormalize(crown_norm, h_center, h_scale * extra_scale))
    return crown


def chamfer(pa, pb):
    ta, tb = cKDTree(pa), cKDTree(pb)
    return 0.5 * (ta.query(pb, k=1)[0].mean() + tb.query(pa, k=1)[0].mean())


def main():
    npz_p = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(REPO / "configs/test/test_cfg.yaml")
    cfg2 = OmegaConf.load(REPO / "configs/test/test_normal.yaml")
    cfg = OmegaConf.merge(cfg, cfg2)
    cfg.net.unet_activation = "SiLU"
    device = torch.device("cuda")
    torch.manual_seed(SEED)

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

    d = np.load(npz_p)
    fdi, bounds = int(d["fdi"]), np.asarray(d["bounds"])
    sid = npz_p.parent.name
    lower_p = Path(r"E:\数据\算法\data\val") / \
        ("lower" if "_lower" in sid else "upper") / \
        sid.split("_")[0] / (sid + ".obj")
    h_center, h_scale = norm_params_from_npz(npz_p, lower_p)
    sample = load_sample(lower_p)

    cond_sdf = np.clip(d["cond"], -1, 1)
    gt_sdf = np.clip(d["gt"], -1, 1)

    # 三态
    crown_defect = mc_to_crown(cond_sdf, fdi, lower_p, h_center, h_scale)
    crown_defect.export(out_dir / "1_defect.stl")

    torch.manual_seed(SEED)
    cond_t = torch.from_numpy(cond_sdf).float().unsqueeze(0).unsqueeze(1).to(device)
    kwargs = {"y": None, "antag": None, "noise_save_path": None, "hint": cond_t}
    with torch.no_grad():
        gen = diffusion.p_sample_loop(
            model=diff_model, control_model=control_model,
            shape=[1, 1, RES, RES, RES], device=device,
            progress=True, noise=None, clip_denoised=False,
            model_kwargs=kwargs).detach().cpu().numpy()[0, 0]
    crown_restored = mc_to_crown(gen, fdi, lower_p, h_center, h_scale)
    crown_restored.export(out_dir / "2_restored.stl")

    crown_orig = mc_to_crown(gt_sdf, fdi, lower_p, h_center, h_scale)
    crown_orig.export(out_dir / "3_original.stl")

    # ---- 定量评价 ----
    pts_r = trimesh.sample.sample_surface(crown_restored, 4000, seed=SEED)[0]
    pts_d = trimesh.sample.sample_surface(crown_defect, 4000, seed=SEED)[0]
    pts_o = trimesh.sample.sample_surface(crown_orig, 4000, seed=SEED)[0]
    cd_r = chamfer(pts_r, pts_o)
    cd_d = chamfer(pts_d, pts_o)

    # masked IoU(体素, 缺口目标牙 bbox)
    il = np.floor(coord_to_idx(bounds[0], RES) - 3).astype(int).clip(0, RES - 1)
    ih = np.ceil(coord_to_idx(bounds[1], RES) + 3).astype(int).clip(0, RES - 1)
    m = np.zeros((RES,) * 3, dtype=bool)
    m[il[0]:ih[0] + 1, il[1]:ih[1] + 1, il[2]:ih[2] + 1] = True
    ai, bi = (gen < 0) & m, (gt_sdf < 0) & m
    iou = float((ai & bi).sum() / max((ai | bi).sum(), 1))

    metrics = {
        "sample": sid, "fdi": fdi,
        "cd_restored_vs_original_mm": round(cd_r, 3),
        "cd_defect_vs_original_mm": round(cd_d, 3),
        "masked_iou_restored": round(iou, 3),
        "volumes_mm3": {"defect": round(crown_defect.volume),
                        "restored": round(crown_restored.volume),
                        "original": round(crown_orig.volume)},
        "watertight": {"defect": crown_defect.is_watertight,
                       "restored": crown_restored.is_watertight,
                       "original": crown_orig.is_watertight},
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
