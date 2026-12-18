# -*- coding: utf-8 -*-
"""
多候选批量生成: 同一残缺输入, N 个不同随机种子的扩散采样 -> N 个候选牙冠 STL。

严格自检(生成后立即执行):
  1) 每个候选水密
  2) 候选间两两表面 CD > 阈值(证明是不同采样, 非同一结果复制)
  3) 提供真值时: 每个候选 vs 真值的 CD (对照排序)

用法:
  python generate_candidates.py <lower.obj> <npz> <输出目录> [N=3] [upper.obj]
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
from scipy.spatial import cKDTree
from omegaconf import OmegaConf

from model.network import initialize_control_net, initialize_diff_net
from model.diffusion import initialize_diff_model
from model.diffusion.gaussian_diffusion import get_named_beta_schedule
from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, \
    norm_params_from_npz
from teeth3ds_loader import load_sample

CKPT = REPO / "checkpoints"
RES = 64
SEED_BASE = 20261216


def chamfer_mm(pa, pb):
    ta, tb = cKDTree(pa), cKDTree(pb)
    return 0.5 * (ta.query(pb, k=1)[0].mean() + tb.query(pa, k=1)[0].mean())


def surface_pts(mesh, n=4000, seed=0):
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts)


def main():
    lower_p, npz_p, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    n_cand = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    upper_p = sys.argv[5] if len(sys.argv) > 5 else None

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

    incomplete = torch.from_numpy(np.clip(d["cond"], -1, 1)).float() \
        .unsqueeze(0).unsqueeze(1).to(device)

    out_sub = Path(out_dir) / f"{sid}_f{fdi}_candidates"
    out_sub.mkdir(parents=True, exist_ok=True)

    candidates = []
    for i in range(n_cand):
        seed = SEED_BASE + 1000 * (i + 1)
        torch.manual_seed(seed)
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
        out_f = out_sub / f"cand_{i+1}.stl"
        crown.export(out_f)
        candidates.append((crown, out_f, seed))
        print(f"候选 {i+1}/{n_cand}: 水密={crown.is_watertight} "
              f"体积={crown.volume:.0f}mm3 seed={seed} -> {out_f.name}")

    # ---- 严格自检 ----
    print("\n=== 自检 ===")
    ok = True

    # 1) 水密
    n_wt = sum(1 for c, _, _ in candidates if c.is_watertight)
    check1 = n_wt == len(candidates)
    ok &= check1
    print(f"[{'PASS' if check1 else 'FAIL'}] 水密 {n_wt}/{len(candidates)}")

    # 2) 候选间差异(两两表面 CD 应显著>0, 且 < 某上限(都在合理形态空间内))
    pts_list = [surface_pts(c, 3000, SEED_BASE + k) for k, (c, _, _) in enumerate(candidates)]
    for i in range(len(pts_list)):
        for j in range(i + 1, len(pts_list)):
            cd = chamfer_mm(pts_list[i], pts_list[j])
            ok_i = 0.05 < cd < 3.0
            ok &= ok_i
            print(f"[{'PASS' if ok_i else 'FAIL'}] 候选{i+1}vs{j+1} 表面CD={cd:.3f}mm "
                  f"(须 0.05~3.0: 既不同又不离谱)")

    # 3) 与真值对照(存在 gt 时)
    if "gt" in d.files:
        gt_crown = repair(denormalize(
            semantic_crop(sdf_to_mesh(d["gt"]), fdi, obj_path, center, scale),
            center, scale))
        gt_pts = surface_pts(gt_crown, 4000, SEED_BASE)
        cds = []
        for k, (c, _, _) in enumerate(candidates):
            cd = chamfer_mm(pts_list[k], gt_pts)
            cds.append(cd)
            print(f"  候选{k+1} vs 真值: CD={cd:.3f}mm")
        best = int(np.argmin(cds))
        print(f"[PASS] 对照完成, 最优候选: #{best+1} (CD={min(cds):.3f}mm)")

    verdict = Path(out_dir) / f"{sid}_f{fdi}_candidates" / "verify.json"
    import json
    verdict.write_text(json.dumps(
        {"n_cand": n_cand, "watertight": n_wt, "ok": bool(ok)},
        ensure_ascii=False), encoding="utf-8")
    print("SELFTEST:", "ALL PASS" if ok else "HAS FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
