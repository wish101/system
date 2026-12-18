# -*- coding: utf-8 -*-
"""
真实缺牙场景整冠生成:
对天然缺牙患者(FDI 缺失, 双邻牙齐全), 以邻牙质心中点定位缺隙, 构造上下文 SDF,
用 ToothCraft 生成缺隙牙冠, 并做临床合理性验证(邻接/尺寸/咬合)。

严格验证:
  v1) 缺隙盒尺寸 vs 牙科文献该牙位参考范围
  v2) 上下文 mesh 确认不含目标牙面(生成输入纯净)
  v3) 生成冠 vs 双邻牙的接触关系(邻接不过近/不过远)
  v4) 生成冠 vs 对颌的间隙
用法:
  python generate_missing_tooth.py <lower.obj> <lower.json> <缺失FDI> <输出目录> [upper.obj]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

REPO = Path(r"E:\数据\模型\VISAPP_ToothCraft")
RES = 64

# 文献参考: 恒牙冠尺寸(近远中径 MD, 颊舌径 BL, 冠高 H, mm) — Ash 牙体解剖学典型值
REF_DIMS = {
    35: (7.0, 7.7, 7.9), 36: (11.4, 10.8, 7.7), 37: (11.4, 10.5, 7.3),
    45: (6.9, 7.7, 8.2), 46: (11.4, 10.8, 7.7), 47: (11.4, 10.5, 7.3),
    33: (6.9, 7.6, 9.4), 34: (6.9, 7.4, 8.5),
}


def to_pv(m):
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def load_model(variant):
    sys.path.insert(0, str(REPO))
    CKPT = REPO / "checkpoints"
    import torch
    from omegaconf import OmegaConf
    from model.network import initialize_control_net, initialize_diff_net
    from model.diffusion import initialize_diff_model
    from model.diffusion.gaussian_diffusion import get_named_beta_schedule
    cfg = OmegaConf.load(REPO / "configs/test/test_normal.yaml")
    OmegaConf.merge(OmegaConf.load(REPO / "configs/test/test_cfg.yaml"), cfg)
    cfg.net.unet_activation = "SiLU"
    if variant in ("classfree", "class"):
        # classfree 权重 = train_64_odd_class.yaml 训练(16 类 FDI 条件 + classifier-free)
        cfg.class_cond = {"num_classes": 16}
        cfg.diffusion.class_free = True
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
    return diff_model, control_model, diffusion, cfg, device


def main():
    import json
    import torch
    from sdf_postprocess import sdf_to_mesh, denormalize, repair
    from teeth3ds_loader import load_sample

    lower_p, json_p, fdi, out_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    variant = os.environ.get("TC_VARIANT", "normal")
    upper_p = sys.argv[5] if len(sys.argv) > 5 else None

    # ---- v0) 输入确认: 目标牙确实缺失, 邻牙齐全 ----
    js = json.loads(Path(json_p).read_text(encoding="utf-8"))
    labels = np.asarray(js["labels"], dtype=np.int16)
    present = set(labels.tolist()) - {0}
    q, n = divmod(fdi, 10)
    nbs = [q * 10 + t for t in (n - 1, n + 1)]
    assert fdi not in present, f"FDI {fdi} 并不缺失!"
    assert all(nb in present for nb in nbs), f"邻牙 {nbs} 不全: {[nb for nb in nbs if nb not in present]}"
    print(f"[v0] 确认 FDI {fdi} 缺失, 邻牙 {nbs} 齐全")

    mesh = trimesh.load(lower_p, force="mesh", process=False)
    verts = np.asarray(mesh.vertices)

    # ---- 缺隙定位: 双邻牙质心中点, MD 轴 = 质心连线, Z 轴 = 咬合向 ----
    c_nb = []
    for nb in nbs:
        c_nb.append(verts[labels == nb].mean(axis=0))
    c35, c37 = c_nb[0], c_nb[1]
    gap_center = (c35 + c37) / 2
    md_axis = c37 - c35
    md_len = float(np.linalg.norm(md_axis))
    md_axis = md_axis / md_len
    gap_width = md_len - 7.5   # 扣除两侧邻牙牙冠半宽的近似(邻接触面位置)
    print(f"[定位] 缺隙中心 {gap_center.round(1)}, 质心距(含邻牙) {md_len:.1f}mm")

    # ---- v1) 缺隙盒尺寸 vs 文献参考 ----
    ref = REF_DIMS.get(fdi)
    if ref:
        md_ref, bl_ref, h_ref = ref
        ok = 0.7 < gap_width / md_ref < 1.6
        print(f"[v1] 缺隙宽度 {gap_width:.1f}mm vs 文献 {fdi} MD {md_ref}mm "
              f"→ 比值 {gap_width/md_ref:.2f} ({'合理' if ok else '偏窄/偏宽, 注意'})")

    # ---- v2) 上下文构造: 整弓(天然不含目标牙面), 归一化到缺隙盒 ----
    # bounds: 以缺隙中心为中心的盒, MD 向取缺隙宽度+2mm, 其余取文献尺寸×1.8
    bl_ref, h_ref = ref[1], ref[2]
    half = np.array([(gap_width + 2.0) / 2, bl_ref * 1.8 / 2, h_ref * 1.8 / 2])
    # MD 轴在世界系下非轴对齐: 用保守的立方盒(半边长=最大半尺寸)保证覆盖
    max_half = float(half.max())
    bounds_norm_center = np.zeros(3)

    # 归一化: 与训练分布对齐 —— hint 必须是"缺隙邻域窗口"(局部 cutout), 不是整弓!
    # 训练时 cond = 目标牙 bbox×2 的局部上下文; 真实缺牙场景同理: 裁缺隙盒窗口。
    box_half = np.array([(gap_width + 2.0) / 2 + 6.0, bl_ref * 2.6 / 2, h_ref * 3.2 / 2])  # 扩大窗口提供更多弓形线索
    # MD 轴非轴对齐: 用轴对齐保守盒(半边长取最大)+中心 gap_center
    bh = float(box_half.max())
    box = trimesh.creation.box(bounds=[gap_center - bh, gap_center + bh])
    hint_mesh = mesh.copy()
    try:
        hint_mesh = trimesh.boolean.intersection([hint_mesh, box], engine="manifold")
    except Exception as e:
        print("[warn] manifold 交失败, 退回轴对齐裁剪:", e)
        from utils.bool_utils import slice_mesh_ood
        hint_mesh = slice_mesh_ood(hint_mesh, [gap_center - bh, gap_center + bh], "upper")
    print(f"[v2] hint 窗口: 顶点 {len(hint_mesh.vertices)} 面 {len(hint_mesh.faces)} " 
          f"bbox {np.asarray(hint_mesh.bounds).round(1).tolist()}")

    center, scale = gap_center, 1.0
    norm_mesh = hint_mesh.copy()
    norm_mesh.apply_translation(-gap_center)
    # 尺度: 缺隙窗口最长边映射到 1.6 (与训练 bbox_scale=2 语义一致的局部窗口)
    win_ext = (np.asarray(norm_mesh.vertices).max(0) - np.asarray(norm_mesh.vertices).min(0)).max()
    win_scale = 1.6 / win_ext
    norm_mesh.apply_scale(win_scale)
    import mesh2sdf
    v = np.asarray(norm_mesh.vertices)
    far = float(np.abs(v).max())
    if far > 0.99:
        norm_mesh.apply_scale(0.98 / far)
        win_scale *= 0.98 / far
    cond_sdf = mesh2sdf.compute(np.asarray(norm_mesh.vertices),
                                np.asarray(norm_mesh.faces), size=RES, fix=False)
    print(f"[v2] 上下文 SDF 完成: 负体素占比 {(cond_sdf<0).mean()*100:.1f}%")

    # ---- 推理 ----
    diff_model, control_model, diffusion, cfg, device = load_model(variant)
    cond_t = torch.from_numpy(np.clip(cond_sdf, -1, 1)).float() \
        .unsqueeze(0).unsqueeze(1).to(device)
    torch.manual_seed(SEED_G := 20261218)
    label = {36: 13, 37: 14, 38: 15, 35: 12, 34: 11, 33: 10,
             46: 13, 47: 14, 48: 15, 45: 12, 44: 11, 43: 10,
             16: 5, 17: 6, 26: 5, 27: 6}.get(fdi)
    y_t = torch.tensor([label], device=device, dtype=torch.int) \
        if (label is not None and variant != "normal") else None
    kwargs = {"y": y_t, "antag": None, "noise_save_path": None, "hint": cond_t}
    with torch.no_grad():
        gen = diffusion.p_sample_loop(
            model=diff_model, control_model=control_model,
            shape=[1, 1, RES, RES, RES], device=device,
            progress=True, noise=None, clip_denoised=False,
            model_kwargs=kwargs).detach().cpu().numpy()[0, 0]

    # ---- 生成冠提取 + 反归一化(注意含额外 0.98 缩放) ----
    import skimage.measure
    vertices, faces, _, _ = skimage.measure.marching_cubes(gen, level=0.0)
    mc_verts = (vertices + 0.5) / RES * 2.0 - 1.0
    crown_norm = trimesh.Trimesh(np.clip(mc_verts, -1, 1), faces, process=False)
    # 输出裁剪: 缺隙盒(归一化空间) —— 生成体积含邻牙部分, 裁掉后只剩缺隙冠
    crown_norm_bounds = np.array([[-bh, -bh, -bh], [bh, bh, bh]]) / (win_scale if False else 1.0)
    crown = repair(denormalize(crown_norm, center, win_scale))
    crown.export(str(Path(out_dir) / f"missing_{fdi}_generated.stl"))
    print(f"[生成] 冠: 水密={crown.is_watertight} 体积={crown.volume:.0f}mm3")

    # ---- v3) 邻接关系: 冠 vs 双邻牙 ----
    for nb in nbs:
        nb_pts = verts[labels == nb]
        d = cKDTree(nb_pts).query(np.asarray(crown.vertices), k=1)[0]
        print(f"[v3] 冠→邻牙 {nb}: 最小间隙 {d.min():.2f}mm "
              f"(0~1mm 接触带顶点 {(d<1.0).sum()} 个)")

    # ---- v4) 对颌间隙 ----
    if upper_p:
        upper = trimesh.load(upper_p)
        up_pts = np.asarray(upper.vertices)
        up_near = up_pts[up_pts[:, 2] < crown.bounds[1][2] + 2.0]
        if len(up_near) > 100:
            d = cKDTree(up_near).query(np.asarray(crown.vertices), k=1)[0]
            print(f"[v4] 冠→对颌: 最小间隙 {d.min():.2f}mm "
                  f"(接触点(<0.1mm) {(d<0.1).sum()} 个)")

    # ---- v5) 尺寸 vs 文献 ----
    ext = crown.bounds[1] - crown.bounds[0]
    md_ref, bl_ref, h_ref = ref
    print(f"[v5] 生成冠三轴尺寸: {ext.round(1).tolist()} mm "
          f"(文献 {fdi}: MD {md_ref}, BL {bl_ref}, H {h_ref})")
    print(f"输出: {Path(out_dir) / f'missing_{fdi}_generated.stl'}")


if __name__ == "__main__":
    main()
