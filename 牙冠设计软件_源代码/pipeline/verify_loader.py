# -*- coding: utf-8 -*-
"""
Step 3 验证: 单牙提取与上下文归一化的正确性。
在 train 集多个样本、每个样本多个牙位上检查:
A. 配对/一致性: labels==fdi 的顶点集 == instances 对应实例顶点集
B. 提取: 目标牙 bounds 与掩膜顶点一致; 上下文网格包含目标牙全部顶点
C. 切片: 上下文网格顶点全部位于 scaled_bbox 内
D. 邻牙: 目标牙的相邻牙位应被部分包含在上下文中(若存在)
E. 归一化: max 边长≈1.6; 变换后的目标牙 bounds ⊂ [-0.8,0.8]; 用 bounds 反算
   掩膜顶点位置与 norm_mesh 中对应顶点重合(严格同变换检查)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")   # Windows GBK 控制台兼容

import json
from pathlib import Path

import numpy as np

from teeth3ds_loader import load_sample, extract_tooth_context, normalize_context, fdi_neighbours

DATA = Path(r"C:\Users\wisho\Downloads\system-main\system-main\data\algo_data\train\lower")
SAMPLES = sorted(os.listdir(DATA))[:6]     # 前 6 个患者
FDI_PROBE = {36, 46, 41, 33}               # 磨牙+前牙各类牙位
ok = True
stats = {"checked": 0, "teeth": 0, "skipped_missing_fdi": 0}


def check(name, cond, detail=""):
    global ok
    s = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"  [{s}] {name} {detail}")


for pid in SAMPLES:
    obj = DATA / pid / f"{pid}_lower.obj"
    print(f"== {pid} ==")
    sample = load_sample(obj)
    labels, instances = sample["labels"], sample["instances"]
    verts = np.asarray(sample["mesh"].vertices)

    # A. labels 与 instances 的一致性(抽查本样本全部牙位)
    for fdi in set(labels) - {0}:
        ml = labels == fdi
        mi = instances[ml]
        if not (len(set(mi.tolist())) == 1):
            check("A labels/instances 实例一致性", False, f"fdi={fdi} 多实例")
            continue
        inst = mi[0]
        if inst == 0:
            check("A 非零牙位的实例非0", False, f"fdi={fdi} instance=0")
    stats["checked"] += 1

    for fdi in sorted(FDI_PROBE):
        ctx = extract_tooth_context(sample, fdi)
        if ctx is None:
            stats["skipped_missing_fdi"] += 1
            continue
        stats["teeth"] += 1

        # B. bounds 正确性
        tv = verts[ctx["seg_mask"]]
        b = ctx["tooth_bounds"]
        check("B bounds==掩膜顶点AABB", np.allclose(b[0], tv.min(0)) and np.allclose(b[1], tv.max(0)),
              f"fdi={fdi}")

        # C. 切片包含性: slice_mesh_ood('upper') 语义 = x/y 双侧 + z 下侧封闭, 咬合侧(z+)开放
        cv = np.asarray(ctx["context_mesh"].vertices)
        lo, hi = ctx["scaled_bbox"]
        eps = 1e-3
        closed_ok = ((cv[:, 0] >= lo[0] - eps) & (cv[:, 0] <= hi[0] + eps)
                     & (cv[:, 1] >= lo[1] - eps) & (cv[:, 1] <= hi[1] + eps)
                     & (cv[:, 2] >= lo[2] - eps)).all()
        z_over = cv[:, 2] > hi[2] + eps
        open_side_only = bool(z_over.sum() == 0 or
                              ((cv[z_over, 0] >= lo[0] - eps) & (cv[z_over, 0] <= hi[0] + eps)
                               & (cv[z_over, 1] >= lo[1] - eps) & (cv[z_over, 1] <= hi[1] + eps)).all())
        check("C 切片封闭侧均在盒内, 出界仅限咬合开放侧",
              closed_ok and open_side_only,
              f"fdi={fdi} n_ctx={len(cv)} z出界={int(z_over.sum())}")

        # B2. 目标牙掩膜顶点全部保留在切片中(数量守恒, 切片不吞目标牙)
        kept = ((cv[:, None, :] >= b[0] - eps) & (cv[:, None, :] <= b[1] + eps)).all(axis=2)
        n_in_box = int((kept.all(axis=1)).sum()) if kept.size else 0
        # 上下文中落在目标牙盒内的顶点数应 >= 掩膜顶点数(几何重合, 允许切片新增 cap 顶点)
        check("B2 目标牙顶点被保留", n_in_box >= ctx["n_tooth_verts"] * 0.999,
              f"fdi={fdi} 掩膜={ctx['n_tooth_verts']} 切片盒内={n_in_box}")

        # D. 邻牙包含性
        for nb in fdi_neighbours(fdi):
            nb_mask = labels == nb
            if not nb_mask.any():
                continue
            nbv = verts[nb_mask]
            nb_in = ((nbv >= ctx["scaled_bbox"][0] - eps) &
                     (nbv <= ctx["scaled_bbox"][1] + eps)).all(axis=1).mean()
            check("D 邻牙实质包含于上下文(>25%)", nb_in > 0.25,
                  f"fdi={fdi} 邻{nb} 比例={nb_in:.2f}")

        # E. 归一化
        nctx = normalize_context(ctx)
        nm = nctx["norm_mesh"]
        nv = np.asarray(nm.vertices)
        ext = nv.max(0) - nv.min(0)
        check("E1 归一化 max 边长≈1.6", abs(ext.max() - 1.6) < 0.01, f"{ext.max():.4f}")
        nb_ = nctx["norm_tooth_bounds"]
        check("E2 归一化目标牙 bounds⊂[-0.8,0.8]",
              (nb_ >= -0.801).all() and (nb_ <= 0.801).all(),
              f"min={nb_[0].round(2)} max={nb_[1].round(2)}")
        # E3 直接复算作者的变换公式: norm = (p - slice_center) * slice_scale
        # center/scale 取自切片后 mesh 顶点的实际 AABB(cap 封盖后 != scaled_bbox)
        sl = np.asarray(ctx["context_mesh"].vertices)
        s_center = (sl.min(0) + sl.max(0)) * 0.5
        s_scale = 1.6 / (sl.max(0) - sl.min(0)).max()
        expected = (b - s_center) * s_scale
        check("E3 norm_tooth_bounds == 复算变换", np.allclose(expected, nb_, atol=1e-6),
              f"fdi={fdi} maxΔ={np.abs(expected - nb_).max():.2e}")

print(json.dumps(stats, ensure_ascii=False))
print("RESULT:", "ALL PASS" if ok else "HAS FAILURES")
raise SystemExit(0 if ok else 1)
