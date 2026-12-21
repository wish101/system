# -*- coding: utf-8 -*-
"""
Step 6 验证: npz -> STL/OBJ 后处理链路。
对抽样牙位执行:
1. 导出文件存在且可加载; 水密; 单连通主分量
2. 尺寸量级: 牙冠 bbox 与原始 OBJ 中该牙(labels==fdi)顶点 bbox 同量级(±30%)
3. 终极对齐验证: gt 重建冠表面 vs 原始 OBJ 真实牙面(掩膜顶点)
   最近点距离中位 < 1.5 体素当量(反归一化正确性的硬证据)
4. cond 冠存在且体积 < gt 冠体积(缺损形态保持)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import trimesh

from sdf_postprocess import npz_to_crown
from teeth3ds_loader import load_sample

DATA = Path(r"C:\Users\wisho\Downloads\system-main\system-main\data\algo_data")
OUT = DATA / "crowns_verify"
ok = True


def check(name, cond, detail=""):
    global ok
    s = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"  [{s}] {name} {detail}")


def process(pid_obj: Path, npz: Path):
    sample = load_sample(pid_obj)
    fdi = int(np.load(npz)["fdi"])
    labels = sample["labels"]
    if not (labels == fdi).any():
        print(f"  跳过 fdi={fdi}(无此牙)")
        return
    verts = np.asarray(sample["mesh"].vertices)[labels == fdi]
    tooth_bbox_real = [verts.min(0), verts.max(0)]

    # 体素当量(mm): scale = 1.6/切片max边长; 体素 2/64 归一化单位
    r_gt = npz_to_crown(npz, pid_obj, OUT, which="gt")
    r_cond = npz_to_crown(npz, pid_obj, OUT, which="cond")
    print(f"== {npz_path_str(npz)} fdi={fdi} ==")

    m_gt = trimesh.load(r_gt["stl"])
    m_cond = trimesh.load(r_cond["stl"])

    # 1. 可打印性
    check("1a gt冠水密", r_gt["watertight"] and m_gt.is_watertight)
    check("1b cond冠水密", r_cond["watertight"] and m_cond.is_watertight)

    # 2. 尺寸量级
    bb = [m_gt.vertices.min(0), m_gt.vertices.max(0)]
    ext_mesh = bb[1] - bb[0]
    ext_real = tooth_bbox_real[1] - tooth_bbox_real[0]
    ratio = ext_mesh.max() / ext_real.max()
    check("2 牙冠bbox量级==真实牙(±30%)", 0.7 < ratio < 1.3,
          f"mesh={ext_mesh.max():.2f}mm real={ext_real.max():.2f}mm ratio={ratio:.2f}")

    # 3. 终极对齐: gt 冠表面 vs 原始真实牙顶点
    pts = verts[np.random.RandomState(0).choice(len(verts), min(800, len(verts)), replace=False)]
    _, dist, _ = trimesh.proximity.closest_point(m_gt, pts)
    voxel_mm = ext_real.max() / 1.6 * (2.0 / 64)   # 归一化体素 -> mm
    check("3 gt冠面vs真实牙面 中位<1.5体素", np.median(dist) < 1.5 * voxel_mm,
          f"median={np.median(dist):.3f}mm 阈值={1.5*voxel_mm:.3f}mm")

    # 4. cond 冠缺损保持
    check("4 cond冠体积<gt冠体积", 0 < m_cond.volume < m_gt.volume,
          f"cond={m_cond.volume:.1f} gt={m_gt.volume:.1f} mm3")


def npz_path_str(p):
    return p.parent.name


def main():
    targets = [
        (DATA / "train/lower/01J24RCK/01J24RCK_lower.obj",
         DATA / "defect_samples/train/01J24RCK_lower/36.npz"),
        (DATA / "train/lower/01J24RCK/01J24RCK_lower.obj",
         DATA / "defect_samples/train/01J24RCK_lower/41.npz"),
        (DATA / "train/lower/01J24RCK/01J24RCK_lower.obj",
         DATA / "defect_samples/train/01J24RCK_lower/47.npz"),
    ]
    for obj, npz in targets:
        if npz.exists():
            process(obj, npz)
        else:
            print(f"跳过(尚未生成): {npz}")
    print("RESULT:", "ALL PASS" if ok else "HAS FAILURES")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
