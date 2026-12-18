# -*- coding: utf-8 -*-
"""
标准牙冠库构建: 从 val 集真值 SDF 批量语义裁剪单牙冠, 按 FDI 牙位组织。
每牙位取 N 例(水密的), 形态为真实扫描形态。库用于模板匹配路线。

产出: data/tooth_library/<FDI>/<sid>_f<FDI>.stl
验证: 全部水密; 每 FDI 数量; 体积分布(每牙位中位数±范围)报告。

用法: python build_tooth_library.py [每牙位数N=6]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import trimesh

from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, \
    norm_params_from_npz
from teeth3ds_loader import load_sample

VAL_NPZ = Path(r"E:\数据\算法\data\defect_samples\val")
VAL_OBJ = Path(r"E:\数据\算法\data\val")
OUT = Path(r"E:\数据\算法\data\tooth_library")


def main():
    per_fdi = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    npz_list = sorted(VAL_NPZ.rglob("*.npz"))
    print(f"val npz 总数: {len(npz_list)}, 每牙位目标 {per_fdi} 例")

    fdi_done: dict[int, int] = {}
    n_ok, n_fail_watertight, n_fail_other = 0, 0, 0
    vols: dict[int, list] = {}

    for npz in npz_list:
        d = np.load(npz)
        fdi, bounds = int(d["fdi"]), np.asarray(d["bounds"])
        if fdi_done.get(fdi, 0) >= per_fdi:
            continue
        sid = npz.parent.name
        jaw = "lower" if "_lower" in sid else "upper"
        obj = VAL_OBJ / jaw / sid.split("_")[0] / (sid + ".obj")
        if not obj.exists():
            continue
        try:
            center, scale = norm_params_from_npz(npz, obj)
            mesh = sdf_to_mesh(d["gt"])
            crown_norm = semantic_crop(mesh, fdi, obj, center, scale)
            crown = repair(denormalize(crown_norm, center, scale))
        except Exception as e:
            n_fail_other += 1
            continue
        if not (crown.is_watertight and crown.volume > 20):
            n_fail_watertight += 1
            continue
        out_dir = OUT / str(fdi)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_f = out_dir / f"{sid}_f{fdi}.stl"
        crown.export(out_f)
        fdi_done[fdi] = fdi_done.get(fdi, 0) + 1
        vols.setdefault(fdi, []).append(crown.volume)
        n_ok += 1

    print(f"\n提取成功 {n_ok} 个 | 非水密丢弃 {n_fail_watertight} | 其它失败 {n_fail_other}")
    print(f"FDI 覆盖: {len(fdi_done)} 个牙位")
    for fdi in sorted(vols):
        v = vols[fdi]
        print(f"  FDI {fdi}: {len(v)} 例, 体积中位 {np.median(v):.0f}mm3 "
              f"范围 {min(v):.0f}~{max(v):.0f}")


if __name__ == "__main__":
    main()
