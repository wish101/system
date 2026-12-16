# -*- coding: utf-8 -*-
"""
Step 7a: 把我们的 npz 导出为 ToothCraft test.py 期望的目录布局。
命名规则(来自 teethloader.get_paths):
    incomplete/<tok>_<sid>_<fdi>.npy
    gt/<tok>_<sid>_gt_<fdi>.npy
    bounds/<tok>_<sid>_b_<fdi>.npy
用法: python export_for_inference.py <npz目录> <输出目录> [最大样本数]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    max_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    tok = "infer"

    for sub in ("incomplete", "gt", "bounds"):
        (dst / sub).mkdir(parents=True, exist_ok=True)

    npz_list = sorted(src.rglob("*.npz"))
    seen_samples, n_exported = set(), 0
    for npz in npz_list:
        sid = npz.parent.name
        if sid in seen_samples:
            continue
        seen_samples.add(sid)
        d = np.load(npz)
        # 该样本全部牙位
        for npz_i in sorted((npz.parent).glob("*.npz")):
            di = np.load(npz_i)
            fdi = int(di["fdi"])
            name = f"{tok}_{sid}_{fdi}.npy"
            np.save(dst / "incomplete" / name, di["cond"].astype(np.float32))
            np.save(dst / "gt" / f"{tok}_{sid}_gt_{fdi}.npy", di["gt"].astype(np.float32))
            np.save(dst / "bounds" / f"{tok}_{sid}_b_{fdi}.npy",
                    np.asarray(di["bounds"], dtype=np.float32))
        n_exported += 1
        if n_exported >= max_samples:
            break
    print(f"导出 {n_exported} 个样本 -> {dst}")
    for sub in ("incomplete", "gt", "bounds"):
        n = len(os.listdir(dst / sub))
        print(f"  {sub}: {n} 个文件")


if __name__ == "__main__":
    main()
