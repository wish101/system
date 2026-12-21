# -*- coding: utf-8 -*-
"""
把课程项目的 npz 缺损样本导出为 ToothCraft train.py 期望的训练目录布局。

teethloader.get_paths 规则（dataset/teethloader.py:68）:
    incomplete/<name>.npy          e.g. demo_C3TQ47Z0_lower_36.npy
    gt/<前段>_gt_<fdi>.npy         e.g. demo_C3TQ47Z0_lower_gt_36.npy
    bounds/<前段>_b_<fdi>.npy      e.g. demo_C3TQ47Z0_lower_b_36.npy

 ToothCraft 配置 data.data_dir = ['data/']，故输出到 <toothcraft>/data/{train,val}/。

用法:
    python export_for_training.py <npz根目录> <toothcraft_data目录> [train比例]
"""
import os
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import shutil
import numpy as np


def export_split(npz_files, dst_root, tok="demo"):
    for sub in ("incomplete", "gt", "bounds"):
        (dst_root / sub).mkdir(parents=True, exist_ok=True)

    n = 0
    for npz in npz_files:
        d = np.load(npz)
        fdi = int(d["fdi"])
        # name 以 _<fdi> 结尾, get_fdi_label 才能解析出牙位
        prefix = f"{tok}_{npz.parent.name}"
        inc_name = f"{prefix}_{fdi}.npy"
        gt_name = f"{prefix}_gt_{fdi}.npy"
        b_name = f"{prefix}_b_{fdi}.npy"
        np.save(dst_root / "incomplete" / inc_name, np.asarray(d["cond"], dtype=np.float32))
        np.save(dst_root / "gt" / gt_name, np.asarray(d["gt"], dtype=np.float32))
        np.save(dst_root / "bounds" / b_name, np.asarray(d["bounds"], dtype=np.float32))
        n += 1
    return n


def main():
    src = Path(sys.argv[1])
    tc_data = Path(sys.argv[2])
    train_ratio = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8

    npz_files = sorted(src.rglob("*.npz"))
    assert npz_files, f"未找到 npz: {src}"
    # 患者级划分：按父目录（患者）分组，避免同一患者 train/val 泄漏
    by_patient = {}
    for p in npz_files:
        by_patient.setdefault(p.parent.name, []).append(p)
    patients = sorted(by_patient)
    n_train = max(1, int(len(patients) * train_ratio))
    train_p = [p for pat in patients[:n_train] for p in by_patient[pat]]
    val_p = [p for pat in patients[n_train:] for p in by_patient[pat]]
    if not val_p:  # 样本太少时，val 复用 train 的一个样本（演示用）
        val_p = train_p[:1]

    n_tr = export_split(train_p, tc_data / "train")
    n_va = export_split(val_p, tc_data / "val")
    print(f"train: {n_tr} 个样本 -> {tc_data / 'train'}")
    print(f"val:   {n_va} 个样本 -> {tc_data / 'val'}")
    print("目录结构:")
    for sub in ("incomplete", "gt", "bounds"):
        print(f"  train/{sub}: {len(list((tc_data / 'train' / sub).glob('*.npy')))}")
        print(f"  val/{sub}:   {len(list((tc_data / 'val' / sub).glob('*.npy')))}")


if __name__ == "__main__":
    main()
