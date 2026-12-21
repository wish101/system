# -*- coding: utf-8 -*-
"""
Step 1: 按 3DTeethSeg22 官方划分（患者级，零交叉）把 Teeth3DS 数据
以硬链接方式重组为 ToothCraft AugmentPipeline 期望的目录布局:

    算法/data/{train,val,test}/{lower,upper}/{患者编号}/{患者编号}_{颌}.obj|.json

train = public-training-set-1 (300 患者)
val   = public-training-set-2 (300 患者)
test  = private-testing-set   (300 患者)

用法:
    python step1_make_splits.py           # 建链接
    python step1_make_splits.py --verify  # 仅严格验证（不修改任何东西）
"""
import argparse
import json
import os
import sys
from pathlib import Path

DATA_ROOT = Path(r"C:\Users\wisho\Downloads\02_数据驱动的个性化牙冠智能设计系统"
                 r"\01Teeth3DS")
SPLIT_DIR = Path(r"C:\Users\wisho\Downloads\02_数据驱动的个性化牙冠智能设计系统"
                 r"\00原始压缩包及数据集划分说明\数据集划分"
                 r"\3DTeethSeg22_challenge_train_test_split")
OUT_ROOT = Path(r"C:\Users\wisho\Downloads\system-main\system-main\data\algo_data")

SET_MAP = {
    "train": "public-training-set-1.txt",
    "val": "public-training-set-2.txt",
    "test": "private-testing-set.txt",
}

EXPECTED_SCANS_PER_SET = 600   # 300 患者 × 上下颌


def read_split(name: str) -> dict[str, list[str]]:
    """读一个划分清单 -> {患者编号: [lower, upper]}，行格式必须是 患者_颌。"""
    path = SPLIT_DIR / SET_MAP[name]
    scans = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    patients: dict[str, list[str]] = {}
    for s in scans:
        patient, jaw = s.rsplit("_", 1)
        if jaw not in ("lower", "upper"):
            raise ValueError(f"清单行格式异常: {s}")
        patients.setdefault(patient, []).append(jaw)
    return patients


def build_links() -> dict:
    """为每个划分的每份扫描建立 obj+json 硬链接。返回统计。"""
    stats = {"linked": 0, "already": 0, "copied": 0, "errors": []}
    for set_name, patients in {k: read_split(k) for k in SET_MAP}.items():
        for patient, jaws in patients.items():
            for jaw in jaws:
                src_dir = DATA_ROOT / jaw / patient
                src_obj = src_dir / f"{patient}_{jaw}.obj"
                src_json = src_dir / f"{patient}_{jaw}.json"
                dst_dir = OUT_ROOT / set_name / jaw / patient
                dst_dir.mkdir(parents=True, exist_ok=True)
                for src in (src_obj, src_json):
                    dst = dst_dir / src.name
                    if not src.exists():
                        stats["errors"].append(f"missing src: {src}")
                        continue
                    if dst.exists():
                        stats["already"] += 1
                        continue
                    try:
                        os.link(src, dst)          # 同卷硬链接，零空间
                        stats["linked"] += 1
                    except OSError:
                        import shutil
                        shutil.copy2(src, dst)     # 跨卷/权限回退：真实复制
                        stats["copied"] += 1
    return stats


def verify() -> dict:
    """严格验证：划分质量 + 目录与清单逐项一致 + 硬链接指向同一文件。"""
    report: dict = {"pass": True, "failures": []}

    def fail(msg: str):
        report["pass"] = False
        report["failures"].append(msg)

    all_patients: dict[str, set] = {}
    # ---- 1. 划分本身：数量、零交叉 ----
    for set_name in SET_MAP:
        patients = read_split(set_name)
        pset = set(patients)
        all_patients[set_name] = pset
        n_scans = sum(len(v) for v in patients.values())
        if n_scans != EXPECTED_SCANS_PER_SET:
            fail(f"{set_name}: 扫描数 {n_scans} != {EXPECTED_SCANS_PER_SET}")
        for p, jaws in patients.items():
            if sorted(jaws) != ["lower", "upper"]:
                fail(f"{set_name}/{p}: 上下颌不全 {jaws}")
    names = list(all_patients)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = all_patients[names[i]] & all_patients[names[j]]
            if inter:
                fail(f"{names[i]} ∩ {names[j]} 患者交叉 {len(inter)} 例: {sorted(inter)[:5]}")

    # ---- 2. 目录内容与清单完全一致（不多、不少）----
    total_checked = 0
    for set_name in SET_MAP:
        patients = read_split(set_name)
        for patient, jaws in patients.items():
            for jaw in jaws:
                d = OUT_ROOT / set_name / jaw / patient
                src_obj = DATA_ROOT / jaw / patient / f"{patient}_{jaw}.obj"
                dst_obj = d / f"{patient}_{jaw}.obj"
                dst_json = d / f"{patient}_{jaw}.json"
                if not dst_obj.exists() or not dst_json.exists():
                    fail(f"缺链接: {dst_obj} / {dst_json}")
                    continue
                # 硬链接必须指向同一个文件（同一 inode）
                if not os.path.samefile(dst_obj, src_obj):
                    fail(f"非同一文件: {dst_obj}")
                if dst_obj.stat().st_size != src_obj.stat().st_size:
                    fail(f"大小不一致: {dst_obj}")
                total_checked += 1
        # 目录里不允许出现清单外的患者目录
        for jaw in ("lower", "upper"):
            jd = OUT_ROOT / set_name / jaw
            if jd.exists():
                extra = set(os.listdir(jd)) - set(patients)
                if extra:
                    fail(f"{set_name}/{jaw} 多出目录: {sorted(extra)[:5]}")

    report["scans_checked"] = total_checked
    report["patient_counts"] = {k: len(v) for k, v in all_patients.items()}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="只验证，不建链接")
    args = ap.parse_args()

    if args.verify:
        report = verify()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        log = OUT_ROOT / "logs"
        log.mkdir(parents=True, exist_ok=True)
        (log / "step1_verify.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        sys.exit(0 if report["pass"] else 1)

    patients_all = {k: read_split(k) for k in SET_MAP}
    n = {k: len(v) for k, v in patients_all.items()}
    print(f"划分患者数: {n}")
    stats = build_links()
    print(f"建链 {stats['linked']}，已存在 {stats['already']}，复制回退 {stats['copied']}，"
          f"错误 {len(stats['errors'])}")
    for e in stats["errors"][:10]:
        print("  ", e)
    if stats["errors"]:
        sys.exit(1)
    print("done. 运行 --verify 进行严格验证。")


if __name__ == "__main__":
    main()
