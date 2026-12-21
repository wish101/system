# -*- coding: utf-8 -*-
"""
Step 5: 批量生成缺损训练对(train+val 全部扫描), 多进程。
- 断点续跑: 已存在的 npz 跳过
- 每个样本一个任务单元
- 产物: data/defect_samples/{train,val}/<sample_id>/<fdi>.npz
- 日志: data/defect_samples/batch_log.txt

用法: python batch_gen.py [进程数]
"""
import os
import sys
import time
import multiprocessing as mp
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

DATA_ROOT = Path(r"C:\Users\wisho\Downloads\system-main\system-main\data\algo_data")
OUT_ROOT = DATA_ROOT / "defect_samples"


def process_one(args):
    """子进程: 处理单个扫描的全部牙位。"""
    obj_path, out_dir = Path(args[0]), Path(args[1])
    t0 = time.time()
    try:
        # 子进程内导入(Windows spawn)
        import random
        import numpy as np
        random.seed(4)
        np.random.seed(4)
        from teeth3ds_loader import load_sample
        from gen_defect_sample import process_tooth

        sample = load_sample(obj_path)
        sid = sample["sample_id"]
        out_sub = out_dir / sid
        out_sub.mkdir(parents=True, exist_ok=True)
        n_ok, n_bad = 0, 0
        for fdi in sorted(set(sample["labels"].tolist()) - {0}):
            npz = out_sub / f"{fdi}.npz"
            if npz.exists():
                n_ok += 1
                continue
            r = process_tooth(sample, fdi)
            if r is None:
                continue
            np.savez_compressed(npz, **r)
            if 0.0 < r["iou"] < 1.0:
                n_ok += 1
            else:
                n_bad += 1
                npz.unlink()          # 坏样本不留盘
        return f"OK {sid}: {n_ok} good, {n_bad} bad, {time.time()-t0:.0f}s"
    except Exception as e:
        return f"ERR {obj_path}: {type(e).__name__} {e}"


def main():
    n_proc = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    tasks = []
    for set_name in ("train", "val"):
        for jaw in ("lower", "upper"):
            base = DATA_ROOT / set_name / jaw
            out_dir = OUT_ROOT / set_name
            for pid in sorted(os.listdir(base)):
                obj = base / pid / f"{pid}_{jaw}.obj"
                if obj.exists():
                    tasks.append((str(obj), str(out_dir)))
    print(f"任务数: {len(tasks)}, 进程数: {n_proc}")

    log = open(OUT_ROOT / "batch_log.txt", "a", encoding="utf-8")
    done = 0
    t0 = time.time()
    with mp.Pool(n_proc) as pool:
        for msg in pool.imap_unordered(process_one, tasks):
            done += 1
            line = f"[{done}/{len(tasks)}] {msg}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
    log.write(f"ALL DONE in {(time.time()-t0)/3600:.2f}h\n")
    log.close()
    print(f"全部完成, 耗时 {(time.time()-t0)/3600:.2f} 小时")


if __name__ == "__main__":
    main()
