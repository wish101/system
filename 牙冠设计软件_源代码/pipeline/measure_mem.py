# -*- coding: utf-8 -*-
"""测量单样本生成的峰值内存与耗时。"""
import sys, time
try:
    import psutil
    _proc = psutil.Process()
except Exception:
    psutil = None
    _proc = None
sys.path.insert(0, "pipeline")
sys.stdout.reconfigure(encoding="utf-8")
from teeth3ds_loader import load_sample
from gen_defect_sample import process_tooth
import numpy as np

obj = sys.argv[1]
t0 = time.time()
s = load_sample(obj)
r = process_tooth(s, 36)
peak_mb = _proc.memory_info().rss / 1024 / 1024 if _proc else -1
print(f"iou={r['iou']:.3f}  rss={peak_mb:.0f}MB  time={time.time()-t0:.1f}s")
