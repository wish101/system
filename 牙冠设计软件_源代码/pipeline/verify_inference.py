# -*- coding: utf-8 -*-
"""
Step 7 验证: 推理生成质量。
对 inference_out 的 sample.npy vs npz 内 gt:
- 目标牙 bbox 内 IoU / 逐体素 L1(作者 masked 指标口径)
- 对照: 残缺输入(cond) vs gt 的同口径指标(生成应显著优于输入)
用法: python verify_inference.py <inference_out/sdf目录> <npz目录>
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np

RES = 64


def masked_mask(bounds, res=RES):
    idx_lo = np.floor((bounds[0] + 1) / 2 * res - 0.5 - 0.05 * res).astype(int)
    idx_hi = np.ceil((bounds[1] + 1) / 2 * res - 0.5 + 0.05 * res).astype(int)
    idx_lo = np.clip(idx_lo, 0, res - 1)
    idx_hi = np.clip(idx_hi, 0, res - 1)
    m = np.zeros((res, res, res), dtype=bool)
    m[idx_lo[0]:idx_hi[0]+1, idx_lo[1]:idx_hi[1]+1, idx_lo[2]:idx_hi[2]+1] = True
    return m


def miou(a, b, m):
    ai, bi = (a < 0) & m, (b < 0) & m
    u = (ai | bi).sum()
    return float((ai & bi).sum() / u) if u else 0.0


def ml1(a, b, m):
    return float(np.abs(a[m] - b[m]).mean())


def main():
    sdf_dir = Path(sys.argv[1])
    npz_dir = Path(sys.argv[2])
    samples = sorted(sdf_dir.glob("*_sample.npy"))
    assert samples, "无推理输出"
    ok = True
    rows = []
    for s in samples:
        stem = s.stem.replace("_sample", "")       # <sid>_f<fdi>
        sid, fdi = stem.rsplit("_f", 1)
        npz = npz_dir / sid / f"{fdi}.npz"
        d = np.load(npz)
        gt, cond, bounds = d["gt"], d["cond"], np.asarray(d["bounds"])
        gen = np.load(s)
        m = masked_mask(bounds)
        gen_i, cond_i = miou(gen, gt, m), miou(cond, gt, m)
        gen_l, cond_l = ml1(gen, gt, m), ml1(cond, gt, m)
        # 判据: 生成冠 IoU>0.85(模型正常工作的量级);
        # 且对中重度缺损(输入IoU<0.9)要求生成改进, 轻缺损允许扩散波动±0.03
        gen_ok = gen_i > 0.85
        improved_or_ok = (gen_i > cond_i) if cond_i < 0.9 else (gen_i > cond_i - 0.03)
        good = gen_ok and improved_or_ok
        if not good:
            ok = False
        rows.append(f"{sid} f{fdi}: IoU 生成={gen_i:.3f} vs 输入={cond_i:.3f} | "
                    f"L1 生成={gen_l:.4f} vs 输入={cond_l:.4f} | "
                    f"{'PASS' if good else 'FAIL'}")
    print("\n".join(rows))
    print("RESULT:", "ALL PASS(生成优于残缺输入)" if ok else "HAS FAILURES")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
