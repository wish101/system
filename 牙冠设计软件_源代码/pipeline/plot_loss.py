# -*- coding: utf-8 -*-
"""从 ToothCraft 训练日志解析 loss 并画曲线, 用于答辩展示。

用法: python plot_loss.py <train.log> <输出.png>
"""
import sys, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("loss_curve.png")

# 匹配: _____ Iter:     10 | Loss: 0.788495 | Lr: 0.000100
pat = re.compile(r"Iter:\s*(\d+)\s*\|\s*Loss:\s*([0-9.]+)")
iters, losses = [], []
for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
    m = pat.search(line)
    if m:
        iters.append(int(m.group(1)))
        losses.append(float(m.group(2)))

if not iters:
    raise SystemExit("日志中未找到 loss 记录, 检查日志文件是否正确")

plt.figure(figsize=(9, 5))
plt.plot(iters, losses, linewidth=1.6, color="#c0392b")
plt.xlabel("Iteration")
plt.ylabel("Training loss (MSE)")
plt.title(f"ToothCraft local training  ({len(iters)} logged points, "
          f"final loss {losses[-1]:.4f})")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out, dpi=150)
print(f"已输出: {out}  ({len(iters)} 点, loss {losses[0]:.4f} -> {losses[-1]:.4f})")
