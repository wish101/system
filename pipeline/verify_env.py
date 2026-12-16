# -*- coding: utf-8 -*-
"""
Step 2 验证（修正版）：环境基石可用性。
坐标约定一律使用 common.py（已实验确定），不再自行假设。
1) mesh_to_sdf：球体 SDF 零面体积 ≈ 真值；球面顶点处 |sdf| ≈ 0
2) sdf_difference：挖除区变正、保留区仍负
3) sdf_union / sdf_intersection 语义
4) add_noise_to_sdf：扰动幅度有界
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import trimesh
from sdf_utils import mesh_to_sdf, sdf_difference, sdf_union, sdf_intersection, add_noise_to_sdf
from common import sample_sdf, sdf_volume, idx_to_coord

RES = 64
ok = True


def check(name, cond, detail=""):
    global ok
    status = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"[{status}] {name} {detail}")


# ---- 1. 球 SDF ----
sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
sdf = mesh_to_sdf(sphere, RES)
vol = sdf_volume(sdf)
true_vol = 4 / 3 * np.pi * 0.5 ** 3
check("球体 SDF 零面体积≈真值", abs(vol - true_vol) / true_vol < 0.10,
      f"vol={vol:.4f} true={true_vol:.4f}")
surf_sdf = sample_sdf(sdf, sphere.vertices)          # 顶点已在 [-1,1]，直接采样
check("球面顶点处 |sdf|≈0", np.median(np.abs(surf_sdf)) < 0.05,
      f"median={np.median(np.abs(surf_sdf)):.4f}")
center_val = sample_sdf(sdf, [[0, 0, 0]])[0]
check("球心为负", center_val < 0, f"{center_val:.3f}")

# ---- 2. 布尔差 ----
cutter = trimesh.creation.icosphere(subdivisions=4, radius=0.2)
cutter.apply_translation([0.3, 0.0, 0.0])
sdf_c = mesh_to_sdf(cutter, RES)
cutter_sdf_at_center = sample_sdf(sdf_c, [[0.3, 0, 0]])[0]
check("切割球自身中心为负(库定位正确)", cutter_sdf_at_center < 0, f"{cutter_sdf_at_center:.3f}")

diff = sdf_difference(sdf, sdf_c)
check("布尔差: 切割球中心被挖成正", sample_sdf(diff, [[0.3, 0, 0]])[0] > 0)
check("布尔差: 大球中心仍负", sample_sdf(diff, [[0, 0, 0]])[0] < 0)
vol_d = sdf_volume(diff)
check("布尔差体积严格小于原体积", 0 < vol_d < vol, f"{vol_d:.4f} < {vol:.4f}")

# ---- 3. union / intersection 语义 ----
uni = sdf_union(sdf, sdf_c)
inter = sdf_intersection(sdf, sdf_c)
check("union: 两球心都为负", sample_sdf(uni, [[0, 0, 0]])[0] < 0
      and sample_sdf(uni, [[0.3, 0, 0]])[0] < 0)
check("intersection: 仅两球重叠区为负",
      sample_sdf(inter, [[0.35, 0, 0]])[0] < 0 and sample_sdf(inter, [[0, 0, 0]])[0] >= 0)

# ---- 4. noise ----
noisy, _ = add_noise_to_sdf(sdf, amp=0.06, freq=2.8)
mask = np.abs(sdf) < 0.5
delta = np.abs(noisy[mask] - sdf[mask])
check("噪声扰动量级", 0.001 < delta.mean() < 0.2,
      f"mean|Δ|={delta.mean():.4f} max={delta.max():.4f}")
check("噪声不翻转深层符号", (np.sign(noisy[np.abs(sdf) > 0.3])
                        == np.sign(sdf[np.abs(sdf) > 0.3])).mean() > 0.95)

print("RESULT:", "ALL PASS" if ok else "HAS FAILURES")
raise SystemExit(0 if ok else 1)
