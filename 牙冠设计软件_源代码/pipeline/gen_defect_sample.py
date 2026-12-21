# -*- coding: utf-8 -*-
"""
Step 4: 对单个 Teeth3DS 样本生成缺损训练对 (cond_sdf, gt_sdf)。
逐牙位复刻作者 process_3ds_separately + make_holes_3ds 逻辑,
全部几何函数直接复用作者实现(已通过 Step 2/3 验证)。

用法:
    python gen_defect_sample.py <obj路径> <输出目录> [牙位1,牙位2,...]
不传牙位则遍历该样本全部存在的 FDI 牙位。
输出: <输出目录>/<sample_id>/<fdi>.npz  (cond, gt, bounds, fdi, iou)
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import trimesh
import skimage.measure
import mesh2sdf

from teeth3ds_loader import load_sample, extract_tooth_context, normalize_context
from sdf_utils import sdf_difference, add_noise_to_sdf
from utils.mesh_utils import get_primitive_object, random_rotate, get_translation, scale_bbox
from utils.bool_utils import slice_mesh_ood

RES = 64
OBJECT_LIST = ["box", "cylinder", "cone", "capsule", "uv_sphere",
               "annulus", "icosahedron"]     # 作者 Generator.object_list
SIZE_REL = [0.2, 0.5]                         # 论文4.2: 基元相对牙尺寸 0.2~0.5
MAX_HOLES = 3                                 # 论文4.2: 基元数最多 3
SHIFT_MAG = 0.35


def mesh_to_sdf_fixed(mesh, res=RES):
    """SDF 转换(fix=False, 与作者一致)。
    已知限制(实测记录): 口扫网格存在自交面片时, mesh2sdf 的符号判定在上下文
    边缘带可能出错(fdi=32 案例 y 边缘带丢 9 体素)。fix=True 会产生薄壳伪实体,
    更糟; manifold 布尔交也无法绕过(符号错误源于上游网格自交)。
    该瑕疵位于上下文边缘, 远离目标牙 bbox; 作者管线同样携带此瑕疵并正常训练。
    """
    return mesh2sdf.compute(np.asarray(mesh.vertices), np.asarray(mesh.faces),
                            size=res, fix=False)


def iou_neg(a, b):
    """负值(内部)集合的 IoU, 作者 compute_iou_sdf 语义。"""
    ai, bi = a < 0, b < 0
    inter = (ai & bi).sum()
    union = (ai | bi).sum()
    return float(inter / union) if union else 0.0


def make_holes_3ds(tooth_sdf, tooth_mesh, bounds):
    """在归一化空间对 gt_sdf 施加 1~3 个带噪基元布尔差(论文4.2口径)。
    基元尺寸 = uniform(0.2,0.5) x 目标牙最长边(归一化空间)。
    作者 make_holes_3ds 的 size 参数传递有 bug(基元仅牙 4~9%, 挖除不足),
    OOD 分支 max_holes=6 连续挖又过猛(实测 IoU 0.11, 牙几乎掏空), 均未采用。
    """
    n = random.randint(1, MAX_HOLES)
    extent = float((bounds[1] - bounds[0]).max())
    unit_bbox = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])   # bbox_scale=1
    size_range = [SIZE_REL[0] * extent, SIZE_REL[1] * extent]
    for _ in range(n):
        object_type = random.choice(OBJECT_LIST)
        obj_mesh = get_primitive_object(object_type, unit_bbox, list(size_range))
        obj_mesh = random_rotate(obj_mesh)
        rand_point, _ = get_translation(tooth_mesh, bounds, SHIFT_MAG, [0, 0, -1])
        obj_mesh.apply_translation(rand_point)
        obj_mesh = slice_mesh_ood(obj_mesh, bounds, "upper")
        obj_sdf = mesh_to_sdf_fixed(obj_mesh, RES)
        obj_sdf, _ = add_noise_to_sdf(obj_sdf, amp=0.06, freq=2.8)
        tooth_sdf = sdf_difference(tooth_sdf, obj_sdf)
    return tooth_sdf


def process_tooth(sample, fdi):
    """单牙位: 提取->归一化->gt_sdf->造缺->marching cubes 修正->同坐标系重算。"""
    ctx = extract_tooth_context(sample, fdi)
    if ctx is None:
        return None
    nctx = normalize_context(ctx)
    norm_mesh, bounds = nctx["norm_mesh"], np.asarray(nctx["norm_tooth_bounds"])

    gt_sdf = mesh_to_sdf_fixed(norm_mesh, RES)
    cond = make_holes_3ds(gt_sdf.copy(), norm_mesh, bounds)

    # SDF 误差修正: marching cubes -> 索引坐标转 [-1,1] -> 重算。
    # 与作者的差异: 作者按 cond 自身 bbox 再归一化(normalize_meshes_for_sdf),
    # 挖除触及 bbox 极值时 cond 与 gt 坐标系漂移(实测违例可达 47%)。
    # 这里按 mesh2sdf 网格约定 ((i+0.5)/32-1) 直接转坐标, cond/gt 严格同坐标系。
    try:
        vertices, faces, _, _ = skimage.measure.marching_cubes(cond, level=0.0)
    except ValueError:
        return {"fdi": fdi, "iou": 0.0, "error": "marching_cubes_empty"}
    verts = (vertices + 0.5) / RES * 2.0 - 1.0
    verts = np.clip(verts, -1.0, 1.0)
    cond_sdf = mesh2sdf.compute(verts, faces, size=RES, fix=False)

    return {
        "fdi": int(fdi),
        "cond": np.asarray(cond_sdf, dtype=np.float32),
        "gt": gt_sdf.astype(np.float32),
        "bounds": bounds.astype(np.float32),
        "iou": iou_neg(cond_sdf, gt_sdf),
        "n_holes": None,
    }


def main():
    obj = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    fdi_filter = None
    if len(sys.argv) > 3:
        fdi_filter = [int(x) for x in sys.argv[3].split(",")]

    random.seed(4)
    np.random.seed(4)

    sample = load_sample(obj)
    out_dir = out_dir / sample["sample_id"]
    out_dir.mkdir(parents=True, exist_ok=True)

    fdis = fdi_filter or sorted(set(sample["labels"].tolist()) - {0})
    print(f"样本 {sample['sample_id']}, 牙位 {fdis}")
    for fdi in fdis:
        r = process_tooth(sample, fdi)
        if r is None:
            print(f"  fdi={fdi}: 无此牙位, 跳过")
            continue
        np.savez_compressed(out_dir / f"{fdi}.npz", **r)
        tag = "OK " if 0.0 < r["iou"] < 1.0 else "BAD"
        print(f"  [{tag}] fdi={fdi} iou={r['iou']:.3f} "
              f"{'(' + r['error'] + ')' if 'error' in r else ''}")


if __name__ == "__main__":
    main()
