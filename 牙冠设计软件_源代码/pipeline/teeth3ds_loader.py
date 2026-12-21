# -*- coding: utf-8 -*-
"""
Step 3: Teeth3DS 样本加载与"目标牙 + 上下文"提取。

行为与 ToothCraft AugmentPipeline 的 process_3ds_separately 对齐:
- labels==fdi 掩膜提取目标牙
- scale_bbox(bounds, 2.0) 得上下文盒
- slice_mesh_ood(mesh, 盒, 'upper') 切片(轴对齐裁剪, cap 封盖)
- normalize_mesh_for_sdf(切片, 目标牙bounds, 0.8) 归一化到 [-0.8,0.8]

区别: 直接用 OBJ+JSON 文件, 不依赖作者的 JawSample(其 3DS 分支未实现)。
"""
import json
from pathlib import Path

import numpy as np
import trimesh

# ---- 复用作者实现, 保证数值行为一致 ----
import sys
_HERE = Path(__file__).resolve().parent.parent
AUG = _HERE / "ToothCraft" / "AugmentPipeline"
sys.path.insert(0, str(AUG))
sys.path.insert(0, str(AUG / "utils"))

from utils.bool_utils import slice_mesh_ood          # noqa: E402
from utils.mesh_utils import scale_bbox, normalize_mesh_for_sdf  # noqa: E402

JAW_TYPE = "upper"   # 作者 3DS 流程对上下颌统一用 'upper' 分支切片


def load_sample(obj_path: str | Path) -> dict:
    """加载 OBJ + 同名 JSON, 校验配对一致性。"""
    obj_path = Path(obj_path)
    json_path = obj_path.with_suffix(".json")
    mesh = trimesh.load(obj_path, force="mesh", process=False)
    js = json.loads(json_path.read_text(encoding="utf-8"))
    labels = np.asarray(js["labels"], dtype=np.int16)
    instances = np.asarray(js["instances"], dtype=np.int16)
    n_v = len(mesh.vertices)
    if not (len(labels) == len(instances) == n_v):
        raise ValueError(f"顶点数不一致 obj={n_v} labels={len(labels)} "
                         f"instances={len(instances)}: {obj_path.name}")
    if js.get("id_patient") and js["id_patient"] != obj_path.name.split("_")[0]:
        raise ValueError(f"id_patient 与文件名不符: {obj_path.name}")
    return {
        "sample_id": obj_path.stem,          # 如 01J24RCK_lower
        "mesh": mesh,
        "labels": labels,
        "instances": instances,
        "jaw": "lower" if "_lower" in obj_path.stem else "upper",
        "json": js,
    }


def fdi_neighbours(fdi: int) -> list[int]:
    """同象限相邻牙位(缺位自动无邻牙), 用于上下文包含性检查。"""
    q, n = divmod(fdi, 10)
    return [q * 10 + t for t in (n - 1, n + 1) if 1 <= t <= 8]


def extract_tooth_context(sample: dict, fdi: int, bbox_scale: float = 2.0) -> dict | None:
    """提取目标牙 + 上下文切片, 与作者管线逐步等价。无该牙位返回 None。"""
    mesh, labels = sample["mesh"], sample["labels"]
    seg_mask = labels == int(fdi)
    if not seg_mask.any():
        return None
    tooth_verts = np.asarray(mesh.vertices)[seg_mask]
    bounds = np.asarray([tooth_verts.min(axis=0), tooth_verts.max(axis=0)])
    scaled_bbox = scale_bbox(bounds.copy(), bbox_scale)
    sliced = slice_mesh_ood(mesh.copy(), scaled_bbox, JAW_TYPE, cap=True)
    return {
        "fdi": int(fdi),
        "seg_mask": seg_mask,
        "tooth_bounds": bounds,           # 目标牙原始坐标 AABB
        "scaled_bbox": scaled_bbox,       # 上下文盒
        "context_mesh": sliced,           # 未归一化上下文网格
        "n_tooth_verts": int(seg_mask.sum()),
    }


def normalize_context(ctx: dict, mesh_scale: float = 0.8) -> dict:
    """归一化上下文到 [-mesh_scale, mesh_scale]; 返回含变换后目标牙 bounds。"""
    m = ctx["context_mesh"].copy()
    b = ctx["tooth_bounds"].copy()
    norm_mesh, norm_bounds = normalize_mesh_for_sdf(m, b, mesh_scale, False)
    out = dict(ctx)
    out["norm_mesh"] = norm_mesh
    out["norm_tooth_bounds"] = norm_bounds
    return out
