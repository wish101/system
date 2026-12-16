# -*- coding: utf-8 -*-
"""
Step 6: SDF npz -> 可打印牙冠网格。
流程: marching cubes(索引->坐标, 已验证约定) -> manifold 布尔交裁目标牙
      -> 反归一化回口扫坐标系 -> pymeshfix 修整 -> 导出 OBJ/STL。

norm 参数(center/scale)优先读 npz 内 'norm_params'; 缺失时由原始 OBJ 现场重算。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import trimesh
import skimage.measure
import mesh2sdf

RES = 64


def sdf_to_mesh(sdf, res=RES) -> trimesh.Trimesh:
    """SDF -> 水密网格, 顶点转到 [-1,1] 坐标(半格约定)。"""
    v, f, _, _ = skimage.measure.marching_cubes(sdf, level=0.0)
    verts = np.clip((v + 0.5) / res * 2.0 - 1.0, -1.0, 1.0)
    return trimesh.Trimesh(verts, f)


def semantic_crop(mesh_norm: trimesh.Trimesh, fdi: int, obj_path,
                  center, scale) -> trimesh.Trimesh:
    """语义裁剪: 依据原 OBJ 的逐顶点分割标注, 只保留目标牙(FDI)表面。
    解决几何包围盒裁剪的缺陷: bbox 内混入邻牙邻面碎片与底部牙龈圈。
    步骤:
      1) mc 网格顶点(归一化空间)逆变换回口扫坐标
      2) KD 树查每个顶点的最近原顶点 -> 其 FDI 标签
      3) 保留 label==fdi 的面片中的最大连通分量(天然颈缘轮廓, 无平底)
    """
    from scipy.spatial import cKDTree
    sample = _load_obj_cached(obj_path)
    verts_orig = np.asarray(mesh_norm.vertices) / scale + center

    tree = cKDTree(np.asarray(sample["mesh"].vertices))
    dist, nn = tree.query(verts_orig, k=1)
    labels = sample["labels"]
    vert_ok = labels[nn] == fdi

    # 面片保留判定: 三顶点均为目标牙标签(严格); 空则放宽为任一顶点
    faces = np.asarray(mesh_norm.faces)
    face_keep = vert_ok[faces].all(axis=1)
    if face_keep.sum() == 0:
        face_keep = vert_ok[faces].any(axis=1)
    # 手动构建子网格(trimesh 4.12 submesh 行为异常)
    fs = faces[face_keep]
    vidx = np.unique(fs)
    remap = -np.ones(len(mesh_norm.vertices), dtype=np.int64)
    remap[vidx] = np.arange(len(vidx))
    sub = trimesh.Trimesh(np.asarray(mesh_norm.vertices)[vidx], remap[fs],
                          process=False)
    # 最大连通分量
    parts = sub.split(only_watertight=False)
    if len(parts) > 1:
        areas = [p.area for p in parts]
        sub = parts[int(np.argmax(areas))]
    return sub


_crop_cache = {}


def _load_obj_cached(obj_path):
    key = str(obj_path)
    if key not in _crop_cache:
        from teeth3ds_loader import load_sample
        _crop_cache[key] = load_sample(obj_path)
    return _crop_cache[key]


def crop_to_bounds(mesh: trimesh.Trimesh, bounds_norm: np.ndarray,
                   margin: float = 0.03) -> trimesh.Trimesh:
    """manifold 布尔交裁出目标牙(归一化空间 bounds ±margin)。"""
    lo = bounds_norm[0] - margin
    hi = bounds_norm[1] + margin
    box = trimesh.creation.box(bounds=[lo, hi])
    return trimesh.boolean.intersection([mesh, box], engine="manifold")


def denormalize(mesh: trimesh.Trimesh, center, scale) -> trimesh.Trimesh:
    """归一化空间 -> 原始口扫坐标: p_orig = p/scale + center。"""
    m = mesh.copy()
    m.apply_scale(1.0 / scale)
    m.apply_translation(center)
    return m


def repair(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """pymeshfix 修整(补小洞/去碎片), 已水密则原样返回。"""
    if mesh.is_watertight and mesh.is_winding_consistent:
        return mesh
    import pymeshfix
    v, f = pymeshfix.clean_from_arrays(
        np.asarray(mesh.vertices), np.asarray(mesh.faces))
    return trimesh.Trimesh(v, f)


def norm_params_from_npz(npz_path: Path, obj_path: Path):
    """读取归一化参数: npz 内 norm_params 或现场重算(extract+normalize)。"""
    d = np.load(npz_path, allow_pickle=True)
    if "norm_params" in d.files:
        center, scale = d["norm_params"]
        return np.asarray(center), float(scale)
    # 现场重算
    from teeth3ds_loader import load_sample, extract_tooth_context, normalize_context
    sample = load_sample(obj_path)
    fdi = int(d["fdi"])
    nctx = normalize_context(extract_tooth_context(sample, fdi))
    # normalize_mesh_for_sdf: center/scale 来自切片 mesh 顶点 AABB
    sl = np.asarray(nctx["context_mesh"].vertices)
    center = (sl.min(0) + sl.max(0)) * 0.5
    scale = 1.6 / (sl.max(0) - sl.min(0)).max()
    return center, scale


def npz_to_crown(npz_path: Path, obj_path: Path, out_dir: Path,
                 which: str = "cond") -> dict:
    """npz -> 口扫坐标系的牙冠 OBJ+STL。which: 'cond'(补全输入侧) 或 'gt'。"""
    d = np.load(npz_path)
    fdi = int(d["fdi"])
    bounds_norm = np.asarray(d["bounds"])
    center, scale = norm_params_from_npz(npz_path, obj_path)

    mesh = sdf_to_mesh(d[which])
    crown_norm = semantic_crop(mesh, fdi, obj_path, center, scale)
    crown = repair(denormalize(crown_norm, center, scale))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{npz_path.parent.name}_f{fdi}_{which}"
    obj_out = out_dir / f"{stem}.obj"
    stl_out = out_dir / f"{stem}.stl"
    crown.export(obj_out)
    crown.export(stl_out)
    return {
        "obj": str(obj_out), "stl": str(stl_out),
        "watertight": bool(crown.is_watertight),
        "volume_mm3": float(crown.volume),
        "n_verts": len(crown.vertices),
        "euler": int(crown.euler_number),
    }
