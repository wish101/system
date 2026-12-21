# -*- coding: utf-8 -*-
"""
公共工具：mesh2sdf 体素网格的坐标↔索引约定（已经实验验证，勿再自行假设）。

约定（来源：mesh2sdf.compute 文档 + 本项目 2026-12-15 实验）：
- 顶点必须位于 [-1,1]^3，网格域固定为 [-1,1]^3，共 RES^3 个节点
- 数组轴序为 arr[x, y, z]
- 体素/节点 i 的坐标: coord = (i + 0.5) / RES * 2 - 1（体素中心在半格点上）
- 反向: idx = coord 转 i 时用 i = (coord + 1) / 2 * RES - 0.5，取整需 clip
"""
import numpy as np

RES_DEFAULT = 64


def coord_to_idx(coord, res=RES_DEFAULT):
    """坐标(标量或数组) -> 节点索引（未取整的浮点），调用方自行 int/clip。"""
    return (np.asarray(coord, dtype=float) + 1.0) / 2.0 * res - 0.5


def idx_to_coord(idx, res=RES_DEFAULT):
    """节点索引(标量或数组) -> 坐标。"""
    return (np.asarray(idx, dtype=float) + 0.5) / res * 2.0 - 1.0


def sample_sdf(sdf, points_xyz, res=RES_DEFAULT):
    """在任意 xyz 坐标点采样 SDF 值（最近节点）。
    points_xyz: (..., 3) 数组。返回 (...)
    """
    pts = np.asarray(points_xyz, dtype=float)
    idx = coord_to_idx(pts, res)
    ijk = np.clip(np.rint(idx).astype(int), 0, res - 1)
    return sdf[ijk[..., 0], ijk[..., 1], ijk[..., 2]]


def sdf_volume(sdf, res=RES_DEFAULT):
    """负值区域体积（域体积 2^3 = 8）。"""
    return (np.asarray(sdf) < 0).sum() / res ** 3 * 8.0
