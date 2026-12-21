"""共用的显示数据。原始三角面、顶点坐标和分析数据始终分开。"""
import json
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def surface(mesh):
    return pv.PolyData.from_regular_faces(np.array(mesh.vertices), np.array(mesh.faces))


def distances(points, reference):
    """从每个顶点到参考三角面的无符号距离，单位沿用输入网格。"""
    _, closest = reference.find_closest_cell(points, return_closest_point=True)
    return np.linalg.norm(points - closest, axis=1)


def load_arch(path):
    # JSON 按原始顶点顺序标注，加载时不可合并或重排顶点。
    mesh = trimesh.load(path, force="mesh", process=False)
    labels = np.zeros(len(mesh.vertices), dtype=int)
    annotation = Path(path).with_suffix(".json")
    if annotation.exists():
        data = json.loads(annotation.read_text(encoding="utf-8"))
        labels = np.asarray(data["labels"], dtype=int)
        if labels.shape != (len(mesh.vertices),):
            raise ValueError(f"{annotation.name} 分割标注与 OBJ 顶点数不符")
    return mesh, labels


def blend(mesh, values, steps=2):
    """仅混合顶点的显示属性，保持分割文件和三维坐标不变。"""
    edges = mesh.edges_unique
    i, j = edges.T
    n = len(mesh.vertices)
    adjacency = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    adjacency = adjacency + adjacency.T
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)), 1)
    for _ in range(steps):
        values = values * 0.45 + (adjacency @ values) / degree * 0.55
    return values


def arch_surface(mesh, labels, selected=None, remove=False):
    """按牙面距离裁去展示底座，保留完整牙弓用于计算和全景显示。"""
    model = surface(mesh)
    teeth = labels > 0
    if not teeth.any():
        return model
    colors = np.where(teeth[:, None], [252, 242, 220], [193, 119, 119])
    if selected:
        colors[labels == selected] = [45, 195, 178]
    model["color"] = blend(mesh, colors).astype(np.uint8)
    margin = cKDTree(mesh.vertices[teeth]).query(mesh.vertices)[0]
    model["margin"] = blend(mesh, margin[:, None], steps=1).ravel()
    if remove and selected:
        keep = np.sum(labels[mesh.faces] == selected, axis=1) < 2
        model = model.extract_cells(keep).extract_surface(algorithm="dataset_surface")
    return model


def nearest_tooth(mesh, labels, crown):
    if not labels.any():
        return None
    nearest = cKDTree(mesh.vertices).query(crown.vertices)[1]
    ids, counts = np.unique(labels[nearest], return_counts=True)
    # 只在绝大多数顶点对应同一牙位时隐藏原牙。
    if counts.max() > 0.65 * len(nearest):
        return int(ids[counts.argmax()]) or None
    return None


def studio(plotter):
    plotter.set_background("#16283c", top="#36566c")
    plotter.remove_all_lights()
    for position, intensity, color in [
        ((-0.55, 0.8, 1), 0.89, "#fff4e3"),
        ((0.8, 0.1, 0.55), 0.46, "#d8eaff"),
        ((0.3, 0.8, -0.6), 0.72, "#e5ffff"),
    ]:
        plotter.add_light(pv.Light(position=position, light_type="camera light",
                                  intensity=intensity, color=color))
    plotter.enable_parallel_projection()


def add_surface(plotter, model, color=None, **kwargs):
    if color is None and "color" in model.point_data:
        kwargs.update(scalars="color", rgb=True)
    elif color:
        kwargs.update(color=color)
    elif "scalars" not in kwargs:
        kwargs.update(color="#f6e8d6")
    return plotter.add_mesh(model, smooth_shading=True, ambient=0.23, diffuse=0.69,
                            specular=0.12, specular_power=38, **kwargs)


def frame(plotter, bounds, direction=(0.35, -1, 0.76), padding=1.35):
    lo, hi = np.asarray(bounds)
    center = (lo + hi) / 2
    eye = np.array(direction, float)
    eye /= np.linalg.norm(eye)
    up = (0, 1, 0) if abs(eye[2]) > 0.99 else (0, 0, 1)
    size = np.linalg.norm(hi - lo)
    plotter.camera_position = [center + eye * max(120, size * 2), center, up]
    plotter.camera.parallel_scale = size * padding / 2
    plotter.reset_camera_clipping_range()
