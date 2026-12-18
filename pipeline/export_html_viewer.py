"""导出单文件离线查看器，网页不访问外部服务。"""
import base64
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from dental_scene import arch_surface, blend, distances, load_arch, surface

ROOT = Path(__file__).resolve().parents[1]


def pack(values, dtype="<f4"):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode("ascii")


def local_shade(mesh):
    """用邻域顶点相对切平面的高度估计凹处遮蔽，不改变顶点位置。"""
    points = np.asarray(mesh.vertices)
    tree = cKDTree(points)
    shade = np.ones(len(points))
    for start in range(0, len(points), 8192):
        chunk = slice(start, start + 8192)
        distance, ids = tree.query(points[chunk], k=min(48, len(points)))
        offsets = points[ids] - points[chunk, None, :]
        height = np.einsum("ijk,ik->ij", offsets, mesh.vertex_normals[chunk])
        occlusion = np.maximum(height / np.maximum(distance, 1e-6) - 0.06, 0)
        shade[chunk] -= np.minimum(occlusion.mean(axis=1) * 1.6, 0.38)
    return shade


def geometry(mesh):
    normals = blend(mesh, mesh.vertex_normals, steps=1)
    return dict(shade=pack(local_shade(mesh)), vertices=pack(mesh.vertices), normals=pack(normals),
                faces=pack(mesh.faces, "<u4"), bounds=mesh.bounds.tolist())


def export_scene(out_html, lower, candidates, truth, fdi, upper=None, *, paired=True):
    """candidates 为 (显示名称, trimesh 网格) 列表，需与真值共坐标系。"""
    mesh, labels = load_arch(lower)
    if fdi not in labels:
        raise ValueError(f"分割中找不到 FDI {fdi}")
    arch = geometry(mesh)
    arch["enamel"] = pack(blend(mesh, (labels > 0)[:, None]))
    arch["margin"] = pack(arch_surface(mesh, labels)["margin"])
    arch["teeth"] = {}
    arch["masks"] = {}
    for key in np.unique(labels[labels > 0]):
        mask = labels == key
        vertices = mesh.vertices[mask]
        weights = blend(mesh, mask[:, None])
        arch["masks"][str(key)] = pack(np.round(weights * 255), "u1")
        arch["teeth"][str(key)] = [vertices.min(0).tolist(), vertices.max(0).tolist()]

    reference = surface(truth)
    models = []
    for name, crown in candidates:
        d = distances(crown.vertices, reference)
        models.append(dict(**geometry(crown), name=name, distance=pack(d),
                           median=float(np.median(d)), p95=float(np.percentile(d, 95))))
    scene = dict(arch=arch, fdi=fdi, paired=paired, models=models, truth=geometry(truth))
    if upper:
        scene["upper"] = geometry(trimesh.load(upper, force="mesh"))
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    data = json.dumps(scene, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    path = Path(out_html)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("/*SCENE*/", data), encoding="utf-8")
    print(f"已导出 {path.resolve()}")


def demo(out_html):
    samples = ROOT / "samples"
    export_scene(out_html, samples / "teeth3ds_sample/C3TQ47Z0/C3TQ47Z0_lower.obj",
                 [("AI 生成冠", trimesh.load(samples / "stl/crown_generated_f33.stl"))],
                 trimesh.load(samples / "stl/crown_ground_truth_f33.stl"), 33, paired=False)


def export_html(lower, npz, out_html, upper=None, sdf_dir=None):
    from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, norm_params_from_npz

    lower, npz = Path(lower), Path(npz)
    center, scale = norm_params_from_npz(npz, lower)

    def reconstruct(field):
        part = semantic_crop(sdf_to_mesh(field), fdi, lower, center, scale)
        return repair(denormalize(part, center, scale))

    with np.load(npz) as sample:
        fdi = int(sample["fdi"])
        truth = reconstruct(sample["gt"])
        defect = reconstruct(sample["cond"])

    folder = Path(sdf_dir) if sdf_dir else ROOT / "data/inference_out/sdf"
    prefix = f"{lower.stem}_f{fdi}_sample"
    paths = sorted(folder.glob(prefix + "*.npy"))
    candidates = [(f"AI 候选 {i}", reconstruct(np.load(path)))
                  for i, path in enumerate(paths, 1)]
    candidates.append(("缺损输入", defect))
    export_scene(out_html, lower, candidates, truth, fdi, upper)


def main():
    args = sys.argv[1:]
    if len(args) >= 4 and args[3].isdigit():  # 兼容旧脚本的候选数占位
        del args[3]
    export_html(*args)


if __name__ == "__main__":
    main()
