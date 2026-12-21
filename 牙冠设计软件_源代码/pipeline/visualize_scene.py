# -*- coding: utf-8 -*-
"""
演示级场景可视化: 下颌牙弓 + 上颌对颌(半透明) + AI生成冠 + 真值冠对照。
输出: 咬合45°/正面/侧面 三视角 PNG; 末尾可选交互模式。

用法:
    python visualize_scene.py <lower.obj> <upper.obj> <gen.stl> <gt.stl> <out前缀> [交互]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pyvista as pv
import trimesh

pv.OFF_SCREEN = True


def to_pv(m: trimesh.Trimesh) -> pv.PolyData:
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def main():
    lower_p, upper_p, gen_p, gt_p, out_prefix = sys.argv[1:6]
    interactive = len(sys.argv) > 6

    lower = trimesh.load(lower_p)
    upper = trimesh.load(upper_p)
    gen = trimesh.load(gen_p)
    gt = trimesh.load(gt_p)

    # 对颌若与下颌明显穿模(数据集未做咬合配准), 沿 z 抬到刚好接触
    upper_lift = 0.0
    overlap = upper.bounds[1][2] - lower.bounds[0][2]
    if overlap > 2.0:   # 上颌最低点深入下颌 2mm 以上 → 未配准
        upper_lift = overlap
        upper.apply_translation([0, 0, upper_lift])

    # 相机焦点: 生成冠中心
    focus = np.asarray(gen.centroid)
    ext = float((gen.bounds[1] - gen.bounds[0]).max())

    views = [("occlusal_45", np.array([1.2, -1.2, 1.6])),
             ("front", np.array([0.0, -2.2, 0.25])),
             ("side", np.array([2.2, 0.0, 0.25]))]

    pl = pv.Plotter(off_screen=not interactive, window_size=(1900, 640), shape=(1, 3))
    for i, (name, direction) in enumerate(views):
        pl.subplot(0, i)
        pl.add_mesh(to_pv(lower), color="gainsboro", smooth_shading=True,
                    specular=0.3, specular_power=15)
        pl.add_mesh(to_pv(upper), color="white", opacity=0.30, smooth_shading=True)
        pl.add_mesh(to_pv(gt), color="royalblue", opacity=0.45, smooth_shading=True)
        pl.add_mesh(to_pv(gen), color="mediumseagreen", smooth_shading=True,
                    specular=0.5, specular_power=20)
        pl.camera.focal_point = focus
        pl.camera.position = focus + direction * ext * 2.4
        pl.camera.up = (0, 1, 0)
        pl.camera.zoom(1.35)

    tag = f"lower arch + maxilla(a.t.) + gen(green) + gt(blue)  lift={upper_lift:.1f}mm"
    if interactive:
        pl.add_text(tag, font_size=10)
        pl.show(interactive=True)
    else:
        for i, (name, _) in enumerate(views):
            pass
        pl.screenshot(out_prefix + "_views.png")
        print(f"已输出: {out_prefix}_views.png")
        print(f"上颌抬升: {upper_lift:.1f}mm")


if __name__ == "__main__":
    main()
