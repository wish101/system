# -*- coding: utf-8 -*-
"""并排对照查看器: 生成冠 vs 真值冠 左右分开摆放对照。
用法: python view_compare.py <生成冠.stl> <真值冠.stl>
编程接口: from view_compare import main; main(gen_stl, gt_stl)
"""
import sys
import numpy as np
import pyvista as pv
import trimesh


def to_pv(m):
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def main(gen_stl: str, gt_stl: str):
    gen = trimesh.load(gen_stl)
    gt = trimesh.load(gt_stl)

    # 并排: 真值不动, 生成冠沿 x 平移到真值右侧
    gap = (gt.bounds[1][0] - gt.bounds[0][0]) * 1.3
    gen.apply_translation([gap, 0, 0])

    pl = pv.Plotter(window_size=(1600, 900))
    pl.add_mesh(to_pv(gt), color="royalblue", smooth_shading=True, label="GT 真值")
    pl.add_mesh(to_pv(gen), color="mediumseagreen", smooth_shading=True,
                label="Generated 生成")
    pl.add_axes()
    pl.add_legend()
    pl.add_text("左: 真值(蓝)   右: AI生成(绿)\n左键拖动=旋转 滚轮=缩放 中键=平移",
                font_size=12)
    pl.reset_camera()
    pl.show(interactive=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
