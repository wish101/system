# -*- coding: utf-8 -*-
"""并排对照查看器: python view_compare.py <生成冠.stl> <真值冠.stl>
两个模型左右分开摆放(不再叠加), 同一相机下旋转对比。绿=生成, 蓝=真值。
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

gen = trimesh.load(sys.argv[1])
gt = trimesh.load(sys.argv[2])

# 并排: 真值不动, 生成冠沿 x 平移到真值右侧
gap = (gt.bounds[1][0] - gt.bounds[0][0]) * 1.3
gen.apply_translation([gap, 0, 0])

pl = pv.Plotter(window_size=(1600, 900))
pl.add_mesh(to_pv(gt), color="royalblue", smooth_shading=True, label="GT 真值")
pl.add_mesh(to_pv(gen), color="mediumseagreen", smooth_shading=True, label="Generated 生成")
pl.add_axes()
pl.add_legend()
pl.add_text("左: 真值(蓝)   右: AI生成(绿)   — 同一颗牙 f33\n左键拖动=旋转 滚轮=缩放 中键=平移", font_size=12)
pl.reset_camera()
pl.show(interactive=True)
