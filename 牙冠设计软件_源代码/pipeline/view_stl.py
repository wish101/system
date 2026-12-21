# -*- coding: utf-8 -*-
"""交互式 STL/OBJ 查看器: python view_stl.py <文件1> [文件2 ...]"""
import sys
import numpy as np
import pyvista as pv
import trimesh

def to_pv(m):
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)

colors = ["mediumseagreen", "royalblue", "tomato", "gold"]
pl = pv.Plotter(window_size=(1400, 900))
for i, p in enumerate(sys.argv[1:]):
    m = trimesh.load(p)
    pl.add_mesh(to_pv(m), color=colors[i % 4], smooth_shading=True,
                label=p.split("\\")[-1])
pl.add_axes()
pl.add_legend()
pl.show()
