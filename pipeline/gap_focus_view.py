# -*- coding: utf-8 -*-
"""缺隙特写: 生成冠(绿) + 牙弓(灰) + 对颌(白透明), 相机锁定缺隙中心。
用法: python gap_focus_view.py <生成冠.stl> <lower.obj> [upper.obj] [截图路径]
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
lower = trimesh.load(sys.argv[2])
upper = trimesh.load(sys.argv[3]) if len(sys.argv) > 3 else None
shot = sys.argv[4] if len(sys.argv) > 4 else None

pv.OFF_SCREEN = bool(shot)
pl = pv.Plotter(window_size=(1600, 950), off_screen=bool(shot))
pl.add_mesh(to_pv(lower), color="gainsboro", smooth_shading=True, opacity=0.55)
if upper is not None:
    pl.add_mesh(to_pv(upper), color="white", opacity=0.25, smooth_shading=True)
pl.add_mesh(to_pv(gen), color="mediumseagreen", smooth_shading=True,
            specular=0.5, label="AI generated crown")
pl.add_legend()

focus = np.asarray(gen.centroid)
ext = float((gen.bounds[1] - gen.bounds[0]).max())
pl.camera_position = [tuple(focus + np.array([1.4, -1.4, 1.0]) * ext * 3.0),
                      tuple(focus), (0, 1, 0)]
pl.camera.zoom(1.3)
pl.add_text("green = AI generated crown in the gap", font_size=12)

if shot:
    pl.screenshot(shot)
    print("screenshot:", shot)
else:
    pl.show(interactive=True)
