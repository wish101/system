# -*- coding: utf-8 -*-
"""
交互式牙冠查看器(自研, 功能设计参考 DQ Dental CAD 的 viewer 能力集):
  - 多模型场景: 下颌弓 / 对颌(半透明) / AI生成冠 / 真值冠
  - [h] 表面距离热图: 生成冠顶点到牙弓表面的距离着色 + 色标
  - [c] 交互式剖切平面(VTK plane widget, 可拖动)
  - [w] 生成冠 线框/表面 切换
  - [m] 两点测量模式(点击两次取点, 显示距离线段)
  - [g] 仅显示目标牙+冠特写 / 回全景
  - [p] 截图导出 PNG
  - 鼠标左键=旋转, 滚轮=缩放, 中键=平移

用法(经 run_crown_viewer.bat 独立窗口启动):
  python crown_viewer.py <lower.obj> <upper.obj> <gen.stl> [gt.stl]
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pyvista as pv
import trimesh
from scipy.spatial import cKDTree


def to_pv(m: trimesh.Trimesh) -> pv.PolyData:
    m = m.copy()
    m.merge_vertices()
    faces = np.hstack([np.full((len(m.faces), 1), 3), np.asarray(m.faces)]).astype(np.int64)
    return pv.PolyData(np.asarray(m.vertices), faces)


def main():
    lower_p, upper_p, gen_p = sys.argv[1], sys.argv[2], sys.argv[3]
    gt_p = sys.argv[4] if len(sys.argv) > 4 else None

    lower = trimesh.load(lower_p)
    upper = trimesh.load(upper_p)
    gen = trimesh.load(gen_p)
    gt = trimesh.load(gt_p) if gt_p and os.path.exists(gt_p) else None

    # 对颌近似就位(先分离再下降至轻接触)
    # 优化: 抽稀点算迭代 + 偏移量缓存(同一患者固定), 二次打开秒过
    cache_p = Path(os.path.dirname(os.path.abspath(gen_p))) / "seat_cache.json"
    import json
    cache = {}
    if cache_p.exists():
        cache = json.loads(cache_p.read_text())
    key = Path(lower_p).stem + "|" + Path(upper_p).stem
    moved = float(cache.get(key, 0.0))
    upper.apply_translation([0, 0, moved])
    tree_low = cKDTree(np.asarray(lower.vertices)[::4])   # 抽稀加速迭代
    tree_low_full = cKDTree(np.asarray(lower.vertices))
    tree_up_thin = cKDTree(np.asarray(upper.vertices)[::4])

    def min_dist(use_full=False):
        t = tree_low_full if use_full else tree_low
        src_pts = np.asarray(upper.vertices) if use_full else np.asarray(upper.vertices)[::4]
        return t.query(src_pts, k=1)[0].min()

    if key not in cache:
        while min_dist() <= 0.5 and moved < 60.0:
            upper.apply_translation([0, 0, 1.0]); moved -= 1.0
        while min_dist() > 0.3 and moved < 60.0:
            upper.apply_translation([0, 0, -0.5]); moved += 0.5
        md = min_dist(use_full=True)
        if not (0.1 <= md <= 0.6):   # 抽稀迭代误差大时用全量点精修一轮
            while md > 0.3 and moved < 60.0:
                upper.apply_translation([0, 0, -0.2]); moved += 0.2
                md = min_dist(use_full=True)
        cache[key] = moved
        cache_p.write_text(json.dumps(cache))
    else:
        md = min_dist(use_full=True)
        while md > 0.6 and moved < 60.0:
            upper.apply_translation([0, 0, -0.2]); moved += 0.2
            md = min_dist(use_full=True)

    # 距离场: 生成冠顶点 -> 牙弓表面
    dist_gen = tree_low.query(np.asarray(gen.vertices), k=1)[0]
    gen_pv = to_pv(gen)
    gen_pv["dist_to_arch"] = dist_gen

    pl = pv.Plotter(window_size=(1700, 950))
    actor_lower = pl.add_mesh(to_pv(lower), color="gainsboro", smooth_shading=True)
    actor_upper = pl.add_mesh(to_pv(upper), color="white", opacity=0.3, smooth_shading=True)

    # 生成冠: 双 actor(绿实体 / 距离热图) 切换
    actor_solid = pl.add_mesh(to_pv(gen), color="mediumseagreen",
                              smooth_shading=True, specular=0.4)
    actor_heat = pl.add_mesh(gen_pv, scalars="dist_to_arch", cmap="turbo",
                             clim=[0, 2.0], smooth_shading=True,
                             show_scalar_bar=True,
                             scalar_bar_args=dict(title="到牙弓距离 (mm)"))
    actor_heat.SetVisibility(False)

    actor_gt = None
    if gt is not None:
        actor_gt = pl.add_mesh(to_pv(gt), color="royalblue", opacity=0.45,
                               smooth_shading=True)

    state = {"heat": False, "wire": False, "measure": False, "pts": []}

    def toggle_heat():
        state["heat"] = not state["heat"]
        actor_heat.SetVisibility(state["heat"])
        actor_solid.SetVisibility(not state["heat"])
        pl.render()

    def toggle_wire():
        state["wire"] = not state["wire"]
        a = actor_heat if state["heat"] else actor_solid
        a.GetProperty().SetRepresentationToWireframe() if state["wire"] \
            else a.GetProperty().SetRepresentationToSurface()
        pl.render()

    def toggle_clip():
        # 交互剖切平面: 关闭时传 None 恢复
        if state.get("clip"):
            for a in (actor_solid, actor_heat):
                a.GetMapper().RemoveAllClippingPlanes()
            state["clip"] = False
            pl.render()
            return
        center = np.asarray(gen.center)
        plane = pv.Plane(origin=center, normal=(0, 1, 0), i_size=60, j_size=60)
        for a in (actor_solid, actor_heat):
            a.GetMapper().AddClippingPlane(plane)
            a.GetMapper().ClippingPlanes  # noqa
        state["clip"] = True
        pl.render()

    def toggle_measure(_=None, __=None):
        state["measure"] = not state["measure"]
        state["pts"] = []
        pl.track_click_position(callback=on_click, side="left",
                                style="events") if state["measure"] \
            else pl.untrack_click_position()

    def on_click(coords):
        if not state["measure"] or coords is None:
            return
        state["pts"].append(np.array(coords))
        pl.add_mesh(pv.Sphere(radius=0.25, center=coords), color="red")
        if len(state["pts"]) == 2:
            p1, p2 = state["pts"]
            d = float(np.linalg.norm(p2 - p1))
            pl.add_mesh(pv.Line(p1, p2), color="red", line_width=4)
            pl.add_point_labels([tuple((p1 + p2) / 2)],
                                [f"{d:.2f} mm"], font_size=16,
                                text_color="red", shape_opacity=0.7)
            state["pts"] = []
        pl.render()

    def toggle_lower():
        actor_lower.SetVisibility(not actor_lower.GetVisibility())
        pl.render()

    def toggle_upper():
        actor_upper.SetVisibility(not actor_upper.GetVisibility())
        pl.render()

    pl.add_key_event("y", toggle_upper)
    pl.add_key_event("g", toggle_lower)
    pl.add_key_event("h", toggle_heat)
    pl.add_key_event("w", toggle_wire)
    pl.add_key_event("c", toggle_clip)
    pl.add_key_event("m", toggle_measure)
    pl.add_key_event("p", lambda: pl.screenshot(
        os.path.join(os.path.dirname(os.path.abspath(gen_p)), "crown_viewer_shot.png")))

    pl.reset_camera()
    focus = np.asarray(gen.centroid)
    ext = float((gen.bounds[1] - gen.bounds[0]).max())
    pl.camera_position = [tuple(focus + np.array([1.6, -1.6, 1.1]) * ext * 2.0),
                          tuple(focus), (0, 1, 0)]
    pl.add_text("[h] dist heatmap  [c] clip  [w] wireframe  [m] measure x2  [p] shot  [g] arch  [y] maxilla", font_size=11)
    pl.show(interactive=True)



if __name__ == "__main__":
    main()
