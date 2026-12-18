"""交互牙冠查看器。缺少对颌时用 - 代替上颌路径。"""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh
from scipy.spatial import cKDTree
from vtkmodules.vtkCommonDataModel import vtkPlane

from dental_scene import (add_surface, arch_surface, distances, frame, load_arch,
                          nearest_tooth, studio, surface)


def seat_upper(lower, upper):
    """仅沿 Z 近似就位。由 XY 相邻顶点计算从上方降至近接触的平移量。"""
    lo, hi = lower.vertices, upper.vertices
    tree = cKDTree(lo[:, :2])
    shift = -np.inf
    # 对每一对水平间距不超过 0.3 mm 的顶点求保持 0.3 mm 间距所需高度。
    for start in range(0, len(hi), 8192):
        chunk = hi[start:start + 8192]
        pairs = tree.sparse_distance_matrix(cKDTree(chunk[:, :2]), 0.3,
                                            output_type="ndarray")
        if len(pairs):
            dz = lo[pairs["i"], 2] - chunk[pairs["j"], 2]
            shift = max(shift, np.max(dz + np.sqrt(np.maximum(0.09 - pairs["v"]**2, 0))))
    if not np.isfinite(shift):
        shift = lo[:, 2].max() - hi[:, 2].min()
    upper.apply_translation((0, 0, shift))


def build_viewer(lower_p, upper_p, gen_p, gt_p=None, *, off_screen=False):
    lower, labels = load_arch(lower_p)
    gen = trimesh.load(gen_p, force="mesh")
    selected = nearest_tooth(lower, labels, gen)
    model = surface(gen)
    model["distance"] = distances(model.points, surface(lower))

    pl = pv.Plotter(window_size=(1500, 900), off_screen=off_screen,
                    title="Crown Studio | 3D")
    studio(pl)
    pl.enable_anti_aliasing("msaa")
    arch = arch_surface(lower, labels, selected, remove=True)
    trimmed = arch.clip_scalar(scalars="margin", value=4) if labels.any() else arch
    lower_actor = add_surface(pl, trimmed)
    full_actor = add_surface(pl, arch)
    full_actor.visibility = False

    upper_actor = None
    if upper_p and upper_p != "-":
        upper = trimesh.load(upper_p, force="mesh")
        seat_upper(lower, upper)
        upper_actor = add_surface(pl, surface(upper), "#b4cde7", opacity=0.28)
        upper_actor.visibility = False

    solid = add_surface(pl, model, "#35cebc")
    heat = add_surface(pl, model, scalars="distance", cmap="viridis",
                       clim=(0, 2), show_scalar_bar=False)
    bar = pl.add_scalar_bar("Distance to scan (mm)", mapper=heat.mapper,
                            color="white", fmt="%.1f", width=0.42,
                            position_x=0.29, position_y=0.04)
    reference = None
    if gt_p:
        reference = add_surface(pl, surface(trimesh.load(gt_p, force="mesh")), "#8bb8ff")
    state = dict(heat=False, wire=False, clip=False, measure=False, arch=True,
                 full=False, reference=False, focus=True)
    actors = [solid, heat] + ([reference] if reference else [])

    def refresh():
        solid.visibility = not state["heat"] and not state["reference"]
        heat.visibility = state["heat"] and not state["reference"]
        bar.SetVisibility(heat.visibility)
        if reference:
            reference.visibility = state["reference"]
        lower_actor.visibility = state["arch"] and not state["full"]
        full_actor.visibility = state["arch"] and state["full"]
        for actor in actors:
            actor.prop.style = "wireframe" if state["wire"] else "surface"
        title = ("REFERENCE" if state["reference"] else
                 "DISTANCE TO SCAN" if state["heat"] else "GENERATED")
        if state["measure"]:
            title += "   /   Pick two points"
        pl.add_text(title, position="upper_left", color="white", font_size=14,
                    name="mode", shadow=False)
        pl.render()

    def toggle(key):
        state[key] = not state[key]
        if key == "heat":
            state["reference"] = False
        if key == "focus":
            if state["focus"]:
                frame(pl, gen.bounds, padding=1.58)
            else:
                frame(pl, lower.bounds, (0.15, -1, 1.8), padding=0.82)
        if key == "clip":
            if state["clip"]:
                plane = vtkPlane()

                def update_plane(normal, origin):
                    plane.SetNormal(normal)
                    plane.SetOrigin(origin)
                for actor in actors:
                    actor.mapper.AddClippingPlane(plane)
                pl.add_plane_widget(update_plane, normal="y", origin=gen.bounds.mean(0),
                                    bounds=model.bounds, color="#f5c879")
            else:
                pl.clear_plane_widgets()
                for actor in actors:
                    actor.mapper.RemoveAllClippingPlanes()
        if key == "measure":
            points.clear()
            if state["measure"]:
                pl.enable_surface_point_picking(callback=pick, left_clicking=True,
                                                show_point=False, show_message=False,
                                                picker="cell")
            else:
                pl.disable_picking()
                for name in ("point0", "point1", "line", "value"):
                    pl.remove_actor(name)
        refresh()

    points = []

    def pick(point):
        if len(points) == 2:
            points.clear()
            for name in ("point1", "line", "value"):
                pl.remove_actor(name)
        pl.add_mesh(pv.Sphere(radius=0.14, center=point), color="#ffd675",
                    pickable=False, name=f"point{len(points)}")
        points.append(np.asarray(point).copy())
        if len(points) == 2:
            length = np.linalg.norm(points[1] - points[0])
            pl.add_mesh(pv.Line(*points), color="#ffd675", line_width=4,
                        name="line", pickable=False)
            pl.add_text(f"{length:.2f} mm", position="upper_right", font_size=16,
                        name="value", color="#ffd675")

    def toggle_upper():
        upper_actor.visibility = not upper_actor.visibility
        pl.reset_camera_clipping_range()
        pl.render()

    keys = {"f": "focus", "g": "arch", "b": "full", "h": "heat",
            "w": "wire", "c": "clip", "m": "measure"}
    if reference:
        keys["t"] = "reference"
    if upper_actor:
        pl.add_key_event("y", toggle_upper)
    for key, name in keys.items():
        pl.clear_events_for_key(key)
        pl.add_key_event(key, lambda action=name: toggle(action))
    pl.clear_events_for_key("p")
    pl.add_key_event("p", lambda: pl.screenshot(
        str(Path(gen_p).with_name("crown_viewer_shot.png")), scale=2))
    hints = "   ".join(f"[{k.upper()}] {v}" for k, v in keys.items())
    if upper_actor:
        hints += "   [Y] upper (unregistered)"
    pl.add_text(hints + "   [P] PNG", position="lower_left",
                font_size=10, color="#e3edf6", shadow=False)
    frame(pl, gen.bounds, padding=1.58)
    refresh()
    return pl


def main():
    build_viewer(*sys.argv[1:5]).show()


if __name__ == "__main__":
    main()
