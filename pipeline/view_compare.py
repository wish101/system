"""真值冠与生成冠等比例同步对照，保留双方原始坐标。"""
import sys

import numpy as np
import pyvista as pv
import trimesh
from matplotlib.colors import LinearSegmentedColormap

from dental_scene import add_surface, distances, frame, studio, surface


def build_comparison(gen_stl, gt_stl, *, off_screen=False):
    gen = trimesh.load(gen_stl, force="mesh")
    gt = trimesh.load(gt_stl, force="mesh")
    bounds = np.stack([np.minimum(gt.bounds[0], gen.bounds[0]),
                       np.maximum(gt.bounds[1], gen.bounds[1])])
    reference, generated = surface(gt), surface(gen)
    generated["distance"] = distances(generated.points, reference)

    pl = pv.Plotter(shape=(1, 2), window_size=(1500, 850), off_screen=off_screen,
                    border_color="#435d72", title="Crown Studio | Comparison")
    for i, (mesh, color, label) in enumerate([
        (reference, "#f6e8d6", "REFERENCE"),
        (generated, "#35cebc", "GENERATED    /    [H] Distance"),
    ]):
        pl.subplot(0, i)
        studio(pl)
        solid = add_surface(pl, mesh, color)
        pl.add_text(label, font_size=12, position="upper_left", color="white")
        frame(pl, bounds, padding=1.25)
    pl.link_views()
    palette = LinearSegmentedColormap.from_list(
        "distance", ["#3443aa", "#10b9b2", "#ffdb67", "#f2604b"])
    heat = add_surface(pl, generated, scalars="distance", cmap=palette,
                       clim=(0, 0.6), show_scalar_bar=False)
    bar = pl.add_scalar_bar("Distance to reference (mm)", mapper=heat.mapper,
                            color="white", n_labels=4, fmt="%.1f", width=0.72,
                            position_x=0.14, position_y=0.06)
    heat.visibility = False
    bar.SetVisibility(False)

    def toggle_heat():
        heat.visibility = not heat.visibility
        solid.visibility = not heat.visibility
        bar.SetVisibility(heat.visibility)
        pl.render()

    pl.add_key_event("h", toggle_heat)
    return pl


def main(gen_stl: str, gt_stl: str):
    build_comparison(gen_stl, gt_stl).show()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
