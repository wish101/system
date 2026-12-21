"""离线查看器回归测试。python -m unittest discover -s pipeline -p test_visualization.py"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from crown_viewer import seat_upper
from dental_scene import arch_surface, distances, load_arch, surface
from export_html_viewer import demo, ROOT


class VisualizationTests(unittest.TestCase):
    def test_distance_to_face_interior(self):
        triangle = trimesh.Trimesh([[0, 0, 0], [4, 0, 0], [0, 4, 0]], [[0, 1, 2]])
        pts = np.array([[1, 1, 0], [1, 1, -0.25], [1, 1, 0.5]])
        np.testing.assert_allclose(distances(pts, surface(triangle)), [0, 0.25, 0.5])

    def test_display_preserves_scan(self):
        mesh, labels = load_arch(next((ROOT / "samples/teeth3ds_sample").glob("*/*.obj")))
        original = mesh.vertices.copy()
        ids = labels.copy()
        view = arch_surface(mesh, labels, 33, remove=True)
        self.assertLess(view.n_cells, len(mesh.faces))
        self.assertGreater(view["margin"].max(), 4)
        np.testing.assert_array_equal(mesh.vertices, original)
        np.testing.assert_array_equal(ids, labels)

    def test_seating_is_repeatable(self):
        lower = trimesh.creation.box()
        upper = lower.copy()
        for _ in range(2):
            seat_upper(lower, upper)
            self.assertAlmostEqual(upper.bounds[0, 2] - lower.bounds[1, 2], 0.3)

    def test_demo(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "demo.html"
            demo(out)
            html = out.read_text(encoding="utf-8")
        self.assertNotIn("<script src=", html)
        self.assertNotIn("/*SCENE*/", html)
        data = json.loads(html.split("const scene = ")[1].split(";\n")[0])
        self.assertFalse(data["paired"])
        self.assertIn("33", data["arch"]["teeth"])
        self.assertEqual(len(data["arch"]["teeth"]), 12)
        model = data["models"][0]
        self.assertAlmostEqual(model["median"], 0.097, places=3)
        self.assertAlmostEqual(model["p95"], 0.347, places=3)


if __name__ == "__main__":
    unittest.main()
