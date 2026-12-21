# -*- coding: utf-8 -*-
"""
可视化统一入口。子命令:
  demo     从仓库样例导出离线网页，无需模型权重
           python visualize.py demo [out.html]

  viewer   交互式 3D 场景窗口(可旋转/热图/剖切/测距/截图)
           python visualize.py viewer <lower.obj> <upper.obj或-> <gen.stl> [gt.stl]
  html     导出 Web 交互查看器(单 HTML, 浏览器打开, 选牙和同步对比)
           python visualize.py html <lower.obj> <npz> <out.html> [upper.obj]
  compare  生成冠 vs 真值冠 并排对照窗口
           python visualize.py compare <gen.stl> <gt.stl>
  shot     三视角(咬合45/正面/侧面)渲染图 PNG
           python visualize.py shot <lower.obj> <upper.obj> <gen.stl> <gt.stl> <out前缀>

编程接口(等价):
    from visualize import scene_viewer, export_html, side_by_side, scene_shots
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------- 编程接口 ----------------

def scene_viewer(lower_obj: str, upper_obj: str, gen_stl: str,
                 gt_stl: str = "", interactive: bool = True):
    """交互式 3D 场景窗口。键位: h热图 c剖切 w线框 m测距 p截图 g牙弓 y对颌 f全景 t真值 b底座。"""
    import crown_viewer
    plotter = crown_viewer.build_viewer(lower_obj, upper_obj, gen_stl, gt_stl,
                                        off_screen=not interactive)
    if interactive:
        plotter.show()
    return plotter


def export_html(lower_obj: str, npz_path: str, out_html: str,
                upper_obj: str = "", sdf_dir: str = ""):
    """导出 Web 交互查看器 HTML。"""
    import export_html_viewer
    export_html_viewer.export_html(lower_obj, npz_path, out_html, upper_obj, sdf_dir)


def side_by_side(gen_stl: str, gt_stl: str):
    """生成冠 vs 真值冠 并排对照窗口(不叠加)。"""
    import view_compare
    view_compare.main(gen_stl, gt_stl)


def scene_shots(lower_obj: str, upper_obj: str, gen_stl: str, gt_stl: str,
                out_prefix: str):
    """三视角(咬合45/正面/侧面)离屏渲染 PNG。"""
    import visualize_scene
    argv_backup = sys.argv
    sys.argv = ["visualize_scene", lower_obj, upper_obj, gen_stl, gt_stl,
                out_prefix]
    try:
        visualize_scene.main()
    finally:
        sys.argv = argv_backup


# ---------------- CLI ----------------

def _cli():
    import argparse
    ap = argparse.ArgumentParser(description="牙冠可视化统一入口")
    sub = ap.add_subparsers(dest="cmd", required=True)

    demo = sub.add_parser("demo", help="导出内置样例查看器")
    demo.add_argument("out_html", nargs="?", default="data/crown_demo.html")

    v = sub.add_parser("viewer", help="交互式 3D 场景窗口")
    v.add_argument("lower_obj")
    v.add_argument("upper_obj")
    v.add_argument("gen_stl")
    v.add_argument("gt_stl", nargs="?")

    h = sub.add_parser("html", help="导出 Web 交互查看器 HTML")
    h.add_argument("lower_obj")
    h.add_argument("npz")
    h.add_argument("--sdf-dir", help="推理输出的 sdf 目录")
    h.add_argument("out_html")
    h.add_argument("upper_obj", nargs="?")

    c = sub.add_parser("compare", help="生成冠 vs 真值 并排对照")
    c.add_argument("gen_stl")
    c.add_argument("gt_stl")

    s = sub.add_parser("shot", help="三视角渲染图")
    s.add_argument("lower_obj")
    s.add_argument("upper_obj")
    s.add_argument("gen_stl")
    s.add_argument("gt_stl")
    s.add_argument("out_prefix")

    a = ap.parse_args()
    if a.cmd == "demo":
        import export_html_viewer
        export_html_viewer.demo(a.out_html)
    elif a.cmd == "viewer":
        scene_viewer(a.lower_obj, a.upper_obj, a.gen_stl, a.gt_stl or "")
    elif a.cmd == "html":
        export_html(a.lower_obj, a.npz, a.out_html, a.upper_obj or "", a.sdf_dir or "")
    elif a.cmd == "compare":
        side_by_side(a.gen_stl, a.gt_stl)
    elif a.cmd == "shot":
        scene_shots(a.lower_obj, a.upper_obj, a.gen_stl, a.gt_stl, a.out_prefix)


if __name__ == "__main__":
    _cli()
