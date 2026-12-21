# -*- coding: utf-8 -*-
"""
ToothCraft Crown Studio - 微调牙冠模型的本地可视化软件后端。

零新增依赖: Python 标准库 http.server + 已装好的 torch/plotly/trimesh/pyvista。
启动: .venv\\Scripts\\python.exe toothcraft_app\\app.py  (或双击 启动软件.bat)
浏览器访问: http://127.0.0.1:8765

设计要点:
  - 权重懒加载并常驻缓存, 之后每次生成只需一次扩散采样(约 20s)
  - 推理任务串行队列(GPU 单卡), 前端轮询状态
  - 3D 视图用离线 plotly.js, 完全不联网
  - 样本索引后台构建并落盘缓存, 第二次启动秒开
"""
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

APP = Path(__file__).resolve().parent
P = APP.parent
REPO = P / "ToothCraft"
CKPT = REPO / "my_checkpoints_finetune"
PIPELINE = P / "pipeline"
ALGO = P / "data" / "algo_data"
DEFECT = ALGO / "defect_samples"
TEST_NPZ = P / "data" / "test_npz"
OUTROOT = APP / "output"
STATIC = APP / "static"
INDEX_CACHE = APP / "samples_index.json"
PORT = int(os.environ.get("TOOTHCRAFT_PORT", 8765))
RES = 64

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "AugmentPipeline"))
sys.path.insert(0, str(PIPELINE))
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- 全局状态
STATE = {
    "index_ready": False,
    "index_progress": 0,
    "samples": [],
    "device": "",
}
TASKS = {}
TASK_LOCK = threading.Lock()
TASK_QUEUE = queue.Queue()
MODEL = None
MODEL_LOCK = threading.Lock()

INFO = {
    "name": "ToothCraft 牙冠智能设计工作台",
    "model": "牙冠设计模型 v1",
    "weights_dir": str(CKPT),
    "desc": "基于患者数据训练的牙冠设计模型",
    "benchmark": {
        "input": 0.978, "scratch": 0.830, "open": 0.966, "finetune": 0.991,
    },
    "port": PORT,
}


def find_obj(sid):
    """sid(如 013FHA7K_lower) -> 原始口扫 OBJ 路径。"""
    jaw = "lower" if sid.endswith("_lower") else "upper"
    short = sid.rsplit("_", 1)[0]
    for split in ("train", "val", "test"):
        p = ALGO / split / jaw / short / (sid + ".obj")
        if p.exists():
            return p
    return None


def sample_key(path):
    """样本唯一 id: 相对 data 目录的 POSIX 路径。"""
    try:
        return path.relative_to(P / "data").as_posix()
    except ValueError:
        return path.as_posix()


def build_index():
    """后台扫描全部 npz, 提取 fdi/iou 并缓存为 json。"""
    if INDEX_CACHE.exists():
        try:
            data = json.loads(INDEX_CACHE.read_text(encoding="utf-8"))
            STATE["samples"] = data
            STATE["index_ready"] = True
            STATE["index_progress"] = len(data)
            print(f"[index] 从缓存加载 {len(data)} 个样本", flush=True)
            return
        except Exception as e:
            print("[index] 缓存损坏, 重建:", e, flush=True)

    import numpy as np
    files = sorted(DEFECT.rglob("*.npz")) + sorted(TEST_NPZ.rglob("*.npz"))
    STATE["index_progress"] = 0
    out = []
    for i, f in enumerate(files):
        try:
            d = np.load(f, allow_pickle=True)
            sid, fdi = f.parent.name, int(d["fdi"])
            iou = float(d["iou"]) if "iou" in d.files else -1.0
        except Exception:
            continue
        if find_obj(sid) is None:
            continue
        split = f.relative_to(DEFECT).parts[0] if f.is_relative_to(DEFECT) else "test"
        out.append({
            "id": sample_key(f), "sid": sid, "fdi": fdi, "iou": round(iou, 4),
            "split": split, "jaw": "下颌" if sid.endswith("_lower") else "上颌",
        })
        if i % 500 == 0:
            STATE["index_progress"] = i
            STATE["samples"] = list(out)   # 渐进可见, 前端无需等 19s
    out.sort(key=lambda x: (x["split"] != "test", x["sid"], x["fdi"]))
    STATE["samples"] = out
    STATE["index_ready"] = True
    STATE["index_progress"] = len(out)
    INDEX_CACHE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[index] 构建完成 {len(out)} 个样本", flush=True)


# ---------------------------------------------------------------- 推理引擎
def load_model():
    """加载微调权重并常驻缓存。"""
    global MODEL
    with MODEL_LOCK:
        if MODEL is not None:
            return MODEL
        import torch
        from omegaconf import OmegaConf
        from model.network import initialize_control_net, initialize_diff_net
        from model.diffusion import initialize_diff_model
        from model.diffusion.gaussian_diffusion import get_named_beta_schedule

        c1 = OmegaConf.load(REPO / "configs/test/test_normal.yaml")
        c2 = OmegaConf.load(REPO / "configs/test/test_cfg.yaml")
        cfg = OmegaConf.merge(c2, c1)
        cfg.exp.batch_size = 1
        cfg.exp.save_preds = True
        cfg.misc.seed = 123
        cfg.net.unet_activation = "SiLU"

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.misc.seed)
        diff_model = initialize_diff_net(cfg).to(device)
        control_model = initialize_control_net(cfg).to(device)
        betas = get_named_beta_schedule(
            cfg.diffusion.beta_schedule, cfg.diffusion.step,
            cfg.diffusion.scale_ratio)
        diffusion = initialize_diff_model(betas, cfg, cfg.diffusion.model)

        sd = torch.load(CKPT / "ToothCraft_normal_diff_branch.pth",
                        map_location=device, weights_only=False)
        diff_model.load_state_dict(sd["state_dict"])
        sd = torch.load(CKPT / "ToothCraft_normal_control_branch.pth",
                        map_location=device, weights_only=False)
        control_model.load_state_dict(sd["state_dict"])
        diff_model.eval()
        control_model.eval()
        STATE["device"] = (torch.cuda.get_device_name(0)
                           if device.type == "cuda" else "CPU")
        MODEL = {"cfg": cfg, "device": device, "diff": diff_model,
                 "control": control_model, "diffusion": diffusion}
        print("[model] 微调权重加载完成, device =", STATE["device"], flush=True)
        return MODEL


def mesh_trace(m, name, color, opacity, max_faces=50000):
    """trimesh -> plotly Mesh3d trace dict(大网格自动减面)。"""
    import numpy as np
    m = m.copy()
    m.merge_vertices()
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    if len(f) > max_faces:
        try:
            import pyvista as pv
            pf = np.hstack([np.full((len(f), 1), 3), f]).astype(np.int64)
            d = pv.PolyData(v, pf).decimate_pro(max_faces / len(f)).extract_surface()
            v, f = np.asarray(d.points), np.asarray(d.faces).reshape(-1, 4)[:, 1:]
        except Exception as e:
            print("[view] 减面失败, 使用原网格:", e, flush=True)
    r = lambda a: [round(float(x), 3) for x in a]
    return {
        "type": "mesh3d", "name": name,
        "x": r(v[:, 0]), "y": r(v[:, 1]), "z": r(v[:, 2]),
        "i": [int(x) for x in f[:, 0]], "j": [int(x) for x in f[:, 1]],
        "k": [int(x) for x in f[:, 2]],
        "color": color, "opacity": opacity, "flatshading": False,
        "lighting": {"ambient": 0.55, "diffuse": 0.8, "specular": 0.35},
        "hoverinfo": "name", "showlegend": True,
    }


FDI_MIRROR = {1: 2, 2: 1, 3: 4, 4: 3}


def mirror_fdi(fdi):
    """FDI 对侧同名牙: 左右象限互换, 牙序号不变 (36->46, 16->26)。"""
    q, n = divmod(int(fdi), 10)
    mq = FDI_MIRROR.get(q)
    return mq * 10 + n if mq else None


def symmetric_tooth_trace(sample, fdi, color="#e11d2e", opacity=0.94):
    """从牙弓中单独抽出对侧同名牙, 生成红色 trace 作为恒定形态参照。

    逐顶点 FDI 标注里, 三个顶点都同属镜像牙位才保留该面片, 避免边缘串色。
    """
    import numpy as np
    import trimesh
    mfdi = mirror_fdi(fdi)
    if mfdi is None:
        return None
    labels = np.asarray(sample["labels"])
    faces = np.asarray(sample["mesh"].faces)
    keep = (labels[faces] == mfdi).all(axis=1)
    if not keep.any():
        print(f"[view] 无对侧同名牙 FDI {mfdi} 标注, 跳过红色参照", flush=True)
        return None
    fi = np.flatnonzero(keep)
    used = np.unique(faces[fi].ravel())
    remap = np.full(len(sample["mesh"].vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    sub = trimesh.Trimesh(vertices=np.asarray(sample["mesh"].vertices)[used],
                          faces=remap[faces[fi]], process=False)
    return mesh_trace(sub, f"对侧同名牙 (FDI {mfdi})", color, opacity,
                      max_faces=12000)


def crown_from_sdf(sdf, d, obj_path, center, scale):
    """SDF -> 口扫坐标系的目标牙冠网格。"""
    from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair
    mesh = sdf_to_mesh(sdf)
    crown = semantic_crop(mesh, int(d["fdi"]), obj_path, center, scale)
    return repair(denormalize(crown, center, scale))


def run_preview(tid, t):
    """第一阶段: 只展示残损输入模型(及参照), 不加载权重、不跑扩散。"""
    import numpy as np
    from sdf_postprocess import norm_params_from_npz
    from teeth3ds_loader import load_sample

    sample = t["sample"]
    f = P / "data" / sample["id"]
    sid, fdi = sample["sid"], int(sample["fdi"])
    obj_path = find_obj(sid)
    if obj_path is None:
        raise FileNotFoundError(f"找不到 {sid} 对应的口扫 OBJ, 无法构建视图")

    t["phase"], t["progress"] = "载入残损模型", 30
    d = np.load(f, allow_pickle=True)
    center, scale = norm_params_from_npz(f, obj_path)
    smp = load_sample(obj_path)
    scene = smp["mesh"]

    t["phase"], t["progress"] = "构建三维视图", 72
    traces = [mesh_trace(scene, f"{sid} 牙弓", "#c9d2dc", 0.28)]
    try:
        ref = symmetric_tooth_trace(smp, fdi)
        if ref:
            traces.append(ref)
    except Exception as e:
        print("[view] 对侧牙参照构建失败(不影响主视图):", e, flush=True)
    traces += [
        mesh_trace(crown_from_sdf(d["gt"], d, obj_path, center, scale),
                   "真值冠 (参照)", "#4c7cf3", 0.35),
        mesh_trace(crown_from_sdf(d["cond"], d, obj_path, center, scale),
                   "残损模型 (输入)", "#f08a24", 0.9),
    ]
    t["traces"] = traces
    t["metrics"] = {"in_iou": round(float(d["iou"]), 4)}
    t["files"] = None
    t["phase"], t["progress"], t["state"] = "残损模型已载入", 100, "done"
    print(f"[task {tid}] 残损模型视图就绪: 输入 IoU={t['metrics']['in_iou']}",
          flush=True)


def run_generate(tid, t):
    import numpy as np
    import torch
    from sdf_postprocess import norm_params_from_npz
    from teeth3ds_loader import load_sample
    from verify_inference import masked_mask, miou, ml1

    sample = t["sample"]
    f = P / "data" / sample["id"]
    sid, fdi = sample["sid"], sample["fdi"]
    obj_path = find_obj(sid)
    if obj_path is None:
        raise FileNotFoundError(f"找不到 {sid} 对应的口扫 OBJ, 无法做语义裁剪")
    out_dir = OUTROOT / tid
    (out_dir / "sdf").mkdir(parents=True, exist_ok=True)
    (out_dir / "crown").mkdir(parents=True, exist_ok=True)

    t["phase"], t["progress"] = "加载微调模型权重", 8
    M = load_model()

    d = np.load(f, allow_pickle=True)
    center, scale = norm_params_from_npz(f, obj_path)
    bounds = np.asarray(d["bounds"])

    t["phase"], t["progress"] = "条件扩散采样 (100 步)", 25
    incomplete = torch.from_numpy(np.clip(d["cond"], -1, 1)).float() \
        .unsqueeze(0).unsqueeze(1).to(M["device"])
    kwargs = {"y": None, "antag": None, "noise_save_path": None,
              "hint": incomplete}
    with torch.no_grad():
        gen = M["diffusion"].p_sample_loop(
            model=M["diff"], control_model=M["control"],
            shape=[1, 1, RES, RES, RES], device=M["device"],
            progress=False, noise=None, clip_denoised=False,
            model_kwargs=kwargs,
        ).detach().cpu().numpy()[0, 0]
    sdf_file = out_dir / "sdf" / f"{sid}_f{fdi}_sample.npy"
    np.save(sdf_file, gen.astype(np.float32))

    t["phase"], t["progress"] = "网格后处理与导出", 62
    crown = crown_from_sdf(gen, d, obj_path, center, scale)
    stem = f"{sid}_f{fdi}_gen"
    stl_file = out_dir / "crown" / f"{stem}.stl"
    obj_file = out_dir / "crown" / f"{stem}.obj"
    crown.export(obj_file)
    crown.export(stl_file)

    t["phase"], t["progress"] = "质量评估", 78
    m = masked_mask(bounds)
    gen_iou, in_iou = miou(gen, d["gt"], m), miou(d["cond"], d["gt"], m)
    gen_l1, in_l1 = ml1(gen, d["gt"], m), ml1(d["cond"], d["gt"], m)
    passed = gen_iou > 0.85 and (gen_iou > in_iou if in_iou < 0.9
                                 else gen_iou > in_iou - 0.03)

    t["phase"], t["progress"] = "构建 3D 视图", 88
    smp = load_sample(obj_path)
    scene = smp["mesh"]
    traces = [mesh_trace(scene, f"{sid} 牙弓", "#c9d2dc", 0.28)]
    try:
        ref = symmetric_tooth_trace(smp, fdi)
        if ref:
            traces.append(ref)
    except Exception as e:
        print("[view] 对侧牙参照构建失败(不影响主视图):", e, flush=True)
    try:
        traces.append(mesh_trace(crown_from_sdf(d["gt"], d, obj_path, center, scale),
                                 "真值冠 (参照)", "#4c7cf3", 0.35))
        traces.append(mesh_trace(crown_from_sdf(d["cond"], d, obj_path, center, scale),
                                 "残损模型 (输入)", "#f08a24", 0.35))
    except Exception as e:
        print("[view] 参照网格构建失败(不影响生成):", e, flush=True)
    traces.append(mesh_trace(crown, "生成后模型", "#16b981", 0.95))

    metrics = {
        "gen_iou": round(gen_iou, 4), "in_iou": round(in_iou, 4),
        "gen_l1": round(gen_l1, 4), "in_l1": round(in_l1, 4),
        "volume": round(float(crown.volume), 1),
        "watertight": bool(crown.is_watertight),
        "n_verts": int(len(crown.vertices)),
        "n_faces": int(len(crown.faces)),
        "passed": bool(passed),
        "elapsed": round(time.time() - t["started"], 1),
    }
    t["traces"] = traces
    t["metrics"] = metrics
    t["files"] = {"stl": stl_file.name, "obj": obj_file.name,
                  "sdf": sdf_file.name}
    t["out_dir"] = str(out_dir)
    t["phase"], t["progress"], t["state"] = "完成", 100, "done"
    print(f"[task {tid}] 完成: IoU={gen_iou:.3f} 体积={metrics['volume']}mm3 "
          f"耗时={metrics['elapsed']}s", flush=True)


def worker():
    while True:
        tid = TASK_QUEUE.get()
        t = TASKS.get(tid)
        if t is None:
            continue
        t["state"] = "running"
        try:
            if t.get("stage") == "preview":
                run_preview(tid, t)
            else:
                run_generate(tid, t)
        except Exception as e:
            t["state"] = "error"
            t["message"] = f"{type(e).__name__}: {e}"
            t["traceback"] = traceback.format_exc()
            print(f"[task {tid}] 失败:", t["traceback"], flush=True)
        finally:
            TASK_QUEUE.task_done()


# ---------------------------------------------------------------- HTTP
MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript",
        ".css": "text/css", ".json": "application/json; charset=utf-8",
        ".png": "image/png", ".stl": "application/octet-stream",
        ".obj": "application/octet-stream", ".npy": "application/octet-stream"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8",
              extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _file(self, path, ctype=None, download=None):
        if not path.exists():
            return self._send(404, {"error": "not found"})
        ctype = ctype or MIME.get(path.suffix.lower(), "application/octet-stream")
        extra = None
        if download:
            extra = {"Content-Disposition":
                     f'attachment; filename="{download}"'}
        return self._send(200, path.read_bytes(), ctype, extra)

    def do_GET(self):
        u = urlparse(self.path)
        path, q = unquote(u.path), parse_qs(u.query)
        if path in ("/", "/index.html"):
            return self._file(STATIC / "index.html")
        if path.startswith("/static/"):
            return self._file(STATIC / path[len("/static/"):])
        if path == "/api/info":
            info = dict(INFO)
            info["index_ready"] = STATE["index_ready"]
            info["sample_count"] = len(STATE["samples"])
            info["device"] = STATE["device"]
            info["model_loaded"] = MODEL is not None
            return self._send(200, info)
        if path == "/api/samples":
            kw = (q.get("q", [""])[0]).strip().lower()
            limit = int(q.get("limit", ["300"])[0])
            arr = STATE["samples"]
            if kw:
                arr = [s for s in arr if kw in s["sid"].lower()
                       or kw in str(s["fdi"])]
            return self._send(200, {
                "ready": STATE["index_ready"],
                "progress": STATE["index_progress"],
                "total": len(arr), "samples": arr[:limit],
            })
        if path == "/api/status":
            tid = q.get("id", [""])[0]
            t = TASKS.get(tid)
            if not t:
                return self._send(404, {"error": "unknown task"})
            return self._send(200, {
                "state": t["state"], "stage": t.get("stage", "generate"),
                "phase": t["phase"], "progress": t["progress"],
                "elapsed": round(time.time() - t["started"], 1),
                "message": t.get("message", ""),
                "sample": t["sample"],
            })
        if path == "/api/result":
            tid = q.get("id", [""])[0]
            t = TASKS.get(tid)
            if not t:
                return self._send(404, {"error": "unknown task"})
            if t["state"] != "done":
                return self._send(202, {"state": t["state"]})
            return self._send(200, {
                "sample": t["sample"], "metrics": t["metrics"],
                "traces": t["traces"], "files": t["files"],
                "task_id": tid,
            })
        if path.startswith("/download/"):
            parts = path.strip("/").split("/")
            if len(parts) != 3:
                return self._send(400, {"error": "bad request"})
            _, tid, kind = parts
            t = TASKS.get(tid)
            if not t or "out_dir" not in t or kind not in t["files"]:
                return self._send(404, {"error": "file not found"})
            sub = "sdf" if kind == "sdf" else "crown"
            return self._file(Path(t["out_dir"]) / sub / t["files"][kind],
                              download=t["files"][kind])
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path not in ("/api/generate", "/api/preview"):
            return self._send(404, {"error": "not found"})
        stage = "preview" if u.path == "/api/preview" else "generate"
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            body = {}
        sid_key = body.get("sample_id", "")
        sample = next((s for s in STATE["samples"] if s["id"] == sid_key), None)
        if sample is None:
            return self._send(400, {"error": "未知样本", "sample_id": sid_key})
        # 同一时刻只允许一个任务在跑/排队
        with TASK_LOCK:
            for tid, t in TASKS.items():
                if t["state"] in ("queued", "running"):
                    return self._send(409, {
                        "error": "已有任务在进行中", "running_task": tid,
                        "phase": t["phase"], "stage": t.get("stage", "generate"),
                    })
            tid = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            TASKS[tid] = {
                "state": "queued", "stage": stage,
                "phase": "排队中", "progress": 0,
                "started": time.time(), "sample": sample,
                "traces": None, "metrics": None, "files": None,
            }
            TASK_QUEUE.put(tid)
        return self._send(200, {"task_id": tid})


def main():
    OUTROOT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=build_index, daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.daemon_threads = True
    print("=" * 62, flush=True)
    print("  ToothCraft 牙冠智能设计工作台", flush=True)
    print(f"  模型: {INFO['model']}  ({INFO['desc']})", flush=True)
    print(f"  权重: {CKPT}", flush=True)
    print(f"  打开浏览器: http://127.0.0.1:{PORT}", flush=True)
    print("  关闭窗口或按 Ctrl+C 退出", flush=True)
    print("=" * 62, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("已退出", flush=True)


if __name__ == "__main__":
    main()
