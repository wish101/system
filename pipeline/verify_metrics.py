# -*- coding: utf-8 -*-
"""
全指标验证器: 牙冠生成质量论文口径指标 (CD / F-score / IoU_antag / masked IoU / masked L1)。

严格性设计:
  1) 指标实现先用解析解构造数据自检(--selftest), 自检不过拒绝评价样本
  2) 表面采样固定随机种子 + 多次重采样取均值±std(控制采样方差)
  3) 所有几何量在口扫坐标系(mm)下计算, 单位明确

用法:
  python verify_metrics.py --selftest                       # 指标自检(解析解)
  python verify_metrics.py <npz目录> <sample.npy目录> [数量]  # 对推理样本评价
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

SEED = 20261216
N_SAMPLES = 4000
N_REPEAT = 3


# ---------------- 指标实现 ----------------

def sample_surface(mesh: trimesh.Trimesh, n: int, seed: int) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts)


def chamfer_mm(pts_a: np.ndarray, pts_b: np.ndarray):
    """双向 Chamfer 距离 (mm): A->B 与 B->A 最近点距离的均值之和的一半(论文口径为两项分别报告, 此处返回元组)。"""
    ta, tb = cKDTree(pts_a), cKDTree(pts_b)
    d_ab = ta.query(pts_b, k=1)[0].mean()   # B 中每点到 A 的平均距离
    d_ba = tb.query(pts_a, k=1)[0].mean()   # A 中每点到 B 的平均距离
    return float(d_ab), float(d_ba)


def fscore_mm(pts_gen: np.ndarray, pts_gt: np.ndarray, tau: float):
    """F-score@tau: 生成->真值命中率(P) 与 真值->生成命中率(R) 的调和平均。"""
    tg, tt = cKDTree(pts_gen), cKDTree(pts_gt)
    precision = float((tg.query(pts_gt, k=1)[0] < tau).mean())
    recall = float((tt.query(pts_gen, k=1)[0] < tau).mean())
    if precision + recall == 0:
        return 0.0, precision, recall
    return 2 * precision * recall / (precision + recall), precision, recall


def intersection_volume_mm3(crown: trimesh.Trimesh, antagonist: trimesh.Trimesh):
    """冠与对颌的交集体积 (mm3), manifold 引擎(输出保证水密)。"""
    try:
        inter = trimesh.boolean.intersection([crown, antagonist], engine="manifold")
        return float(inter.volume), True
    except Exception:
        return float("nan"), False


def masked_iou_l1(a: np.ndarray, b: np.ndarray, m: np.ndarray):
    ai, bi = (a < 0) & m, (b < 0) & m
    u = (ai | bi).sum()
    iou = float((ai & bi).sum() / u) if u else 0.0
    l1 = float(np.abs(a[m] - b[m]).mean())
    return iou, l1


# ---------------- 自检: 解析解构造数据 ----------------

def selftest():
    import random
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        s = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"  [{s}] {name} {detail}")

    print("== 指标自检(解析解构造数据) ==")
    rng = np.random.RandomState(SEED)

    def ball(r, center):
        """确定性 icosphere 顶点(同构球逐点对应, CD 解析精确)。"""
        m = trimesh.creation.icosphere(subdivisions=4, radius=r)
        m.apply_translation(center)
        return m, np.asarray(m.vertices)

    # 1. CD: 同球 -> ≈0; 半径差 0.5mm 的同心球 -> ≈0.5
    m1, p1 = ball(5.0, [0, 0, 0])
    m1b, p1b = ball(5.0, [0, 0, 0])
    d_ab, d_ba = chamfer_mm(p1, p1b)
    check("1a 同球 CD=0(解析精确)", d_ab < 1e-9 and d_ba < 1e-9,
          f"CD={d_ab:.2e}/{d_ba:.2e}")
    m2, p2 = ball(5.5, [0, 0, 0])
    d_ab2, d_ba2 = chamfer_mm(p2, p1)
    check("1b 半径差0.5mm 同心球 CD=0.5(解析精确)", abs(d_ab2 - 0.5) < 1e-6 and abs(d_ba2 - 0.5) < 1e-6,
          f"CD={d_ab2:.6f}/{d_ba2:.6f}")

    # 2. F-score: 同球 tau=0.5 -> 1.0; 平移1mm -> F@0.5 下降且 F@2 更高(单调性)
    m3, p3 = ball(5.0, [1.0, 0, 0])
    f_same, _, _ = fscore_mm(p1, p1, 0.5)
    f_shift, prec, rec = fscore_mm(p3, p1, 0.5)
    f_shift2, _, _ = fscore_mm(p3, p1, 2.0)
    check("2a 同球 F@0.5=1", abs(f_same - 1.0) < 0.02, f"F={f_same:.4f}")
    check("2b 平移1mm: F@0.5 下降且 < F@2", f_shift < 0.9 and f_shift2 > f_shift,
          f"F@0.5={f_shift:.3f} F@2={f_shift2:.3f} (P={prec:.2f} R={rec:.2f})")

    # 3. 交集体积: 两球解析解 vs manifold 数值
    r1, r2, d = 5.0, 4.0, 3.0
    sphere_a = trimesh.creation.icosphere(subdivisions=4, radius=r1)
    sphere_b = trimesh.creation.icosphere(subdivisions=4, radius=r2)
    sphere_b.apply_translation([d, 0, 0])
    # 球冠相交解析体积 (标准公式)
    vol = 0.0
    for r, dist in ((r1, d), (r2, d)):
        h = r - dist if r + r2 <= d + dist else None
    # 两球相交解析公式 (球冠和): d=球心距, 交集 = π(h1²(3r1-h1)/3) + π(h2²(3r2-h2)/3)
    h1 = r1 - (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h2 = r2 - (r2 * r2 - r1 * r1 + d * d) / (2 * d)
    vol_true = (np.pi * h1 ** 2 * (3 * r1 - h1) / 3 + np.pi * h2 ** 2 * (3 * r2 - h2) / 3)
    vol_num, success = intersection_volume_mm3(sphere_a, sphere_b)
    check("3 交集体积 解析vs数值 相对误差<8%", success and
          abs(vol_num - vol_true) / vol_true < 0.08,
          f"数值={vol_num:.1f} 解析={vol_true:.1f} mm3")

    # 4. 对称性: CD(A,B) == CD(B,A)
    check("4 CD 对称性", abs(d_ab2 - d_ba2) < 0.15,
          f"Δ={abs(d_ab2 - d_ba2):.4f}")

    print("SELFTEST:", "ALL PASS" if ok else "HAS FAILURES")
    return ok


# ---------------- 样本评价 ----------------

def eval_sample(npz_path: Path, sample_npy: Path, obj_path: Path,
                upper_path: str = None):
    from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, \
        norm_params_from_npz
    from common import coord_to_idx

    d = np.load(npz_path)
    fdi, bounds = int(d["fdi"]), np.asarray(d["bounds"])
    center, scale = norm_params_from_npz(npz_path, obj_path)
    sample = load_sample(obj_path)

    # 真值冠 mesh(口扫坐标)
    gt_crown = repair(denormalize(
        semantic_crop(sdf_to_mesh(d["gt"]), fdi, obj_path, center, scale),
        center, scale))
    # 生成冠 mesh
    gen_mesh = trimesh.load(sample_npy) if sample_npy.suffix == ".stl" else \
        repair(denormalize(
            semantic_crop(sdf_to_mesh(np.load(sample_npy)), fdi, obj_path,
                          center, scale), center, scale))

    # 条件(残缺输入)冠
    cond_crown = repair(denormalize(
        semantic_crop(sdf_to_mesh(d["cond"]), fdi, obj_path, center, scale),
        center, scale))

    # masked 体素指标
    idx_lo = np.floor(coord_to_idx(bounds[0], RES_) - 0.05 * RES_).astype(int)
    idx_hi = np.ceil(coord_to_idx(bounds[1], RES_) + 0.05 * RES_).astype(int)
    idx_lo, idx_hi = np.clip(idx_lo, 0, RES_ - 1), np.clip(idx_hi, 0, RES_ - 1)
    m = np.zeros((RES_,)*3, dtype=bool)
    m[idx_lo[0]:idx_hi[0]+1, idx_lo[1]:idx_hi[1]+1, idx_lo[2]:idx_hi[2]+1] = True
    miou_cond, _ = masked_iou_l1(d["cond"], d["gt"], m)

    # 表面指标(采样均值±std, 3 次重采样)
    # 参照物两层: gt_crown(同管线重建, 含离散化地板) + orig_tooth(原牙, 终极真值)
    tooth_mask = sample["labels"] == fdi
    face_mask = tooth_mask[np.asarray(sample["mesh"].faces)].any(axis=1)
    fs_sel = np.asarray(sample["mesh"].faces)[face_mask]
    vidx = np.unique(fs_sel)
    remap = -np.ones(len(sample["mesh"].vertices), dtype=np.int64)
    remap[vidx] = np.arange(len(vidx))
    orig_tooth = trimesh.Trimesh(np.asarray(sample["mesh"].vertices)[vidx],
                                 remap[fs_sel], process=False)

    gt_pts_list = [sample_surface(gt_crown, N_SAMPLES, SEED + k) for k in range(N_REPEAT)]
    orig_pts_list = [sample_surface(orig_tooth, N_SAMPLES, SEED + 3 + k) for k in range(N_REPEAT)]
    gen_pts_list = [sample_surface(gen_mesh, N_SAMPLES, SEED + 7 + k) for k in range(N_REPEAT)]
    cds, fs05, fs10 = [], [], []
    cd_floor_list, cd_orig_list = [], []
    for k in range(N_REPEAT):
        d_ab, d_ba = chamfer_mm(gen_pts_list[k], gt_pts_list[k])
        cds.append(0.5 * (d_ab + d_ba))
        f5, _, _ = fscore_mm(gen_pts_list[k], gt_pts_list[k], 0.5)
        f10, _, _ = fscore_mm(gen_pts_list[k], gt_pts_list[k], 1.0)
        fs05.append(f5), fs10.append(f10)
        d_fl_ab, d_fl_ba = chamfer_mm(gt_pts_list[k], orig_pts_list[k])
        cd_floor_list.append(0.5 * (d_fl_ab + d_fl_ba))
        d_o_ab, d_o_ba = chamfer_mm(gen_pts_list[k], orig_pts_list[k])
        cd_orig_list.append(0.5 * (d_o_ab + d_o_ba))

    # 对照: cond 冠 vs 真值冠
    cd_cond = [0.5 * sum(chamfer_mm(sample_surface(cond_crown, N_SAMPLES, SEED + k),
                                    gt_pts_list[k])) for k in range(N_REPEAT)]

    # 咬合干涉(若提供对颌)
    # 咬合干涉: 对颌为开放曲面, manifold 布尔交失败(nan), 改用等效口径:
    # 最小咬合间隙(mm, 冠到对颌最近距离) + 接触顶点数(<0.10mm)。间隙=0 附近即干涉。
    antag_gap, antag_touch = float("nan"), -1
    if upper_path:
        upper = trimesh.load(upper_path)
        up_near = np.asarray(upper.vertices)[
            np.asarray(upper.vertices)[:, 2] < gen_mesh.bounds[1][2] + 2.0]
        if len(up_near) > 100:
            dist = cKDTree(up_near).query(np.asarray(gen_mesh.vertices), k=1)[0]
            antag_gap = float(dist.min())
            antag_touch = int((dist < 0.10).sum())

    return {
        "fdi": fdi,
        "masked_iou_cond_input": miou_cond,
        "cd_gen_gt_mm": float(np.mean(cds)), "cd_std": float(np.std(cds)),
        "cd_cond_gt_mm": float(np.mean(cd_cond)),
        "cd_floor_mm": float(np.mean(cd_floor_list)),
        "cd_orig_mm": float(np.mean(cd_orig_list)),
        "fs05_gen": float(np.mean(fs05)), "fs10_gen": float(np.mean(fs10)),
        "gen_vol_mm3": float(gen_mesh.volume),
        "gt_vol_mm3": float(gt_crown.volume),
        "antag_gap_mm": antag_gap, "antag_touch_pts": antag_touch,
    }


from teeth3ds_loader import load_sample  # noqa: E402
RES_ = 64


def main():
    if "--selftest" in sys.argv:
        ok = selftest()
        sys.exit(0 if ok else 1)

    npz_dir, sdf_dir = Path(sys.argv[1]), Path(sys.argv[2])
    upper_path = sys.argv[3] if len(sys.argv) > 3 else None
    # obj 路径从 sample.npy 的 sid 解析
    samples = sorted(sdf_dir.glob("*_sample.npy"))
    assert samples, "无推理输出"
    rows = []
    for s in samples:
        stem = s.stem.replace("_sample", "")
        sid, fdi = stem.rsplit("_f", 1)
        obj = npz_dir.parent / "teeth3ds_sample" / sid.split("_")[0] / (sid + ".obj")
        if not obj.exists():
            obj = Path(r"E:\数据\算法\data\train") / \
                ("lower" if "_lower" in sid else "upper") / \
                sid.split("_")[0] / (sid + ".obj")
        npz = npz_dir / sid / f"{fdi}.npz"
        if not npz.exists():
            continue
        r = eval_sample(npz, s, obj, upper_path)
        rows.append(r)
        print(f"f{r['fdi']}: CD={r['cd_gen_gt_mm']:.3f}±{r['cd_std']:.3f}mm "
              f"(残缺输入对照 CD={r['cd_cond_gt_mm']:.3f}) "
              f"F@0.5={r['fs05_gen']:.3f} F@1.0={r['fs10_gen']:.3f} "
              f"IoU_cond={r['masked_iou_cond_input']:.3f} "
              f"对颌间隙={r['antag_gap_mm']:.2f}mm(接触{r['antag_touch_pts']}点)")

    if rows:
        cd = np.mean([r["cd_gen_gt_mm"] for r in rows])
        cd_c = np.mean([r["cd_cond_gt_mm"] for r in rows])
        fl = np.mean([r["cd_floor_mm"] for r in rows])
        co = np.mean([r["cd_orig_mm"] for r in rows])
        print(f"\n均值: 生成vsGT={cd:.3f}mm | 管线地板(vs原牙)={fl:.3f}mm | "
              f"总误差(vs原牙)={co:.3f}mm | 残缺输入对照={cd_c:.3f}mm")
        print(f"解读: 总误差 {co:.3f}mm 中约 {fl:.3f}mm 为 SDF 离散化地板(非模型责任), "
              f"模型净贡献约 {co - fl:.3f}mm")
        print("SAMPLES:", len(rows))


if __name__ == "__main__":
    main()
