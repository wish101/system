# -*- coding: utf-8 -*-
"""
评估 ToothCraft 预训练模型在本项目数据(val)上的扩散训练损失。
与作者 train.py 完全同口径: 同一 training_losses 函数/参数, 随机时间步覆盖 [0,1000)。

严格性:
  - 固定种子可复现; 每样本 K 个随机时间步(覆盖全区间)
  - 输出: 总体分布(均值/中位/P90/最大), 按 t 三段分解(低/中/高噪声), 逐样本明细
  - 高损失样本自动列出(数据质量筛查)

用法: python evaluate_loss.py <npz目录> [样本数=10] [每样本时间步=20]
"""
import os
import sys
from pathlib import Path

REPO = Path(r"E:\数据\模型\VISAPP_ToothCraft")
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from omegaconf import OmegaConf

from model.network import initialize_control_net, initialize_diff_net
from model.diffusion import initialize_diff_model
from model.diffusion.gaussian_diffusion import get_named_beta_schedule
from teeth3ds_loader import load_sample
from sdf_postprocess import norm_params_from_npz

CKPT = REPO / "checkpoints"
RES = 64
SEED = 20261218


def main():
    npz_dir = Path(sys.argv[1])
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    n_t = int(sys.argv[3]) if len(sys.argv) > 3 else 20

    cfg = OmegaConf.load(REPO / "configs/test/test_normal.yaml")
    OmegaConf.merge(OmegaConf.load(REPO / "configs/test/test_cfg.yaml"), cfg)
    cfg.net.unet_activation = "SiLU"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)

    diff_model = initialize_diff_net(cfg).to(device)
    control_model = initialize_control_net(cfg).to(device)
    betas = get_named_beta_schedule(cfg.diffusion.beta_schedule,
                                    cfg.diffusion.step, cfg.diffusion.scale_ratio)
    diffusion = initialize_diff_model(betas, cfg, cfg.diffusion.model)
    diff_model.load_state_dict(torch.load(
        CKPT / "ToothCraft_normal_diff_branch.pth", map_location=device,
        weights_only=False)["state_dict"])
    control_model.load_state_dict(torch.load(
        CKPT / "ToothCraft_normal_control_branch.pth", map_location=device,
        weights_only=False)["state_dict"])
    diff_model.eval(), control_model.eval()
    print("模型加载完成\n")

    npz_list = sorted(npz_dir.rglob("*.npz"))
    # 每样本取一个牙位(首个), 共 n_samples 个样本
    chosen, seen = [], set()
    for p in npz_list:
        sid = p.parent.name
        if sid not in seen:
            seen.add(sid)
            chosen.append(p)
        if len(chosen) >= n_samples:
            break
    assert chosen, "无 npz"

    all_losses = []          # (sample, t, loss)
    per_sample = {}
    for idx, npz in enumerate(chosen):
        d = np.load(npz)
        fdi = int(d["fdi"])
        sid = npz.parent.name
        gt = torch.from_numpy(np.clip(d["gt"], -1, 1)).float() \
            .unsqueeze(0).unsqueeze(1).to(device)
        inc = torch.from_numpy(np.clip(d["cond"], -1, 1)).float() \
            .unsqueeze(0).unsqueeze(1).to(device)
        kwargs = {"y": None, "antag": None, "noise_save_path": None, "hint": inc}

        # respacing 后的实际时间轴(均匀覆盖全区间), 逐时间步计算(batch=1 防 OOM)
        ts = torch.linspace(0, diffusion.num_timesteps - 1, n_t).long()
        losses = []
        for t_i in ts:
            t_t = t_i.unsqueeze(0).to(device)
            with torch.no_grad():
                tl = diffusion.training_losses(
                    model=diff_model, control_model=control_model,
                    x_start=gt, hint=inc, t=t_t,
                    weighted_loss=False, model_kwargs=kwargs)
            losses.append(float(tl["loss"][0]))
        all_losses.extend([(sid, int(t), l) for t, l in zip(ts.tolist(), losses)])
        per_sample[sid] = float(np.mean(losses))
        print(f"[{idx+1}/{len(chosen)}] {sid} f{fdi}: loss 均值={np.mean(losses):.5f} "
              f"中位={np.median(losses):.5f} 最大={max(losses):.5f}")

    arr = np.array([l for _, _, l in all_losses])
    ts_all = np.array([t for _, t, _ in all_losses])
    print("\n===== 总体 =====")
    print(f"样本数 {len(per_sample)} | 时间步总数 {len(arr)}")
    print(f"loss: 均值={arr.mean():.5f} 中位={np.median(arr):.5f} "
          f"P90={np.percentile(arr, 90):.5f} 最大={arr.max():.5f} 最小={arr.min():.5f}")

    print("\n按噪声水平三段分解:")
    for name, lo, hi in (("低噪声 t<300 (细节)", 0, 300),
                         ("中噪声 300<=t<650", 300, 650),
                         ("高噪声 t>=650 (全局形状)", 650, 1000)):
        seg = arr[(ts_all >= lo) & (ts_all < hi)]
        if len(seg):
            print(f"  {name}: 均值={seg.mean():.5f} (n={len(seg)})")

    worst = sorted(per_sample.items(), key=lambda kv: -kv[1])[:3]
    print("\n损失最高的 3 个样本(数据质量筛查线索):")
    for s, v in worst:
        print(f"  {s}: {v:.5f}")


if __name__ == "__main__":
    main()
