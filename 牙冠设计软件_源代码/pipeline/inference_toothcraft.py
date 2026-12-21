# -*- coding: utf-8 -*-
"""
Step 7: ToothCraft 独立推理入口(不依赖 wandb/hydra)。
加载预训练权重 -> 对 npz(cond) 做条件扩散采样 -> sample.npy -> 牙冠 STL。

用法:
    python inference_toothcraft.py <npz目录> <输出目录> [数量]
仅处理目录下前 N 个 npz(batch=1 逐个)。
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent / "ToothCraft"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "AugmentPipeline"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from omegaconf import OmegaConf

from model.network import initialize_control_net, initialize_diff_net
from model.diffusion import initialize_diff_model
from model.diffusion.gaussian_diffusion import get_named_beta_schedule
from sdf_postprocess import sdf_to_mesh, semantic_crop, denormalize, repair, \
    norm_params_from_npz

# 权重目录: 默认用开源权重; 设 TOOTHCRAFT_CKPT 可切到自训练 checkpoint 目录
# 目录内需含 ToothCraft_normal_diff_branch.pth / ToothCraft_normal_control_branch.pth
CKPT = Path(os.environ.get("TOOTHCRAFT_CKPT", str(REPO / "checkpoints")))
RES = 64

# teethloader.mirrored_fdi_label 的镜像表(对称牙位 -> 16 类)
MIRROR = {11: 0, 21: 0, 12: 1, 22: 1, 13: 2, 23: 2, 14: 3, 24: 3,
          15: 4, 25: 4, 16: 5, 26: 5, 17: 6, 27: 6, 18: 7, 28: 7,
          31: 8, 41: 8, 32: 9, 42: 9, 33: 10, 43: 10, 34: 11, 44: 11,
          35: 12, 45: 12, 36: 13, 46: 13, 37: 14, 47: 14, 38: 15, 48: 15}


def build_config():
    c1 = OmegaConf.load(REPO / "configs/test/test_normal.yaml")
    c2 = OmegaConf.load(REPO / "configs/test/test_cfg.yaml")
    cfg = OmegaConf.merge(c2, c1)     # test_normal 优先
    cfg.exp.batch_size = 1
    cfg.exp.save_preds = True
    cfg.misc.seed = 123
    # 作者 yaml 中这些字段显式为空(None), 代码默认值需要显式写回
    cfg.net.unet_activation = "SiLU"
    return cfg


def main():
    npz_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    max_n = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    cfg = build_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.misc.seed)

    # 构建网络 + 扩散
    diff_model = initialize_diff_net(cfg).to(device)
    control_model = initialize_control_net(cfg).to(device)
    betas = get_named_beta_schedule(cfg.diffusion.beta_schedule,
                                    cfg.diffusion.step, cfg.diffusion.scale_ratio)
    diffusion = initialize_diff_model(betas, cfg, cfg.diffusion.model)

    sd = torch.load(CKPT / "ToothCraft_normal_diff_branch.pth",
                    map_location=device, weights_only=False)
    diff_model.load_state_dict(sd["state_dict"])
    sd = torch.load(CKPT / "ToothCraft_normal_control_branch.pth",
                    map_location=device, weights_only=False)
    control_model.load_state_dict(sd["state_dict"])
    diff_model.eval()
    control_model.eval()
    print("权重加载完成")

    npz_list = sorted(npz_dir.rglob("*.npz"))[:max_n]
    assert npz_list, "无 npz"
    (out_dir / "sdf").mkdir(parents=True, exist_ok=True)
    (out_dir / "crown").mkdir(parents=True, exist_ok=True)

    for npz in npz_list:
        d = np.load(npz)
        fdi, bounds = int(d["fdi"]), np.asarray(d["bounds"])
        sid = npz.parent.name
        incomplete = torch.from_numpy(np.clip(d["cond"], -1, 1)).float() \
            .unsqueeze(0).unsqueeze(1).to(device)          # [1,1,64,64,64]

        model_kwargs = {"y": None, "antag": None, "noise_save_path": None,
                        "hint": incomplete}
        with torch.no_grad():
            gen = diffusion.p_sample_loop(
                model=diff_model, control_model=control_model,
                shape=[1, 1, RES, RES, RES], device=device,
                progress=True, noise=None, clip_denoised=False,
                model_kwargs=model_kwargs,
            ).detach().cpu().numpy()[0, 0]

        np.save(out_dir / "sdf" / f"{sid}_f{fdi}_sample.npy", gen.astype(np.float32))

        # 后处理 -> 口扫坐标牙冠
        mesh = sdf_to_mesh(gen)
        obj_path = (Path(r"C:\Users\wisho\Downloads\system-main\system-main\data\algo_data\train") /
                    ("lower" if "_lower" in sid else "upper") /
                    (sid.split("_")[0]) / (sid + ".obj"))
        center, scale = norm_params_from_npz(npz, obj_path)
        crown_norm = semantic_crop(mesh, fdi, obj_path, center, scale)
        crown = repair(denormalize(crown_norm, center, scale))
        stem = f"{sid}_f{fdi}_gen"
        crown.export(out_dir / "crown" / f"{stem}.obj")
        crown.export(out_dir / "crown" / f"{stem}.stl")
        print(f"[OK] {sid} f{fdi}: sample.npy + 牙冠已导出 "
              f"(水密={crown.is_watertight}, 体积={crown.volume:.0f}mm3)")

    print("推理完成")


if __name__ == "__main__":
    main()
