# -*- coding: utf-8 -*-
"""
把自训练产出的 checkpoint 转成推理脚本可直接加载的目录。

用法:
    python use_trained_weights.py [源weights目录] [目标目录]

默认:
    源 = C:/Users/wisho/Downloads/ToothCraft/exps/teeth_normal/weights
    目标 = C:/Users/wisho/Downloads/ToothCraft/my_checkpoints

逻辑: 在源目录里找迭代号最大的 check_diff_*.pth / check_control_*.pth,
      提取 state_dict, 存成推理脚本期望的两个固定文件名。
只提取 state_dict, 不含 optimizer/scaler, 文件更小、加载更快。
"""
import sys
import re
from pathlib import Path

import torch


def pick_latest(directory: Path, prefix: str):
    """返回 (迭代号, 路径); 无匹配返回 (None, None)。"""
    cands = []
    for p in directory.glob(f"{prefix}_*.pth"):
        m = re.search(r"_(\d+)\.pth$", p.name)
        if m:
            cands.append((int(m.group(1)), p))
    if not cands:
        return None, None
    return max(cands, key=lambda x: x[0])


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(r"C:\Users\wisho\Downloads\ToothCraft\exps\teeth_normal\weights")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else \
        Path(r"C:\Users\wisho\Downloads\ToothCraft\my_checkpoints")
    dst.mkdir(parents=True, exist_ok=True)

    mapping = [
        ("check_diff", "ToothCraft_normal_diff_branch.pth"),
        ("check_control", "ToothCraft_normal_control_branch.pth"),
    ]
    found = False
    for prefix, out_name in mapping:
        it, p = pick_latest(src, prefix)
        if p is None:
            print(f"[跳过] {prefix}: 源目录无 check_*.pth")
            continue
        sd = torch.load(p, map_location="cpu", weights_only=False)
        state = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
        out = dst / out_name
        torch.save({"state_dict": state}, out)
        print(f"[OK] {p.name} (iter={it}) -> {out.name}  "
              f"({out.stat().st_size/1024/1024:.1f} MB, {len(state)} tensors)")
        found = True

    if not found:
        print("[错误] 没找到任何 checkpoint。请确认训练已跑过并保存了权重。")
        sys.exit(1)
    print(f"\n完成。推理时设置环境变量 TOOTHCRAFT_CKPT={dst}")
    print("Git Bash:   export TOOTHCRAFT_CKPT='" + str(dst).replace("\\", "/") + "'")
    print("PowerShell: $env:TOOTHCRAFT_CKPT='" + str(dst) + "'")


if __name__ == "__main__":
    main()
