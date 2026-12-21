# 数据驱动的个性化牙冠智能设计系统

基于口内扫描（IOS）数据的单牙冠生成系统：给定含牙齿分割标注的口扫数据与目标牙位，
自动构造缺损样本、调用 SDF 扩散模型（ToothCraft）补全牙冠，输出水密可 3D 打印的
单独牙冠模型（OBJ/STL），并附五层自动化验证体系与交互可视化。

> 课程实践项目对应任务书见 [`项目目标.md`](项目目标.md)。

---

## 先看三维演示

已有 `data/crown_demo.html` 时，直接用支持 WebGL 2 的 Chrome 或 Edge 打开。页面内嵌网格，无需联网。首次从源码生成时，在仓库根目录执行以下命令（Python 3.12）。

```bash
python -m pip install numpy scipy "trimesh>=4,<5" "pyvista>=0.48,<0.50"
python pipeline/visualize.py demo
```

Windows 也可以双击 `pipeline/run_crown_viewer.bat` 生成并打开演示。优先使用仓库的 `.venv`，找不到时使用系统 Python。演示仅需随仓库附带的样例，无需 ToothCraft 或显卡推理。

- **牙弓定位**　点击 FDI 牙位，聚焦后可观察邻牙。牙弓按 OBJ 同名 JSON 着色，底座默认隐藏，可手动恢复。颜色过渡和法线平滑只用于显示。
- **牙冠对比**　左侧为候选或缺损输入，右侧为真值。拖动旋转、滚轮缩放、右键平移，双击恢复视角。热图表示左侧顶点到右侧三角面的无符号距离，单位 mm，0.6 mm 以上同色。中位数和 P95 使用未截断的距离。导出图片会保存当前视角和热图色标。
- **数据边界**　内置牙弓 C3TQ47Z0 与 FDI 33 牙冠 STL 缺乏配对依据，分开演示。选择其他牙位只改变牙弓高亮。导出页面含模型数据，分享前请确认授权。

## 一、现有成果

### 1. 端到端管线（已全部打通并验证）

```
口扫 OBJ + 分割 JSON (Teeth3DS 格式)
 → [Step1] 患者级数据划分（3DTeethSeg22 官方划分, train/val/test = 300/300/300 患者, 零交叉）
 → [Step3] 目标牙提取 + 邻牙上下文 + 归一化          ~10s
 → [Step4] 合成缺损构造 + 64³ SDF 转换               ~20s
 → [Step7] ToothCraft 条件扩散采样（100 步）          ~35s
 → [Step6] 语义裁剪 + 反归一化 + 网格修复            ~5s
 → 输出: 单独牙冠 OBJ/STL（水密, 颈缘自然轮廓）
 合计 ~1 分钟/颗牙（RTX 5060 Laptop 实测）
```

### 2. 数据资产

| 资产 | 规模 | 位置 |
|---|---|---|
| 缺损训练对 | 15,726 个 npz（cond+gt+bounds+FDI），21 GB | `data/defect_samples/{train,val}/` |
| AI 生成牙冠 | f31–f36 六个牙位 STL | `data/inference_out/crown/` |
| 真值对照冠 | f33/f36/f41/f47 STL | `data/crowns_verify/` |
| 交互查看器 | HTML（牙位选择、同步对比、距离热图） | `data/crown_demo.html` |

> 数据文件不入库（体积原因），由管线从原始数据集一键重建。

### 3. 生成质量（患者 01J24RCK 实测）

| 牙位 | 残缺输入 IoU | AI 生成冠 IoU | masked L1 |
|---|---:|---:|---:|
| f32 | 0.883 | **0.930** | 0.014 |
| f33 | 0.831 | **0.951** | 0.024 |
| f31（轻缺损） | 0.910 | 0.891 | 0.026 |

生成冠 IoU 量级高于 ToothCraft 原论文报告值（81.8%，测试集不同仅作参考）。

### 4. 已修复的第三方代码缺陷（相对作者原始仓库）

| 问题 | 修复 |
|---|---|
| `make_holes_3ds` 基元尺寸参数传错（实际仅牙尺寸 4–9%，缺损不足） | 按论文口径：≤3 基元、单基元 0.2–0.5 牙尺寸 |
| 修正步骤按 cond 自身 bbox 再归一化 → cond/gt 坐标系漂移（实测标签违例 47%） | marching cubes 顶点按已验证坐标约定直接转回 [-1,1]，cond/gt 严格同坐标系 |
| `fdi_neighbours` 返回错误牙位号（36→[5,7]，应为[35,37]） | 已修复并通过全部牙位验证 |
| requirements 漏列 xformers / shapely / rtree | 已补，见下方环境说明 |

---

## 二、数据集来源与许可

| 数据 | 来源 | 许可 | 用途 |
|---|---|---|---|
| Teeth3DS+ 口扫与分割（1,800 对） | [官方项目](https://crns-smartvision.github.io/teeth3ds/)，OSF 发布；论文 arXiv:2210.06094 | CC BY-NC-ND 4.0 | 主数据：牙弓网格+逐顶点 FDI 分割 |
| ToothCraft 预训练权重（7 个 .pth） | [HuggingFace DejvaX/ToothCraft](https://huggingface.co/DejvaX/ToothCraft)，仓库 [VISAPP_ToothCraft](https://github.com/ikarus1211/VISAPP_ToothCraft)（VISAPP 2026, DOI 10.5220/0014646500004084） | AGPL-3.0（代码）/ 权重见 HF 页 | SDF 扩散补全模型 |
| 3DTeethLand 关键点标注（340 例） | 同 Teeth3DS+ 发布 | 同上 | 辅助验证（本管线暂未使用） |
| 划分清单 | 3DTeethSeg22 challenge 官方 public/private 划分 | — | 患者级 train/val/test |

> 引用：Ben-Hamadou et al., Teeth3Ds+: An Extended Benchmark for Intra-oral 3D Scans
> Analysis, arXiv:2210.06094, 2022；Pukanec et al., From Synthetic Data to Real
> Restorations: Diffusion Model for Patient-specific Dental Crown Completion,
> VISAPP 2026, pp. 734–742。
>
> **本仓库包含管线代码和少量演示样例，不含完整数据集**；数据获取与许可遵守上述原始发布。

---

## 三、如何保证结果正确

五层自动化验证，全部通过后才进入下一步（验证脚本与生成器同仓库，可随时复跑）：

| 层 | 验证内容 | 判据 | 脚本 |
|---|---|---|---|
| L1 环境基石 | SDF 转换体积保真、布尔差/并/交语义、噪声幅度、坐标约定 | 球体体积误差<10%、语义断言 | `verify_env.py`（11/11） |
| L2 提取层 | labels/instances 一致性、目标牙 bounds、切片包含性、归一化变换复算 | 变换复算 maxΔ=0 | `verify_loader.py`（24 牙位全过） |
| L3 样本层 | 形状/类型、gt 体积保真、布尔差不变式（新物质仅限表面带）、缺损存在与位置、可视化抽查 | 违例<8% 且 90% 限表面 2 体素 | `verify_gen.py`（train/val 各抽 10 全过） |
| L4 后处理层 | 水密、尺寸量级（±30%）、**gt 重建面 vs 原始真实牙面距离**（反归一化硬证据） | 中位 0.17–0.21mm | `verify_postprocess.py`（全过） |
| L5 推理层 | 生成冠 vs 真值 masked IoU/L1，且不劣于残缺输入 | IoU>0.85 | `verify_inference.py`（全过） |

坐标约定（mesh2sdf 体素网格：节点半格偏移、轴序 [x,y,z]、域 [-1,1]³）经实验固化于
`common.py`，全部脚本统一引用，避免坐标系误判（排查期间曾三次靠它定位假设错误）。

---

## 四、能力边界（重要）

1. **非临床可用**：生成冠为研究/演示级。边缘精度约 0.2mm（临床要求 <0.12mm），
   组织面（内冠空腔）缺失——**不能直接戴入患者口内或用于临床制作**。
2. **缺损为合成分布**：训练/测试缺损均为几何基元布尔差构造（真实龋坏/磨耗形态未覆盖）；
   对真实缺损的迁移能力未实测（作者论文在 16 例真实缺损上验证过模型本身）。
3. **分辨率极限**：64³ SDF 体素 ≈0.2mm，窝沟细节被平滑（作者论文同样承认）。
4. **上下文边缘带瑕疵**：口扫网格自交导致 SDF 符号判定在上下文边缘带出错
   （与作者管线一致），已验证不影响目标牙 bbox 区域。
5. **整颗牙缺失不直接支持**：目标牙位无表面时管线无法定位（模型本身具备整牙生成能力，
   需补 bounds 推算适配）。
6. **对颌咬合为近似**：Teeth3DS 上下颌未做咬合配准，咬合干涉分析采用"平移至轻接触"
   的近似咬合位。
7. **单牙位串行**：模型不支持多颗牙同时补全（作者明确说明），牙列级需求按牙位循环。
8. **整颗牙缺失生成是模型能力边界**（2026-12-18 实测）：天然缺牙患者（缺隙仅覆平坦牙龈，
   双邻牙齐全，缺隙宽 11.5mm 与文献 36 齿位 11.4mm 吻合）上端到端生成，输出为鞍状
   牙槽嵴填充面而非解剖牙冠（体积随 hint 窗口线性变化，扩大窗口无改善）。根因：
   训练合成缺损以部分缺损为主，且全部公开权重（normal/classfree/antag）均无牙位
   类别条件（实测 state_dict 无 label_emb）。generate_missing_tooth.py 已实现缺隙
   定位/上下文构造/邻接与咬合验证（v0-v5 全过），形态受模型边界限制。
9. **评价的三层分解**（2026-12-18 引入，verify_metrics.py）：对原牙总误差 0.454mm 中
   0.373mm 为 64³ SDF 离散化地板（表示精度极限，非模型责任），模型净贡献约 0.08mm。
   地板源自模型格式（预训练权重仅支持 64³），突破需 128³ 重训或后处理精化。

---

## 五、待推进工作

| 项 | 说明 | 优先级 |
|---|---|---|
| **真实缺牙数据验证** | ToothCraft 的 16 例 TESCAN 真实缺损未公开；已定位替代源 SS-IoSR（MICCAI 2026，同团队）真实缺陷口扫测试集（OSF 下载中）。接入后对真实缺损跑端到端并人工/量化评价 | 高 |
| **可视化交互完善** | 已支持网页选牙、多候选切换与真值对照。待补咬合干涉热图和演示视频录制 | 高 |
| ~~Chamfer Distance 指标~~ | ✅ 已实现：CD/F-score@0.5/1.0/IoU_antag口径(最小咬合间隙+接触点数)，见 verify_metrics.py（指标自检 6/6 解析精确） | 完成 |
| 咬合精确配准 | 近似咬合位（平移至轻接触）升级为 ICP 配准后重新评价咬合干涉 | 中 |
| 可戴入冠（组织面空腔） | 需真实预备牙桩数据（CrownFusion MICCAI 2026 数据集, prep_mesh.ply, 23.5GB, CC BY-NC-SA），已确认格式与对接方案 | 中 |
| 牙列级批量生成 | 按患者牙位循环 + 全弓咬合检查 | 低 |
| 大规模 val/test 指标统计 | 当前抽样 10/层，可扩展为全量分布 | 低 |

---

## 六、快速开始

```bash
# 环境: Python 3.12, RTX 50 系需 cu128 版 PyTorch
pip install numpy scikit-image trimesh "trimesh<5" hydra-core noise mesh2sdf \
            manifold3d wandb matplotlib shapely rtree pymeshfix "pyvista>=0.48,<0.50"
pip install torch xformers --index-url https://download.pytorch.org/whl/cu128

# 1) 数据划分(硬链接重组, 需本机 Teeth3DS 数据与 3DTeethSeg22 清单)
python pipeline/step1_make_splits.py && python pipeline/step1_make_splits.py --verify

# 2) 单样本缺损生成 + 验证
python pipeline/gen_defect_sample.py <obj> <out_dir>
python pipeline/verify_gen.py <out_dir>

# 3) 批量生成(断点续跑)
python pipeline/batch_gen.py 16

# 4) 推理出冠(需 ToothCraft checkpoints/)
python pipeline/inference_toothcraft.py <npz目录> <输出目录> 3

# 5) 可视化统一入口(子命令, 详见第七节)
python pipeline/visualize.py viewer <lower.obj> <upper.obj> <gen.stl> [gt.stl]  # 交互3D窗口(热图/剖切/测距)
python pipeline/visualize.py html   <lower.obj> <npz> viewer.html [upper.obj]   # Web查看器导出
python pipeline/visualize.py compare <gen.stl> <gt.stl>                          # 生成vs真值并排对照
python pipeline/visualize.py shot   <lower.obj> <upper.obj> <gen.stl> <gt.stl> <out前缀>  # 三视角渲染图
```

外部依赖：ToothCraft 仓库与权重（下载后置 `E:\数据\模型\VISAPP_ToothCraft`，路径在
`teeth3ds_loader.py` / `inference_toothcraft.py` 顶部常量处修改）。

---

## 七、可视化接口

统一入口 `pipeline/visualize.py`（demo 加快速开始第 5 条的四个子命令），亦可编程调用：

```python
from visualize import scene_viewer, export_html, side_by_side, scene_shots
scene_viewer(lower_obj, upper_obj, gen_stl, gt_stl)        # 交互窗口: h距离热图 c剖切 w线框 m测距 p截图 g/y 显隐
export_html(lower_obj, npz_path, "viewer.html", upper_obj)  # Web查看器(浏览器打开, 选牙与同步对比)
side_by_side(gen_stl, gt_stl)                               # 生成vs真值并排对照窗口
scene_shots(lower_obj, upper_obj, gen_stl, gt_stl, "out")   # 三视角渲染图 PNG
```

### 使用自己的数据

```bash
python pipeline/visualize.py html <lower.obj> <npz> viewer.html [upper.obj] --sdf-dir <推理输出的sdf目录>
```

此入口需要完整的 ToothCraft 预处理环境。提供同一样本的下颌 OBJ、同名 JSON 和 NPZ，程序按 `<下颌OBJ文件名去扩展名>_f<牙位>_sample*.npy` 搜索候选，默认目录为 `data/inference_out/sdf`。缺少推理结果时只对比缺损输入和真值。匹配样本可在牙弓中预览替换，须自行确认坐标系一致。可选上颌以原始坐标显示，未做咬合配准。

桌面 `viewer` 可用 `-` 代替缺失的上颌。按 F 切换全景和特写，G 隐藏牙弓，B 显示底座，T 切换真值冠，Y 显示沿 Z 方向近似就位的对颌。H 显示生成冠到原始牙弓的距离，C 拖动剖切，W 切换线框，M 开关两点测距，P 保存图片。缺少 JSON 时保留原牙弓。桌面 `compare` 维持左真值、右生成的顺序，H 显示生成冠到真值冠的距离。两种距离均不能用作咬合干涉判据。

运行 `python -m unittest discover -s pipeline -p test_visualization.py` 检查样例导出、显示数据、对颌平移及点到三角面的距离。

功能设计参考开源项目 DQ Dental CAD（Apache 2.0,
https://github.com/ZoliQua/Dental-CAD-Designer）的 viewer 能力集（距离热图/剖切/测量/
边缘对照），实现基于 pyvista 自研。本地交互窗口从脚本会话启动时请使用独立进程
（PowerShell Start-Process），否则输入焦点可能不正常；Web HTML 方案无此限制，
推荐作为主展示途径。

## 八、仓库内容

```
pipeline/          全部管线脚本与验证程序（见上表）
项目目标.md        课程任务书原文与资源对应
README.md          本文档
```
