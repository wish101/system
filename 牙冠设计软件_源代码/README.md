# 牙冠设计软件 · 源代码包

这份是**纯源代码**，7.16 MB / 82 个文件，可直接上传网盘、发邮件或提交代码仓库。
它和 `牙冠设计软件_整包\` 里的代码**逐字节一致**（从整包原样拷出，未做任何改写），只是去掉了运行环境、数据和权重。

## 一、源代码在哪里

1. **整包里本来就有**：`牙冠设计软件_整包\` 下的 `ToothCraft\`、`pipeline\`、`toothcraft_app\` 三个目录就是全部源码（76 个代码/配置文件），README 的目录结构表里也列了。整包 53.8 GiB 的体积几乎全部来自 `.venv\`（4.77 GiB）和 `data\algo_data\`（48.84 GiB），源码只占约 7 MB。
2. **单独一份便于转发**：即本文件夹 `牙冠设计软件_源代码\`。

## 二、目录结构与分层

| 目录 | 文件数 | 作用 |
|---|---|---|
| `ToothCraft\configs\` | 8 | Hydra 训练/测试配置，含本机适配的 `train_local.yaml`、`train_smoke.yaml` |
| `ToothCraft\model\` | 9 | 条件扩散核心：`gaussian_diffusion.py`、`samplers.py`、`resnet3d.py`、`condition.py`、`net_util.py` |
| `ToothCraft\dataset\` | 3 | 64³ SDF 数据加载 `teethloader.py` |
| `ToothCraft\utils\` | 4 | 指标、调度器、求解器、计量 |
| `ToothCraft\AugmentPipeline\` | 25 | 上游推理/增强管线：牙弓解析、镜像、SDF 网格工具、配置 |
| `pipeline\` | 29 | 自建全流程脚本：造数据、导出、后处理、指标、可视化、样本加载 |
| `toothcraft_app\` | 4 | 软件本体：`app.py`（HTTP 服务 + 推理调度）、`static/index.html`（中文界面）、离线 `plotly.min.js`、`samples_index.json`（15727 病例索引） |
| `启动软件.bat` | 1 | 启动器（整包版本，会重写 `pyvenv.cfg` 并打开浏览器） |

### 关键自建脚本（`pipeline\`）

- `step1_make_splits.py` / `batch_gen.py` / `gen_defect_sample.py`：把 15726 个口扫病例造为残损-真值配对样本
- `export_for_training.py`：导出 train 12602 / val 3124 训练格式
- `export_for_inference.py` / `inference_toothcraft.py`：单次推理入口
- `sdf_utils.py` / `sdf_postprocess.py`：SDF 后处理、语义裁剪、marching cubes
- `candidate_compare.py` / `use_trained_weights.py` / `verify_*.py`：三模型对比、权重装载、逐环节校验
- `teeth3ds_loader.py`：读取逐顶点 FDI 标注的口扫 OBJ/JSON
- `compare_three_viewer.py` / `interactive_viewer.py` / `plot_loss.py`：3D 对比页、loss 曲线

### 相对上游代码做过的适配（都在源码里）

- 路径改为相对定位：`app.py` 的 `REPO = P / "ToothCraft"`、`teeth3ds_loader.py` 的 `_HERE`、`inference_toothcraft.py` 的 `REPO`
- `net_util.py`：xformers/triton 不可用时回退到 PyTorch SDPA
- 整包 `.venv\Lib\site-packages\` 内的 `sitecustomize.py` 轴序 shim、纯 Python `noise` 与 `mesh2sdf2` wheel，绕开本机编译链（属于运行环境，不在本包）
- `app.py`：两阶段展示（残损模型 → 生成后模型）、红色对侧同名牙、任务串行队列、STL/OBJ/SDF 下载
- `启动软件.bat`：`chcp 65001`、`%~dp0` 自适应路径、`pyvenv.cfg` 重写

## 三、怎么运行

**方式 A（推荐，零配置）**：把本文件夹里的 `ToothCraft\`、`pipeline\`、`toothcraft_app\`、`启动软件.bat` 覆盖到 `牙冠设计软件_整包\` 的同名位置，双击 `启动软件.bat`。整包已自带 Python 3.13 环境、数据和微调权重。

**方式 B（自己重建环境）**：按 `requirements.txt` 装依赖，另外需要
- 微调权重 `牙冠设计模型_可上传包\牙冠设计模型_v1.zip`（160 MB，diff 362 / control 198 张量）
- 数据 `data\algo_data\`（15726 个 npz + 口扫 OBJ/JSON，48.84 GiB，本包内**不含**）
- Python 3.13 + CUDA 12.8 对应的 torch

本包内的 `启动软件.bat` 会去找 `.venv\Scripts\python.exe`，单独使用时需相应修改；保留它在这里是为了让源码包与整包保持完全一致。

## 四、不含的内容

`.venv\`(4.77 GiB)、`python_base\`(0.04 GiB)、`data\algo_data\`(48.84 GiB)、`ToothCraft\my_checkpoints_finetune\`(权重)、运行时 `output\` 与 `__pycache__`。
权重、模型卡、加载示例见独立交付物 `牙冠设计模型_可上传包\`；只看效果用 `牙冠设计_成果展示.html`(5.9 MB 单文件离线 3D 对比)。
