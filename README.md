# MIR-Fusion Studio · 组合图像检索

当前分支提供 Phase 11 的算法、Demo 和可重跑实验。在 FashionIQ 同类别图库中，用参考服装和英文修改指令检索目标。工作台默认使用 **CSMCIR + CLIP4Cir 等权 RRF**。扩展 RER、条件查询、CCM 和条件召回可在 Experiments 查看。330 条独立评价上，等权 RRF 的 M 为 66.67%，RER@300 为 68.33%，条件均值残差为 65.61%。本轮开发门控未选出替换默认算法的 Phase 11 配置。

## 安装与启动

推荐 Python 3.12。仅浏览冻结报告可使用 CPU。重新编码全量图库及复现实验建议使用 NVIDIA CUDA。记录的实验环境为 Windows、Python 3.12.16、PyTorch 2.12.1+cu130、RTX 5070 Ti Laptop。

~~~powershell
git clone --branch feature-update https://github.com/sjh2006724/VectoSearch-Multimodal-Semantic-Image-Retrieval.git
cd VectoSearch-Multimodal-Semantic-Image-Retrieval
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start_showcase.ps1
~~~

浏览器打开 [MIR-Fusion Showcase](http://localhost:8503/)。首页可以载入 FashionIQ 真实查询案例。在侧边栏切换检索工作台、案例回放、E1–E5 实验结果与技术架构。冻结指标随代码发布，图片展示和实时检索所需的本地资产见下节。

Windows 上建议在较短的目录下克隆，避免 PyTorch 安装遇到路径长度限制。也可运行 `python -m streamlit run app_showcase.py --server.port 8503`。如需启动原版 Demo，运行 `.\start_cuelens.ps1`（8502）。

若在支持 CUDA 13.0 的驱动环境中复现，可在安装其余依赖前，用官方 wheel 安装实验版本。其他 CUDA 环境应按 PyTorch 的安装指引选择匹配驱动的 wheel。

~~~powershell
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
$env:VECTO_DEVICE='cuda'
~~~

## 资产准备与实验复现

~~~powershell
.\start_cuelens.ps1 -Mode verify
.\start_cuelens.ps1 -Mode prepare
.\start_cuelens.ps1 -Mode reproduce
~~~

- `verify` 校验随分支发布的冻结清单和报告。
- `prepare` 获取固定版本的 FashionIQ 官方清单、验证图像及模型，校验 SHA-256，然后构建 dress 3,817、shirt 6,346、toptee 5,373 张的完整图库。模型为 CSMCIR、CLIP4Cir 和 OpenCLIP。首次需从 GitHub 与 Hugging Face 下载资产，CLIP4Cir 官方权重由三个分卷提取。建议预留 20 GB 磁盘空间，下载及建库可按缓存续跑。完成后即可在 Search 上传参考图并实时检索。
- `prepare -DataOnly` 只准备图像回放。模型和数据已放在规定位置时可用 `prepare -Offline`。跨平台命令为 `python -m cuelens.cir prepare --offline`，也支持 `--data-only`。
- `reproduce` 使用发布清单中的 330 条独立查询、60 条配对换图与 30 条实际计时查询重跑 E1–E5。自有结果写入 `results/phase11/`，发布报告在 `reports/phase11/`。官方目标图仅用于评价。在线延迟随设备和负载波动。

如下载受限，先在有网络的机器运行资产准备，再复制对应的模型和数据目录。可用 `VECTO_MODEL_CACHE`、`VECTO_FASHIONIQ`、`VECTO_CHECKPOINT` 指定本地缓存、FashionIQ 根目录和匹配的 OpenCLIP 权重，`VECTO_ARTIFACTS` 指定生成结果和索引的父目录。默认的资产目录为 `.model-cache/`、`data_fashioniq/`。模型、图库图片、缓存和逐查询长实验日志由本地准备或生成。

资产源为 [FashionIQ 官方项目](https://github.com/XiaoxiaoGuo/fashion-iq)、[FashionIQ 验证图像副本](https://huggingface.co/datasets/royokong/fashioniq_val_imgs)、[CSMCIR 权重](https://huggingface.co/peng12138/CSMCIR)、[CLIP4Cir 官方分卷](https://github.com/ABaldrati/CLIP4Cir/releases/tag/weights) 和 [OpenCLIP 权重](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)。使用数据及模型需遵循各来源的许可和使用条件。

## 可选检索模式

模型资产准备与以下图库相互独立。

| 模式 | 准备方式 |
|---|---|
| Flickr30K 文本或整图搜索 | 在 `data_flickr30k/` 放入 Flickr30K Parquet（`VECTO_DATA` 可改路径）。运行 `python prepare.py --split test --limit 96` 构建试用索引，需要全量时省略 `--limit`。可用 `VECTO_FLICKR_ARTIFACTS` 指定已准备的位于其他目录的索引和向量。 |
| Style Reference 跨类别样式 | 使用已准备的 `indexes/cuelens/` 图库，或在同一 Flickr30K 数据上运行 `python -m cuelens.build --dataset flickr --split test --limit 96 --region-cap 2`。选「跨类别样式」即可画框、指定目标和查看局部证据。现有匹配了校准配置的图库可用 ACBR／ACBR-ALM。新建网格图库使用 Joint 联合检索。 |

迁移已建样式图库时，请一并复制图库清单引用的原图目录（如 `data_paco/` 或 `data_phase5/`）和相应视觉权重。图库内的相对图片路径以项目根目录为基准。

可通过 `python download_dataset.py --help` 查看 Flickr30K 数据准备入口。PACO 图库的可调输入见 `python -m cuelens.build --help`。运行 `python -m unittest discover -s tests` 可检查发布配置、算法和无资产时的 Demo 入口。
