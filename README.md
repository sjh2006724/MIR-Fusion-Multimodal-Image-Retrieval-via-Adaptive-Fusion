# MIR-Fusion · 组合式多模态图像检索

**MIR-Fusion: Multimodal Image Retrieval via Adaptive Fusion**

MIR-Fusion 在 FashionIQ 同类图库中用参考图和修改描述检索服装。CSMCIR MaxSim 提供 256 维查询与每图 32 个向量的基础排序。Qwen3-VL-Embedding-2B 提供独立的 2048 维匹配证据。两路分数用 Median/IQR 校准，在 CSMCIR Top-100 做 α=0.15 的融合。BPL 复用冻结的 25 维偏好模型，每次至多执行一次第 10 或第 50 名的候选提升。

330 条历史查询复盘中，CSMCIR、Qwen 图文、简单融合和 MIR-Fusion 的 M 分别为 65.00%、56.06%、65.30% 和 65.30%。BPL 的独立评价门控未通过，主界面的 MIR-Fusion 使用研究预览配置。历史报告和经典入口仍可访问。

## 安装与启动

推荐 Python 3.12。仅浏览冻结报告可使用 CPU。重新编码全量图库及复现实验建议使用 NVIDIA CUDA。记录的实验环境为 Windows、Python 3.12.16、PyTorch 2.12.1+cu130、RTX 5070 Ti Laptop。

~~~powershell
git clone --branch feature-update https://github.com/sjh2006724/VectoSearch-Multimodal-Semantic-Image-Retrieval.git
cd VectoSearch-Multimodal-Semantic-Image-Retrieval
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start_showcase.ps1
~~~

浏览器打开 [MIR-Fusion Showcase](http://localhost:8503/)。侧边栏包含 Overview、Studio、Explorer 和 Experiments。Studio 将三路单图对比与多轮迭代放在「单图查询」，多参考图属性绑定放在「多图查询」。Explorer 提供双语义空间、案例回放和排序决策实验室。实验页 E1 并排展示 FashionIQ 和 Fashion200K 的召回曲线。经典 Demo 继续通过 `./start_cuelens.ps1` 启动（8502），包含 Phase 11 的等权 RRF、跨类别样式及单模态检索入口。

Windows 建议克隆到较短路径。也可运行 `python -m streamlit run app_showcase.py --server.port 8503`。实验报告和检索回放的资产要求见下节。

排序决策实验室在 Explorer 中，也可以通过 [`/decision`](http://localhost:8503/decision) 进入。按上面的启动步骤即可在 CPU 上使用随仓库发布的 13 份分数快照，调参、执行 BPL 和模拟候选提升。未准备 FashionIQ 原图时会显示占位图。实时上传检索所需模型与图库见下节。课堂操作与数据来源见 [排序决策实验室](docs/ranking-decision-lab.md)。

若在支持 CUDA 13.0 的驱动环境中复现，可在安装其余依赖前，用官方 wheel 安装实验版本。其他 CUDA 环境应按 PyTorch 的安装指引选择匹配驱动的 wheel。

~~~powershell
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
$env:VECTO_DEVICE='cuda'
~~~

## MIR-Fusion 资产与复现

仅浏览实验图表可直接使用随代码附带的 `reports/comir/analytics.json`。加载候选图片需要 FashionIQ 原图及 `results/fashioniq/{split,manifest}.json`。实时运行需要 CSMCIR、Qwen 权重，以及两个预编码图库。

已有本地资产时，直接运行投影与回放命令。新检出先按下文准备 FashionIQ 和 CSMCIR，再补齐 Qwen。使用相同的 bfloat16 CUDA 运行环境可直接复用冻结图库。

~~~powershell
$env:VECTO_DEVICE = 'cuda'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
python -m pip install 'qwen-vl-utils==0.0.14' 'sentencepiece==0.2.1'
python -m cuelens.cir_dual.assets qwen-embedding --range-workers 8 --qwen-modelscope
python -m cuelens.cir_bpl.data gallery
python -m cuelens.comir.prepare projection
python -m cuelens.comir.prepare benchmark --limit 3
python -m cuelens.comir.prepare benchmark --limit 12
.\start_showcase.ps1
~~~

`projection` 保存三类图库的双空间 PCA，`benchmark` 生成本地回放与计时，输出到 `results/cuelens-comir/`。已有相同资产的机器可复制该目录。还原已有数据时，CSMCIR 的图库在 `results/fashioniq/csm-gallery-full/`，Qwen 的图库在 `results/cuelens-cir-dual/gallery/qwen-embedding/full/`。资源目录可通过下面列出的环境变量指定。

从查询缓存复现 E1–E4 时，先完成下文的 BPL 复现及双模型协议的 `visual` 查询编码，执行 `python -m cuelens.cir_dual.visual` 生成 60 条配对干预。随后执行以下命令。前一条核对冻结 BPL 排名并计算真实实验统计，第二条运行三种固定图片的单属性干预，第三条将本地报告汇总到随 Demo 发布的 JSON。

~~~powershell
python -m cuelens.comir.prepare analytics
python -m cuelens.comir.prepare controlled-edits
python -m cuelens.comir.prepare publish
~~~

60 条同输入子集只用于诊断，330 条历史查询已用于错误分析。项目未新增独立测试或人工判断。E5 计时与质量来自分别标明的样本。版本、配对结果与阻塞记录见 [cuelens_comir_progress.md](cuelens_comir_progress.md)。

## Fashion200K 迁移实验

在 [实验结果](http://localhost:8503/experiments) 的 E1 可查看 FashionIQ 和 Fashion200K 两张召回曲线。Fashion200K 曲线使用随代码发布的 `reports/fashion200k/pilot.json`。标准 TIRG 查询文件返回 403，本轮使用 288 张镜像图片和 48 条商品描述单词替换查询。

~~~powershell
python -m pip install 'datasets==4.7.0'
python -m cuelens.comir.fashion200k_data
python -m cuelens.comir.fashion200k_experiment
python -m cuelens.comir.fashion200k_experiment --publish
~~~

## 经典资产准备与实验复现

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

## 双模型研究复现 · ACM 与 ICR

新研究以 CSMCIR MaxSim 为共用主干。ACM 从 FashionSigLIP 抽取服装属性对比以及参考图相对变化。ICR 从 Qwen3-VL-Embedding 提取完整图文和可用的条件视角，复用预编码图库。两条路线分别比较，当前 Phase 11 在线等权 RRF 继续作为工作台默认方法。

先按上节完成 FashionIQ 和 CSMCIR 资产准备。建议在 PowerShell 中使用同一 CUDA Python 环境，增量模型原始权重约 5.1 GB，下载暂存和特征块另计。复现实验的清单、参数和结果分别存放在 `reports/cir-dual/` 和 `results/cuelens-cir-dual/`。

~~~powershell
$env:VECTO_DEVICE = 'cuda'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
python -m pip install 'qwen-vl-utils==0.0.14' 'sentencepiece==0.2.1'
python -m cuelens.cir_dual.protocol
python -m cuelens.cir_dual.assets fashion-siglip --range-workers 4
python -m cuelens.cir_dual.assets qwen-embedding --range-workers 8 --qwen-modelscope
python -m cuelens.cir_dual.smoke fashion-siglip
python -m cuelens.cir_dual.smoke qwen-embedding
python -m cuelens.cir_dual.materialize gallery fashion-siglip
python -m cuelens.cir_dual.materialize gallery qwen-embedding
foreach ($modelName in @('base','qwen-embedding')) {
    foreach ($splitName in @('dev','check')) {
        python -m cuelens.cir_dual.materialize queries $modelName $splitName
        if ($LASTEXITCODE -ne 0) { throw "Failed: $modelName $splitName" }
    }
}
python -m cuelens.cir_dual.study freeze
foreach ($modelName in @('base','qwen-embedding')) {
    foreach ($splitName in @('test','visual')) {
        python -m cuelens.cir_dual.materialize queries $modelName $splitName
        if ($LASTEXITCODE -ne 0) { throw "Failed: $modelName $splitName" }
    }
}
python -m cuelens.cir_dual.study evaluate
python -m cuelens.cir_dual.visual
foreach ($method in @('base','fashion','qwen')) {
    python -m cuelens.cir_dual.efficiency $method
    if ($LASTEXITCODE -ne 0) { throw "Timing failed: $method" }
}
python -m cuelens.cir_dual.efficiency combine
~~~

`freeze` 在同一结果目录只运行一次。有冻结文件后可直接续跑后续查询。正式评估用新留出的 330 条官方验证集查询，每类 110 条。配置只在 90 条开发查询和 75 条历史开发校验查询上选择。另有 60 条配对输入对照和 30 条在线计时。改图和改方向的对照只计算结果差异，官方目标用于原始输入的召回率。发布模型可能使用过 FashionIQ 验证数据选 checkpoint，本轮独立性指本项目的参数选择与评价隔离。

下载命令从固定版本读取元数据，完整权重校验 SHA-256。Qwen ModelScope 选项可省略，省略时使用 Hugging Face。全图库编码可从已落盘的分块恢复。线上请求的 E6 需要同时加载主干与对应辅助模型。显存不足时可运行 `python -m cuelens.cir_dual.efficiency qwen --base-device cpu`，设备不同的结果应注明。Demo 在可用显存低于 8 GiB 时自动把 Qwen 路线的主干放到 CPU，也可手动设 `$env:VECTO_DUAL_QWEN_BASE_DEVICE='cpu'`。仅浏览实验结果无需载入模型。

`python -m unittest discover -s tests -p 'test_cir_dual.py'` 检查研究算法。进展、已验证结果和限制见 `cuelens_cir_dual_progress.md`。


## SER 研究复现

SER 使用上一轮已冻结的图像和查询向量。依次运行
`python -B -m cuelens.cir_ser.p0`、`python -B -m cuelens.cir_ser.p1`、
`python -B -m cuelens.cir_ser.report`，在 `results/cuelens-cir-ser/` 生成逐查询信息和研究汇总。
本轮 SER 未通过采用门控。已发布的实验报告位于 `reports/cir-ser/`。
详见 [cuelens_ser_progress.md](cuelens_ser_progress.md)。

## BPL 研究

BPL 使用冻结的 CSMCIR 和 Qwen 分数学习前十／前五十边界插入。CPU 五折训练和实际排序结果见 [cuelens_bpl_progress.md](cuelens_bpl_progress.md)。本轮未通过采用门控。已发布的实验报告位于 `reports/cir-bpl/`。

### 从干净检出复现 BPL

在项目根目录使用已安装 `requirements.txt` 的 Python。下例使用 Windows 的 `.venv`。先按「资产准备」完成 FashionIQ 和 CSMCIR 全库。已有图库或权重可按该节设置目录复用。额外需要支持 bfloat16 的 CUDA GPU 来补齐 Qwen 资产。轻量训练和浏览报告使用 CPU。

~~~powershell
$python = '.\.venv\Scripts\python.exe'
$env:VECTO_DEVICE = 'cuda'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
& $python -B -m cuelens.cir_bpl.data verify
.\start_showcase.ps1 -Mode prepare -PythonExecutable $python
& $python -m pip install 'qwen-vl-utils==0.0.14' 'sentencepiece==0.2.1'
& $python -B -m cuelens.cir_dual.assets qwen-embedding --range-workers 8 --qwen-modelscope
& $python -B -m cuelens.cir_bpl.data supervision
& $python -B -m cuelens.cir_bpl.data gallery
& $python -B -m cuelens.cir_bpl.data encode
& $python -B -m cuelens.cir_bpl.audit
& $python -B -m cuelens.cir_bpl.study
& $python -B -m cuelens.cir_bpl.report
~~~

`supervision` 还原并核验随分支发布的训练清单及官方目标，`gallery` 校验完整 Qwen 缓存或基于固定模型建库，`encode` 仅补齐缺失的完整图文查询向量和 MaxSim 分数。复现 BPL 可以直接使用已发布的双模型协议和 SER 配置。结果写入 `results/cuelens-cir-bpl/`。`reports/cir-bpl/` 中是冻结研究参数、训练清单及发布报告。重新建库时，设备和运行库差异可能引起浮点分数及临界名次变化。