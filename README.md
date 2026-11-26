# CueLens · 跨品类视觉元素检索

CueLens 允许用户框选参考照片中的配色、图案或质感，再用英文指定想应用这一元素的目标物品。工作台并排展示文字、视觉和联合结果，可检查匹配对象与局部区域。PACO-LVIS 用于跨品类 pilot，Flickr30K 用于基础图文检索及索引对照。 [CueLens 建库与实验说明](cuelens/README.md)

本机可用 `./start_cuelens.ps1` 启动。脚本可复用相邻 main 目录的本地数据和模型，支持 `-PythonExecutable` 指定 Python。也可安装依赖后通过以下命令准备 Flickr30K 演示。

```powershell
python -m pip install -r requirements.txt
python -m cuelens.build --dataset flickr --split test --limit 96 --region-cap 2
python -m streamlit run app.py
```

PACO 图库的联合模式默认使用冻结后的 ACBR，可切换旧 Joint。配色启用同对象视觉残差，纹理与综合外观的联合模式当前回退文字评分。查看本轮和历史结果、阶段记录与复现命令。 [CueLens 轻量优化进度](docs/cuelens_optimization_progress.md)

Phase 5 增加 Fashionpedia 分割服饰试点与 ACBR-ALM 局部纹理匹配。可在检索工作台切换图库并检查真实 Patch 证据，独立验证与限制见 [Phase 5 实施记录](results/cuelens-phase5/progress.md)。

## Flickr30K 基础功能

Streamlit 的传统检索入口提供 CLIP、BM25、Hybrid、BLIP 重排序和整图搜索。原有 FAISS 与 Flickr30K 实验可以从「实验与结果分析」中的历史模块打开。下文介绍基础功能的初始化和评测。

## 安装

推荐 64 位 Python 3.11 或 3.12。在项目根目录执行以下 PowerShell 命令。已有 PyTorch CUDA 环境时，可在该环境中运行最后一行。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

以下命令中的 `python` 请替换为 `.\.venv\Scripts\python.exe`，或在已激活的 Python 环境中直接执行。Linux/macOS 可用 `python3 -m venv .venv` 创建环境，再使用 `.venv/bin/python`。

程序优先使用 CUDA，CPU 也能完成初始化和查询。使用 RTX 5080 等 Blackwell 显卡时，先按 PyTorch 官方安装指引在同一环境装好支持该显卡的 CUDA 版 `torch` 和匹配的 `torchvision`，再安装项目依赖。FAISS 使用 CPU。 [PyTorch 安装指引](https://pytorch.org/get-started/locally/)

## 数据和首次启动

当前工作区已包含 `data_flickr30k/data/` 下的 11 个 Parquet 文件。程序直接读取其中内嵌的图片和每图五条 `original_alt_text` 描述，保留 `filename` 和原始划分，将 `val` 映射为 `validation`。已有文件可直接使用。其他数据目录可通过 `VECTO_DATA` 指定。

| 划分 | 图片 | 描述 |
| --- | ---: | ---: |
| train | 29,000 | 145,000 |
| validation | 1,014 | 5,070 |
| test | 1,000 | 5,000 |
| 总计 | 31,014 | 155,070 |

~~~bash
python prepare.py --split test
python -m streamlit run app.py
~~~

浏览器打开 `http://localhost:8501`。首次初始化会下载 OpenCLIP 的 `laion2b_s34b_b79k` 权重，生成向量、三种 FAISS 索引和 BM25 索引。重复执行会复用缓存。现场离线演示前，在展示机器上完成初始化并保留模型缓存、向量缓存、索引和本地 Parquet。也可在 PowerShell 中用 `$env:VECTO_CHECKPOINT = "D:\models\open_clip_pytorch_model.bin"` 指定同一预训练版本的本地 OpenCLIP 权重。 [预训练权重](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)

快速检查可以先执行 `python prepare.py --split test --limit 64`。完整图库用 `python prepare.py --split all`。显存不足时可追加 `--batch-size 8 --text-batch-size 32`。已有缓存会自动出现在图库选择器里。

| 环境变量 | 用途 |
| --- | --- |
| `VECTO_DATA` | Parquet 根目录，默认 `data_flickr30k/` |
| `VECTO_MODEL_CACHE` | 模型文件缓存，默认 `.model-cache/` |
| `VECTO_CHECKPOINT` | 同一预训练版本的本地 OpenCLIP 权重文件 |
| `VECTO_DEVICE` | `auto`、`cuda` 或 `cpu`，默认 `auto` |
| `VECTO_BLIP_DEVICE` | BLIP 单独使用的设备，默认跟随 `VECTO_DEVICE` |
| `VECTO_BLIP_MODEL` | BLIP 模型 ID 或包含处理器配置、分词器和权重的本地模型目录 |
| `VECTO_ARTIFACTS` | 向量、索引和实验报告的共同父目录，默认项目根目录 |

## 文本检索模式

| 模式 | 排名依据 |
| --- | --- |
| CLIP-only | 使用 FAISS 对 L2 归一化图文向量做内积，分数为余弦相似度 |
| BM25-only | 对图库的五条描述分别做 BM25 评分，按图片 ID 取最高描述分，避免同一张图占据多个名次 |
| Hybrid | 将 CLIP 和 BM25 的候选图按排名融合。图片每出现于一个分支，累加 `1 / (k₀ + 分支名次)` |
| CLIP + BLIP Reranking | CLIP 先召回候选图，BLIP ITM 对各图文对批量打分，按匹配类别的 softmax 概率重排 |

在「图文搜索」切换检索模式，用同一句英文描述比较排序。Hybrid 默认使用每支 100 个候选、k₀=10，卡片显示两支的原始得分和排名。BLIP 卡片显示 CLIP 名次和 ITM 概率，候选数默认 100，可与批量大小一起调整。

首次使用 BLIP 时，Streamlit 会加载并缓存预训练模型。使用以下命令可提前获取权重并检查模型，适合离线展示准备。 [BLIP 模型](https://huggingface.co/Salesforce/blip-itm-base-coco)

~~~bash
python prepare.py --split test --with-blip
~~~

## 混合检索与重排序评测

~~~bash
python prepare.py --split validation
python prepare.py --split test
python -m evaluation.retrieval_benchmark
~~~

评测按固定种子为每张图留出一条描述。BM25 评测语料使用同图库的其余描述，并剔除所有词元序列与留出文本相同的副本。图片保留在图库中作为待匹配对象，配对标签仅用于算分。产品搜索使用完整描述索引。

- validation 上扫描候选深度 20、50、100 和 RRF k₀ 10、30、60。可用的 BLIP 同时扫描三档候选深度。按 Recall@10、@5、@1 的顺序选择配置，平局时优先较小参数。
- test 上固定 Hybrid 参数，评测 CLIP、BM25、Hybrid 及各档 BLIP。所有参评模式使用相同的图片和留出查询。报告记录候选集命中率、重排前后 Recall@1/5/10，以及相对 CLIP 新增和损失的命中数。
- 按查询分别记录 CLIP 编码、FAISS、BM25、RRF、BLIP 处理及推理时间、平均端到端延迟和 P95。模型加载与图库预加载单独记录，实验中的 BLIP 从内存读取预加载的原始图片。

CPU 上可用 `--query-limit 100 --blip-batch 4` 缩小运行量，采样上限对所有参评模式一致。用 `--skip-blip` 运行前三种方法及 CLIP 候选召回。模型加载失败时，报告会记录失败原因，页面显示 BLIP 尚未测试。新报告写入 `results/retrieval-*.json`，可在「性能对比」和「实验分析」查看。

本次完整测试集评测中，validation 选定每支 100 个候选、k₀=10。Hybrid 的 test Recall@1/5/10 为 **71.0% / 91.7% / 96.1%**，CLIP-only 为 **67.7% / 88.6% / 93.1%**。BLIP 待取得预训练权重后实测。

## 现场演示

1. 打开「图文搜索」，选 `test` 图库、CLIP-only 和 Flat，将 Top-K 设为 9。
2. 选择「草地上的狗」或输入 `A black and white dog is running in a grassy garden surrounded by a white fence.`，点击「搜索图片」。查看图片网格、相似度、文件名、五条描述和耗时。
3. 用同一句描述分别查询 IVF-Flat 和 HNSW。调整 IVF 的 `nprobe` 或 HNSW 的 `efSearch`，观察返回项和索引耗时。改变 `nlist`、`M` 或 `efConstruction` 时，首次查询会构建对应索引。
4. 切换到「图片搜图」，上传 JPEG、PNG 或 WebP。也可以勾选「使用图库首张图片演示自身排除」并运行一次。程序按 EXIF 校正后的 RGB 像素识别原图及相同像素的副本。缩放、截图或有损重编码可能改变像素。
5. 打开「性能对比」和「实验分析」，查看已生成的报告、对照图与参数扫描曲线。

## FAISS 索引评测

~~~bash
python -m evaluation.benchmark --split test --query-split test
~~~

默认用同一组测试图和全部对应描述，每组索引在同一台机器上用相同 FAISS 线程数对每条查询计时两次。默认扫描多组 `nprobe` 和 `efSearch`。快速验证实验入口可加 `--query-limit 100`。完整图库且只用测试描述，执行 `python -m evaluation.benchmark --split all --query-split test`。使用其它划分时，请将 `--query-split` 设为图库包含的划分。可用 `--cache-key` 选定某个子集缓存。

| 指标 | 定义 |
| --- | --- |
| 配对检索 Recall@1/5/10 | 对每条描述检查 Top-K 是否命中对应原图，再对全部查询取平均 |
| ANN Recall@1/5/10 | 对每条查询计算结果与 Flat 精确 Top-K 的重合数量除以 K，再取平均 |
| 平均 / P95 延迟 | 预热之后测量单条 FAISS 调用，采用已缓存的 CLIP 查询向量 |
| 构建时间 | 新建索引、IVF 训练及向量写入索引的耗时 |
| 内存和文件大小 | 独立进程加载一个索引前后的 RSS 差值，以及 FAISS 序列化的文件字节数 |

RSS 差值受系统内存页及分配器影响，尤其是小图库。报告保存在 `results/benchmark-*.json`，记录查询集合、算法参数、线程数、FAISS 版本和全部指标。没有报告时，网页显示「尚未测试」。性能结论随所选报告和指标变化。

## 项目结构

~~~text
OpenProject/
├── app.py                    Streamlit 入口与导航
├── prepare.py                初始化向量和索引
├── config.py                 路径、设备和模型配置
├── requirements.txt
├── data_flickr30k/            现有原始 Parquet
├── models/                   OpenCLIP 编码与 BLIP ITM 推理
├── utils/                    Parquet 读取、图片定位和向量缓存
├── retrieval/                FAISS、BM25、RRF 和两阶段检索
├── evaluation/               索引基准、留出描述的检索评测和图表
├── web/                      主页、图文搜索和实验页面
├── assets/style.css           展示样式
├── .streamlit/config.toml    界面主题与上传设置
├── tests/                    BM25、查询隔离与 RRF 回归测试
├── embeddings/               初始化后生成
├── indexes/                  初始化后生成
└── results/                  实验完成后生成
~~~
