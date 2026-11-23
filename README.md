# VectoSearch · 跨模态语义图文检索

VectoSearch 使用预训练 OpenCLIP ViT-B-32，将 Flickr30K 图片和英文描述编码为同一空间中的向量。FAISS 对 L2 归一化向量做内积检索，得分可读作余弦相似度。Streamlit 提供文本搜图、图片搜图、三种索引切换和实验图表。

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

浏览器打开 `http://localhost:8501`。首次初始化会下载 OpenCLIP 的 `laion2b_s34b_b79k` 权重并构建向量、元数据与三种索引。重复执行会复用缓存。现场离线演示前，在展示机器上完成初始化并保留模型缓存、向量缓存、索引和本地 Parquet。也可在 PowerShell 中用 `$env:VECTO_CHECKPOINT = "D:\models\open_clip_pytorch_model.bin"` 指定同一预训练版本的本地 OpenCLIP 权重。 [预训练权重](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)

快速检查可以先执行 `python prepare.py --split test --limit 64`。完整图库用 `python prepare.py --split all`。显存不足时可追加 `--batch-size 8 --text-batch-size 32`。已有缓存会自动出现在图库选择器里。

| 环境变量 | 用途 |
| --- | --- |
| `VECTO_DATA` | Parquet 根目录，默认 `data_flickr30k/` |
| `VECTO_MODEL_CACHE` | 模型文件缓存，默认 `.model-cache/` |
| `VECTO_CHECKPOINT` | 同一预训练版本的本地 OpenCLIP 权重文件 |
| `VECTO_DEVICE` | `auto`、`cuda` 或 `cpu`，默认 `auto` |
| `VECTO_ARTIFACTS` | 向量、索引和实验报告的共同父目录，默认项目根目录 |

## 现场演示

1. 打开「图文搜索」，选 `test` 图库和 Flat，将 Top-K 设为 9。
2. 选择「草地上的狗」或输入 `A black and white dog is running in a grassy garden surrounded by a white fence.`，点击「搜索图片」。查看图片网格、相似度、文件名、五条描述和耗时。
3. 用同一句描述分别查询 IVF-Flat 和 HNSW。调整 IVF 的 `nprobe` 或 HNSW 的 `efSearch`，观察返回项和索引耗时。改变 `nlist`、`M` 或 `efConstruction` 时，首次查询会构建对应索引。
4. 切换到「图片搜图」，上传 JPEG、PNG 或 WebP。也可以勾选「使用图库首张图片演示自身排除」并运行一次。程序按 EXIF 校正后的 RGB 像素识别原图及相同像素的副本。缩放、截图或有损重编码可能改变像素。
5. 打开「性能对比」和「实验分析」，查看已生成的报告、对照图与参数扫描曲线。

## 跑一次真实评测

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
├── models/clip_encoder.py    OpenCLIP 批量推理与归一化
├── utils/                    Parquet 读取、图片定位和向量缓存
├── retrieval/                FAISS 构建、持久化和统一查询
├── evaluation/               配对召回、ANN 召回、测量和图表
├── web/                      主页、图文搜索和实验页面
├── assets/style.css           展示样式
├── .streamlit/config.toml    界面主题与上传设置
├── embeddings/               初始化后生成
├── indexes/                  初始化后生成
└── results/                  实验完成后生成
~~~
