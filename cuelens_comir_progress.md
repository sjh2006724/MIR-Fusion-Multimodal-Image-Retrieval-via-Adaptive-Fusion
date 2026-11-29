# CoMIR 实施与验证记录

工作区为 `VectoSearch-Multimodal-Semantic-Image-Retrieval-feature-update`，起点为 `7783191656966953a33f73d5b5e83d2d0b662824`。本轮复用 CSMCIR、Qwen 及上一轮冻结 BPL。三路实时工作台位于 `app_showcase.py`，经典入口仍为 `app.py`。

## 实施进度

| 环节 | 结果 | 位置 |
|---|---|---|
| 数据和配置审计 | 核对完整同类图库、Qwen 图库指纹及 BPL 冻结清单。历史排名与之前报告逐条一致。 | `cuelens/comir/runtime.py`、`cuelens/comir/prepare.py` |
| 检索 | Image-only、Text-only 使用 Qwen 单模态，CoMIR 使用 CSMCIR、Qwen、同池融合和冻结 BPL。支持同输入并排比较。 | `web/comir_studio.py` |
| 解释工具 | 分类别独立拟合两路 PCA，CSMCIR 使用 32 向量均值投影。支持选点联动、实时改词、BPL 参数试验、单次动作动画及 7 步真实回放。 | `web/comir_interactive.py`、`results/cuelens-comir/pca/`、`results/cuelens-comir/replays/` |
| 实验 | E1–E5、互补性矩阵、模态对照、查询类型与成功／失败案例。原 BPL、SER、ACM／ICR 和 Phase 11 归档从实验页访问。 | `web/comir_dashboard.py`、`reports/comir/analytics.json` |
| 技术架构与文档 | 展示双模型匹配、稳健校准、基于官方目标的弱监督及 BPL 边界决策。 | `web/comir_architecture.py`、`README.md` |

## 数据与冻结配置

FashionIQ 共有 15,415 张唯一图片，三个同类完整图库分别为 Dress 3,817、Shirt 6,346、Toptee 5,373 张。检索排除参考图，已有官方目标 ID 仅用于训练标签构造与评价。历史 BPL 的训练保留 300 条查询、300 个隔离分组。90 条开发、75 条历史校验和 330 条历史留出来自原冻结协议。60 条模态干预由历史留出每类取 20 条。本轮无新增训练、人工判断或独立最终集。

- CSMCIR 源码提交 `774f94e2076ff17ea91703a6239d2a08f0e1a44e`，模型 revision `cf0c19bb346266c295b4b5772ebf03bd1c4f0467`。查询 256 维，每图 32 个 256 维归一化向量，以 MaxSim 匹配。
- Qwen3-VL-Embedding-2B revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`，2048 维，使用 bfloat16、SDPA、Transformers 4.57.6。每图单向量，在线使用精确归一化点积。
- 两路分数用同类图库的 Median/IQR 校准，IQR 下限 0.005，标准化值限幅到 [−6, 6]。简单融合对 CSMCIR Top-100 使用 α=0.15，其余候选保持原位置。BPL 冻结动作为 `full_conservative`，包含 25 维特征、78 参数三分类模型、严格收益门槛 0.02、严格风险上限 0.10，每查询最多一次插入。

## E1–E4 检索结果

| 历史 330 条 | R@10 | R@50 | M |
|---|---:|---:|---:|
| CSMCIR MaxSim | 54.24% | 75.76% | 65.00% |
| Qwen 完整图文 | 44.55% | 67.58% | 56.06% |
| 同池简单融合 | 53.64% | 76.97% | 65.30% |
| CoMIR / BPL | 53.64% | 76.97% | 65.30% |

相对 CSMCIR，CoMIR 的 M 变化为 +0.30 个百分点，95% 配对 Bootstrap 区间为 [−0.91, +1.52] 个百分点。前十召回下降 0.61 个百分点，前五十召回增加 1.21 个百分点。相对同池简单融合，CoMIR 的 M 变化为 0.00 个百分点。14 次 BPL 动作均未改变官方目标在任一关键边界的命中。开发和历史校验的 CoMIR M 分别为 69.44% 和 65.33%，也与简单融合一致。

E2 中，平均 Top-10 候选重合率为 36.82%。有 13 条查询只有 Qwen 排进前十。事后逐查询取两路较佳结果的 M 上限为 69.70%。固定候选池的已生成动作 Oracle 为 67.42%。两个 Oracle 都依赖官方目标回看。Toptee 的 `toptee-val-1324` 中，官方目标在 CSMCIR 第 182 名、Qwen 第 2 名，无法通过池内提升找回。Dress 的 `dress-val-1040` 有一个被拒绝的正收益动作。该例 Qwen 的历史缓存目标排名是第 10 名，本机单条在线回放是第 12 名，最终 CoMIR 在两种来源均为第 23 名。回放页并列显示实测和历史缓存排名。

E3 中，60 条同输入对照的 M 为 Image-only 11.67%、Text-only 32.50%、Qwen 完整图文 53.33%、CSMCIR 60.83%、简单融合与 CoMIR 61.67%。Qwen 图文相对同编码器的仅文字提高 20.83 个百分点。60 条换图和 21 条可规则反转的改词案例采用双参考图屏蔽。另实测了 3 条固定图片的颜色、领型、纹样干预，Top-10 原新结果分别重合 0、5、0 张。改动后的输入只有排序响应，官方标签只对应原输入。

E4 根据解析出的条件统计颜色、袖长及领型、纹样、相对属性、多条件和未解析组。可切换 M 或相对 CSMCIR 的变化，显示组内样本数。组别支持重叠。BPL 的阈值交互是单例探索，冻结指标仍使用原配置。

## E5 资源开销

RTX 5070 Ti Laptop GPU，PyTorch 2.12.1+cu130，在 12 条为解释目的分层选取的查询上测量。两路模型均用 CUDA 编码，CSMCIR 在 GPU 匹配，Qwen 使用 CPU 图库矩阵点积。每类先热身，再对每条请求重新编码。

- CoMIR 请求 P50 **1,337.29 ms**，P95 **1,692.54 ms**。
- 融合 P50 **1.77 ms**。BPL P50 **0.506 ms**，P95 **0.618 ms**。动作生成、特征计算、预测与插入的 P50 分别约 0.034、0.200、0.235 ms。独立端到端测量对应 CoMIR。其他三个图点是同批热请求中提取的阶段和，单独列示。
- CSMCIR 特征约 485.5 MiB，Flat 索引约 485.5 MiB，旧建库记录的编码耗时约 6.61 分钟。Qwen 特征约 120.4 MiB，旧建库记录的编码耗时约 11.03 分钟。
- 12 条独立 FAISS Flat 查询的候选 Top-100 与对应精确 MaxSim Top-100 完全重合。FAISS CPU 索引结果和 GPU 矩阵计时分别记录。
- 预算对照使用候选数 50、100、300，固定 α=0.15；BPL 只应用冻结的 100 池。样本计时不含图片磁盘读取和前端渲染。

## 执行与产物

在项目根目录使用现有 `vectosearch` Python，设置 `VECTO_DEVICE=cuda`、`OMP_NUM_THREADS=2`、`OPENBLAS_NUM_THREADS=1` 后执行：

~~~powershell
python -m cuelens.comir.prepare analytics
python -m cuelens.comir.prepare projection
python -m cuelens.comir.prepare benchmark --limit 3
python -m cuelens.comir.prepare benchmark --limit 12
python -m cuelens.comir.prepare controlled-edits
python -m cuelens.comir.prepare publish
python -m unittest tests.test_comir tests.test_cir_bpl tests.test_cir_ser tests.test_cir_dual tests.test_cir_ranking tests.test_release
~~~

- `results/cuelens-comir/analytics.json` 包含逐查询目标排名、候选、组别与干预结果。E1–E4 缓存分析耗时约 8 秒。
- `results/cuelens-comir/latency.json` 包含逐阶段时延、设备、冷启动、单模态 smoke 及 CPU 索引对照；`replays/manifest.json` 区分历史与在线实测目标排名。
- `results/cuelens-comir/replays/*.npz` 包含 12 条真实请求两路查询向量、对齐的图库 ID 和原始分数。三个类别的独立投影放在 `results/cuelens-comir/pca/`。
- `reports/comir/analytics.json` 提供便携的看板数据；没有本地库时仍可看真实指标和排名，图片依赖 FashionIQ，本地在线重新排序依赖对应模型和图库。
- 32 项回归测试通过。Streamlit AppTest 验证首页、实际三路在线结果、两路 PCA、BPL 执行、七个回放阶段、E1–E5、失败案例和历史归档。原 8503 服务的健康接口返回 200。

首次投影因输出子目录未创建而中止，修复路径创建后已完成三类投影。一次合并的 AppTest 在还原沙箱 Git 环境时丢失空值，导致加载 CSMCIR 源码指纹检查失败。单独进程复测实际三路检索和架构页通过。在线回放与离线批缓存个别相似候选的精确排名有出入，报告记录两种来源。

剩余研究是通过新的独立留出查询验证 BPL 是否有增量。原开发和历史校验门控都未通过，本轮以 CoMIR 研究展示和误差诊断为准。
