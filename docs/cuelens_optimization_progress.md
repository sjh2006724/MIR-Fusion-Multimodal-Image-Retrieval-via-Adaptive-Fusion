# CueLens 轻量优化进度

## Phase 0 · 已冻结基线

已读实施任务书、根目录与 CueLens README，核查代码、缓存、依赖和历史 E1/E2/E3。目标目录没有 Git 元数据，使用报告中的源码 SHA-256 和历史文件哈希追踪版本。按命令行检查同类 Python 进程，启动前无同类任务。

PACO-LVIS 官方 val 和 test 各有 1,000 张图库图片，区域分别为 17,614 和 17,646。图库缓存包含 CLIP 全图/区域、HSV 直方图、LBP/Gabor、DINOv2 CLS/patch 均值，以及现有 Grounding DINO 父框和框内子窗口。使用现成本地 CLIP、DINOv2 和 BLIP 权重在 CUDA 上重跑。无检测框时旧图库提供 Unknown 网格。

旧文字为全图和对象 CLIP 校准分的最大值。区域 DINOv2 同时使用文字分和截断后的 DINOv2 区域分。旧 Joint 在同一对象内混合文字、视觉与最小值奖励，对精确类别字符串冲突施加罚分。文字截断区间为 [0.12, 0.32]，颜色 [0.05, 1]、纹理 [0.75, 1]、外观与区域 DINOv2 [0.25, 1]。视觉证据在分布低端可能被截成同分。复合检测短语会误触类别惩罚。框缺失时旧联合分没有文字回退。

原 6×8 人工固定池基线正式重跑，汇总与逐查询联合差值均等于历史结果。Text-only 0.7239、Region DINOv2（含文字）0.7239、V0 Joint 0.5125。现有 CueLens 单元测试 6 项通过。产物为 [V0 清单](../results/cuelens-opt-manifest-v0.json)、[汇总](../results/cuelens-opt-regression-v0.json) 与 [逐查询](../results/cuelens-opt-regression-v0.jsonl)，运行命令见清单。

## 阶段计划

1. Phase 1 保留原始分、修复类别和证据回退，使用独立 val 校准，复跑原人工回归集。
2. Phase 2 复用属性向量，先做 E0 dev，再验证 ACBR 和固定融合，决定 Phase 3 门控。
3. Phase 4 冻结后执行独立 test 与效率复测，生成盲审队列和更新原有 Demo 页面。

## Phase 1 · 已完成修复与回归

用官方 val 的 32 条独立代理查询拟合平滑单调标度。补充词元/短语、复数和明确同义词匹配，借助区域 CLIP 支持低置信度类别证据。最多对每查询文字 Top-5 中缺可靠框的高文字分图片按目标提示重定位，复用现有 Grounding DINO 和缓存。缺可靠证据时记录 Unknown，保留全图/区域最大原文字分并回退到经单调校准的文字排序。

原人工固定池 nDCG@3 为 Text-only 0.7239、旧 Joint 0.5125、V1 0.6006。四条有绑定困难负例的查询，前三侵入比例依次为 50.0%、16.7%、25.0%。V1 候选 19/48 回退，3 张触发重定位，2 张返回候选框。区域 DINOv2 根框旧分有 159/185 个零分。颜色原始唯一分数数目为正例 97、负例 195，校准后相同。逐区域报告含 raw、旧分、截断、校准及正负分布。

17 个有人工框的正例中，12 个有候选目标框达到 IoU≥0.5，重定位后仍为 12 个。负例没有可配对的人为目标框，故不计算 Oracle 排名。Oracle 框仅写入回归诊断。3 项新增回归测试通过，覆盖复合类别、近似异类、截零、全图文字、无目标框和错误绑定。

产物为 [独立划分](../results/cuelens-opt-split.json)、[开发分布和配置](../results/cuelens-opt-phase1-val.json)、[V1 回归](../results/cuelens-opt-regression-v1.json) 以及对应 JSONL。命令为 python -B -m cuelens.optimization prepare 和 python -B -m cuelens.optimization phase1 --resume。最终 test 在 Phase 2 冻结前只构造清单。后续需确认属性分支有效性、融合权重与线上效率。

## Phase 2 · 已完成并冻结配置

保留图库向量，颜色比较原 152 维 HSV Hellinger 与合并饱和度后的 56 维色相/明度直方图。后者保留原有框内中心权重与启发式前景，仍可能混入背景。纹理在固定 64×64 灰度 crop 比较原 LBP/Gabor 与 10 维 LBP 分量。综合外观保留原始 DINOv2 余弦。新特征用于重排，未重建 ANN。

独立开发 E0 颜色 128 组，DINO raw 53.12%、HSV 55.08%、色相/明度 56.64%。纹理 93 组，DINO raw 48.39%、LBP/Gabor 44.09%、LBP 50.54%，未达到 55% 的预设开发门槛。综合外观没有足够独立代理数据。因此冻结配色权重 0.25，纹理与外观权重 0。相同区域组合类别置信分及校准视觉分，选择 p×v 最大的对象，并只对文字分施加有界残差。

独立开发 E1 有 32 条。Text-only、Fixed Fusion、ACBR 的 nDCG@3 分别为 0.4701、0.4882、0.4774，17 条含绑定困难负例的查询中前三侵入分别为 44.12%、35.29%、38.24%。固定融合在此开发池略优。命令为 python -B -m cuelens.optimization dev --smoke --resume 及 python -B -m cuelens.optimization dev --resume。产物为 [E0 dev](../results/cuelens-opt-e0-val.json)、[E1 dev](../results/cuelens-opt-e1-val.json)、[冻结配置](../results/cuelens-opt-frozen.json) 和对应逐项缓存。正式测试与 8 条人工复核查询 ID 在此冻结。

## Phase 3 · 依门控跳过

同目标类别的正/负属性配对仍区分不足，E0 无法确定通用特征的类别纠缠是主要瓶颈。现有本地图库亦无独立训练划分。保留冻结的颜色分支与纹理/外观文字回退，优先进入 Phase 4。未训练模型或新增人工任务。

## Phase 4 · 已完成自动评测、效率复测与 Demo

最终配置冻结后，在 48 条新查询与 430 个固定查询候选对上运行 E1/E2。每种属性 24 条查询。候选包含 133 个代理正例、142 个文字困难负例、43 个视觉困难负例、35 个绑定困难负例与 77 个 Unknown。官方 val/test 候选图库无重叠 ID，63 位 pHash 距离≤6 未发现重复组，排除旧 compact-r2 的 78 个参考或候选 ID。纳入候选抽样的图库为 val 973 张、test 949 张。本文用 PACO 的明确类别负例与对象—属性负例，缺标保留 Unknown。[PACO 数据集格式](https://github.com/facebookresearch/paco/blob/main/docs/PACO_DATASET.md)

| 方法 | 代理 nDCG@3 | 已判断 Precision@3 | 绑定困难负例前三侵入 |
| --- | ---: | ---: | ---: |
| Text-only | 0.4431 | 44.44% | 30.43% |
| Image-only | 0.3210 | 37.15% | 32.61% |
| Attribute Image-only | 0.3203 | 36.11% | 43.48% |
| Fixed Fusion | 0.4468 | 45.83% | 28.26% |
| V0 Joint | 0.3918 | 43.75% | 30.43% |
| ACBR | 0.4407 | 45.14% | 26.09% |

绑定比例先以每查询所有已知绑定负例为分母，再在 23 条有此类负例的查询上取均值。ACBR 对纯文字 nDCG@3 差 −0.0024，1 胜、44 平、3 负。按查询配对的 1,000 次 bootstrap 描述性 95% 区间为 [−0.0167, +0.0100]。代理 nDCG@3 压缩前三中的 Unknown，Precision@3 仅计已判断项。ACBR 前三标签 Unknown 为 9.72%。系统视觉证据在全部 203 个纹理候选上回退，在颜色候选中 119/227 回退。这两个 Unknown 的含义不同。

E0 test 的 128 组颜色配对中，开发选定的色相/明度准确率为 46.09%，DINO raw 为 50.78%；77 组纹理配对中，LBP 为 44.16%，DINO raw 为 62.34%，旧处理后 DINO 有 57 组同分。开发选出的视觉特征优势未复现。E0 使用不同图像的 PACO 标注框，控制正负样本目标类别一致。代理属性范围、候选类别和裁剪背景有别于训练数据分布，可影响实验表现；这些结果支持保守解释，未使用 test 重新挑特征或权重。

E2 的 V0 与 V1 在独立池为 0.3918 与 0.3988，V1 的绑定侵入从 30.43% 升至 45.65%。ACBR 的两项消融中，替换为通用 DINO 后 nDCG@3 为 0.4258，解除绑定后为 0.4371、绑定侵入为 28.26%。小幅变化仅限本次固定池。排序改善例 proxy-test-022（黑色灯具）由 0.2961 到 0.5307，退化例 proxy-test-007（白色自行车）由 0.6131 到 0.3869，后者的视觉残差将真实代理正例从第一移到第二。Demo 允许查看实际候选与区域证据。

E3 在 20 条既有 pilot 输入、相同 HNSW、每路 30 候选、CUDA 同步、4 线程的条件下运行。两版召回候选逐查询一致，平均并集 58.25。原版 P50/P95 为 24.37/27.33 ms，ACBR 冷缓存为 24.50/1214.14 ms，暖缓存为 25.03/28.99 ms。冷/暖使用隔离内存缓存分别记录，目标重定位冷、暖请求均为 13 个，命中分别为 0、13。Grounding DINO 模型单独初始化约 527 ms。计时从解码后的参考图开始；首次重定位是主要长尾，小样本 P95 仅作描述。现有运行新增 73 个持久重定位文件，2,364,621 字节，无新增 ANN 索引。E0 单独存储诊断用特征约 17 MB。历史 HNSW/Flat 对 6 条人工池已知正例的候选召回均为 94.44%。

产物为 [E0 test](../results/cuelens-opt-e0-test.json)、[E1 test](../results/cuelens-opt-e1-test.json)、[E2 test](../results/cuelens-opt-e2-test.json)、[E3 test](../results/cuelens-opt-e3-test.json) 与对应 JSONL。AppTest 通过 Overview、E0–E3 与历史报告、代理回放、线上三路搜索、逐图证据与原 Joint 切换。复现命令见本页末尾。所有历史 compact-r2 JSON/JSONL 的 SHA-256 完成后复查。

### 人工初审已导入

新版初审覆盖 8 条查询、26 项。20 项 0 分、2 项 1 分、4 项 2 分，0 项 Unknown。配色和图案 / 纹理各 13 项。收到 1 位评审的初审，独立复审 0 项。[初审报告与逐查询结果](../results/cuelens-opt-human-review-v2.json)

其中 4 条配色查询的参考、候选和复核前 Top-3 并集与冻结记录一致。仅在这 4 条计算方法对比；其中 3 条至少有一项相关候选，可计算 pooled nDCG@3。4 条新版纹理题完成初审，但没有对应的复核前三法排序记录，保留为人工评分描述。

| 方法 | 人工 pooled nDCG@3（3 条） | 前三相关（1 或 2 分，4 条） | 前三高度匹配（2 分，4 条） |
| --- | ---: | ---: | ---: |
| Text-only | 1.000 | 25.0% | 16.7% |
| Fixed Fusion | 0.667 | 16.7% | 16.7% |
| ACBR | 0.667 | 16.7% | 16.7% |

有 3 条配色查询含 4 项人工绑定负例，三法均将这些负例排入前三。黑色灯具题 proxy-test-022 在代理评测中是排序改善例，人工评审给两个融合方法的前三均打 0 分，纯文字首位得到 1 分。它解释了这组三法对比的 nDCG 差距。此结果只描述有限盲审候选池。

在已配置项目 Python 环境中运行以下命令可校验并复现本次导入。

~~~powershell
python -B -m cuelens.opt_human_review cuelens-review-v2-primary.csv
~~~

### 其余验证

- 冻结后未进行 Patch 补充或 Caption Rewrite 扩展。Patch 没有现成的逐区域 token 缓存，纹理专属分在开发集未达到门槛；历史 Caption Rewrite 结果仍在原报告。当前代理评测覆盖颜色及部分可验证的图案纹理；综合外观仅有旧人工回归证据。

## 启动与复现

在 feature-update 目录用 PowerShell 运行。启动脚本按当前项目及相邻 main 目录复用依赖和本地权重。可用 -PythonExecutable 与 -SourceRoot 指定位置。冻结参数由 results/cuelens-opt-frozen.json 提供，当前默认选择 ACBR，可在工作台切换原 Joint。

~~~powershell
.\start_cuelens.ps1
~~~

在新结果子目录复现实验，保留已交付报告。Phase 0 的命令及两个图库版本见 V0 清单。下面各批量步骤均可用 -Resume 续跑。

~~~powershell
$outputDir = 'results/cuelens-rerun'
.\start_cuelens.ps1 -Experiment prepare -ResultsDirectory $outputDir
.\start_cuelens.ps1 -Experiment phase1 -ResultsDirectory $outputDir -Resume
.\start_cuelens.ps1 -Experiment dev -ResultsDirectory $outputDir -Smoke -Resume
.\start_cuelens.ps1 -Experiment dev -ResultsDirectory $outputDir -Resume
.\start_cuelens.ps1 -Experiment test -ResultsDirectory $outputDir -Smoke -Resume
.\start_cuelens.ps1 -Experiment test -ResultsDirectory $outputDir -Resume
.\start_cuelens.ps1 -Experiment efficiency -ResultsDirectory $outputDir -Smoke -Resume
.\start_cuelens.ps1 -Experiment efficiency -ResultsDirectory $outputDir -Resume
~~~

Test 的冒烟只使用已知开发查询。正式 test 先验证冻结参数、图库与数据哈希，再评测未用于选择参数的官方测试子集。环境已配置后可直接用 python -B -m cuelens.optimization 调用相同阶段，或运行 python -B -m unittest discover -s tests 验证。对复现文件的缓存，JSONL 保存每个工作单元，.checkpoint 匹配配置后可续跑。
