# CueLens 建库与评测

CueLens 同时接收参考图里的矩形区域和目标物品文字。文字分支按 CLIP 全局及区域语义召回，属性分支按颜色、纹理或外观召回。联合排序比较同一父对象的语义和局部属性，并保留可查看的匹配框。

## 已验证的本地流程

~~~powershell
python -m pip install -r requirements.txt
python -m cuelens.build --dataset flickr --split test --limit 96 --region-cap 2
python -m streamlit run app.py
~~~

在检索工作台载入案例、拖动参考框并搜索。同一图库会并排显示 Text-only、Image-only 和 Joint。配色采用加权 HSV 直方图，纹理采用灰度 LBP 与 Gabor。网格图库以区域 CLIP 作为综合外观代理，物体身份显示 Unknown。案例可以检验交互和检索结果，PACO 的属性与对象绑定质量通过人工复核评测单独度量。

## PACO-LVIS 图库

1. 从官方 PACO-LVIS 归档提取 val 和 test JSON，校验归档 SHA-256 为 `02ac4edb22c251e07853e6231d69aec3fad0a180f03de2f8c880650322debc80`。图片下载器按种子固定抽样，通过 COCO 官方 S3 读取原图并保存选图清单。[官方归档说明](https://github.com/facebookresearch/paco#dataset-setup)
2. Grounding DINO 使用固定类别词表定位对象，图库的人工框、mask、逐图类别和属性用于覆盖统计及评测。检测框内部使用多尺度子窗口。DINOv2 综合外观使用 CLS 与 Patch 均值。颜色以 Lab 边缘背景对比估计前景，再提取 HSV 直方图。纹理可选择同时考虑配色。第二张参考图在同一父对象内匹配。
3. 开发与测试使用相同的检测分辨率、对象上限和特征配置。该配置会写入图库清单和实验 JSON。

~~~powershell
foreach ($split in 'val','test') {
  $ann = "data_paco/annotations/paco_lvis_v1_$split.json"
  $list = "data_paco/$split-1000-images.json"
  python -m cuelens.download_paco --split $split --annotations $ann --images data_paco/images --output $list --limit 1000
  python -m cuelens.build --split $split --annotations $ann --images data_paco/images --image-list $list --region-cap 4 --detector-batch 4 --detector-max-edge 576 --batch-size 32 --algorithms Flat IVF-Flat HNSW IVF-PQ
}
~~~

建库输出的目录用于以下命令。设备由 `VECTO_DEVICE` 指定，Grounding DINO 可通过 `VECTO_GROUNDING_DEVICE` 单独配置。`VECTO_GROUNDING_MODEL` 和 `--appearance` 可指向本地权重目录。各向量空间独立持久化 FAISS 索引。小规模网格诊断可使用 `--grid --appearance clip`，它会在报告中记录为单独的协议。

## E1 与 E2 质量评测

当前先复核小样本 pilot，共 3 条开发查询和 6 条测试查询，每条 8 个候选。主审 72 项，第二位独立抽查 18 项。打开 [开发主审](../data_paco/review-val-compact/primary.html)、[开发复审](../data_paco/review-val-compact/secondary.html)、[测试主审](../data_paco/review-test-compact/primary.html) 或 [测试复审](../data_paco/review-test-compact/secondary.html)。四份导出分别对应两个划分和两个角色。合并时使用 `val-compact-pool.json`、`test-compact-pool.json`，将结果传给下面的评测命令。各方法在同一组 8 个候选上比较前 3 名，使用预设融合权重。结果用于小样本排序诊断。

开发题 `val-005` 和 `val-013` 已修订。两题提供带框的参考原图。复核人用原来的浏览器和页面地址重新载入，可沿用已保存的 `val-015` 判定。修订后的开发集导出文件名以 `-r2.json` 结尾。

测试集 6 题已修订，每种属性仍有一条跨类别查询和一条同类别对照。参考区域和带框原图同时显示。测试复核页面更新后，请使用新版题目重新判断，导出文件名以 `-r2.json` 结尾。修订发生在正式人工评分和方法比较之前。

按划分复现小样本包时，运行 `python -m cuelens.compact_review --split val` 或 `python -m cuelens.compact_review --split test`。

完整候选池包含 20 条开发查询和 30 条测试查询，按颜色、纹理和外观分层并保留同类别控制组。PACO 属性只用于提议候选。脚本排除参考图和图库里 pHash 距离小于等于 6 的项目。共同标注池合并不同方法的 Top-10、独立抽样和根据属性提议的正例及困难负例。

~~~powershell
$valGallery = Get-ChildItem indexes/cuelens -Directory -Filter 'paco-val-*' | Select-Object -First 1 -ExpandProperty FullName
$testGallery = Get-ChildItem indexes/cuelens -Directory -Filter 'paco-test-*' | Select-Object -First 1 -ExpandProperty FullName
python -m cuelens.pilot --gallery $valGallery --annotations data_paco/annotations/paco_lvis_v1_val.json --output data_paco/val-draft.json
python -m cuelens.pilot --gallery $testGallery --annotations data_paco/annotations/paco_lvis_v1_test.json --output data_paco/test-draft.json
python -m cuelens.evaluate --gallery $valGallery --queries data_paco/val-draft.json --prepare-pool --output data_paco/val-pool.json
python -m cuelens.evaluate --gallery $testGallery --queries data_paco/test-draft.json --prepare-pool --output data_paco/test-pool.json
python -m cuelens.review export --gallery $valGallery --pool data_paco/val-pool.json --output data_paco/review-val
python -m cuelens.review export --gallery $testGallery --pool data_paco/test-pool.json --output data_paco/review-test
~~~

用浏览器打开各划分复核目录的 `primary.html` 和 `secondary.html`，并把 `images/` 与 HTML 放在同一目录。第一位复核人核对全部候选，第二位独立核对每条查询固定抽样的 20% 候选。两人使用不同代号。页面随机化候选顺序，隐藏算法、排名和预筛信息，自动保存填写进度。

| 字段 | 含义 |
| --- | --- |
| `grade` | 0 不满足，1 类别与粗属性满足，2 局部高度相似且对象正确，`null` 为未知 |
| `joint` | 目标类别和视觉条件是否同时出现在同一个对象上，可填 `null` |
| `attribute_grade` | 属性相似度 0、1、2，未知填 `null` |
| `hard_negative` | `visual`、`text`、`binding` 或 `null` |
| `boxes` | 人工核对的对象框列表，使用原图像素 xyxy |
| `grades` | 双人复核时填两名标注员各自的等级，最终等级写入 `grade` |

两人导出后合并 JSON。若存在分歧，脚本导出只含分歧项的仲裁页面，仲裁后在合并命令中追加 `--adjudication` 指定其导出。评测在 val 上选校准区间和融合参数，在 test 上报告共同候选排序、端到端排序、逐查询差值和一致性。保留正例稀少的查询，记录每条查询的正例数。零正例的 nDCG 和 Recall 标记为未定义，Unknown 不进入相关度分母。

~~~powershell
$primary = "path/to/cuelens-val-primary.json"
$secondary = "path/to/cuelens-val-secondary.json"
python -m cuelens.review merge --gallery $valGallery --pool data_paco/val-pool.json --primary $primary --secondary $secondary --output data_paco/val-reviewed.json
# 使用测试图库、test-pool.json 和测试复核文件执行同样的合并
python -m cuelens.evaluate --gallery $testGallery --queries data_paco/test-reviewed.json --validation-gallery $valGallery --validation-queries data_paco/val-reviewed.json
~~~

Caption Rewrite 复用预训练 BLIP Captioner，可通过 `VECTO_CAPTION_MODEL` 指向本地目录。无法取得该模型时，`--no-caption` 可评测其余方法，报告状态为部分完成。

## E3 效率实验

~~~powershell
$gallery = Get-ChildItem indexes/cuelens -Directory -Filter 'flickr-test-*' | Select-Object -First 1 -ExpandProperty FullName
python -m cuelens.efficiency --gallery $gallery --query-count 12 --depth 10 30 50
~~~

E3 记录索引构建耗时、序列化大小、完整索引的独立进程 RSS 增量、ANN Recall@10、P50/P95 和串行 QPS。ANN 子实验复用相同的查询向量并比较图库规模。流水线计时从已解码的参考图开始，包含查询编码、召回和排序。用 `--queries data_paco/test-draft.json` 在真实 pilot 查询上测效率，候选召回率仍待人工复核。换用 `test-reviewed.json` 后可计算标注池候选召回率。报告和逐查询数据可从实验页下载。
