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

1. 从 PACO 官方项目获取静态图像子集的 train、val、test JSON。将 JSON 放入 `data_paco/annotations/`，并把对应原图放入 `data_paco/images/` 下的 COCO 子目录。构建器支持 `file_name`、`coco_url` 及 COCO 标准子目录。 [官方数据说明](https://github.com/facebookresearch/paco/blob/main/docs/PACO_DATASET.md)
2. 用 `--coverage-only` 统计属性与类别覆盖，再根据真实样本确认图库范围。以下 JSON 文件名按实际下载文件调整。
3. 使用 Grounding DINO 定位对象。它使用类别词表，图库的人工框、mask、类别和属性留给评测。对象内部补充固定多尺度窗口。综合外观使用 DINOv2 的 CLS 与 Patch 均值向量。两种预训练模型可从 Hugging Face 下载，也可用 `VECTO_GROUNDING_MODEL` 和 `--appearance` 指向对应的本地目录。

~~~powershell
python -m cuelens.build --split val --annotations data_paco/annotations/paco_lvis_v1_val.json --coverage-only results/paco-val-coverage.json
python -m cuelens.build --split val --annotations data_paco/annotations/paco_lvis_v1_val.json --images data_paco/images --limit 1000
python -m cuelens.build --split test --annotations data_paco/annotations/paco_lvis_v1_test.json --images data_paco/images --limit 1000
~~~

建库输出的目录用于以下命令。默认使用 CPU 或自动选择 CUDA，具体由 `VECTO_DEVICE` 控制。Grounding DINO 可单独使用 `VECTO_GROUNDING_DEVICE`。各向量空间单独持久化 Flat、IVF-Flat 与 HNSW。运行 `--grid --appearance clip` 可以检查数据流程，报告会记录网格协议与外观代理。

## E1 与 E2 质量评测

先为 val、test 分别生成查询草案和共同标注池。草案按颜色、纹理和外观分层，保留同类别控制组。属性标签只用于提议粗粒度候选。脚本排除参考图和图库里 pHash 距离小于等于 6 的近重复图。共同标注池合并多方法候选、属性标注筛出的候选和独立抽样。

~~~powershell
$valGallery = Get-ChildItem indexes/cuelens -Directory -Filter 'paco-val-*' | Select-Object -First 1 -ExpandProperty FullName
$testGallery = Get-ChildItem indexes/cuelens -Directory -Filter 'paco-test-*' | Select-Object -First 1 -ExpandProperty FullName
python -m cuelens.pilot --gallery $valGallery --annotations data_paco/annotations/paco_lvis_v1_val.json --output data_paco/val-draft.json
python -m cuelens.pilot --gallery $testGallery --annotations data_paco/annotations/paco_lvis_v1_test.json --output data_paco/test-draft.json
python -m cuelens.evaluate --gallery $valGallery --queries data_paco/val-draft.json --prepare-pool --output data_paco/val-review.json
python -m cuelens.evaluate --gallery $testGallery --queries data_paco/test-draft.json --prepare-pool --output data_paco/test-review.json
~~~

按图片 ID 在每条查询的 `judgments` 中填写复核结果。

| 字段 | 含义 |
| --- | --- |
| `grade` | 0 不满足，1 类别与粗属性满足，2 局部高度相似且对象正确，`null` 为未知 |
| `joint` | 目标类别和视觉条件是否同时出现在同一个对象上，可填 `null` |
| `attribute_grade` | 属性相似度 0、1、2，未知填 `null` |
| `hard_negative` | `visual`、`text`、`binding` 或 `null` |
| `boxes` | 人工核对的对象框列表，使用原图像素 xyxy |
| `grades` | 双人复核时填两名标注员各自的等级，最终等级写入 `grade` |

每条查询至少确认两个正例，再将文件的 `stage` 改为 `reviewed`。评测在 val 上选校准区间和融合参数，在 test 上报告共同候选排序、端到端排序和逐查询差值。Precision、nDCG 和 Recall 对应人工标注池，Unknown 比例单独列出。标注员抽样双评时，报告附一致率与 Cohen κ。

~~~powershell
python -m cuelens.evaluate --gallery $testGallery --queries data_paco/test-review.json --validation-gallery $valGallery --validation-queries data_paco/val-review.json
~~~

Caption Rewrite 复用预训练 BLIP Captioner，可通过 `VECTO_CAPTION_MODEL` 指向本地目录。无法取得该模型时，`--no-caption` 可评测其余方法，报告状态为部分完成。

## E3 效率实验

~~~powershell
$gallery = Get-ChildItem indexes/cuelens -Directory -Filter 'flickr-test-*' | Select-Object -First 1 -ExpandProperty FullName
python -m cuelens.efficiency --gallery $gallery --query-count 12 --depth 10 30 50
~~~

E3 记录索引构建耗时、大小、ANN Recall@10、P50/P95 和串行 QPS。索引子实验固定向量空间和查询，按图库规模比较。完整流水线从已解码参考图开始计时，包含查询编码、召回和排序。传入 `--queries data_paco/test-review.json` 和对应 PACO 图库后，还会统计人工标注池候选召回率。报告与逐查询文件位于 `results/`，可从实验页下载。
