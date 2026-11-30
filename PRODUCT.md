# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

现有工作流支持两项任务：根据参考图和修改指令查找服饰，以及检查检索排序、对照案例和实验结果。主要受众及两项任务的优先级待确认。

## Product Purpose

MIR-Fusion Studio 将组合图像检索（Composed Image Retrieval，CIR）做成可交互、可比较、可复现的演示。用户从案例选取参考服饰图或上传自己的图片，用英文描述要修改的细节，并在指定服饰类别中查看排序结果。案例回放展示冻结实验中的换图结果，实验页面提供指标、对照和复现依据。

## Positioning

组合检索把参考图和修改指令共同用于排序。完整建库后的默认方法用等权倒数排名融合（RRF）合并 CSMCIR 的局部匹配排名和 CLIP4Cir 的整体匹配排名。换图对照固定修改指令和候选池，比较两张参考图各自的前三名结果和同一官方目标的排名。

## Operating Context

- 项目以本地 Streamlit Web 应用运行。主要演示入口为 `./start_showcase.ps1`（`app_showcase.py`，默认端口 8503），另有 `./start_cuelens.ps1` 启动原版 Demo（`app.py`，默认端口 8502）。
- Showcase 提供首页、检索工作台、案例回放、实验结果和技术架构。当前入口使用 FashionIQ 同类别图库和 Phase 11 实验。仓库中另有尚未接入当前入口的 Fashionpedia 实现，图库切换以实际运行入口为准。
- 冻结实验报告可在 CPU 环境浏览。实时检索依赖本地数据、向量索引和模型权重，全量编码及实验复现建议使用 NVIDIA CUDA。

## Capabilities and Constraints

- 组合图文检索使用参考图、英文修改指令及目标服饰类别。图片和排名来自对应的数据集及检索方法。
- 跨类别样式模式使用参考图中的选定区域与目标类别，按配色、纹理或外观线索检索，并展示局部匹配证据。该模式依赖单独准备的图库。
- FashionIQ 的官方目标图用于实验评价。换图实验衡量排序对参考图的依赖，替换参考图没有单独的人工相关性标注。实测延迟随设备和运行负载变化。
- 数据集和模型的使用遵循各来源的许可及使用条件。

## Brand Commitments

产品名为 MIR-Fusion Studio。MIR-Fusion 的全称是 Multimodal Image Retrieval via Feature Fusion。现有界面说明以中文为主，保留数据集名称、算法名、指标缩写及英文检索指令。

## Evidence on Hand

- `README.md` 记录了数据准备、启动、校验、实验复现和模型来源。
- `reports/phase11/` 包含 FashionIQ 的冻结发布清单、评价划分和 E1–E5 报告。复现生成的报告写入 `results/phase11/`。
- `assets/cuelens_cases.json` 提供样式检索案例配置，`reports/style-matching.json` 和 `reports/style-calibration.json` 保存相关实验记录。

## Product Principles

- 让用户能直接提交参考图和修改指令，并从排序结果中判断修改是否命中。
- 对照实验明确交代变化的输入、固定条件和评价范围，让用户能据此解释差异。
- 让报告可追溯到数据划分、方法及复现步骤，并让用户在缺少实时检索资产时仍能查阅可用的实验依据。
