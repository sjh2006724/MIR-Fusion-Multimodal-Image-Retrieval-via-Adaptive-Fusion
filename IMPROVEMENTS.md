# MIR-Fusion 前端升级记录

## 页面与交互

- 全站采用暖白、炭黑、米灰与低饱和橘红的 Editorial Fashion Tech 视觉体系，增加衬线展示标题、留白、图片悬停动效和窄屏布局。
- 首页改为杂志式品牌入口，展示 FashionIQ 冻结案例、真实检索结果、Composed Search 与 Style Reference 入口，以及已实现的检索流程和 Phase 11 指标。
- Search Studio 保留上传图片和 FashionIQ 案例输入，支持多种已接入的实时排序方式、Top-K、纯文字基线、结果详情，以及通过现有 Ranker 真正执行的图文对照。
- Retrieval Replay 使用冻结的 E3 查询记录，对照原参考图、同类替换参考图和纯文字条件的真实排名与 Top-3 结果。
- Experiments 保留 E1–E5 数据，提供指标和类别筛选、性能图表、数据分布、失败案例及配对分析。
- Style Reference 继续使用现有 Flickr30K/ACBR-ALM 检索功能。首页示例从现有图库加载真实参考图，图库不可用时显示文字说明。

## 数据口径与边界

- 仓库中有 Phase 11 报告，未发现 Phase 10 独立评价记录。因此界面展示 Phase 11 的已冻结数据，没有采用 prompt 中举例的 Phase 10 数值。
- 当前在线 Ranker 未提供实时 RER 所需的条件响应证据。RER 保留在离线实验与冻结回放中，没有作为实时排序选项展示。
- 回放排名和 Top-3 图片来自真实冻结记录。FashionIQ 图片依赖本地数据，缺失时可以查看排名和实验结果，图片区域会提示资源不可用。

## 修改文件

- `app.py` 与 `.streamlit/config.toml`：产品标题、顶部导航和浅色主题。
- `assets/style.css`：统一视觉系统、响应式布局和微交互。
- `web/cir_experiments.py`：首页、案例回放和实验分析展示。
- `web/cir_search.py` 与 `web/cir_widgets.py`：检索工作台、图文对照和结果图片卡片。
- `web/cuelens_pages.py`：与现有 Style Reference 页面衔接。
- `README.md`：产品入口和当前功能说明。

## 验证

- `python -m compileall -q app.py web tests cuelens retrieval` 通过。
- `python -m unittest discover -s tests -v`，8 项通过。
- Streamlit AppTest 检查首页、搜索页和回放页无异常，实验 RQ1 与 RQ5 图表正常渲染，Style Reference 首页示例可以读取真实图片。
- 已启动应用并确认 `http://localhost:8502/` 返回 HTTP 200。此轮没有运行现场模型推理，实时检索依赖本机模型和图库索引。
