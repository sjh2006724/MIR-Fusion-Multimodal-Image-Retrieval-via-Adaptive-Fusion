---
name: VectoSearch · MIR-Fusion Studio
description: FashionIQ 桌面图文检索与实验展示的视觉体系
colors:
  action-orange: "#ff9f1c"
  action-hover: "#f18b00"
  peach-edit: "#fff0d9"
  edit-ink: "#654318"
  teal: "#13887d"
  teal-ink: "#075b52"
  mint-wash: "#e1f4ee"
  cyan-wash: "#e6f5f5"
  chart-neutral: "#91aca7"
  chart-grid: "#e5e8e3"
  paper: "#f8f7f3"
  white: "#ffffff"
  ink: "#232925"
  muted-ink: "#53615a"
  rule: "#dbdfd8"
  disabled-surface: "#eeeae3"
  disabled-ink: "#646a63"
typography:
  home-display:
    fontFamily: '"VectoSearch Display", "Microsoft YaHei", "PingFang SC", sans-serif'
    fontSize: "clamp(2.5rem, 3.85vw, 4.35rem)"
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: "-.035em"
  page-display:
    fontFamily: '"VectoSearch Display", "Microsoft YaHei", "PingFang SC", sans-serif'
    fontSize: "clamp(2.25rem, 3.7vw, 3.95rem)"
    fontWeight: 700
    lineHeight: 1.13
    letterSpacing: "-.035em"
  section-heading:
    fontSize: "clamp(1.34rem, 1.7vw, 1.68rem)"
    fontWeight: 660
  panel-heading:
    fontSize: "1.16rem"
    fontWeight: 650
  body:
    fontFamily: '"Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif'
  intro:
    fontFamily: '"Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif'
    lineHeight: 1.65
  edit-display:
    fontFamily: '"VectoSearch Display", "Microsoft YaHei", "PingFang SC", sans-serif'
    fontSize: "clamp(1.125rem, 1.6vw, 1.62rem)"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "-.02em"
  edit-inline:
    fontFamily: '"Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif'
    fontSize: "1rem"
    fontWeight: 620
    lineHeight: 1.5
  caption:
    fontSize: ".82rem"
    lineHeight: 1.35
  nav:
    fontFamily: '"Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif'
    fontSize: ".875rem"
  replay-rank:
    fontFamily: '"VectoSearch Display", "Microsoft YaHei", "PingFang SC", sans-serif'
    fontSize: "clamp(1.6rem, 3.05vw, 2.85rem)"
    fontWeight: 650
    lineHeight: 1.2
  analysis-value:
    fontFamily: '"VectoSearch Display", "Microsoft YaHei", "PingFang SC", sans-serif'
    fontSize: "clamp(1.4rem, 2.3vw, 2rem)"
    fontWeight: 660
    lineHeight: 1.15
rounded:
  panel: "14px"
  control: ".5rem"
  preview: ".2rem"
spacing:
  inset-tight: ".35rem"
  tile-gap: ".55rem"
  query-gap: ".7rem"
  card-inset: "1rem"
  panel-inset: "1.15rem"
  page-gutter: "clamp(2rem, 5.1vw, 5.5rem)"
components:
  button-primary:
    backgroundColor: "{colors.action-orange}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
  button-primary-hover:
    backgroundColor: "{colors.action-hover}"
    textColor: "{colors.ink}"
  button-primary-disabled:
    backgroundColor: "{colors.disabled-surface}"
    textColor: "{colors.disabled-ink}"
  button-secondary:
    backgroundColor: "{colors.white}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
  button-secondary-hover:
    backgroundColor: "{colors.mint-wash}"
    textColor: "{colors.teal-ink}"
  nav-link:
    textColor: "{colors.ink}"
    typography: "{typography.nav}"
    padding: ".62rem .5rem"
  nav-link-current:
    textColor: "{colors.ink}"
  search-mode:
    backgroundColor: "{colors.white}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.control}"
    padding: ".42rem .7rem"
  search-mode-selected:
    backgroundColor: "{colors.mint-wash}"
    rounded: "{rounded.control}"
  experiment-segment:
    backgroundColor: "{colors.white}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    height: "38px"
  experiment-segment-selected:
    backgroundColor: "{colors.mint-wash}"
    textColor: "{colors.teal-ink}"
  edit-field:
    typography: "{typography.body}"
    height: "92px"
  edit-field-prefilled:
    typography: "{typography.body}"
    height: "104px"
  evidence-panel:
    padding: ".92rem 0 0"
  analysis-notes:
    backgroundColor: "{colors.mint-wash}"
    padding: "1rem 1.15rem"
  waiting-state:
    backgroundColor: "{colors.white}"
    textColor: "{colors.muted-ink}"
    padding: "2rem 2.25rem"
  ready-state:
    backgroundColor: "{colors.mint-wash}"
    textColor: "{colors.muted-ink}"
  replay-summary:
    backgroundColor: "{colors.white}"
  replay-command:
    backgroundColor: "{colors.peach-edit}"
    textColor: "{colors.ink}"
    typography: "{typography.edit-inline}"
  replay-change:
    backgroundColor: "{colors.mint-wash}"
    textColor: "{colors.teal-ink}"
  photo-tray:
    backgroundColor: "{colors.white}"
    textColor: "{colors.muted-ink}"
    rounded: "{rounded.preview}"
    padding: "{spacing.inset-tight}"
  photo-tray-result:
    backgroundColor: "{colors.cyan-wash}"
    textColor: "{colors.muted-ink}"
    rounded: "{rounded.control}"
---

# Design System: VectoSearch · MIR-Fusion Studio

## Overview

**Creative North Star: "服饰照片对照"**

让参考图、英文修改指令、结果图和名次在同一视线内可互相核对。使用原始服饰图像和明确的图注，让访客从照片中判断颜色、图案和剪裁的变化。

暖白底色、深墨文字和细线划分信息。图文检索使用紧凑的原生表单，实验页面给并排照片和带数字标签的图表留出空间。界面说明以中文为主，保留品牌、方法和指标原名及原始英文指令。

**Key Characteristics:**

- 用并排图像承载证据，用邻近的名次和标签说明每张图的角色。
- 暖色标记主要操作和修改指令，薄荷色与浅青色标记状态和对照结果。
- 使用平面托盘、细线和留白组织内容，圆角集中用于表单和操作控件。

## Colors

### Primary

- **检索橙**（`action-orange`）用于品牌标记、主要按钮和召回质量图中的默认方法。按钮悬浮时加深，文字始终使用深墨色。
- **浅桃色**（`peach-edit`）用于英文指令托盘和导航悬浮。当前导航项下方使用检索橙细线。指令的辅助标签使用深棕色（`edit-ink`）。

### Secondary

- **青绿**（`teal`）用于选中边框、选择标记与部分实验图表；深青绿（`teal-ink`）用于焦点轮廓、名次和指标强调。
- **薄荷白**（`mint-wash`）用于结果图背景、已就绪状态、当前筛选、名次变化和图表释义。**浅青白**（`cyan-wash`）用于回放结果图托盘。

### Neutral

- **暖纸白**（`paper`）铺设页面及上传区域，**白色**（`white`）承载表单、结果和图表。**细线灰**（`rule`）分隔面板与名次单元。
- **深墨色**（`ink`）用于标题、指令与主要数值。**灰绿色文字**（`muted-ink`）用于说明、占位文字和图注。
- **灰青色**（`chart-neutral`）用于召回质量图中的其他方法，**浅灰网线**（`chart-grid`）提供刻度参照。

**The Labeled Evidence Rule.** 用方法名、数值和单位说明图表中的颜色差异。

## Typography

VectoSearch Display 用于品牌、一级标题、首页英文指令及大型数值。它是本地加载的 Noto Sans SC 子集，覆盖界面所用的汉字、拉丁字符和数字，字重范围为 600–700，沿用 SIL Open Font License 1.1。正文和控件使用 Segoe UI。两组字体栈都为中文提供 Microsoft YaHei 和 PingFang SC 回退。[本地字体](assets/fonts/vectosearch-display.woff2) · [本地许可证](assets/fonts/OFL.txt) · [Noto Sans SC 上游](https://github.com/google/fonts/tree/main/ofl/notosanssc)

- 首页标题字重为 700，使用首页专用流体字号。各功能页共用较紧凑的一级标题。二级标题标记主要区块，三级标题用于案例和释义。
- 介绍正文行高为 1.65，最长 75ch。英文指令保留数据原文，并以 `lang="en"` 标注。图注使用稳定的小字号。
- 名次、指标和实验摘要数字使用等宽数字，便于沿列比较。

## Layout

桌面检查尺寸为 1280 × 800 和 1440 × 1000。主容器宽度上限为 1656px，水平留白随视口增长。顶栏用一条细横线划分页面内容。

- 首页以两行标题和操作引出右侧示例。参考图与英文指令成组，旁边的大幅结果图突出修改效果。下方三组案例使用统一图幅和对齐的操作行。
- 检索使用约 35:65 的查询栏与结果栏。输入、操作与预览在同一栏内，结果区以标题、图库标签和细线开头。
- 性能对比在摘要下对齐原图、替换图和官方目标，两组前三名各用同规格的三列图片。召回质量在宽图表右侧放置窄释义栏，列宽约 2.5:1。

## Elevation & Depth

容器靠暖底与白色或浅色面板形成层级，主要托盘通过 1px 边框、分隔线和留白界定。键盘焦点使用 2px 深青绿实线，外偏移 3px。

## Shapes

查询面板使用 14px 圆角。首页展示板和回放摘要采用直角。回放照片按同一高度对齐，案例缩略图为 1:1。图片在框内等比完整显示，回放图注居中排在图片下方。FashionIQ 照片按报告中的图片标识从本地图库读取，并在运行时生成缩略图。

## Components

- **操作按钮**。主按钮使用橙底和深墨色文字，悬浮加深，禁用时切换为暖灰底和灰字。次按钮使用白底细边，悬浮时切换为薄荷底和青绿边。
- **字段与选择控件**。保留原生控件语义和可见字段标签。参考图上传区使用暖底。搜索模式用横向单选项，实验视角用分段按钮，选中时显示薄荷底和青绿边。
- **导航**。品牌居左，页面链接横向排列。当前页使用橙色下划线和加粗字重，悬浮使用浅桃底。
- **证据面板**。以细横线分隔结果、图表和回放。图表释义用薄荷底。结果区以左对齐的标题和下一步说明呈现等待与就绪状态。
- **照片与名次对照**。回放摘要按固定指令、原图名次、替换图名次和变化排列。前三名图注标出命中的官方目标。缺少图库图片时保留托盘及图注，并显示「图片待准备」。首页照片的轻微悬浮放大遵循系统的减少动态效果设置。

## Do's and Don'ts

### Do

- **Do** 以统一图幅对齐相关照片，并在图下标明角色或名次。
- **Do** 在比较区域标出固定的指令与评价对象。
- **Do** 在图表旁说明指标定义或统计范围，并直接标出读数。

### Don't

- **Don't** 裁掉服饰轮廓以填满照片托盘。
- **Don't** 用颜色单独表达名次、控件状态或图表类别。

实现见 [桌面样式](assets/showcase.css)。页面方向见 [Showcase 方向约定](.impeccable/surfaces/app-showcase-py.md)。照片来源见 [回放图片实现](web/cir_experiments.py)。
