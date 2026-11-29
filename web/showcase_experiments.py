"""Interactive summaries of the frozen Phase 11 experiments."""

import plotly.graph_objects as go
import streamlit as st

from cuelens.cir.dataset import CATEGORIES
from cuelens.cir.metrics import SUP
from cuelens.cir.ranking import union_name
from cuelens.cir.retrieval import MATURE
from cuelens.cir.scoring import FIXED
from web.cir_experiments import report, rq2
from web.cir_dual_study import LATEST, experiments as dual_experiments
from web.bpl_research import BPL_EDITION, experiments as bpl_experiments
from web.ser_research import RESEARCH, edition, experiments as ser_experiments
from web.cir_widgets import CATEGORY, name, paired_table, scope, table
from web.common import page_heading


INK = "#173531"
TEAL = "#2ec4b6"
ORANGE = "#ff9f1c"
MUTED = "#77968f"
GRID = "#c8dfdb"
CHART_FONT = "system-ui, Microsoft YaHei, PingFang SC, sans-serif"


def _bars(labels, values, colors, *, percentage=True, axis_title=None):
    texts = [f"{v:.1%}" if percentage else f"{v:.0f} ms" for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           text=texts, textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False)
    fig.update_xaxes(rangemode="tozero", range=[0, max(values) * 1.16], showgrid=True,
                     gridcolor=GRID, zeroline=False, title=axis_title,
                     tickformat=".0%" if percentage else None)
    fig.update_layout(height=max(206, len(labels) * 43 + 54),
                      margin=dict(l=8, r=34, t=12, b=42),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      bargap=.47, font=dict(family=CHART_FONT, color=INK, size=13))
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def _quality(e1, default):
    stats = e1["methods"]
    rrf = stats[default]["M"]
    st.subheader("E1 · 单路、双路与可靠性扩展")
    a, b, c = st.columns(3)
    a.metric("在线等权 RRF 的 M", f"{rrf:.2%}")
    b.metric("相对 CSMCIR MaxSim", f"{100 * (rrf - stats[MATURE]['M']):+.2f} 个百分点")
    c.metric("离线 RER@300 的 M", f"{stats['RER@300']['M']:.2%}")
    metric = st.radio("指标", ("M", "r10", "r50"), horizontal=True,
                      format_func={"M": "M", "r10": "R@10", "r50": "R@50"}.get)
    methods = (SUP, MATURE, default, FIXED, "RER@300")
    labels = [name(SUP), name(MATURE), name(default), "双路固定分数融合", "RER@300"]
    _bars(labels, [stats[m][metric] for m in methods], [MUTED, MUTED, TEAL, ORANGE, INK],
          axis_title="三类宏平均")
    st.caption(f"同一批 {e1['n']} 条独立查询。M = (R@10 + R@50) / 2。"
               "双路等权 RRF 高于两个单路基线，差值为本次样本实测。RER@300 属于冻结离线比较。")
    with st.expander("查看宏平均与各类别完整指标"):
        category = st.selectbox("图库类别", ("宏平均", *CATEGORIES),
                                format_func=lambda key: CATEGORY.get(key, key))
        table({m: stats[m] for m in methods}, by_category=None if category == "宏平均" else category)


def _visual_value(e3, default):
    pair = e3["paired"][default]["correct_vs_wrong"]
    before, after = (e3["methods"][pair[key]] for key in ("left", "right"))
    st.subheader("E3 · 同一指令，参考图有多重要")
    a, b, c = st.columns(3)
    a.metric("原参考图 R@10", f"{before['r10']:.1%}")
    b.metric("替换参考图 R@10", f"{after['r10']:.1%}")
    c.metric("原图带来的 M 增量", f"{pair['delta']['M'] * 100:+.1f} 个百分点")
    fig = go.Figure()
    labels, metrics = ["R@10", "R@50", "M"], ["r10", "r50", "M"]
    for label, values, color in (("原参考图", before, TEAL), ("同类替换参考图", after, MUTED)):
        scores = [values[metric] for metric in metrics]
        fig.add_bar(x=labels, y=scores, name=label, marker_color=color,
                    text=[f"{value:.1%}" for value in scores], textposition="outside",
                    hovertemplate="%{x} · %{text}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", height=330, margin=dict(l=8, r=8, t=40, b=14),
                      yaxis=dict(range=[0, 1], tickformat=".0%", gridcolor=GRID, zeroline=False),
                      legend=dict(orientation="h", y=1.16), font=dict(family=CHART_FONT, color=INK),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    lower, upper = pair["bootstrap95"]["M"]
    st.caption(f"{e3['n']} 条配对查询，指令和官方目标固定。M 增量的 95% 配对 Bootstrap 区间为 "
               f"[{lower * 100:+.2f}, {upper * 100:+.2f}] 个百分点。"
               "该实验衡量对原始目标的参考图依赖，替换图没有单独的人工相关性标注。")


def _efficiency(e4):
    st.subheader("E4 · 同候选预算下的质量与效率")
    budget = st.radio("每次进入重排的候选数", (100, 300), index=1, horizontal=True)
    options = e4["coverage"][str(budget)]
    base = options[f"{MATURE}@{budget}"]["coverage"]
    union = options[union_name(budget, .5)]["coverage"]
    a, b = st.columns(2)
    with a:
        st.markdown("**官方目标覆盖率**")
        _bars(["CLIP4Cir 单路", "CSMCIR 单路", "双路配额并集"],
              [options[f"{SUP}@{budget}"]["coverage"], base, union],
              [MUTED, INK, TEAL])
        st.caption(f"{e4['n_quality']} 条独立查询。相同 K 下，并集比 CSMCIR 单路多覆盖 "
                   f"{(union - base) * 100:.2f} 个百分点的官方目标。")
    with b:
        st.markdown("**实际请求端到端 P95**")
        ids = [f"CSMCIR@{budget}", f"Dual@{budget}"]
        _bars(["CSMCIR 单路", "双路请求"],
              [e4["profiles"][key]["end_to_end_ms"]["p95_ms"] for key in ids],
              [INK, TEAL], percentage=False, axis_title="毫秒")
        st.caption(f"{e4['n_efficiency']} 条预注册开发查询，每次重新编码。"
                   "此处展示冻结实验环境下的耗时。")


def _research(settings, e2, e5):
    st.subheader("E2 · 候选窗口与条件一致性")
    windows = ("RER@100", "RER@300", union_name(100, .5), union_name(300, .5))
    _bars(["RER · K=100", "RER · K=300", "双路 RER · K=100", "双路 RER · K=300"],
          [e2["windows"][m]["M"] for m in windows], [MUTED, TEAL, MUTED, ORANGE], axis_title="M")
    with st.expander("条件查询消融与候选互补性"):
        rq2(settings)

    st.subheader("E5 · 研究分支为什么没有取代默认方案")
    pair = e5["primary"]
    if pair:
        lower, upper = pair["bootstrap95"]["M"]
        a, b, c = st.columns(3)
        a.metric("条件均值残差相对原始 RER", f"{pair['delta']['M'] * 100:+.2f} 个百分点")
        b.metric("R@10 新增命中", pair["gained_lost"]["10"][0])
        c.metric("R@10 损失命中", pair["gained_lost"]["10"][1])
        st.caption(f"M 差异的 95% 配对区间为 [{lower * 100:+.2f}, {upper * 100:+.2f}] 个百分点。"
                   "条件化方案保留为研究分支，工作台采用双路等权 RRF。")
        with st.expander("配对统计"):
            paired_table([pair])


def showcase_experiments(settings):
    selected = edition(settings, "showcase-experiment-edition")
    if selected == BPL_EDITION:
        bpl_experiments(settings)
        return
    if selected == RESEARCH:
        ser_experiments(settings)
        return
    if selected == LATEST:
        page_heading("双模型研究", "ACM 与 ICR 实验结果", "同类完整图库，独立留出查询")
        dual_experiments(settings)
        return
    e1, e2, e3, e4, e5 = (report(settings, key) for key in ("e1", "e2", "e3", "e4", "e5"))
    page_heading("Phase 11 · 冻结实验", "检索效果，有数据可查", scope(e1))
    section = st.segmented_control("实验视角", ("召回质量", "图片的价值", "预算与延迟", "消融与门控"),
                                   default="召回质量", key="sc-experiment-section")
    default = e5["live_default"]
    if section == "图片的价值":
        _visual_value(e3, default)
    elif section == "预算与延迟":
        _efficiency(e4)
    elif section == "消融与门控":
        _research(settings, e2, e5)
    else:
        _quality(e1, default)
