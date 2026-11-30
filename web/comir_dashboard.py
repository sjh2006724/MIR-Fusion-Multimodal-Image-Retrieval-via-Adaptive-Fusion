"""MIR-Fusion experiments for FashionIQ and the Fashion200K transfer pilot."""

from math import log10, sqrt

import plotly.graph_objects as go
import streamlit as st

from cuelens.cir.metrics import KS, measures, paired
from cuelens.cir_bpl.actions import BASE, SIMPLE
from cuelens.comir.fashion200k_experiment import DEMO_REPORT
from cuelens.comir.prepare import FASHIONIQ_E1
from cuelens.comir.runtime import COMIR, IMAGE, QWEN, TEXT
from web.cir_experiments import demo_data
from .comir_common import (BRAND_NAME, CATEGORIES, COLORS, READY, analytics, chart,
                           heading, image_cards, read, selected_id, short)

LABEL = {BASE:"CSMCIR", QWEN:"Qwen 完整图文", SIMPLE:"同池简单融合",
         COMIR:f"{BRAND_NAME} / BPL", IMAGE:IMAGE, TEXT:TEXT}
PALETTE = dict(zip((COMIR,SIMPLE,BASE,QWEN,IMAGE,TEXT),COLORS,strict=True))
METHOD_ORDER = (IMAGE, TEXT, BASE, QWEN, COMIR, SIMPLE)
MARKERS = {IMAGE: "square", TEXT: "diamond", SIMPLE: "circle-open"}
PAGES = ("E1 召回质量", "E2 双空间互补", "E3 输入干预", "E4 查询类型")


def _recall_fig(metrics, key):
    fig = go.Figure()
    for method in METHOD_ORDER:
        if method not in metrics:
            continue
        data = metrics[method]
        fig.add_scatter(x=list(KS), y=[data[f"r{k}"] for k in KS],
                        name=LABEL[method], mode="lines+markers",
                        line=dict(color=PALETTE[method], width=4 if method==COMIR else 2,
                                  dash="dash" if method==SIMPLE else "solid"),
                        marker=dict(symbol=MARKERS.get(method, "circle")),
                        hovertemplate="R@%{x} · %{y:.1%}")
    fig.update_layout(height=500,
                      xaxis=dict(type="category", title="截断位置 K"),
                      yaxis=dict(tickformat=".0%", title="Macro Recall", range=[0,1.03]),
                      legend=dict(orientation="h", y=-.16))
    chart(fig,key=key)


def quality(rows, pilot):
    st.subheader("E1 · 召回随排序深度的变化")
    fashioniq = measures(rows)
    if FASHIONIQ_E1.is_file():
        baseline_rows = {row["id"]: row for row in read(FASHIONIQ_E1)["rows"]}
        paired_rows = [baseline_rows.get(row["id"]) for row in rows]
        identity = ("id", "category", "reference_id", "captions", "target")
        if all(baseline is not None and all(row[key] == baseline[key] for key in identity)
               for row, baseline in zip(rows, paired_rows, strict=True)):
            baselines = [{**row, "methods": {method: row["methods"][method] for method in (IMAGE, TEXT)}}
                         for row in paired_rows]
            fashioniq.update(measures(baselines))
    fashion200k = pilot["caption_recall"] if pilot else {}
    possible = [m for m in METHOD_ORDER if m in fashioniq or m in fashion200k]
    methods = st.multiselect("显示方法",possible,default=possible,format_func=LABEL.get)
    left,right = st.columns(2)
    with left:
        st.markdown("**FashionIQ**")
        st.caption(f"{len(rows)} 条查询 · 官方目标 ID")
        _recall_fig({m:fashioniq[m] for m in methods if m in fashioniq}, "recall-fashioniq")
    with right:
        st.markdown("**Fashion200K**")
        if pilot:
            n_images = sum(pilot["gallery"].values())
            st.caption(f"{pilot['queries']} 条查询 · {n_images} 张图 · 抽样图库，按目标商品描述命中")
            _recall_fig({m:fashion200k[m] for m in methods if m in fashion200k}, "recall-fashion200k")
        else:
            st.info("Fashion200K 抽样报告待生成。")
    metrics = {m:fashioniq[m] for m in methods if m in fashioniq}
    if not metrics:
        return

    st.markdown("**FashionIQ 分类别召回**")
    cut = st.radio("FashionIQ 类别图的截断位置",KS,index=2,horizontal=True)
    cats = go.Figure()
    bar_methods = list(metrics)
    if COMIR in metrics and SIMPLE in metrics:
        fusion = bar_methods.index(COMIR)
        simple = bar_methods.index(SIMPLE)
        bar_methods[fusion], bar_methods[simple] = bar_methods[simple], bar_methods[fusion]
    for m in bar_methods:
        v = metrics[m]
        cats.add_bar(x=[CATEGORIES[c] for c in v["by_category"]],
                     y=[line[f"r{cut}"] for line in v["by_category"].values()],name=LABEL[m],
                     marker_color=PALETTE[m],customdata=[line["n"] for line in v["by_category"].values()],
                     texttemplate="%{y:.1%}",textposition="outside",cliponaxis=False,
                     hovertemplate="%{x} · %{y:.1%} · n=%{customdata}<extra></extra>")
    cats.update_layout(height=450,barmode="group",yaxis=dict(tickformat=".0%",title=f"R@{cut}"))
    chart(cats,key="recall-fashioniq-categories")


def complementarity_fig(rows, k):
    fig = go.Figure()
    end = max(k*1.5, max(r["methods"][m]["target_rank"] for r in rows for m in (BASE,QWEN))) * 1.15
    minimum = .75
    # Place the split between integer ranks k and k+1, so rank k is a hit.
    split = sqrt(k*(k+1))
    quadrants = (
        (minimum, split, minimum, split, "两路命中", "#e6efe4"),
        (minimum, split, split, end, "仅 CSMCIR 命中", "#fff0d9"),
        (split, end, minimum, split, "仅 Qwen 命中", "#dff0f5"),
        (split, end, split, end, "两路未命中", "#f2eef0"),
    )
    for x0,x1,y0,y1,label,fill in quadrants:
        fig.add_shape(type="rect",xref="x",yref="y",x0=x0,x1=x1,y0=y0,y1=y1,
                      fillcolor=fill,line_width=0,layer="below")
        fig.add_annotation(x=(log10(x0)+log10(x1))/2, y=log10(y1), yshift=-7,
                           text=label,showarrow=False,yanchor="top",
                           font=dict(size=11,color="#374650"),bgcolor="rgba(255,255,255,.76)",borderpad=2)

    fig.add_shape(type="line",x0=1,x1=end,y0=1,y1=end,line=dict(color="#818686",dash="dot"))
    for cut in sorted({10,50,split} - {k}):
        active = cut == split
        style = dict(line_dash="solid" if active else "dot",line_color="#82949a" if active else "#a2b6b8")
        fig.add_hline(y=cut,**style)
        fig.add_vline(x=cut,**style)
    for i,(category,title) in enumerate(CATEGORIES.items()):
        subset = [r for r in rows if r["category"]==category]
        if not subset:
            continue
        fig.add_scatter(x=[r["methods"][BASE]["target_rank"] for r in subset],
                        y=[r["methods"][QWEN]["target_rank"] for r in subset],mode="markers",
                        name=title,customdata=[r["id"] for r in subset],
                        marker=dict(color=COLORS[i],size=9,opacity=.75),
                        hovertemplate="CSMCIR #%{x}<br>Qwen #%{y}<extra></extra>")
    bounds = [log10(minimum),log10(end)]
    fig.update_layout(xaxis=dict(type="log",title="CSMCIR 官方目标排名",range=bounds),
                      yaxis=dict(type="log",title="Qwen 官方目标排名",range=bounds),
                      clickmode="event+select",height=500)
    return fig


def complementarity(data, rows, k):
    st.subheader("E2 · 两路模型命中与分歧")
    st.caption(f"背景按 Top-{k} 命中划分。点击散点查看该次查询的原图、修改文本和目标图。")
    iid = selected_id(chart(complementarity_fig(rows,k),key="comir-complementarity",selectable=True))
    selected = next((r for r in rows if r["id"]==iid),None) if iid else None
    if selected:
        with st.container(border=True):
            st.markdown("**修改文本**")
            st.text(selected["edit"])
            image_cards(data,[selected["reference_id"],selected["target"]],["查询原图","FashionIQ 官方目标图"])


def modalities(data, rows, tests):
    st.subheader("E3 · 输入干预")
    if not rows:
        st.info("当前筛选条件下没有输入干预案例。")
        return
    scores = measures(rows)
    a,b,c = st.columns(3)
    for col,name in zip((a,b,c),(IMAGE,TEXT,QWEN),strict=True):
        col.metric(LABEL[name]+" · M",f"{scores[name]['M']:.2%}")
    p = paired(rows,QWEN,TEXT)
    low,high = p["bootstrap95"]["M"]
    st.caption(f"同一 Qwen 图库 · {len(rows)} 条。图文相对仅文字 ΔM {100*p['delta']['M']:+.2f} pp，"
               f"95% 配对区间 [{low*100:+.2f}, {high*100:+.2f}] pp。")
    usable = sorted((r for r in rows if "reverse" in tests[r["id"]]["top"] or "controlled" in tests[r["id"]]),
                    key=lambda r:"controlled" not in tests[r["id"]])
    if not usable:
        st.info("当前筛选条件下只有换图记录。")
    order = usable+[r for r in rows if r not in usable]
    item = st.selectbox("反事实查询",order,format_func=short)
    event = tests[item["id"]]
    controlled = event.get("controlled")
    change = st.radio("更改文字的来源",("手动单属性对照","规则反转"),horizontal=True) if controlled and "reverse" in event["top"] else None
    if controlled and change != "规则反转":
        event = {**event,"reverse_text":f"{controlled['attribute']} · {controlled['edit']}",
                 "controlled_original":controlled["top"]["original"],
                 "top":{**event["top"],"reverse":controlled["top"]["changed"]},
                 "overlap":{**event["overlap"],"reverse":controlled["overlap"]}}
    st.caption("两个干预均从同一 Qwen 图文检索出发。为保证比较一致，三组结果都排除两张参考图。改变后没有新的官方目标。")
    for col,key in zip(st.columns(2),("reverse","alternate"),strict=True):
        with col:
            st.markdown("**固定图片，改变文字**" if key=="reverse" else "**固定文字，替换图片**")
            if key not in event["top"]:
                st.info("这条查询没有可验证的文字反转。")
                continue
            before = event["reference"]
            after = before if key=="reverse" else event["alternate_reference"]
            image_cards(data,[before] if before==after else [before,after],
                        ["固定参考图"] if before==after else ["原参考图","替换参考图"])
            st.write(event["original_text"])
            st.caption("更改后")
            if key=="reverse":
                st.write(event["reverse_text"])
            st.caption(f"Top-10 重合 {event['overlap'][key]}/10")
            st.caption("原输入的前三名")
            image_cards(data,(event.get("controlled_original",event["top"]["original"]) if key=="reverse" else event["top"]["original"])[:3])
            st.caption("更改输入后的前三名")
            image_cards(data,event["top"][key][:3])


def query_type(rows, types):
    st.subheader("E4 · 各类修改指令")
    st.caption(f"FashionIQ · {len(rows)} 条历史复盘 · 全部服装类别。同一查询可以属于多个指令类型。")
    methods = (BASE,SIMPLE,COMIR)
    cells = []
    shown = st.radio("单元格含义",("M","相对 CSMCIR 的 ΔM"),horizontal=True)
    for key in types:
        group = [r for r in rows if key in r["types"]]
        score = measures(group) if group else None
        cells.append([(score[m]["M"] if shown=="M" else score[m]["M"]-score[BASE]["M"],len(group))
                      if group else (None,0) for m in methods])
    z = [[v for v,_ in row] for row in cells]
    labels = [[f"{value:.1%}<br>n={n}" if value is not None else "—<br>n=0" for value,n in row] for row in cells]
    fig = go.Figure(go.Heatmap(x=[LABEL[m] for m in methods],y=list(types.values()),z=z,text=labels,
                               texttemplate="%{text}",colorscale="Teal" if shown=="M" else "RdBu",
                               zmid=0 if shown!="M" else None,colorbar={"tickformat":".0%"}))
    fig.update_layout(height=440,yaxis_autorange="reversed")
    chart(fig)


def dashboard(settings):
    heading("实验分析","比较召回质量、两路模型的互补性和查询属性。")
    report = analytics(settings)
    if report is None:
        st.info(READY)
        return
    page = st.radio("实验视角",PAGES,horizontal=True,key="mir-experiment-view")
    if page==PAGES[3]:
        query_type(report["cohorts"]["historical"],report["types"])
        return

    category_col, trait_col = st.columns(2)
    role = "modalities" if page==PAGES[2] else "historical"
    cat = category_col.selectbox("服装类别",[None,*CATEGORIES],format_func=lambda key:CATEGORIES.get(key,"全部"))
    trait = trait_col.selectbox("指令类型",[None,*report["types"]],format_func=lambda key:report["types"].get(key,"全部"))
    rows = [r for r in report["cohorts"][role]
            if (cat is None or r["category"]==cat) and (trait is None or trait in r["types"])]
    if page!=PAGES[1]:
        st.caption(report["protocol"][role])
    if not rows and page!=PAGES[2]:
        st.info("这个筛选组合没有查询。")
        return
    if page==PAGES[0]:
        pilot = read(DEMO_REPORT)["result"] if DEMO_REPORT.is_file() else None
        quality(rows,pilot)
    elif page==PAGES[1]:
        k = st.radio("命中截断位置",KS,index=2,horizontal=True)
        complementarity(demo_data(settings),rows,k)
    else:
        modalities(demo_data(settings),rows,report["interventions"])
