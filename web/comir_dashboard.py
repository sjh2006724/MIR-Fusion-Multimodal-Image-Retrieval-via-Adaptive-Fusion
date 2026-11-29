"""CoMIR experiment dashboards over the original official target IDs."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from cuelens.cir.metrics import KS, measures, paired
from cuelens.cir_bpl.actions import BASE, SIMPLE
from cuelens.comir.prepare import BUDGETS
from cuelens.comir.runtime import COMIR, IMAGE, QWEN, TEXT, output
from web.cir_experiments import demo_data
from .comir_common import (BRAND_NAME, CATEGORIES, COLORS, READY, analytics, case_detail,
                           chart, heading, image_cards, read, selected_id, short)
from .fashion200k import SOURCE, fashion200k

LABEL = {BASE:"CSMCIR",QWEN:"Qwen 完整图文",SIMPLE:"同池简单融合",COMIR:f"{BRAND_NAME} / BPL",
         IMAGE:IMAGE,TEXT:TEXT}
PALETTE = dict(zip((COMIR,SIMPLE,BASE,QWEN,IMAGE,TEXT),COLORS,strict=True))


def _recall_fig(metrics):
    fig = go.Figure()
    for m,data in metrics.items():
        fig.add_scatter(x=list(KS),y=[data[f"r{k}"] for k in KS],name=LABEL[m],mode="lines+markers",
                        line=dict(color=PALETTE[m],width=4 if m==COMIR else 2,dash="dash" if m==SIMPLE else "solid"))
    fig.update_layout(xaxis=dict(type="category",title="截断位置 K"),yaxis=dict(tickformat=".0%",title="Macro Recall"),
                      legend=dict(orientation="h",y=-.23))
    chart(fig)


def quality(rows, cohort):
    st.subheader("E1 · 召回随排序深度的变化")
    possible = list(rows[0]["methods"])
    methods = st.multiselect("显示方法",possible,default=possible,format_func=LABEL.get)
    if not methods:
        return
    metrics = {m:v for m,v in measures(rows).items() if m in methods}
    _recall_fig(metrics)
    st.dataframe([{"方法":LABEL[m],"R@1":f"{v['r1']:.2%}","R@5":f"{v['r5']:.2%}",
                   "R@10":f"{v['r10']:.2%}","R@50":f"{v['r50']:.2%}","M":f"{v['M']:.2%}",
                   "MRR":f"{v['mrr']:.3f}","查询数":v["n"]} for m,v in metrics.items()],
                 width="stretch",hide_index=True)
    if cohort=="modalities":
        st.caption("六种方法使用相同的 60 条查询与相同图库屏蔽规则。单模态对照与 Qwen 图文使用同一编码器。")
    else:
        st.caption("单模态向量只对 60 条诊断查询可用。可切换「60 条同输入对照」查看六路比较。")
    cut = st.radio("类别图的截断位置",KS,index=2,horizontal=True)
    cats = go.Figure()
    for m,v in metrics.items():
        cats.add_bar(x=[CATEGORIES[c] for c in v["by_category"]],
                     y=[line[f"r{cut}"] for line in v["by_category"].values()],name=LABEL[m],
                     marker_color=PALETTE[m],customdata=[line["n"] for line in v["by_category"].values()],
                     hovertemplate="%{x} · %{y:.1%} · n=%{customdata}<extra></extra>")
    cats.update_layout(barmode="group",yaxis=dict(tickformat=".0%",title=f"R@{cut}"))
    chart(cats)
    pairs = [paired(rows,COMIR,m) for m in (BASE,SIMPLE)]
    interval = go.Figure()
    for p in pairs:
        value = 100*p["delta"]["M"]
        lo,hi = (100*x for x in p["bootstrap95"]["M"])
        interval.add_scatter(x=[value],y=[f"相对 {LABEL[p['right']]}"],name=LABEL[p["right"]],mode="markers",
                             error_x=dict(symmetric=False,array=[max(hi-value,0)],arrayminus=[max(value-lo,0)]),
                             marker=dict(size=11,color=PALETTE[p["right"]]))
    interval.add_vline(x=0,line_dash="dash",line_color="#666")
    interval.update_layout(height=205,xaxis_title="M 差值 · 百分点，95% 配对 Bootstrap",showlegend=False)
    chart(interval)
    st.dataframe([{f"{BRAND_NAME} 对比":LABEL[p["right"]],**{f"Δ {key}":f"{p['delta'][key]*100:+.2f} pp"
                                                     for key in ("r1","r5","r10","r50","M")}} for p in pairs],
                 width="stretch",hide_index=True)


def complementarity(data, rows, k):
    st.subheader("E2 · 两路模型命中与分歧")
    groups = {"仅 CSMCIR":[],"仅 Qwen":[],"两路命中":[],"两路未命中":[]}
    for r in rows:
        methods = r["methods"]
        c,q = (methods[m]["target_rank"]<=k for m in (BASE,QWEN))
        group = "两路命中" if c and q else "仅 CSMCIR" if c else "仅 Qwen" if q else "两路未命中"
        groups[group].append(r)
    for keys in (("两路命中","仅 CSMCIR"),("仅 Qwen","两路未命中")):
        for col,key in zip(st.columns(2),keys,strict=True):
            if col.button(f"{key} · {len(groups[key])}",key=f"comir-matrix-{key}",width="stretch"):
                st.session_state["comir-matrix-group"] = key
    group = st.session_state.get("comir-matrix-group","仅 Qwen")
    st.caption(f"查看 {group} · R@{k} · {len(groups[group])} 条")
    selected = None
    if groups[group]:
        selected = st.selectbox("矩阵组内案例",groups[group],format_func=short,key=f"comir-matrix-case-{group}-{k}")
    overlap = {cut:float(np.mean([x["overlap"][cut] for x in rows])) for cut in rows[0]["overlap"]}
    st.caption("平均候选重合率 · "+" · ".join(f"K={cut} {value:.1%}" for cut,value in sorted(overlap.items(),key=lambda v:int(v[0]))))
    oracle = []
    for row in rows:
        base = row["methods"][BASE]["target_rank"]
        aux = row["methods"][QWEN]["target_rank"]
        oracle.append({**row,"methods":{"pick":{"target_rank":min(base,aux)}}})
    o = measures(oracle)["pick"]
    stats = measures(rows)
    cats = {r["category"] for r in rows}
    ceiling = float(np.mean([np.mean([r["bpl"]["action_oracle"] for r in rows if r["category"]==c]) for c in cats]))
    a,b,c = st.columns(3)
    a.metric("事后逐查询取最佳 · M",f"{o['M']:.2%}")
    b.metric("已生成动作的 Oracle · M",f"{stats[SIMPLE]['M']+ceiling:.2%}")
    c.metric("Qwen 命中但原目标在池外",sum(r["methods"][BASE]["target_rank"]>100 and
                                           r["methods"][QWEN]["target_rank"]<=k for r in rows))
    st.caption("Oracle 使用官方目标回看性能上限。动作 Oracle 保持同一 CSMCIR Top-100，且每条最多选择一个已生成动作。")
    fig = go.Figure()
    for category in CATEGORIES:
        subset = [r for r in rows if r["category"]==category]
        if not subset:
            continue
        fig.add_scatter(x=[r["methods"][BASE]["target_rank"] for r in subset],
                        y=[r["methods"][QWEN]["target_rank"] for r in subset],mode="markers",
                        name=CATEGORIES[category],customdata=[r["id"] for r in subset],
                        marker=dict(color=COLORS[list(CATEGORIES).index(category)],size=9,opacity=.65),
                        hovertemplate="%{customdata}<br>CSMCIR #%{x}<br>Qwen #%{y}<extra></extra>")
    end = max(r["methods"][m]["target_rank"] for r in rows for m in (BASE,QWEN))
    fig.add_shape(type="line",x0=1,x1=end,y0=1,y1=end,line=dict(color="#888",dash="dot"))
    for cut in (10,50):
        fig.add_hline(y=cut,line_dash="dot",line_color="#a2b6b8")
        fig.add_vline(x=cut,line_dash="dot",line_color="#a2b6b8")
    fig.update_layout(xaxis=dict(type="log",title="CSMCIR 官方目标排名"),yaxis=dict(type="log",title="Qwen 官方目标排名"),
                      height=470)
    iid = selected_id(chart(fig,key="comir-complementarity",selectable=True))
    if iid:
        selected = next((r for r in rows if r["id"]==iid),selected)
    if selected:
        case_detail(data,selected,(BASE,QWEN,SIMPLE,COMIR))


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
    st.caption("同一查询可以属于多个组。规则解析从修改描述中提取可识别属性。")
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
    seen = [r for r in rows if "bpl" in r]
    if seen:
        a,b,c = st.columns(3)
        a.metric("执行一次 BPL",f"{sum(r['bpl']['triggered'] for r in seen)}/{len(seen)}")
        b.metric("实际恢复了一个命中",sum(r["bpl"]["delta"]>0 for r in seen))
        c.metric("实际挤出了一个命中",sum(r["bpl"]["delta"]<0 for r in seen))


FAILURES = {"仅图片与仅文字均漏检":lambda r,k:all(r["methods"].get(m,{}).get("target_rank",0)>k for m in (IMAGE,TEXT)),
            "Qwen 命中、CSMCIR 漏检":lambda r,k:r["methods"][QWEN]["target_rank"]<=k<r["methods"][BASE]["target_rank"],
            "简单融合恢复命中":lambda r,k:r["methods"][SIMPLE]["target_rank"]<=k<r["methods"][BASE]["target_rank"],
            "BPL 恢复关键命中":lambda r,k:r["bpl"]["delta"]>0,
            "BPL 导致关键命中丢失":lambda r,k:r["bpl"]["delta"]<0,
            "BPL 有可行增益动作却未选":lambda r,k:r["bpl"]["rejected_gain"],
            "CSMCIR 与 Qwen 均漏检":lambda r,k:min(r["methods"][m]["target_rank"] for m in (BASE,QWEN))>k}


def failures(data, rows, control, k):
    st.subheader("失败与成功案例")
    name = st.selectbox("按排序轨迹筛选",list(FAILURES))
    source = control if name.startswith("仅图片") else rows
    selected = [r for r in source if FAILURES[name](r,k)]
    if not selected:
        st.info("当前范围中这类事件为 0。")
        return
    row = st.selectbox(f"匹配查询 · {len(selected)} 条",selected,format_func=short)
    case_detail(data,row,row["methods"])
    for col,method in zip(st.columns(3),(BASE,SIMPLE,COMIR),strict=True):
        with col:
            st.markdown(f"**{LABEL[method]}**")
            image_cards(data,row["methods"][method]["top"])


def _frontier(points):
    front = []
    current = -1.
    for point in sorted(points,key=lambda p:(p[1],-p[2])):
        if point[2] > current:
            front.append(point)
            current = point[2]
    return front


def efficiency(settings, report, rows):
    st.subheader("E5 · 质量与计算成本")
    local = output(settings)/"latency.json"
    receipt = read(local) if local.is_file() else report.get("latency")
    if not receipt:
        st.info(f"暂无 {BRAND_NAME} 在线计时。可运行 README 中的 benchmark 命令。")
    else:
        st.caption(f"{receipt['hardware']} · CSMCIR {receipt['csm_device']} · Qwen {receipt['qwen_device']} · "
                   f"{receipt['n']} 次热请求。{receipt['scope']}")
        columns = {BASE:("csm_encode_ms","csm_match_ms",None,None),
                   QWEN:("qwen_encode_ms","qwen_match_ms",None,None),
                   SIMPLE:("both_encode_ms","both_match_ms","fusion_ms",None),
                   COMIR:("both_encode_ms","both_match_ms","fusion_ms","bpl_ms")}
        profiles = [{**r,"both_encode_ms":r["csm_encode_ms"]+r["qwen_encode_ms"],
                     "both_match_ms":r["csm_match_ms"]+r["qwen_match_ms"]} for r in receipt["rows"]]
        timing = go.Figure()
        for i,stage in enumerate(("查询编码","向量匹配","分数校准与融合","BPL 特征与决策")):
            timing.add_bar(x=[LABEL[m] for m in columns],
                           y=[float(np.median([r[keys[i]] for r in profiles])) if keys[i] else 0
                              for keys in columns.values()],name=stage,marker_color=COLORS[i])
        timing.update_layout(barmode="stack",yaxis_title="各阶段中位数 · ms",legend=dict(orientation="h",y=-.24))
        chart(timing)
        totals = {BASE:"csm_total_ms",QWEN:"qwen_total_ms",SIMPLE:"simple_total_ms",COMIR:"request_ms"}
        warm = receipt["warm"]
        st.dataframe([{"方法":LABEL[m],"P50 ms":round(warm[key]["p50"],2),"P95 ms":round(warm[key]["p95"],2),
                       "来源":"实测请求" if m==COMIR else "同批热请求阶段和"} for m,key in totals.items()],
                     hide_index=True,width="stretch")
        scores = measures(rows)
        points = [(LABEL[m],warm[key]["p50"],scores[m]["M"]) for m,key in totals.items()]
        front = _frontier(points)
        fig = go.Figure()
        fig.add_scatter(x=[x for _,x,_ in front],y=[y for _,_,y in front],mode="lines",name="非支配边界",
                        line=dict(dash="dot",color="#5b7772"))
        fig.add_scatter(x=[x for _,x,_ in points],y=[y for _,_,y in points],text=[m for m,_,_ in points],
                        mode="markers",marker=dict(size=13,color=[PALETTE[m] for m in totals]),name="方法",
                        hovertemplate="%{text}: %{x:.1f} ms · M %{y:.1%}<extra></extra>")
        fig.update_layout(xaxis_title="同设备热请求 P50 · ms",yaxis=dict(tickformat=".0%",title="当前评价范围的 M"))
        chart(fig)
        st.caption("质量和耗时来自各自标明的样本。保留原始计时精度，同质量点的延迟差值可能属于计时波动。")
        b,q = receipt["base_gallery"],receipt["qwen_gallery"]
        st.dataframe([{"空间":"CSMCIR MaxSim","每张图维度":"32 × 256","图库特征 MiB":round(b["vectors_bytes"]/2**20,1),
                       "FAISS Flat MiB":round(b["index_bytes"]/2**20,1),"离线编码 min":round(b["offline_encode_ms"]/6e4,2)},
                      {"空间":"Qwen","每张图维度":"2048","图库特征 MiB":round(q["vectors_bytes"]/2**20,1),
                       "FAISS Flat MiB":0,"离线编码 min":round(q["encode_ms"]/6e4,2)}],hide_index=True,width="stretch")
        st.caption("在线回放运行精确矩阵匹配。FAISS Flat 是独立的 CPU 索引对照。")
        index_rows = receipt.get("faiss_flat_top100",[])
        if index_rows:
            st.write(f"FAISS Flat · {len(index_rows)} 条查询，Top-100 与矩阵匹配的平均候选重合率 "
                     f"{np.mean([r['top100_overlap'] for r in index_rows]):.1%}，"
                     f"索引查询中位数 {np.median([r['index_search_ms'] for r in index_rows]):.1f} ms。")
    budget = st.select_slider("诊断候选预算",options=BUDGETS,value=100)
    budget_rows = [{**r,"methods":{str(budget):{"target_rank":r["budgets"][str(budget)]}}} for r in rows]
    m = measures(budget_rows)[str(budget)]
    a,b,c = st.columns(3)
    a.metric(f"Top-{budget} 官方目标覆盖",f"{np.mean([r['methods'][BASE]['target_rank']<=budget for r in rows]):.2%}")
    b.metric("对应简单融合 · M",f"{m['M']:.2%}")
    c.metric("BPL 冻结使用候选数",100)
    st.caption("预算诊断保持 α=0.15。已训练 BPL 只用于原定的 Top-100。")


def dashboard(settings):
    heading("实验分析","分数据集查看检索效果、参考图的作用和排序开销。")
    source = st.radio("实验来源",("FashionIQ",SOURCE,"历史实验归档"),horizontal=True,key="mir-experiment-source")
    if source==SOURCE:
        fashion200k(settings)
        return
    if source=="历史实验归档":
        from web.showcase_experiments import showcase_experiments
        showcase_experiments(settings)
        return
    st.caption("FashionIQ 用官方目标 ID 衡量召回。当前 BPL 为冻结研究配置。")
    report = analytics(settings)
    if report is None:
        st.info(READY)
        return
    st.caption(f"FashionIQ · {report['unique_images']:,} 张唯一图片 · 每类完整图库 "
               +" / ".join(f"{CATEGORIES[c]} {n:,}" for c,n in report["gallery"].items()))
    page = st.radio("实验视角",("E1 召回质量","E2 双空间互补","E3 输入干预","E4 查询类型","E5 效率","案例探索"),
                    horizontal=True)
    filters = st.columns(3)
    options = {"historical":"330 条历史复盘","dev":"90 条开发","check":"75 条历史校验"}
    if page.startswith("E1"):
        options["modalities"] = "60 条同输入对照"
    role = filters[0].selectbox("评价范围",list(options),index=len(options)-1 if page.startswith("E1") else 0,
                                format_func=options.get,disabled=page.startswith("E3"))
    cat = filters[1].selectbox("服装类别",[None,*CATEGORIES],format_func=lambda key:CATEGORIES.get(key,"全部"))
    trait = filters[2].selectbox("指令类型",[None,*report["types"]],format_func=lambda key:report["types"].get(key,"全部"))
    def subset(records):
        return [r for r in records if (cat is None or r["category"]==cat) and (trait is None or trait in r["types"])]
    rows = subset(report["cohorts"][role])
    controls = subset(report["cohorts"]["modalities"])
    st.caption(report["protocol"]["modalities" if page.startswith("E3") else role])
    if not rows and not page.startswith("E3"):
        st.info("这个筛选组合没有查询。")
        return
    data = demo_data(settings)
    if page.startswith("E1"):
        quality(rows,role)
    elif page.startswith("E2"):
        k = st.radio("命中截断位置",KS,index=2,horizontal=True)
        complementarity(data,rows,k)
    elif page.startswith("E3"):
        modalities(data,controls,report["interventions"])
    elif page.startswith("E4"):
        query_type(rows,report["types"])
    elif page.startswith("E5"):
        efficiency(settings,report,rows)
    else:
        k = st.radio("案例命中边界",(10,50),horizontal=True)
        failures(data,rows,controls,k)
