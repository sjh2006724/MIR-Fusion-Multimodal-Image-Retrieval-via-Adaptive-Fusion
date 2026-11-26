"""Phase 11 overlays for the existing CueLens Overview and Experiments pages."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from cuelens.cir.dataset import CATEGORIES, Data
from cuelens.cir.metrics import TEXT
from cuelens.cir.scoring import RER
from cuelens.cir.experiment import MODES
from cuelens.cir.protocol import REPORTS, output
from utils.cache import read_json
from web.cir_widgets import CATEGORY, QUESTIONS, TRAITS, name, paired_table, percent, read_cases, scope, table


def ready(settings):
    return all((REPORTS / f).is_file() for f in ("e1.json", "e2.json", "e3.json", "e4.json", "e5.json"))


def report(settings, name):
    return read_json(REPORTS / (name + ".json"))


def overview(settings, search_page, experiments_page):
    e1, e5 = report(settings, "e1"), report(settings, "e5")
    live = e5["live_default"]
    st.html('<section class="vs-hero"><div><h1>CueLens</h1>'
            '<h2>用参考服装和修改指令寻找目标。</h2>'
            '<p>组合检索与跨类别样式参考共用同一个工作台。</p></div>'
            '<div class="vs-path"><div>参考图与修改指令</div><span>↓</span>'
            '<div>CSMCIR 与 CLIP4Cir 编码</div><span>↓</span>'
            '<div>同类别候选排序</div></div></section>')
    a,b = st.columns(2)
    a.page_link(search_page, label="打开检索工作台", icon=":material/search:")
    b.page_link(experiments_page, label="查看 Phase 11 实验", icon=":material/monitoring:")
    st.caption(scope(e1))
    for col,k in zip(st.columns(4),(1,5,10,50),strict=True):
        col.metric(f"宏 R@{k}",percent(e1["methods"][live][f"r{k}"]))
    st.caption(f"工作台默认 · {name(live)} · 宏 M {percent(e1['methods'][live]['M'])}")
    st.subheader("条件化多查询检索")
    if e1["research"]:
        st.write("CIR-CARE 复用同一张参考图的视觉特征，额外用单条描述或显式属性提示查询图库。"
                 "同预算实验检查这些分支是否补充候选，以及条件一致性是否改善排序。")
    if not e5["promotion_pass"]:
        st.caption("CIR-CARE 为研究候选。页面中的正式对照采用冻结的 FashionIQ 协议。")


def replay_data(settings):
    try:
        return Data(settings)
    except FileNotFoundError:
        st.caption("回放图片需要准备 FashionIQ 图像。实验数据和名次可直接查看。")
        return None


def visual(settings):
    e3 = report(settings, "e3")
    st.subheader("E3 固定修改指令，替换参考图")
    names = e3["visual_methods"]
    method = st.selectbox("组合查询方法", names, index=names.index(RER) if RER in names else 0, format_func=name, key="p11-visual-method")
    trait = st.selectbox("修改类型", ("全部条件", *e3["groups"]), format_func=lambda k:TRAITS.get(k,k), key="p11-visual-trait")
    group = e3 if trait == "全部条件" else e3["groups"][trait]
    correct, wrong = method + " / correct", method + " / wrong"
    keys = {correct:"正确参考图", wrong:"同类替换参考图", TEXT:"纯文字"}
    st.caption(f"{group['n']} 条配对查询 · 三个条件共享候选池，共同排除两张参考图")
    table({title:group["methods"][k] for k,title in keys.items()})
    paired_table(list(group["paired"][method].values()))
    st.caption("替换参考图沿用原官方目标，结果衡量该目标的参考图依赖。")
    rows = read_cases(REPORTS/"e3.jsonl", e3["finished_at"], tuple(e3["config"]["query_ids"]))
    options = [i for i,r in rows.items() if trait == "全部条件" or r["traits"][trait]]
    selection = st.selectbox("换图回放", options, key="p11-visual-case")
    row = rows[selection]
    data = replay_data(settings)
    st.write(row["edit"])
    st.caption("官方目标名次 · " + " · ".join(f"{t} #{row['methods'][k]['target_rank']}" for k,t in keys.items()))
    for col,k,title in zip(st.columns(3),("reference","alternate","target"),("正确参考图","同类替换参考图","官方目标"),strict=True):
        if data is not None:
            col.image(str(data.path(row[k])),width=145,caption=title)


def rq1(settings, e1):
    st.subheader("E1 新留出集检索质量")
    choice = st.selectbox("服装类别", ("宏平均",*CATEGORIES), format_func=lambda k:CATEGORY.get(k,k), key="p11-e1-category")
    table({m:e1["methods"][m] for m in e1["main"]},by_category=None if choice=="宏平均" else choice)
    if e1["primary_pair"]:
        paired_table([e1["primary_pair"]])
    if not e1["final_ours"]:
        st.caption("开发门控没有选出可替换基础算法的配置。表中的条件化方法为冻结研究对照。")
    with st.expander("同查询配对对照"):
        paired_table(e1["paired"])
    visual(settings)


def rq2(settings):
    e2,e5 = report(settings,"e2"), report(settings,"e5")
    st.subheader("E2-A 多查询与条件一致性")
    if not e2["modes"]:
        st.caption("条件互补门控未通过。本轮保留原始诊断。")
        return
    mode = st.selectbox("条件构造", tuple(e2["modes"]),format_func=MODES.get,key="p11-cond-mode")
    table(e2["modes"][mode])
    with st.expander("同编码与同候选的配对增量"):
        paired_table(e2["matched_ccm_pairs"][mode])
    st.subheader("E5 条件查询互补性")
    diag = e5["conditions"][mode]["overall"]
    a,b,c=st.columns(3)
    a.metric("两条条件向量的余弦中位数",f"{diag['q1_q2_cosine']['median']:.3f}")
    b.metric("条件与完整查询的排名相关性中位数",f"{diag['rank_spearman']['median']:.3f}")
    c.metric("完整查询 Top-50 外的目标被条件命中",diag["target_recoveries"]["50"])
    st.caption(f"{diag['n']} 条独立查询。条件分支也会漏掉完整查询的已有命中。")
    if e2["attribute_vs_clauses"]:
        with st.expander("显式属性与双描述的同编码对照"):
            paired_table(e2["attribute_vs_clauses"])


def heatmaps(settings, cases):
    records = {r["id"]:r for r in cases}
    if not records:
        return
    selection = st.selectbox("冻结查询案例", tuple(records), key="p11-matrix-case")
    example = records[selection]
    st.write(example["edit"])
    st.caption(f"{CATEGORY[example['category']]} · {example['kind']} · " + " / ".join(example["conditions"]))
    data = replay_data(settings)
    for col,k,label in zip(st.columns(3),("reference","target","leader"),("参考图","官方目标","直接基线第一名"),strict=True):
        if data is not None:
            col.image(str(data.path(example[k])),caption=label,width=145)
    st.dataframe(pd.DataFrame([{"方法":name(m),"目标名次":v} for m,v in example["ranks"].items()]),hide_index=True,width="stretch")
    labels=["完整查询",*[f"条件 {i}" for i in range(1,len(example["conditions"])+1)]]
    matrices=[np.asarray(example["target_matrix"]),np.asarray(example["leader_matrix"])]
    low=min(float(x.min()) for x in matrices)
    high=max(float(x.max()) for x in matrices)
    for col,title,z in zip(st.columns(2),("官方目标","直接基线第一名"),matrices,strict=True):
        fig=px.imshow(z,y=labels,x=list(range(1,33)),aspect="auto",range_color=[low,high],
                      color_continuous_scale="Teal",labels={"x":"图库潜在 token","y":"查询","color":"归一化点积"},title=title)
        fig.update_layout(height=270,margin=dict(l=10,r=10,t=50,b=35))
        col.plotly_chart(fig,width="stretch")
    st.caption("每行是一次联合查询与候选图 32 个潜在 token 的实际点积。两图使用相同色阶。")


def rq3(settings):
    st.subheader("E2-B 原始 RER 与候选扩展")
    e2,e5=report(settings,"e2"), report(settings,"e5")
    table(e2["windows"])
    with st.expander("同候选的 Union-RER 对分数融合"):
        paired_table(e2["matched_extensions"])
    st.subheader("E5 新增命中、损失命中与响应矩阵")
    st.caption("配对统计使用同一批新留出查询。非主比较用于探索。")
    if e5["primary"]:
        paired_table([e5["primary"]])
        counts=e5["primary"]["gained_lost"]
        st.dataframe(pd.DataFrame([{"截断":f"Top-{k}","新增命中":counts[k][0],"损失命中":counts[k][1]}
                                   for k in ("1","5","10","50")]),hide_index=True,width="stretch")
    heatmaps(settings,e5["cases"])


def rq4(settings):
    st.subheader("E4 等候选预算与真实在线延迟")
    e4=report(settings,"e4")
    k=st.selectbox("候选预算",("100","300"),key="p11-budget")
    st.caption(f"覆盖率使用 {e4['n_quality']} 条新留出查询。运行成本使用 {e4['n_efficiency']} 条预注册开发查询，每次重新编码。")
    st.dataframe(pd.DataFrame([{"方法":name(m),"平均候选数":round(x["size"],1),"官方目标覆盖":percent(x["coverage"])}
                               for m,x in e4["coverage"][k].items()]),hide_index=True,width="stretch")
    values=[]
    for m,x in e4["profiles"].items():
        values.append({"实际请求":m,"CSM 联合编码次数":round(x["mean_csm_qformer_fusions"],2),
                       "峰值显存 GiB":round(x["peak_allocated_gpu_bytes"]/2**30,2) if x["peak_allocated_gpu_bytes"] else None,
                       "编码 P95 ms":round(x["encode_ms"]["p95_ms"],2),"匹配 P95 ms":round(x["match_ms"]["p95_ms"],2),
                       "排序 P95 ms":round(x["rank_ms"]["p95_ms"],2),"端到端 P50 ms":round(x["end_to_end_ms"]["p50_ms"],2),
                       "端到端 P95 ms":round(x["end_to_end_ms"]["p95_ms"],2)})
    st.dataframe(pd.DataFrame(values),hide_index=True,width="stretch")
    if k=="300":
        st.caption("K=100 的等预算开发增量未通过门控，K=300 只比较原始和扩展双模型范围。")


def experiments(settings):
    e1=report(settings,"e1")
    st.caption(scope(e1))
    active=st.radio("研究问题",QUESTIONS,horizontal=True,key="p11-rq")
    if active==QUESTIONS[0]:
        rq1(settings,e1)
    else:
        (rq2,rq3,rq4)[QUESTIONS.index(active)-1](settings)
    with st.expander("实验报告与下载"):
        if st.checkbox("显示下载链接",key="p11-download"):
            root=REPORTS
            for filename in ("split.json","frozen.json","e1.json","e2.json","e3.json","e3.jsonl",
                             "e4.json","e5.json","manifest.json"):
                st.download_button(f"下载 {filename}",(root/filename).read_bytes(),filename,key="p11-"+filename)
