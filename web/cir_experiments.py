"""Overview, frozen retrieval replay and Phase 11 experiments."""
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import ImageOps

from cuelens.cir.dataset import CATEGORIES, Data
from cuelens.gallery import Photo, available_galleries, read_photo
from cuelens.cir.metrics import TEXT
from cuelens.cir.retrieval import EQUAL
from cuelens.cir.scoring import RER
from cuelens.cir.experiment import MODES
from cuelens.cir.protocol import REPORTS, output
from config import ROOT
from utils.cache import read_json
from utils.data_loader import decode_image
from web.common import page_heading
from web.cir_widgets import CATEGORY, METRICS, QUESTIONS, TRAITS, name, paired_table, percent, read_cases, scope, table


def ready(settings):
    return all((REPORTS / f).is_file() for f in ("e1.json", "e2.json", "e3.json", "e4.json", "e5.json"))


def report(settings, name):
    return read_json(REPORTS / (name + ".json"))


DEMO_CASES = {
    "toptee-val-0915": "亮色花卉上衣",
    "dress-val-0538": "休闲花纹连衣裙",
    "shirt-val-0391": "浅色条纹衬衫",
}


def visual_rows(settings):
    e3 = report(settings, "e3")
    path = REPORTS / "e3.jsonl"
    return read_cases(path, path.stat().st_mtime_ns, tuple(e3["config"]["query_ids"]))


def demo_data(settings):
    try:
        return Data(settings)
    except (OSError, ValueError, KeyError):
        return None


def photo(data, image_id, label):
    """Render a bounded thumbnail from a FashionIQ image for the editorial layout."""
    image = ""
    if data is not None and image_id:
        try:
            thumbnail = ImageOps.contain(data.image(image_id).convert("RGB"), (420, 480))
            buffer = BytesIO()
            thumbnail.save(buffer, format="JPEG", quality=82)
            encoded = b64encode(buffer.getvalue()).decode("ascii")
            image = f'<img src="data:image/jpeg;base64,{encoded}" alt="{escape(label)}">'
        except (OSError, KeyError, ValueError):
            pass
    return (f'<figure class="studio-photo"><div>{image or "<span>图片待准备</span>"}</div>'
            f'<figcaption>{escape(label)}</figcaption></figure>')


@st.cache_data(show_spinner=False, max_entries=4)
def style_demo_image(gallery_path, photo_id):
    path = Path(gallery_path)
    info = read_json(path / "manifest.json")
    metadata = read_json(path / "gallery.json")
    row = next(item for item in metadata["photos"] if item["id"] == photo_id)
    return decode_image(read_photo(Path(info["image_root"]).resolve(), Photo(**row)))


def style_demo(settings):
    cases = read_json(ROOT / "assets" / "cuelens_cases.json")
    galleries = available_galleries(settings.indexes / "cuelens")
    for case in cases:
        for path, info in galleries:
            identity = (info["dataset"], info["split"], info.get("limit"), info["protocol"])
            expected = (case["dataset"], case["split"], case["limit"], "grid-proposals")
            if identity == expected:
                try:
                    return case, style_demo_image(str(path), case["reference_id"])
                except (OSError, KeyError, ValueError, StopIteration):
                    return None, None
    return None, None


def overview(settings, search_page, replay_page):
    e1, e5 = report(settings, "e1"), report(settings, "e5")
    live = e5["live_default"]
    row = visual_rows(settings)[next(iter(DEMO_CASES))]
    data = demo_data(settings)
    style_case, style_image = style_demo(settings)
    result = row["methods"][EQUAL + " / correct"]["top"][0]
    st.html('<section class="studio-hero"><div class="studio-hero-copy">'
            '<div class="vs-eyebrow">MIR-FUSION STUDIO</div>'
            '<h1>Find the image<br><span>you mean.</span></h1>'
            '<p>Multimodal Image Retrieval via Feature Fusion. 给一张参考图，再用自然语言描述你想改变的细节，从真实服饰图库中寻找匹配结果。</p>'
            '</div><div class="studio-hero-demo">'
            '<div class="hero-pair">'
            f'{photo(data, row["reference"], "参考图")}'
            '<span class="hero-arrow" aria-hidden="true">→</span>'
            f'{photo(data, result["image_id"], "等权 RRF · 第 1 名")}'
            '</div><div class="hero-query"><span>修改指令 · 冻结案例</span>'
            f'<p>{escape(row["edit"])}</p></div></div></section>')
    primary, secondary = st.columns(2)
    with primary:
        if st.button("在工作台试用此案例", type="primary", icon=":material/arrow_forward:", width="stretch"):
            st.session_state["studio-example"] = row["id"]
            st.switch_page(search_page)
    secondary.page_link(replay_page, label="回放这次检索", icon=":material/play_circle:", width="stretch")

    capability_cards = st.columns(2, gap="large")
    with capability_cards[0], st.container(border=True):
        st.markdown("**COMPOSED SEARCH**")
        st.write("参考图片 + 修改描述，检索符合组合意图的服饰。")
        st.caption("例如，保留上衣风格，同时寻找颜色更深、袖子更长的款式。")
        if st.button("试用组合检索", key="home-composed", width="stretch"):
            st.session_state["studio-mode"] = "属性修改 · CIR"
            st.switch_page(search_page)
    with capability_cards[1], st.container(border=True):
        st.markdown("**STYLE REFERENCE**")
        if style_image is not None:
            st.image(style_image, width="stretch")
        st.write("以整张图片或局部风格作参考，在其他类别中寻找相似视觉风格。")
        if style_case:
            st.caption(f"真实 Flickr30K 案例 · {style_case['target_text']}")
        else:
            st.caption("例如，从服饰的颜色、纹样和局部区域寻找跨类别风格线索。")
        if st.button("试用跨类别样式", key="home-style", width="stretch"):
            st.session_state["studio-mode"] = "跨类别样式"
            st.switch_page(search_page)

    st.markdown('<div class="section-kicker section-gap">PHASE 11 · HELD-OUT EVALUATION</div>', unsafe_allow_html=True)
    st.caption(scope(e1))
    metric_cols = st.columns(3)
    metric_cols[0].metric(f"{name(live)} · M", percent(e1["methods"][live]["M"]))
    metric_cols[1].metric("新留出查询", f"{e1['n']:,}")
    metric_cols[2].metric("同类图库成员", f"{sum(e1['gallery_counts'].values()):,}")
    st.caption(f"当前工作台默认 · {name(live)}。M 是 R@10 与 R@50 的宏平均。")

    st.markdown('<div class="section-kicker section-gap">FROM QUERY TO RANKED RESULTS</div>', unsafe_allow_html=True)
    cards = st.columns(3)
    for col, title, description in zip(
            cards,
            ("Encode", "Retrieve", "Fuse"),
            ("冻结的视觉语言模型将参考图与修改描述编码。",
             "CSMCIR 多向量 MaxSim 与 CLIP4Cir 分别召回候选。",
             "RRF 汇合两路排序，实验页展示真实对照与限制。"), strict=True):
        with col:
            st.markdown(f'<div class="method-card"><h3>{title}</h3><p>{description}</p></div>',
                        unsafe_allow_html=True)

    st.subheader("条件化多查询检索")
    if e1["research"]:
        st.write("CIR-CARE 复用同一张参考图的视觉特征，额外用单条描述或显式属性提示查询图库。"
                 "同预算实验检查这些分支是否补充候选，以及条件一致性是否改善排序。")
    if not e5["promotion_pass"]:
        st.caption("CIR-CARE 为研究候选。页面中的正式对照采用冻结的 FashionIQ 协议。")


def replay(settings, *, show_text_control=True):
    page_heading("FashionIQ · Phase 11", "一条指令，两张参考图",
                 "查看冻结的换图实验，比较同一句修改指令下的 Top-3 结果与官方目标排名。")
    rows = visual_rows(settings)
    data = demo_data(settings)
    case_col, method_col = st.columns(2)
    case = case_col.selectbox("演示案例", tuple(DEMO_CASES), format_func=DEMO_CASES.get)
    methods = report(settings, "e3")["visual_methods"]
    method = method_col.selectbox("组合检索方法", methods, index=methods.index(EQUAL), format_func=name)
    row = rows[case]
    with st.container(border=True):
        st.caption(f"{CATEGORY[row['category']]} · {row['gallery_size']:,} 张同类图库图片")
        st.markdown(f"**修改指令**　{row['edit']}")
        st.html('<div class="replay-inputs">'
                + photo(data, row["reference"], "原参考图")
                + photo(data, row["alternate"], "同类替换参考图")
                + photo(data, row["target"], "官方目标") + '</div>')

    st.html('<div class="replay-timeline"><span><b>输入</b>参考图 + 修改指令</span>'
            '<i>→</i><span><b>对照</b>同一图库与官方目标</span>'
            '<i>→</i><span><b>排序</b>比较冻结方法名次</span></div>')
    before = row["methods"]["CSMCIR (no extra captions) / correct"]["target_rank"]
    after = row["methods"]["CSMCIR + RER / correct"]["target_rank"]
    delta = before - after
    st.metric("RER 相对 CSMCIR MaxSim 的官方目标名次变化",
              f"{after:,} 位", delta=f"上升 {delta:,} 位" if delta > 0 else f"下降 {abs(delta):,} 位" if delta < 0 else "名次不变")

    arms = [(method + " / correct", "原参考图 + 修改指令"),
            (method + " / wrong", "替换参考图 + 修改指令")]
    if show_text_control:
        arms.append((TEXT, "仅使用修改指令"))
    for column, (key, label) in zip(st.columns(len(arms)), arms, strict=True):
        result = row["methods"][key]
        rank = result["target_rank"]
        with column, st.container(border=True):
            st.markdown(f"**{label}**")
            st.metric("官方目标名次", f"#{rank:,}")
            items = "".join(photo(data, hit["image_id"], f"第 {hit['rank']} 名")
                            for hit in result["top"][:3])
            st.html(f'<div class="replay-results">{items}</div>')
    st.caption("来源为 Phase 11 E3 的 60 条配对查询。各条件共用候选池并排除两张参考图，保留原官方目标。"
               "单案例用于回放，整体差异见实验统计。")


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
    st.caption("Phase 11 独立评价结果")
    choice = st.selectbox("服装类别", ("宏平均",*CATEGORIES), format_func=lambda k:CATEGORY.get(k,k), key="p11-e1-category")
    metric_labels = tuple(label for key, label in METRICS.items() if key != "mrr")
    metric_label = st.selectbox("评价指标", metric_labels, key="p11-e1-metric")
    metric_key = next(key for key, label in METRICS.items() if label == metric_label)
    quality = []
    for method in e1["main"]:
        result = e1["methods"][method]
        scores = result if choice == "宏平均" else result["by_category"][choice]
        value = (scores["r10"] + scores["r50"]) / 2 if metric_key == "M" else scores[metric_key]
        quality.append({"方法": name(method), metric_label: value})
    frame = pd.DataFrame(quality).sort_values(metric_label)
    fig = px.bar(frame, x=metric_label, y="方法", orientation="h", text_auto=".1%")
    default = name(report(settings, "e5")["live_default"])
    fig.update_traces(marker_color=["#d97757" if x == "CSMCIR + RER" else
                                    "#292723" if x == default else "#c8c0b6"
                                    for x in frame["方法"]],
                      textposition="outside", cliponaxis=False,
                      hovertemplate=f"%{{y}}<br>{metric_label} %{{x:.2%}}<extra></extra>")
    fig.update_xaxes(tickformat=".0%", range=[0, min(1, float(frame[metric_label].max()) + .14)],
                     showgrid=True, gridcolor="#ece8e1", zeroline=False)
    fig.update_yaxes(title=None, automargin=True)
    fig.update_layout(height=max(350, 42 * len(frame)), margin=dict(l=8, r=24, t=12, b=28),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#4d4a45", showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"橘色标出 RER，炭黑标出当前工作台默认方法。Phase 11 独立评价包含 {e1['n']} 条查询。M 为 R@10 与 R@50 的宏平均。")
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


def insights(settings):
    split = report(settings, "split")
    e3, e5 = report(settings, "e3"), report(settings, "e5")
    queries = split["queries"]["test"]
    distribution = pd.DataFrame([
        {"类别": CATEGORY[row["category"]], "描述词数": len(" ".join(row["captions"]).split())}
        for row in queries
    ])
    counts = distribution["类别"].value_counts().rename_axis("类别").reset_index(name="留出查询数")
    left, right = st.columns([.8, 1.2], gap="large")
    with left:
        st.subheader("评价查询类别")
        fig = px.pie(counts, values="留出查询数", names="类别", hole=.68,
                     color_discrete_sequence=("#d97757", "#b7a79a", "#393630"))
        fig.update_layout(height=310, margin=dict(l=4, r=4, t=8, b=4),
                          paper_bgcolor="rgba(0,0,0,0)", font_color="#4d4a45", showlegend=True)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Phase 11 独立评价的 {len(queries)} 条查询，分布来自冻结协议。")
    with right:
        st.subheader("修改描述长度")
        fig = px.histogram(distribution, x="描述词数", color="类别", nbins=18,
                           color_discrete_sequence=("#d97757", "#b7a79a", "#393630"), opacity=.88)
        fig.update_layout(height=310, margin=dict(l=8, r=8, t=8, b=8), barmode="overlay",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#4d4a45", legend_title_text="")
        fig.update_yaxes(title="查询数", showgrid=True, gridcolor="#ece8e1", zeroline=False)
        fig.update_xaxes(title="两条原始描述合计词数", showgrid=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("词数仅描述查询输入长度，不代表检索难度。")

    st.subheader("真实失败与排名变化案例")
    cases = e5["cases"]
    case_map = {row["id"]: row for row in cases}
    selected = st.selectbox("冻结案例", tuple(case_map), format_func=lambda key: key)
    case = case_map[selected]
    st.markdown(f"**{CATEGORY[case['category']]}**　{case['edit']}")
    data = replay_data(settings)
    if data is not None:
        cols = st.columns(3)
        for col, key, label in zip(cols, ("reference", "target", "leader"),
                                   ("参考图", "官方目标", "直接基线第一名"), strict=True):
            try:
                col.image(data.image(case[key]), caption=label, width="stretch")
            except (OSError, KeyError, ValueError):
                col.info("图片暂不可用")
    st.dataframe(pd.DataFrame([{"方法": name(method), "官方目标名次": rank}
                               for method, rank in case["ranks"].items()]),
                 hide_index=True, width="stretch")
    st.caption(f"案例类型：{case['kind']}。排名和图片来自 E5 冻结逐查询记录。")


def experiments(settings):
    e1=report(settings,"e1")
    st.caption(scope(e1))
    active=st.radio("研究问题",QUESTIONS,horizontal=True,key="p11-rq")
    if active==QUESTIONS[0]:
        rq1(settings,e1)
    elif active==QUESTIONS[-1]:
        insights(settings)
    else:
        (rq2,rq3,rq4)[QUESTIONS.index(active)-1](settings)
    with st.expander("实验报告与下载"):
        if st.checkbox("显示下载链接",key="p11-download"):
            root=REPORTS
            for filename in ("split.json","frozen.json","e1.json","e2.json","e3.json","e3.jsonl",
                             "e4.json","e5.json","manifest.json"):
                st.download_button(f"下载 {filename}",(root/filename).read_bytes(),filename,key="p11-"+filename)
