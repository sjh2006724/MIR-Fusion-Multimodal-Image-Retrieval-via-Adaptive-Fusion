"""Explore the measured Fashion200K transfer pilot in Showcase."""

from collections import Counter

import plotly.graph_objects as go
import streamlit as st

from cuelens.cir_bpl.actions import BASE, SIMPLE
from cuelens.comir.fashion200k_data import folder
from cuelens.comir.fashion200k_experiment import DEMO_REPORT, METHODS
from cuelens.comir.runtime import COMIR, QWEN, TEXT
from utils.data_loader import decode_image
from .comir_common import BRAND_NAME, COLORS, chart, image_cards, read

SOURCE = "Fashion200K"
CATEGORIES = {"dress":"连衣裙","toptee":"上装"}
LABELS = {SIMPLE:"同池简单融合", COMIR:f"{BRAND_NAME} / BPL"}
COLORS_BY_METHOD = {**dict(zip(METHODS, (COLORS[5],COLORS[4],COLORS[2],COLORS[1],COLORS[3],COLORS[0]),strict=True))}
METRICS = {"r1":"R@1","r5":"R@5","r10":"R@10","r50":"R@50","M":"M"}


class PilotImages:
    def __init__(self, root, manifest):
        self.root = root
        self.paths = {r["product"]:r["path"] for r in manifest["gallery"]}

    def image(self, product):
        return decode_image((self.root/self.paths[product]).read_bytes())


def label(method):
    return LABELS.get(method,method)


def _report(root):
    result,rows,manifest = (root/name for name in ("experiment.json","query-rows.json","manifest.json"))
    if all(path.is_file() for path in (result,rows,manifest)):
        return read(result), read(rows), PilotImages(root,read(manifest))
    if DEMO_REPORT.is_file():
        data = read(DEMO_REPORT)
        return data["result"], data["rows"], None
    return None,[],None


def _metric_table(rows):
    return [{"方法":label(m),**{title:f"{rows[m][key]:.2%}" for key,title in METRICS.items()}}
            for m in METHODS]


def _quality(result):
    st.subheader("Fashion200K 六种方法对比")
    category = st.selectbox("服装类别",("all",*CATEGORIES),format_func=lambda key:CATEGORIES.get(key,"全部类别"))
    scores = result["caption_recall"]
    if category!="all":
        scores = {m:s["by_category"][category] for m,s in scores.items()}
        scores = {m:{**s,"M":(s["r10"]+s["r50"])/2} for m,s in scores.items()}
    st.dataframe(_metric_table(scores),hide_index=True,width="stretch")
    n = scores[METHODS[0]]["n"]
    st.caption(f"当前范围 {n} 条查询。M 为 R@10 与 R@50 的均值，全类别结果按类别宏平均。")
    key = st.radio("图表指标",tuple(METRICS),index=2,format_func=METRICS.get,horizontal=True)
    levels = [scores[m][key] for m in METHODS]
    fig = go.Figure(go.Bar(x=[label(m) for m in METHODS],y=levels,
                           text=[f"{v:.2%}" for v in levels],textposition="outside",cliponaxis=False,
                           marker_color=[COLORS_BY_METHOD[m] for m in METHODS],
                           hovertemplate="%{x} · %{y:.2%}<extra></extra>"))
    fig.update_layout(height=395,yaxis=dict(tickformat=".0%",range=[0,1.04],title=METRICS[key]))
    chart(fig,key="f200k-quality")


def _case_browser(rows, data):
    st.subheader("参考图改变了哪些结果？")
    if data is None:
        st.caption("当前使用随 Demo 发布的实验记录。准备本地 Fashion200K 图片后可查看商品缩略图。")
    default = max(rows,key=lambda r:r["methods"][TEXT]["target_rank"]-r["methods"][QWEN]["target_rank"])
    all_rows = {r["id"]:r for r in rows}
    choices = list(all_rows)
    selected = st.selectbox("检索案例",choices,index=choices.index(default["id"]),
                            format_func=lambda k:f"{CATEGORIES[all_rows[k]['category']]} · {k} · {all_rows[k]['modification']}")
    row = all_rows[selected]
    ref,levels = row["reference"],row["methods"]
    image_cards(data,[ref,row["target"]],[f"参考商品 · {ref}",f"配对目标 · {row['target']}"])
    st.markdown(f"**修改指令** · {row['modification']}")
    st.write(f"{row['source_caption']} → {row['target_caption']}")
    st.dataframe([{"方法":label(m),"目标描述首次命中":levels[m]["target_rank"],
                   "配对商品排名":levels[m]["exact_product_rank"]} for m in METHODS],
                 hide_index=True,width="stretch")
    cols = st.columns(3)
    for col,method in zip(cols,(TEXT,QWEN,COMIR),strict=True):
        with col:
            st.markdown(f"**{label(method)}**")
            image_cards(data,levels[method]["top5"][:3])


def fashion200k(settings):
    st.title("Fashion200K 实验结果")
    result,rows,data = _report(folder(settings))
    if result is None:
        st.info("Fashion200K 实验报告待生成。准备和导出命令见 README。")
        return
    counts = Counter(r["category"] for r in rows)
    st.caption(" · ".join(f"{CATEGORIES[c]} {n} 张 / {counts[c]} 条" for c,n in result["gallery"].items())
               + f"。共 {sum(result['gallery'].values())} 张图、{result['queries']} 条单词替换查询。沿用 FashionIQ 冻结配置。")
    pair = next(p for p in result["paired"] if (p["left"],p["right"])==(QWEN,TEXT))
    delta = pair["delta"]["M"]*100
    low,high = (v*100 for v in pair["bootstrap95"]["M"])
    quality = result["caption_recall"]
    a,b,c = st.columns(3)
    a.metric(f"{BRAND_NAME} · M",f"{quality[COMIR]['M']:.2%}")
    b.metric("同一 Qwen 加入参考图 · ΔM",f"{delta:+.2f} pp")
    c.metric("BPL 执行提升",f"{result['bpl']['triggered']}/{result['queries']}")
    st.caption(f"图文相对仅文字的 95% 配对区间为 [{low:+.2f}, {high:+.2f}] 个百分点。")
    gain = 100*(quality[SIMPLE]["M"]-quality[BASE]["M"])
    bpl_gain = 100*(quality[COMIR]["M"]-quality[SIMPLE]["M"])
    st.write(f"简单融合相对 CSMCIR 的 M 变化为 {gain:+.2f} 个百分点。加入冻结 BPL 后的变化为 {bpl_gain:+.2f} 个百分点。")
    _quality(result)
    with st.expander("Fashion200K 抽样与评价口径"):
        st.write("标准 TIRG 查询文件返回 403。本页使用 Fashion200K 镜像抽样图库，"
                 "主口径为首个同目标商品描述的候选，参考商品已排除。")
    _case_browser(rows,data)
