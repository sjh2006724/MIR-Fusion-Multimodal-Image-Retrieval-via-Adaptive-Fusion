import json

import pandas as pd
import plotly.express as px
import streamlit as st

from evaluation.retrieval_benchmark import REPORT_VERSION
from evaluation.visualization import _style
from retrieval.text_search import BLIP, BM25, CLIP, HYBRID
from utils.cache import read_json

METHOD_COLORS = {CLIP: "#b9b4fc", BM25: "#6fb4fc", HYBRID: "#54dfb9", BLIP: "#f6ae73"}
STAGES = {
    "clip_encode_ms": "CLIP 编码",
    "faiss_ms": "FAISS 查询",
    "bm25_ms": "BM25 查询",
    "rrf_ms": "RRF 融合",
    "image_fetch_ms": "候选图片读取",
    "blip_preprocess_ms": "BLIP 预处理",
    "blip_inference_ms": "BLIP 推理",
}


def _report(settings, key):
    reports = {}
    for file in sorted(settings.results.glob("retrieval-*.json"), reverse=True):
        try:
            report = read_json(file)
            if report["version"] == REPORT_VERSION and report["rows"]:
                label = f"{report['created_at']} · {report['query_count']:,} 条测试查询 · {file.stem.split('-')[1]}"
                reports[label] = report
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not reports:
        st.info("混合检索和重排序尚未测试。")
        st.code("python prepare.py --split validation\npython prepare.py --split test\npython -m evaluation.retrieval_benchmark")
        return None
    report = reports[st.selectbox("对照实验报告", list(reports), key=key)]
    st.caption(
        f"validation {report['validation']['query_count']:,} 条选参查询 · "
        f"test {report['query_count']:,} 条查询 / {report['gallery']['count']:,} 张图 · "
        f"CLIP {report['clip_device'].upper()} · {report['threads']} 个 CPU 线程"
    )
    st.caption("每图留出一条描述，BM25 评测索引剔除时也排除所有词元相同的副本。")
    if report["blip"]["status"] != "measured":
        st.info(f"BLIP 暂无实测结果。{report['blip']['reason']}")
    return report


def overview(settings):
    report = _report(settings, "retrieval-overview-report")
    if report is None:
        return
    rows = [
        row for row in report["rows"] if row["method"] != BLIP or row["selected_on_validation"]
    ]
    recall = pd.DataFrame([
        {"模式": row["method"], "K": str(k), "配对 Recall": row[f"r{k}"]}
        for row in rows for k in (1, 5, 10)
    ])
    latency = pd.DataFrame([
        {"模式": row["method"], "统计量": stat, "端到端延迟（ms）": ms}
        for row in rows for stat, ms in (
            ("平均", row["timing_ms"]["total_ms"]), ("P95", row["p95_ms"])
        )
    ])
    left, right = st.columns(2)
    with left:
        st.subheader("配对检索 Recall@K")
        fig = px.bar(recall, x="K", y="配对 Recall", color="模式", barmode="group",
                     color_discrete_map=METHOD_COLORS)
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(_style(fig), use_container_width=True)
    with right:
        st.subheader("查询延迟")
        fig = px.bar(latency, x="统计量", y="端到端延迟（ms）", color="模式",
                     barmode="group", color_discrete_map=METHOD_COLORS)
        fig.update_yaxes(type="log")
        st.plotly_chart(_style(fig), use_container_width=True)
        st.caption("延迟图使用对数刻度。模型加载和建索引在计时前完成。")

    st.subheader("分阶段查询时间")
    stages = [
        {"模式": row["method"], "阶段": label, "平均耗时（ms）": row["timing_ms"][name]}
        for row in rows for name, label in STAGES.items() if name in row["timing_ms"]
    ]
    st.dataframe(pd.DataFrame(stages), use_container_width=True, hide_index=True,
                 column_config={"平均耗时（ms）": st.column_config.NumberColumn(format="%.3f")})
    st.download_button("下载检索对照报告", json.dumps(report, ensure_ascii=False, indent=2),
                       file_name="vectosearch-retrieval.json", mime="application/json")


def analysis(settings):
    report = _report(settings, "retrieval-analysis-report")
    if report is None:
        return
    k = st.select_slider("Recall@K", options=[1, 5, 10], value=10, key="retrieval-rank-k")
    method_rows = {row["method"]: row for row in report["rows"] if row["method"] != BLIP}
    chosen = report["validation"]["hybrid_selected"]
    baseline = method_rows[CLIP][f"r{k}"]
    hybrid = method_rows[HYBRID][f"r{k}"]
    counts = next(row for row in report["complementarity"] if row["k"] == k)

    st.subheader("语义检索与关键词检索的互补性")
    st.caption(f"validation 选定每支 Top-{chosen['depth']} 和 RRF k₀={chosen['k0']}。")
    a, b, c = st.columns(3)
    a.metric(f"Hybrid Recall@{k}", f"{hybrid:.1%}", f"{(hybrid - baseline) * 100:+.2f} 个百分点")
    b.metric("仅 BM25 命中的查询", counts["bm25_only_hits"])
    c.metric("仅 CLIP 命中的查询", counts["clip_only_hits"])
    st.caption(
        f"相对 CLIP，Hybrid 新增 {counts['hybrid_wins_vs_clip']} 个命中，"
        f"损失 {counts['hybrid_losses_vs_clip']} 个命中。"
    )

    st.subheader("候选召回与 BLIP 重排序")
    candidates = report["candidate_baselines"]
    before_after = []
    for row in candidates:
        before_after.append({"候选数": row["depth"], "系列": "候选召回率上限", "Recall": row["recall"]})
        before_after.append({"候选数": row["depth"], "系列": f"重排前 Recall@{k}", "Recall": row["before"][f"r{k}"]})
    blip_rows = [row for row in report["rows"] if row["method"] == BLIP]
    for row in blip_rows:
        before_after.append({"候选数": row["depth"], "系列": f"BLIP 重排后 Recall@{k}", "Recall": row[f"r{k}"]})
    chart = px.line(pd.DataFrame(before_after), x="候选数", y="Recall", color="系列", markers=True)
    chart.update_xaxes(tickvals=[row["depth"] for row in candidates])
    chart.update_yaxes(tickformat=".0%", range=[0, 1.03])
    st.plotly_chart(_style(chart), use_container_width=True)
    st.caption("候选召回率上限是正确图片存在于候选集的比例。此比例约束重排序可达到的 Recall。")
    if blip_rows:
        selected = report["validation"]["blip_selected_depth"]
        st.caption(f"validation 选定 BLIP Top-{selected} 候选。实验读取预先载入内存的原始图库图片。")
        data = [
            {"候选数": row["depth"], "阶段": label, "平均耗时（ms）": value}
            for row in blip_rows for label, value in (
                ("CLIP 编码", row["timing_ms"]["clip_encode_ms"]),
                ("FAISS 召回", row["timing_ms"]["faiss_ms"]),
                ("BLIP 重排序", row["timing_ms"]["rerank_ms"]),
                ("端到端", row["timing_ms"]["total_ms"]),
            )
        ]
        fig = px.line(pd.DataFrame(data), x="候选数", y="平均耗时（ms）", color="阶段", markers=True)
        fig.update_yaxes(type="log")
        st.plotly_chart(_style(fig), use_container_width=True)
