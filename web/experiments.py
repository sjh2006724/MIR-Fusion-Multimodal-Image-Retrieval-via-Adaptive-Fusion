import json

import pandas as pd
import streamlit as st

from evaluation.benchmark import KS, REPORT_VERSION
from evaluation.visualization import (
    build_chart,
    latency_chart,
    parameter_label,
    recall_chart,
    sweep_chart,
    tradeoff_chart,
)
from utils.cache import read_json
from web.common import page_heading
from web import retrieval_experiments


def _report(settings, key):
    paths = {}
    for path in sorted(settings.results.glob("benchmark-*.json"), reverse=True):
        try:
            report = read_json(path)
            if report["version"] != REPORT_VERSION or not report["rows"]:
                continue
            name = (
                f"{report['created_at']} · {report['gallery']['split']}"
                f" · {report['gallery']['count']:,} 张 / {report['query_count']:,} 条 · {path.stem[10:32]}"
            )
            paths[name] = report
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not paths:
        st.info("尚未测试。运行评测后，此页会自动读取真实报告。")
        st.code("python prepare.py --split test\npython -m evaluation.benchmark", language="bash")
        return None
    name = st.selectbox("实验报告", list(paths), key=key)
    report = paths[name]
    st.caption(
        f"图库 {report['gallery']['split']} · 查询 {report['query_split']} · "
        f"FAISS {report['faiss']} · CPU 线程 {report['threads']} · 每条查询重复 {report['repeats']} 次"
    )
    return report


def benchmark_page(settings):
    page_heading("Benchmark", "算法性能对比", "查看索引或文本检索模式的实测召回率与查询延迟。")
    section = st.radio("对比对象", ["文本检索模式", "FAISS 索引"], horizontal=True)
    if section == "文本检索模式":
        retrieval_experiments.overview(settings)
        return
    report = _report(settings, "benchmark-run")
    if not report:
        return
    rows = [row for row in report["rows"] if row["primary"]]
    a, b, c = st.columns(3)
    a.metric("图库图片", f"{report['gallery']['count']:,}")
    b.metric("文字查询", f"{report['query_count']:,}")
    c.metric("向量维度", report["gallery"]["dimension"])

    left, right = st.columns(2)
    with left:
        st.subheader("配对检索 Recall@K")
        st.caption("前 K 张结果是否包含该描述对应的原始图片。")
        st.plotly_chart(recall_chart(rows, "task", "配对检索 Recall"), use_container_width=True)
    with right:
        st.subheader("ANN Recall@K")
        st.caption("前 K 张结果与 Flat 精确检索前 K 张的平均重合比例。")
        st.plotly_chart(recall_chart(rows, "ann", "ANN Recall"), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("平均和 P95 查询延迟")
        st.plotly_chart(latency_chart(rows), use_container_width=True)
    with right:
        st.subheader("索引构建时间")
        st.plotly_chart(build_chart(rows), use_container_width=True)

    st.subheader("索引大小与运行参数")
    details = pd.DataFrame([
        {"算法": row["algorithm"], "参数": parameter_label(row),
         "索引内存增量（MiB）": row["rss_bytes"] / 2**20,
         "索引大小（MiB）": row["storage_bytes"] / 2**20} for row in rows
    ])
    st.dataframe(details, hide_index=True, use_container_width=True,
                 column_config={name: st.column_config.NumberColumn(format="%.3f")
                                for name in ("索引内存增量（MiB）", "索引大小（MiB）")})
    st.caption("内存增量是在独立进程中加载一个索引前后的 RSS 差值。索引大小取 FAISS 文件字节数。查询延迟按单条 FAISS 调用计时。")
    st.download_button("下载原始实验 JSON", json.dumps(report, ensure_ascii=False, indent=2),
                       file_name="vectosearch-benchmark.json", mime="application/json")


def analysis_page(settings):
    page_heading("Analysis", "准确率与效率", "观察融合、候选重排和索引配置如何改变召回率与延迟。")
    section = st.radio("分析对象", ["混合检索与重排序", "FAISS 索引"], horizontal=True)
    if section == "混合检索与重排序":
        retrieval_experiments.analysis(settings)
        return
    report = _report(settings, "analysis-run")
    if not report:
        return
    rows = report["rows"]
    a, b = st.columns(2)
    k = a.select_slider("Recall@K", options=list(KS), value=10)
    name = b.radio("召回口径", ["ANN Recall", "配对检索 Recall"], horizontal=True)
    metric = "ann" if name == "ANN Recall" else "task"
    st.plotly_chart(tradeoff_chart(rows, k, metric, name), use_container_width=True)
    st.caption("每个点对应一组索引参数。越靠左表示查询耗时越短，越靠上表示召回率越高。")
    sweeps = st.columns(2)
    for column, algorithm, parameter in zip(sweeps, ("IVF-Flat", "HNSW"), ("nprobe", "efSearch")):
        with column:
            st.subheader(f"{algorithm} · {parameter}")
            profiles = [row for row in rows if row["algorithm"] == algorithm]
            if len(profiles) < 2:
                st.caption("当前报告只有一组查询参数。")
            else:
                st.plotly_chart(sweep_chart(rows, algorithm, k, metric, name), use_container_width=True)
                values = [
                    {parameter: row["query"][parameter], name: f"{row[f'{metric}_r{k}']:.1%}",
                     "平均延迟（ms）": row["mean_ms"]} for row in profiles
                ]
                st.dataframe(pd.DataFrame(values).sort_values(parameter), use_container_width=True, hide_index=True)

    st.subheader("本次实测")
    field = f"{metric}_r{k}"
    peak = max(row[field] for row in rows)
    best = min((row for row in rows if row[field] == peak), key=lambda row: row["mean_ms"])
    fast = min(rows, key=lambda row: row["mean_ms"])
    st.markdown(
        f"- **最高 {name}@{k}** 为 **{peak:.1%}**。达到该值的配置中，"
        f"{best['algorithm']}（{parameter_label(best)}）延迟最短，为 **{best['mean_ms']:.4f} ms**。\n"
        f"- **平均延迟最低**的是 {fast['algorithm']}（{parameter_label(fast)}），"
        f"耗时 **{fast['mean_ms']:.4f} ms**，对应 {name}@{k} 为 **{fast[field]:.1%}**。"
    )
