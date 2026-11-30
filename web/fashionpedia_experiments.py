"""Fashionpedia retrieval evaluation and access to the FashionIQ archive."""

from datetime import datetime

import pandas as pd
import streamlit as st

from cuelens.cir.fashionpedia import CATEGORIES, Data
from cuelens.cir.fashionpedia_experiment import (FUSION, IMAGE, read_report, report_path,
                                                validation_source)
from cuelens.cir.metrics import TEXT, jsonl
from cuelens.cir.retrieval import EQUAL
from web.cir_widgets import name
from web.common import page_heading


METHOD_LABELS = {TEXT: "OpenCLIP 纯文字", IMAGE: "OpenCLIP 纯图片", FUSION: "OpenCLIP 图文融合"}
METRICS = {"hit1": "Hit@1", "hit5": "Hit@5", "hit10": "Hit@10", "hit50": "Hit@50", "M": "M",
           "recall10": "Recall@10", "recall50": "Recall@50", "ndcg10": "nDCG@10", "map": "mAP"}
SECTIONS = ("检索质量", "图文消融", "换图对照", "运行效率", "分组分析")
OPERATION = {"add": "添加配饰", "remove": "移除配饰"}


def method_name(method):
    return METHOD_LABELS.get(method, name(method))


def metric_table(methods):
    frame = pd.DataFrame.from_dict(methods, orient="index").rename(index=method_name, columns=METRICS)
    frame.index.name = "方法"
    st.dataframe(frame[list(METRICS.values())].style.format("{:.2%}"), width="stretch")


def bar(methods, metric):
    values = {method_name(method): methods[method][metric] for method in methods}
    st.bar_chart(pd.DataFrame({METRICS[metric]: values}), horizontal=True, sort=True)


def quality(report):
    st.subheader("E1 · 组合检索质量")
    methods = report["methods"]
    left, middle, right = st.columns(3)
    left.metric("等权 RRF · nDCG@10", f"{methods[EQUAL]['ndcg10']:.2%}")
    middle.metric("等权 RRF · mAP", f"{methods[EQUAL]['map']:.2%}")
    top = max(methods, key=lambda method: methods[method]["ndcg10"])
    right.metric(f"最高 nDCG@10 · {method_name(top)}", f"{methods[top]['ndcg10']:.2%}")
    metric = st.selectbox("评价指标", ("ndcg10", "map", "hit10", "recall10", "M"), format_func=METRICS.get)
    bar(methods, metric)
    metric_table(methods)
    st.caption("Hit@K 衡量前 K 个结果是否至少包含一个相关图。Recall@K 衡量找到了多少比例的相关图。M 为 Hit@10 和 Hit@50 的均值。")


def ablation(report):
    st.subheader("E2 · 参考图与文字消融")
    st.caption("使用同一 OpenCLIP 权重与候选池，分别比较纯文字、纯图片和等权图文向量。")
    selected = st.radio("修改类型", ("all", *OPERATION), horizontal=True,
                        format_func=lambda key: OPERATION.get(key, "全部查询"))
    values = report["methods"] if selected == "all" else report["operations"][selected]["methods"]
    branches = {method: values[method] for method in (TEXT, IMAGE, FUSION)}
    bar(branches, "ndcg10")
    metric_table(branches)


@st.cache_data(show_spinner=False, max_entries=4)
def paired_cases(path, stamp):
    return [row for row in jsonl(path) if row["alternate"]]


def swap(report, source, path):
    st.subheader("E3 · 固定指令，替换参考图")
    visual = report["visual"]
    st.caption(f"{visual['n']} 条配对查询。替换图来自其他服装类别，两次检索使用相同指令、候选池和相关图集合。")
    if not visual["n"]:
        return
    scores = visual["ndcg10"]
    a, b, c = st.columns(3)
    a.metric("原图 nDCG@10", f"{scores['original']:.2%}")
    b.metric("替换图 nDCG@10", f"{scores['alternate']:.2%}")
    c.metric("原图增量", f"{scores['delta']['mean'] * 100:+.2f} 个百分点")
    lower, upper = scores["delta"]["ci95"]
    st.caption(f"95% 配对查询 Bootstrap 区间 [{100 * lower:+.2f}, {100 * upper:+.2f}] 个百分点")
    rows = {row["id"]: row for row in paired_cases(path, path.stat().st_mtime_ns)}
    case = rows[st.selectbox("查询案例", tuple(rows), format_func=lambda key: f"{rows[key]['edit']} · {rows[key]['reference']}")]
    try:
        data = Data(source)
        for column, title, reference, result in zip(
            st.columns(2), ("原参考图", "替换参考图"), (case["reference"], case["alternate"]),
            (case["methods"][EQUAL], case["alternate_metrics"]), strict=True,
        ):
            column.image(data.image(reference), caption=title, width=150)
            column.caption("等权 RRF 前三名 · ✓ 表示符合标注条件")
            for tile, image_id in zip(column.columns(3), result["top5"][:3], strict=True):
                tile.image(data.image(image_id), width="stretch",
                           caption=f"{'✓ ' if image_id in case['positives'] else ''}{image_id}")
    except (OSError, KeyError, ValueError) as exc:
        st.info(f"案例图片暂不可用。{exc}")


def efficiency(report):
    st.subheader("E4 · 查询计算耗时")
    st.caption(f"{report['n']} 条查询 · {report['device'].upper()} · 模型预热后，计入编码、匹配和排序。")
    rows = [{"方法": method_name(method), "P50 ms": result["p50_ms"], "P95 ms": result["p95_ms"]}
            for method, result in report["latency"].items()]
    st.dataframe(pd.DataFrame(rows).style.format({"P50 ms": "{:.2f}", "P95 ms": "{:.2f}"}),
                 hide_index=True, width="stretch")


def breakdown(report):
    st.subheader("E5 · 按修改方向与服装类别分析")
    pair = report["rrf_vs_csm_ndcg10"]
    lower, upper = pair["ci95"]
    st.caption(f"等权 RRF 相对 CSMCIR 的 nDCG@10 增量为 {100 * pair['mean']:+.2f} 个百分点，"
               f"95% 配对查询 Bootstrap 区间 [{100 * lower:+.2f}, {100 * upper:+.2f}] 个百分点。")
    rows = [{"修改类型": OPERATION[operation], "查询数": value["n"],
             "相关图占候选比例": value["positive_fraction"], "等权 RRF nDCG@10": value["methods"][EQUAL]["ndcg10"]}
            for operation, value in report["operations"].items()]
    st.dataframe(pd.DataFrame(rows).style.format({"相关图占候选比例": "{:.2%}", "等权 RRF nDCG@10": "{:.2%}"}),
                 hide_index=True, width="stretch")
    groups = report["by_anchor"]
    category = st.selectbox("服装类别", tuple(groups), format_func=lambda key: CATEGORIES[int(key)])
    st.caption(f"{groups[category]['n']} 条查询")
    metric_table(groups[category]["methods"])


def experiments(settings, archive):
    dataset = st.radio("实验数据集", ("Fashionpedia", "FashionIQ"), horizontal=True, key="history-dataset")
    if dataset == "FashionIQ":
        archive(settings)
        return
    page_heading("Fashionpedia · val", "历史实验", "保留指定服装类别，并按文字要求添加或移除配饰。")
    try:
        source = validation_source(settings)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.info(f"Fashionpedia 验证集暂不可用。{exc}")
        return
    path = report_path(source)
    rows_path = path.with_suffix(".jsonl")
    try:
        report = read_report(path)
    except FileNotFoundError:
        if rows_path.is_file():
            with rows_path.open("rb") as stream:
                completed = sum(line.endswith(b"\n") for line in stream)
            st.info(f"汇总报告正在等待生成，已有 {completed} 条查询结果。")
        else:
            st.info("当前验证集尚无 Fashionpedia 实验报告。")
        st.code(r".\start_showcase.ps1 -Mode reproduce -Offline", language="powershell")
        return
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"无法读取 Fashionpedia 评测报告。{exc}")
        return
    finished = datetime.fromisoformat(report["finished_at"]).astimezone()
    st.caption(f"本机评测 · {report['gallery_size']:,} 张图库图片 · {report['n']} 条查询 · {finished:%Y-%m-%d %H:%M}")
    st.caption("查询由 Fashionpedia 的边界框类别构造。相关图包含指定服装类别，配饰的有无满足指令。评估使用现有权重进行迁移测试。")
    section = st.segmented_control("实验视角", SECTIONS, default=SECTIONS[0], key="fp-experiment-section")
    if section == SECTIONS[2]:
        swap(report, source, rows_path)
    else:
        views = dict(zip((SECTIONS[0], SECTIONS[1], SECTIONS[3], SECTIONS[4]),
                         (quality, ablation, efficiency, breakdown), strict=True))
        views.get(section, quality)(report)
    with st.expander("报告下载"):
        if st.checkbox("显示下载链接", key="fp-report-download"):
            for artifact, label in ((path, "汇总报告"), (rows_path, "逐查询结果")):
                st.download_button(label, artifact.read_bytes(), artifact.name)
