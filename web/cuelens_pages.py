import json
from collections import defaultdict

import pandas as pd
import plotly.express as px
import streamlit as st

from cuelens.gallery import available_galleries
from cuelens.search import JOINT
from utils.cache import read_json
from web.common import page_heading
from web.cuelens_search import examples, workbench
from web.experiments import analysis_page, benchmark_page
from web.search import search_page
from web.v2_experiments import v2_experiments

METRICS = {
    "ndcg10": "nDCG@10（已判断结果）", "precision10_judged": "Precision@10（已判断结果）",
    "joint_rate": "联合条件满足率（已判断结果）", "pool_recall10": "标注池 Recall@10",
    "iou": "对象框 IoU", "unknown_rate": "Unknown 比例", "attribute_grade": "属性相似度等级",
    "visual_intrusion": "视觉困难负例", "text_intrusion": "文本困难负例", "binding_intrusion": "绑定困难负例",
}


def _reports(settings):
    output = {}
    for file in settings.results.glob("v2-cuelens-*.json"):
        try:
            report = read_json(file)
            output[report["run_id"]] = report
        except (OSError, KeyError, ValueError):
            continue
    return dict(sorted(output.items(), reverse=True))


def _open(case, search):
    st.session_state["cue-replay"] = case
    st.session_state["cue-source"] = "图库"
    st.switch_page(search)


def _coverage(info):
    coverage = info.get("coverage")
    if not coverage:
        return
    st.caption(f"PACO 人工标注统计 · {coverage['objects']} 个对象 · {coverage['parts']} 个部件")
    rows = pd.DataFrame(coverage["coverage"])
    if rows.empty:
        st.info("当前子集没有可统计的已知属性。")
        return
    totals = rows.groupby("attribute")["count"].sum().nlargest(24).index
    matrix = rows[rows["attribute"].isin(totals)].pivot(index="category", columns="attribute", values="count").fillna(0)
    figure = px.imshow(matrix, color_continuous_scale="Teal", labels={"color": "标注数"}, aspect="auto",
                       title="属性 × 对象类别")
    st.plotly_chart(figure, use_container_width=True)
    st.dataframe(rows, hide_index=True, use_container_width=True)


def overview(settings, search, experiments):
    galleries = available_galleries(settings.indexes / "cuelens")
    st.html(
        '<section class="vs-hero"><div><div class="vs-eyebrow">跨品类视觉元素检索</div>'
        '<h1>CueLens</h1><h2>用参考图表达视觉元素，用文字指定目标物品。</h2>'
        '<p>从一张参考图提取配色、纹样或质感，检索带有相似元素的目标物品。</p></div>'
        '<div class="vs-path"><div>参考区域 + 目标类别</div><span>↓</span>'
        '<div>文字语义与局部属性分别召回</div><span>↓</span>'
        '<div>同一对象内评分并展示匹配区域</div></div></section>'
    )
    left, right = st.columns(2)
    left.page_link(search, label="进入检索工作台", icon=":material/search:", use_container_width=True)
    right.page_link(experiments, label="查看实验报告", icon=":material/monitoring:", use_container_width=True)
    for case in examples(galleries):
        if st.button(case["label"], key=f"overview-{case['id']}"):
            _open(case, search)
    st.subheader("方法与实现")
    for col, (title, body) in zip(st.columns(3), (
        ("多粒度索引", "全局和区域复用 OpenCLIP 与 FAISS。配色采用 HSV 直方图，纹理采用 LBP 和 Gabor，综合外观可接入 DINOv2。"),
        ("目标对象绑定", "对每个目标候选对象，比较它的语义及其内部局部区域的属性。匹配结果标出对象框与局部框。"),
        ("实验验证", "使用共同候选池比较排序，分别测量向量近邻重合率和完整查询耗时。PACO 质量评测需要人工复核的标注池。"),
    )):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)
    st.subheader("已索引图库")
    if not galleries:
        st.info("CueLens 图库待构建。Flickr30K 传统图文搜索和历史报告可从其他页面进入。")
    else:
        _, info = st.selectbox("图库概况", galleries, format_func=lambda item: item[0].name)
        st.caption(f"{info['dataset']} · {info['split']} · {info['proposals']} · 外观特征 {info['appearance']}")
        a, b, c, d = st.columns(4)
        for column, label, value in zip((a, b, c, d),
            ("图片", "检测对象", "未知对象候选", "子区域"),
            (info["images"], info["objects"], info["unknown_roots"], info["child_regions"])):
            column.metric(label, value)
        st.dataframe(pd.DataFrame([
            {"向量空间": space, "维度": dimension, "索引大小 MiB": sum(info["index_bytes"][space].values()) / 2**20}
            for space, dimension in info["dimensions"].items()
        ]), hide_index=True, use_container_width=True)
        _coverage(info)
    reports = _reports(settings)
    quality_report = next((value for value in reports.values() if value["kind"] == "cuelens-quality"), None)
    if quality_report:
        values = quality_report["summaries"]["全部"]["fixed"][JOINT]
        st.subheader("最新质量评测")
        st.caption(f"{quality_report['config']['dataset']} · 共同候选池 · {quality_report['finished_at']}")
        st.write({METRICS[key]: values[key] for key in ("ndcg10", "joint_rate")})
        differences = list(quality_report["paired_ndcg10"].values())
        if differences:
            st.caption(f"相对最强单模态 {quality_report['strongest_single']} · "
                       f"配对 nDCG@10 差值 {sum(differences) / len(differences):+.3f}")
    else:
        st.info("E1 多模态互补性和 E2 区域绑定质量待测。")
    efficiency_report = next((value for value in reports.values() if value["kind"] == "cuelens-efficiency"), None)
    if efficiency_report:
        row = next(item for item in efficiency_report["summaries"] if item["group"] == "pipeline")
        st.caption(f"E3 P95 {row['p95_ms']:.1f} ms · {efficiency_report['config']['dataset']} · "
                   f"{row['algorithm']}、每支 Top-{row['depth']} · {efficiency_report['finished_at']}")


def search_hub(settings):
    page_heading("Search", "视觉灵感检索工作台", "框选参考图中的局部元素，并用英文指定目标物品。")
    mode = st.radio("搜索任务", ("跨品类图文搜索", "传统文本 / 整图搜索"), horizontal=True)
    if mode == "传统文本 / 整图搜索":
        search_page(settings)
        return
    galleries = available_galleries(settings.indexes / "cuelens")
    cases = examples(galleries)
    if cases:
        options = {case["label"]: case for case in cases}
        with st.expander("已核对的图库案例"):
            selection = st.selectbox("案例", list(options))
            if st.button("载入案例"):
                st.session_state["cue-replay"] = options[selection]
                st.session_state["cue-source"] = "图库"
    if st.session_state.get("cue-replay") and st.button("清除案例"):
        st.session_state.pop("cue-replay")
    workbench(settings)


def _quality(settings, report, search):
    st.caption("指标只统计人工判断的候选。Unknown 与未判断项独立记录。")
    group = st.selectbox("查询子组", report["summaries"])
    protocol = st.radio("候选协议", ["fixed", "end_to_end"], horizontal=True,
                        format_func={"fixed": "共同候选排序", "end_to_end": "端到端召回与排序"}.get)
    summary = report["summaries"][group][protocol]
    st.caption(f"{report['groups'][group]} 条查询 · 复核池 {report['pool_size']} 项 · 双人复核 {report['agreement']['double_labeled']} 项")
    if report["agreement"]["agreement"] is not None:
        st.write(f"双人一致率 {report['agreement']['agreement']:.1%} · Cohen κ {report['agreement']['kappa']}")
    st.subheader("E1 · 多模态互补性")
    keys = ["ndcg10", "precision10_judged", "joint_rate", "pool_recall10"]
    table = pd.DataFrame(summary).T.rename(columns=METRICS)
    st.plotly_chart(px.bar(table, y=[METRICS[key] for key in keys], barmode="group", labels={"index":"方法"}),
                    use_container_width=True)
    st.subheader("E2 · 区域、属性和绑定消融")
    st.dataframe(table, use_container_width=True)
    difficult = [METRICS[key] for key in ("visual_intrusion", "text_intrusion", "binding_intrusion")]
    if table[difficult].notna().any().any():
        figure = px.bar(table, y=difficult, barmode="group", labels={"index": "方法", "value": "进入前十的比例"})
        figure.update_yaxes(tickformat=".0%")
        st.plotly_chart(figure, use_container_width=True)
    rows_file = settings.results / report["per_query_file"]
    if rows_file.is_file():
        rows = [json.loads(line) for line in rows_file.read_text(encoding="utf-8").splitlines()]
        st.subheader("查询回放与错误分析")
        if group in ("跨类别", "同类别"):
            rows = [row for row in rows if row["cross_category"] == (group == "跨类别")]
        elif group in ("color", "pattern", "appearance"):
            rows = [row for row in rows if row["query"]["facet"] == group]
        elif group != "全部":
            rows = [row for row in rows if " → ".join(
                (row["query"]["reference_category"], row["query"]["target_text"])
            ) == group]
        if not rows:
            return
        def describe_query(row):
            query = row["query"]
            scores = row["comparisons"][protocol]["scores"][JOINT]
            metric = scores["ndcg10"]
            display = f"nDCG@10 {metric:.2f}" if metric is not None else "nDCG@10 未定义"
            return f"{row['id']} · {query['reference_category']} → {query['target_text']} · {display}"

        entry = st.selectbox("代表性查询", rows, format_func=describe_query)
        rankings = entry["comparisons"][protocol]["rankings"]
        st.dataframe(pd.DataFrame([
            {"模式": method, "排名": rank, "图片": hit["image_id"], "区域": hit["object_box"],
             "分数": hit["score"], "状态": hit["status"], "人工标注": entry["query"]["judgments"].get(hit["image_id"])}
            for method, hits in rankings.items() for rank, hit in enumerate(hits[:3], 1)
        ]), hide_index=True, use_container_width=True)
        if st.button("在工作台查看区域证据"):
            _open(entry["query"] | {"gallery_key": report["config"]["gallery"]["key"]}, search)


def _efficiency(report):
    st.subheader("E3 · 多粒度检索效率")
    rows = pd.DataFrame([row for row in report["summaries"] if row["group"] == "ann"])
    pipeline = pd.DataFrame([row for row in report["summaries"] if row["group"] == "pipeline"])
    if not rows.empty:
        space = st.selectbox("向量空间", rows["space"].unique())
        selected = rows[rows["space"] == space].sort_values("images")
        figure = px.scatter(selected, x="p95_ms", y="ann_recall10", color="algorithm", symbol="images",
                            hover_data=["vectors", "build_ms", "bytes", "query_count"],
                            labels={"p95_ms": "索引查询 P95（ms）", "ann_recall10": "ANN Recall@10"})
        figure.update_yaxes(tickformat=".0%", range=[0, 1.03])
        st.plotly_chart(figure, use_container_width=True)
        st.dataframe(selected[["algorithm", "images", "vectors", "p50_ms", "p95_ms", "build_ms", "bytes"]],
                     hide_index=True, use_container_width=True)
    if not pipeline.empty:
        st.plotly_chart(px.line(pipeline, x="depth", y="p95_ms", color="algorithm", markers=True,
                               labels={"depth": "每路候选数量", "p95_ms": "流水线 P95（ms）"}),
                        use_container_width=True)
        if pipeline["candidate_recall"].notna().any():
            st.plotly_chart(px.line(pipeline, x="depth", y="candidate_recall", color="algorithm", markers=True),
                            use_container_width=True)
        else:
            st.caption("候选召回率待用有人工判断的查询测量。")
        st.dataframe(pipeline[["algorithm", "depth", "p50_ms", "p95_ms", "recall_p95_ms", "qps", "candidate_recall"]],
                     hide_index=True, use_container_width=True)


def experiments_page(settings, search):
    page_heading("Experiments", "实验与结果分析", "查看检索质量、区域证据和高维近邻索引的实测报告。")
    section = st.radio("实验范围", ("CueLens", "Flickr30K 历史实验"), horizontal=True)
    if section == "Flickr30K 历史实验":
        page = st.selectbox("历史模块", ("性能对比", "实验分析", "2.0 实验与回放"))
        {"性能对比": benchmark_page, "实验分析": analysis_page, "2.0 实验与回放": v2_experiments}[page](settings)
        return
    reports = _reports(settings)
    if not any(report["kind"] == "cuelens-quality" for report in reports.values()):
        st.info("E1/E2 待测。需要 PACO-LVIS val/test 图库和人工复核的候选池。")
    if not reports:
        st.info("E3 尚无实测报告。")
        return
    by_dataset = defaultdict(list)
    for key, report in reports.items():
        by_dataset[report["config"]["dataset"]].append(key)
    dataset = st.selectbox("数据集", sorted(by_dataset))
    protocols = sorted({reports[key]["config"]["protocol"] for key in by_dataset[dataset]})
    protocol = st.selectbox("评测协议", protocols)
    key = st.selectbox("实验报告", [key for key in by_dataset[dataset] if reports[key]["config"]["protocol"] == protocol])
    report = reports[key]
    config = report["config"]
    st.caption(f"{report['status']} · {config['dataset']} · {config['gallery']['images']} 张图 · "
               f"{report['sample_count']} 条查询 · {report['finished_at']}")
    with st.expander("实验配置与版本"):
        st.json({"config": config, "environment": report["environment"]})
    if report["kind"] == "cuelens-quality":
        _quality(settings, report, search)
    else:
        _efficiency(report)
    st.download_button("下载实验 JSON", json.dumps(report, ensure_ascii=False, indent=2), f"{key}.json")
    rows_file = settings.results / report["per_query_file"]
    if rows_file.is_file():
        st.download_button("下载逐查询与索引数据", rows_file.read_bytes(), rows_file.name)
