import json
import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from cuelens.gallery import Gallery, available_galleries
from cuelens.features import crop
from cuelens.opt_rank import FINAL, FIXED
from cuelens.search import EARLY, IMAGE, JOINT, LATE, REWRITE, TEXT
from utils.cache import read_json
from utils.data_loader import decode_image
from web.common import page_heading
from web.cuelens_search import examples, workbench
from web import phase5_views
from web.experiments import analysis_page, benchmark_page
from web.search import search_page
from web.v2_experiments import v2_experiments

METRICS = {
    "joint_rate": "联合条件满足率（已判断结果）",
    "iou": "对象框 IoU", "unknown_rate": "Unknown 比例", "attribute_grade": "属性相似度等级",
    "visual_intrusion": "视觉困难负例", "text_intrusion": "文本困难负例", "binding_intrusion": "绑定困难负例",
}


def _metric_labels(cutoff):
    return METRICS | {
        f"ndcg{cutoff}": f"nDCG@{cutoff}（已判断结果）",
        f"precision{cutoff}_judged": f"Precision@{cutoff}（已判断结果）",
        f"pool_recall{cutoff}": f"标注池 Recall@{cutoff}",
    }


def _reports(settings):
    output = {}
    for file in settings.results.glob("v2-cuelens-*.json"):
        try:
            report = read_json(file)
            output[report["run_id"]] = report
        except (OSError, KeyError, ValueError):
            continue
    return dict(sorted(output.items(), key=lambda item: item[1].get("finished_at", ""), reverse=True))


def _optimization_reports(settings):
    names = {stage: f"cuelens-opt-{stage}-test.json" for stage in ("e0", "e1", "e2", "e3")}
    names["review"] = "cuelens-opt-human-review/status.json"
    names["human"] = "cuelens-opt-human-review-v2.json"
    documents = {}
    for stage, name in names.items():
        try:
            documents[stage] = read_json(settings.results / name)
        except (OSError, KeyError, ValueError):
            continue
    return documents


def _optimization_overview(settings):
    documents = _optimization_reports(settings)
    report = documents.get("e1")
    st.subheader("最新独立代理评测")
    if report is None:
        st.info("独立代理测试未完成。")
        return
    values = report["summaries"]
    for col, method in zip(st.columns(3), (TEXT, FIXED, FINAL), strict=True):
        col.metric(f"{method} nDCG@3", f"{values[method]['ndcg3']:.3f}")
    delta = report["paired_comparisons"][TEXT]
    st.caption(f"PACO-LVIS · {report['sample_count']} 条独立查询 · {report['config']['candidates']} 个固定查询候选对 · "
               f"ACBR 较纯文字 {delta['wins']} 胜 / {delta['ties']} 平 / {delta['losses']} 负")
    st.caption(f"有 {values[FINAL]['binding_queries']} 条查询含已知绑定负例。ACBR 前三侵入 "
               f"{values[FINAL]['binding_intrusion']:.1%}，纯文字 {values[TEXT]['binding_intrusion']:.1%}。"
               "代理标签表示 PACO 对象与属性是否一致。")
    if human := documents.get("human"):
        st.caption(f"人工初审已导入 {human['query_count']} 条、{human['primary_pairs']} 项。"
                   f"其中 {len(human['comparison_query_ids'])} 条配色题可与冻结排名对照。")


def _opt_metric_table(summary):
    columns = {"ndcg3": "代理 nDCG@3", "precision3_judged": "代理 Precision@3（已判断）",
               "binding_intrusion": "绑定负例前三侵入", "binding_queries": "适用查询", "unknown_rate": "前三未知标签"}
    return pd.DataFrame(summary).T.reindex(columns=list(columns)).rename(columns=columns)


def _opt_download(settings, report, label, filename):
    st.download_button(f"下载 {label} 汇总", json.dumps(report, ensure_ascii=False, indent=2), filename,
                       key=f"cue-opt-{label}-json")
    if per_query := report.get("per_query_file"):
        path = settings.results / per_query
        if path.is_file():
            st.download_button(f"下载 {label} 逐项", path.read_bytes(), path.name, key=f"cue-opt-{label}-rows")


def _opt_cases(settings, report, search, human=None):
    path = settings.results / report["per_query_file"]
    if not path.is_file():
        st.info("逐查询文件待生成。")
        return
    rows = {row["id"]: row for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() for row in [json.loads(line)]}
    metrics = [{
        "查询": row["id"], "目标": row["query"]["target_text"], "维度": row["facet"],
        "Text-only": row["metrics"][TEXT]["ndcg3"], "Fixed Fusion": row["metrics"][FIXED]["ndcg3"],
        "ACBR": row["metrics"][FINAL]["ndcg3"],
    } for row in rows.values()]
    with st.expander("逐查询代理结果"):
        st.dataframe(pd.DataFrame(metrics), hide_index=True, use_container_width=True)
    for label, kind in (("排序改善", "improvement"), ("排序退化", "regression")):
        qid = report["cases"].get(kind)
        if not qid or qid not in rows:
            continue
        case = rows[qid]
        entry = case["query"]
        data = case["metrics"]
        st.markdown(f"**{label} · {qid} · {entry['target_text']}**")
        st.caption(f"代理 nDCG@3 · 纯文字 {data[TEXT]['ndcg3']:.3f} · ACBR {data[FINAL]['ndcg3']:.3f}")
        judged = (human or {}).get("per_query", {}).get(qid, {}).get("comparison")
        if judged and judged[TEXT]["pooled_ndcg_at_3"] is not None:
            st.caption(f"人工 nDCG@3 · 纯文字 {judged[TEXT]['pooled_ndcg_at_3']:.3f}"
                       f" · ACBR {judged[FINAL]['pooled_ndcg_at_3']:.3f}")
        if st.button(f"回放{label}案例", key=f"cue-opt-example-{qid}"):
            shown = (TEXT, IMAGE, FIXED, FINAL, JOINT)
            _open(entry | {
                "gallery_key": report["config"]["gallery"]["key"],
                "note": "此案例使用 PACO 属性级代理标签，区域框来自系统。",
                "report_replay": {"run_id": report["run_id"], "protocol": "属性级代理排序",
                                  "review_protocol": "paco-proxy-fixed", "depth": len(entry["judgments"]),
                                  "rankings": {m: case["rankings"][m][:3] for m in shown}},
            }, search)


def _optimized_experiments(settings, documents, search):
    st.caption("PACO-LVIS 官方划分 · 参数只用独立开发集选择 · 最终测试使用冻结配置")
    if report := documents.get("e0"):
        st.subheader("E0 · 跨类别属性度量")
        table = [{"属性": facet, "方法": method, "三元组": value["count"],
                  "配对准确率": metrics["acc_pair"], "同分对数": metrics["ties"]}
                 for facet, value in report["summaries"].items() for method, metrics in value["methods"].items()]
        st.caption("使用 PACO 标注区域诊断属性距离。配对同分计 0.5。")
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
        _opt_download(settings, report, "E0", "cuelens-opt-e0-test.json")
    if report := documents.get("e1"):
        st.subheader("E1 · 独立共同候选排序")
        st.caption(f"{report['sample_count']} 条查询 · {report['config']['candidates']} 个查询候选对 · "
                   "Unknown 从已判断指标中剔除。绑定负例比例以每查询已知绑定负例为分母。")
        group = st.selectbox("E1 查询分组", ("全部", "配色", "图案 / 纹理"))
        key = {"配色": "color", "图案 / 纹理": "pattern"}.get(group)
        result = report["by_facet"][key] if key else report["summaries"]
        table = _opt_metric_table(result)
        st.plotly_chart(px.bar(table, y="代理 nDCG@3", labels={"index": "方法"}, range_y=[0, 1]),
                        use_container_width=True)
        st.dataframe(table, use_container_width=True)
        st.caption(f"候选标签分布 {report['coverage'][key or 'all']['labels']}")
        _opt_cases(settings, report, search, documents.get("human"))
        _opt_download(settings, report, "E1", "cuelens-opt-e1-test.json")
    if report := documents.get("e2"):
        st.subheader("E2 · 修复、属性特征与同对象绑定")
        st.dataframe(_opt_metric_table(report["summaries"]), use_container_width=True)
        _opt_download(settings, report, "E2", "cuelens-opt-e2-test.json")
    if report := documents.get("e3"):
        st.subheader("E3 · 端到端效率")
        modes = {"legacy": "原版 Joint", "final_cold": "ACBR 冷缓存", "final_warm": "ACBR 暖缓存"}
        table = []
        for mode, caption in modes.items():
            row = report["summaries"][mode]
            stages = row["stages"]
            table.append({"方法": caption, "查询数": row["queries"], "P50 ms": stages["wall_ms"]["p50_ms"],
                          "P95 ms": stages["wall_ms"]["p95_ms"],
                          "重定位 P95 ms": stages.get("redetect_ms", {}).get("p95_ms"),
                          "缓存命中": row["cache_hits"], "缓存请求": row["cache_lookups"]})
        st.caption("HNSW · 每路 30 个候选 · 计时从已解码参考图开始 · 串行预热后测量")
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
        st.caption("历史候选召回只基于人工复核池中已知正例。此轮两版召回候选一致。")
        _opt_download(settings, report, "E3", "cuelens-opt-e3-test.json")
    else:
        st.info("E3 本轮复测未完成。历史效率报告仍可查看。")
    _human_review_results(settings, documents)


def _human_review_results(settings, documents):
    review = documents.get("review")
    report = documents.get("human")
    st.subheader("人工初审")
    if report:
        st.caption(f"已导入 {report['query_count']} 条查询、{report['primary_pairs']} 项。"
                   f"提交独立复审 {report['secondary_pairs']} 项。")
        st.caption(f"冻结排名对照包含 {len(report['comparison_query_ids'])} 条配色题，"
                   f"其中 {report['ndcg_query_count']} 条有正例，可计算 nDCG@3。"
                   f"另 {len(report['excluded_query_ids'])} 条新版纹理题缺少对应的复核前排名，只统计评分。")
        columns = {"pooled_ndcg_at_3": "人工 pooled nDCG@3", "positive_at_3": "前三相关（1 或 2 分）",
                   "strict_at_3": "前三高度匹配（2 分）", "binding_intrusion_at_3": "绑定负例前三侵入"}
        summary = pd.DataFrame.from_dict(report["methods"], orient="index").reindex(
            [TEXT, FIXED, FINAL], columns=list(columns)).rename(columns=columns)
        st.dataframe(summary, use_container_width=True)
        st.caption(f"绑定侵入基于 {report['binding_query_count']} 条有绑定负例的查询。"
                   "本表只衡量共同候选池。")
        facets = {"color": "配色", "pattern": "图案 / 纹理"}
        rows = pd.DataFrame(report["counts_by_facet"]).T.rename(index=facets)
        st.dataframe(rows, use_container_width=True)
        _opt_download(settings, report, "人工初审", "cuelens-opt-human-review-v2.json")
    elif review:
        st.info(f"独立人工验证待完成 · {review['query_count']} 条 · {review['primary_pairs']} 项初审 · "
                f"最多 {review['max_secondary']} 项抽样复审")
    else:
        st.info("独立人工复核未完成。")
    if review:
        root = settings.results / "cuelens-opt-human-review"
        queue = review.get("active_queue", review["queue"])
        for name, label in ((queue, "下载盲审队列 CSV"), ("human_review_instructions.md", "下载盲审规则")):
            path = root / name
            if path.is_file():
                st.download_button(label, path.read_bytes(), name, key=f"cue-opt-{name}")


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
        '<div>目标对象内绑定属性，再调整文字排序</div></div></section>'
    )
    left, right = st.columns(2)
    left.page_link(search, label="进入检索工作台", icon=":material/search:", use_container_width=True)
    right.page_link(experiments, label="查看实验报告", icon=":material/monitoring:", use_container_width=True)
    for case in examples(galleries, settings):
        if st.button(case["label"], key=f"overview-{case['id']}"):
            _open(case, search)
    st.subheader("方法与实现")
    st.write("研究问题是属性特征能否跨品类保留局部视觉元素，以及同对象绑定能否减少错配。")
    for col, (title, body) in zip(st.columns(3), (
        ("多粒度索引", "复用全图 CLIP、区域向量与 FAISS。当前配色重排以色相和明度直方图比较视觉相似度。"),
        ("目标对象绑定", "从同一目标对象提取属性证据，以有界视觉残差调整文字排序。缺可靠证据时回退文字。"),
        ("实验验证", "以独立 PACO 代理标签检验联合排序，现有人工复核用于回归诊断。纹理和综合外观当前保留文字回退。"),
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
    _optimization_overview(settings)
    phase5_views.overview(settings)
    reports = _reports(settings)
    paco = {info["split"] for _, info in galleries if info["dataset"] == "PACO-LVIS"}
    st.caption("PACO 图库 " + ("、".join(sorted(paco)) if paco else "待建")
               + " · 保留历史人工复核固定池")
    quality_report = next((value for value in reports.values() if value["kind"] == "cuelens-quality"), None)
    if quality_report:
        values = quality_report["summaries"]["全部"]["fixed"][JOINT]
        st.subheader("历史人工复核回归")
        cutoff = quality_report["config"].get("metric_k", 10)
        labels = _metric_labels(cutoff)
        ndcg_key = f"ndcg{cutoff}"
        st.caption(f"{quality_report['config']['dataset']} · {quality_report['config']['protocol']} · "
                   f"{quality_report['sample_count']} 条测试查询 · {quality_report['finished_at']}")
        st.write({labels[key]: values[key] for key in (ndcg_key, "joint_rate")})
        differences = list(quality_report[f"paired_{ndcg_key}"].values())
        if differences:
            st.caption(f"相对最强单模态 {quality_report['strongest_single']} · "
                       f"配对 nDCG@{cutoff} 差值 {sum(differences) / len(differences):+.3f}")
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
        configured = os.getenv("VECTO_LEGACY_ARTIFACTS")
        legacy = Path(configured).resolve() if configured else settings.embeddings.parent
        search_page(replace(settings, indexes=legacy / "indexes", embeddings=legacy / "embeddings"))
        return
    galleries = available_galleries(settings.indexes / "cuelens")
    cases = examples(galleries, settings)
    if cases:
        options = {case["label"]: case for case in cases}
        with st.expander("图库案例"):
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
    protocols = list(report["summaries"][group])
    protocol = st.radio("候选协议", protocols, horizontal=True,
                        format_func={"fixed": "共同候选排序", "end_to_end": "端到端召回与排序"}.get)
    cutoff = report["config"].get("metric_k", 10)
    labels = _metric_labels(cutoff)
    ndcg_key = f"ndcg{cutoff}"
    if report["config"].get("review_protocol") == "compact-fixed-pool":
        st.info("小样本 pilot，每条查询在同一组 8 张人工复核候选上比较排序。")
    summary = report["summaries"][group][protocol]
    st.caption(f"{report['groups'][group]} 条查询 · 复核池 {report['pool_size']} 项 · 双人复核 {report['agreement']['double_labeled']} 项")
    if coverage := report.get("positive_coverage", {}).get("test"):
        st.caption(f"测试查询正例数 · 0 个 {coverage['zero']} · 1 个 {coverage['one']} · 多个 {coverage['multiple']}")
    if report["agreement"]["agreement"] is not None:
        st.write(f"双人一致率 {report['agreement']['agreement']:.1%} · Cohen κ {report['agreement']['kappa']}")
    st.subheader("E1 · 多模态互补性")
    keys = [ndcg_key, f"precision{cutoff}_judged", "joint_rate", f"pool_recall{cutoff}"]
    table = pd.DataFrame(summary).T.rename(columns=labels)
    e1 = [method for method in (TEXT, IMAGE, REWRITE, EARLY, LATE, JOINT) if method in table.index]
    st.plotly_chart(px.bar(table.loc[e1], y=[labels[key] for key in keys], barmode="group", labels={"index":"方法"}),
                    use_container_width=True)
    st.subheader("E2 · 区域、属性和绑定消融")
    st.dataframe(table, use_container_width=True)
    difficult = [METRICS[key] for key in ("visual_intrusion", "text_intrusion", "binding_intrusion")]
    if table[difficult].notna().any().any():
        figure = px.bar(table, y=difficult, barmode="group", labels={"index": "方法", "value": f"进入前 {cutoff} 的比例"})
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
        baseline = report["strongest_single"]
        changes = []
        delta_label = f"nDCG@{cutoff} 差值"
        for row in rows:
            scores = row["comparisons"][protocol]["scores"]
            joint, single = scores[JOINT][ndcg_key], scores[baseline][ndcg_key]
            if joint is not None and single is not None:
                changes.append({"查询": row["id"], delta_label: joint - single})
        if changes:
            st.plotly_chart(px.bar(pd.DataFrame(changes), x="查询", y=delta_label,
                                   title=f"Joint 相对 {baseline} 的逐查询变化"), use_container_width=True)
        def describe_query(row):
            query = row["query"]
            scores = row["comparisons"][protocol]["scores"][JOINT]
            metric = scores[ndcg_key]
            display = f"nDCG@{cutoff} {metric:.2f}" if metric is not None else f"nDCG@{cutoff} 未定义"
            return f"{row['id']} · {query['reference_category']} → {query['target_text']} · {display}"

        entry = st.selectbox("代表性查询", rows, format_func=describe_query)
        rankings = entry["comparisons"][protocol]["rankings"]
        indexed = next((path for path, info in available_galleries(settings.indexes / "cuelens")
                        if info["key"] == report["config"]["gallery"]["key"]), None)
        if indexed is not None:
            gallery = Gallery.load(indexed, None)
            photos = {photo.id: photo for photo in gallery.photos}
            query = entry["query"]
            left, right = st.columns(2)
            left.image(crop(decode_image(gallery.raw(photos[query["reference_id"]])), query["bbox"]),
                       caption="参考区域", width=280)
            results = rankings[JOINT]
            if results:
                hit = results[0]
                judged = query["judgments"].get(hit["image_id"], {})
                right.image(gallery.raw(photos[hit["image_id"]]),
                            caption=f"Joint 第一名 · 人工相关度 {judged.get('grade', '未复核')}", width=280)
        st.dataframe(pd.DataFrame([
            {"模式": method, "排名": rank, "图片": hit["image_id"], "区域": hit["object_box"],
             "分数": hit["score"], "状态": hit["status"], "人工标注": entry["query"]["judgments"].get(hit["image_id"])}
            for method, hits in rankings.items() for rank, hit in enumerate(hits[:3], 1)
        ]), hide_index=True, use_container_width=True)
        if st.button("在工作台查看报告中的区域证据", disabled=indexed is None):
            _open(entry["query"] | {"gallery_key": report["config"]["gallery"]["key"],
                                    "report_replay": {"run_id": report["run_id"], "protocol": protocol,
                                                      "depth": report["config"]["depth"], "rankings": rankings,
                                                      "review_protocol": report["config"].get("review_protocol")}}, search)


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
        memory = pd.DataFrame([row for row in report["summaries"] if row["group"] == "memory" and row["space"] == space])
        if not memory.empty:
            st.caption("完整图库索引的 RSS 增量来自独立加载进程。")
            st.dataframe(memory[["algorithm", "rss_bytes", "bytes"]], hide_index=True, use_container_width=True)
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
    documents = _optimization_reports(settings)
    categories = ("Phase 5 试点", "轻量优化", "历史报告") if phase5_views.report(settings, "data_audit.json") else ("轻量优化", "历史报告")
    selected = st.radio("CueLens 评测", categories, horizontal=True)
    if selected == "Phase 5 试点":
        phase5_views.experiments(settings, search, _open)
        return
    if selected == "轻量优化":
        if documents:
            _optimized_experiments(settings, documents, search)
        else:
            st.info("轻量优化报告未完成。")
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
    dataset = st.selectbox("数据集", sorted(by_dataset, key=lambda name: (name != "PACO-LVIS", name)))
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
