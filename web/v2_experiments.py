"""Versioned reports, recorded replay and a blinded annotation queue."""

import csv
import io
import json

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from evaluation.annotations import STATES, constraint_descriptions, read_judgments
from evaluation.grounded import read_rows
from utils.cache import Embeddings, read_json
from web.adaptive_views import images_for, show_adaptive
from web.common import page_heading


def catalog(settings):
    reports = {}
    for path in sorted(settings.results.glob("*.json")):
        try:
            report = read_json(path)
        except (OSError, ValueError):
            continue
        if report.get("schema_version") == 2:
            reports[path] = report
    return reports


def _table_methods(methods):
    return [{"方法": name, "R@1": row["r1"], "R@5": row["r5"], "R@10": row["r10"],
             "MRR": row["mrr"], "MedR": row["medr"], "平均 ms": row["timing"].get("mean_ms"),
             "P95 ms": row["timing"].get("p95_ms")} for name, row in methods.items()]


def _table_export(rows, run_id):
    if not rows:
        return
    st.dataframe(rows, hide_index=True)
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    st.download_button("下载当前表格 CSV", data.getvalue(), file_name=f"{run_id}.csv", mime="text/csv")


def _base(path, report):
    splits = list(report["summaries"])
    split = st.radio("评测划分", splits, horizontal=True, index=splits.index("test") if "test" in splits else 0)
    summary = report["summaries"][split]
    st.write(f"{summary['sample_count']:,} 条查询 · {summary.get('image_count', 0):,} 张图 · {summary['failure_count']} 条失败")
    _table_export(_table_methods(summary["methods"]), f"{report['run_id']}-{split}")
    with st.expander("候选召回与配对 Bootstrap"):
        st.json({"candidate_ceiling": summary.get("candidate_coverage"), "methods": {
            name: {"paired_ci": row["paired_ci"], "changes": row["changes"]} for name, row in summary["methods"].items()},
            "caption_exclusions": report["corpus"][split]}, expanded=False)
    if "Hybrid" not in summary["methods"]:
        return
    case = st.radio("配对案例", ["改善", "退化"], horizontal=True)
    _, rows = read_rows(path)
    change = []
    for row in rows:
        if row["split"] != split or "ranks" not in row:
            continue
        clip, hybrid = [row["ranks"][method] for method in ("CLIP", "Hybrid")]
        if (case == "改善" and 0 < hybrid <= 10 < clip) or (case == "退化" and 0 < clip <= 10 < hybrid):
            change.append(row)
    if change:
        picked = min(change, key=lambda row: row["id"])
        st.caption(f"从 {len(change)} 条跨越 Top-10 的查询中选择 ID 最小的一条。")
        st.write(picked["query"])
        st.json({"id": picked["id"], "ranks": picked["ranks"], "top10": picked["top10"]}, expanded=False)
    else:
        st.info("本报告在该划分没有此类跨越 Top-10 的查询。")


def _ann(report):
    size = st.selectbox("图库规模", sorted(set(row["size"] for row in report["rows"])))
    metric = st.radio("横轴", ["索引查询 ms", "序列化 MB"], horizontal=True)
    points = [{"算法": row["algorithm"], "索引查询 ms": row["timing"]["mean_ms"],
               "序列化 MB": row["storage_bytes"] / 1e6, "ANN R@10": row["ann_r10"],
               "配对 R@10": row["task_r10"], "参数": str(row["options"]), "构建 ms": row["build_ms"],
               "在线均值 ms": row.get("online_timing", {}).get("total", {}).get("mean_ms")}
              for row in report["rows"] if row["size"] == size and "skipped" not in row]
    fig = px.scatter(points, x=metric, y="ANN R@10", color="算法", hover_data=["参数", "配对 R@10"])
    frontier, best = [], -1
    for point in sorted(points, key=lambda p: (p[metric], -p["ANN R@10"])):
        if point["ANN R@10"] > best:
            frontier.append(point)
            best = point["ANN R@10"]
    if frontier:
        fig.add_trace(go.Scatter(x=[p[metric] for p in frontier], y=[p["ANN R@10"] for p in frontier],
                                 mode="lines", name="Pareto", line=dict(dash="dash", color="#192b3b")))
    st.plotly_chart(fig, use_container_width=True)
    _table_export(points, f"{report['run_id']}-{size}")


def _router(report):
    _table_export(_table_methods(report["methods"]), report["run_id"])
    points = [{"方法": label, "MRR": row["mrr"], "实测平均 ms": row["timing"]["mean_ms"], "P95 ms": row["timing"]["p95_ms"],
               "调度": str(row["calls"])} for label, row in report["methods"].items()]
    st.plotly_chart(px.scatter(points, x="实测平均 ms", y="MRR", hover_name="方法", hover_data=["P95 ms", "调度"]),
                    use_container_width=True)
    with st.expander("Base+D 相对 Base 的配对消融"):
        st.json(report["ablation"], expanded=False)


def _annotation(settings, bundle, report, queue_path):
    with queue_path.open(encoding="utf-8-sig", newline="") as stream:
        queue = list(csv.DictReader(stream))
    run_id = report["run_id"]
    state_key = f"labels-{run_id}"
    labels = st.session_state.setdefault(state_key, {})
    query_text = {row["query_id"]: row["query"] for row in queue}
    allowed = {(row["query_id"], row["image_id"]) for row in queue}
    imported = st.file_uploader("继续先前的标注 CSV", type="csv", key=f"annotation-import-{run_id}")
    if imported is not None and st.button("合并 CSV 标注", key=f"annotation-merge-{run_id}"):
        try:
            labels, skipped = read_judgments(io.StringIO(imported.getvalue().decode("utf-8-sig")),
                                             query_text, allowed, allow_unmatched=True, existing=labels)
            st.session_state[state_key] = labels
            st.success(f"已合并。当前候选池之外的已填写行有 {skipped} 条。")
        except ValueError as exc:
            st.error(str(exc))
    complete_pairs = sum(label["grade"] is not None for label in labels.values())
    st.write(f"已评相关性 {complete_pairs} / {len(queue)} 对")
    pending = st.checkbox("仅看尚未评相关性的候选", key=f"annotation-pending-{run_id}")
    available = [row for row in queue if not pending or labels.get((row["query_id"], row["image_id"]), {}).get("grade") is None]
    ids = list(dict.fromkeys(row["query_id"] for row in available))
    if not ids:
        st.info("当前筛选下没有待评候选。")
        _export_annotations(queue, labels, run_id)
        return
    chosen = st.selectbox("标注查询", ids)
    candidates = {row["image_id"]: row for row in available if row["query_id"] == chosen}
    image_id = st.selectbox("标注图片 ID", list(candidates))
    row = candidates[image_id]
    records = {rec.id: rec for rec in bundle.records}
    batch = (records[image_id],)
    left, right = st.columns([1.2, 1])
    left.image(images_for(settings.data, batch)[image_id], use_container_width=True)
    with right:
        st.write(row["query"])
        st.caption("0 不相关 · 1 部分相关 · 2 满足查询。逐项判断依据为画面内容。")
        key = (chosen, image_id)
        existing = labels.get(key, {})
        descriptions = constraint_descriptions(row["query"])
        with st.form(f"mark-{run_id}-{chosen}-{image_id}"):
            grades = (None, 0, 1, 2)
            grade = st.selectbox("整体相关性", grades, index=grades.index(existing.get("grade")),
                                 format_func=lambda value: "待标注" if value is None else str(value))
            states = {}
            options = ("", *STATES)
            for constraint in json.loads(row["constraint_ids"]):
                state = st.selectbox(f"{constraint} · {descriptions[constraint]}", options,
                                     index=options.index(existing.get("states", {}).get(constraint, "")))
                if state:
                    states[constraint] = state
            notes = st.text_input("备注", existing.get("notes", ""))
            if st.form_submit_button("保留标注"):
                labels[key] = {"grade": grade, "states": states, "notes": notes}
                st.rerun()
    _export_annotations(queue, labels, run_id)


def _export_annotations(queue, labels, run_id):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(queue[0]))
    writer.writeheader()
    for record in queue:
        entry = labels.get((record["query_id"], record["image_id"]))
        if entry:
            record = record | {"grade": entry["grade"], "constraint_states": json.dumps(entry["states"]), "notes": entry["notes"]}
        writer.writerow(record)
    st.download_button("导出标注 CSV", data.getvalue().encode("utf-8-sig"), file_name=f"judgments-{run_id}.csv", mime="text/csv")


def _grounded(settings, path, report):
    cache = settings.embeddings / report["config"]["gallery"]["key"]
    if not cache.is_dir():
        st.info("当前工作区缺少该实验的图库缓存。")
        return
    bundle = Embeddings.load(cache)
    if report["config"].get("queue_only"):
        st.info("冻结候选池。视觉验证可以在 Grounded 运行报告中回放。")
    blind_first = report["config"].get("profile") == "full"
    mode = st.radio("查看内容", ("证据回放", "人工标注", "社区证据诊断"), index=int(blind_first),
                    horizontal=True, key=f"ground-view-{report['run_id']}")
    queue_path = path.with_name(report["annotation_queue"])
    if mode == "人工标注":
        _annotation(settings, bundle, report, queue_path)
    elif mode == "社区证据诊断":
        st.caption("下表为检测与验证模块的输出计数，人工相关性标注待补。")
        st.dataframe(report["community_diagnostics"], hide_index=True)
        st.json(report["per_action_timing"], expanded=False)
        st.download_button("下载原始标注队列", queue_path.read_bytes(), file_name=queue_path.name, mime="text/csv")
    else:
        _, rows = read_rows(path)
        by_id = {row["id"]: row for row in rows}
        chosen = st.selectbox("回放查询", list(by_id), format_func=lambda key: f"{key} · {by_id[key]['query']}")
        show_adaptive(settings, bundle, by_id[chosen]["result"], replay=True)


def _dimensions(report):
    config = report["config"]
    galleries = config.get("galleries", [config.get("gallery")])
    galleries = [gallery for gallery in galleries if isinstance(gallery, dict)]
    sizes = set(config.get("sizes", [])) or {gallery["count"] for gallery in galleries if "count" in gallery}
    models = {gallery["model"]["model"] for gallery in galleries if "model" in gallery}
    for field in ("models", "blip"):
        configured = config.get(field)
        if isinstance(configured, (list, tuple)) and configured:
            models.add(configured[0])
    for entry in (report.get("detector"), config.get("model"), {"source": config.get("source")}):
        if isinstance(entry, dict) and entry.get("source"):
            models.add(entry["source"])
    device = report.get("device")
    hardware = {str(report["environment"]["cpu"])}
    if isinstance(device, dict):
        hardware.update(str(value) for value in device.values() if value)
    elif device:
        hardware.add(str(device))
    return sizes, models, hardware


def v2_experiments(settings):
    page_heading("Benchmarks", "2.0 实验与回放", "查看真实运行报告、视觉证据与待标注候选。")
    reports = catalog(settings)
    if not reports:
        st.info("当前没有 2.0 运行报告。")
        return
    display = {"base": "图文配对", "ann": "ANN 多规模", "near": "近重复", "atlas": "语义图谱",
               "grounded": "约束与标注", "router-eval": "自适应路由", "entities": "短语定位",
               "captions": "自动描述缓存", "constraints": "人工约束评测", "ground-calibration": "否定阈值校准",
               "blip-offline-scores": "BLIP 离线配对"}
    kinds = sorted({report["kind"] for report in reports.values()})
    layout = st.columns(2)
    kind = layout[0].selectbox("实验类型", kinds, format_func=lambda key: display.get(key, key))
    candidates = [path for path, report in reports.items() if report["kind"] == kind]
    protocols = sorted({reports[path].get("protocol", reports[path]["config"].get("protocol", "—")) for path in candidates})
    if len(protocols) > 1:
        protocol = layout[1].selectbox("数据协议", protocols)
        candidates = [path for path in candidates if reports[path].get("protocol", reports[path]["config"].get("protocol", "—")) == protocol]
    dimensions = {path: _dimensions(reports[path]) for path in candidates}
    with st.expander("报告筛选"):
        filters = st.columns(3)
        labels = ("报告图库规模", "报告模型", "报告硬件")
        selected = [column.selectbox(label, [None, *sorted(set().union(*(v[i] for v in dimensions.values())))],
                                     format_func=lambda value: "全部" if value is None else str(value), key=f"{kind}-filter-{i}")
                    for i, (column, label) in enumerate(zip(filters, labels, strict=True))]
        candidates = [path for path in candidates if all(value is None or value in dimensions[path][i]
                                                          for i, value in enumerate(selected))]
    if not candidates:
        st.info("没有匹配筛选条件的报告。")
        return
    if kind == "grounded":
        candidates.sort(key=lambda p: bool(reports[p]["config"].get("queue_only")))
    path = st.selectbox("运行报告", candidates, format_func=lambda p: p.stem)
    report = reports[path]
    st.caption(f"{report['finished_at']} · schema {report['schema_version']} · {report['timing_boundary']}")
    if kind == "base":
        _base(path, report)
    elif kind == "ann":
        _ann(report)
    elif kind == "router-eval":
        _router(report)
    elif kind == "grounded":
        _grounded(settings, path, report)
    elif kind == "near":
        _table_export([row | {"扰动": name} for name, methods in report["summaries"].items() for row in _table_methods(methods)], report["run_id"])
    else:
        st.json({key: value for key, value in report.items() if key not in ("environment", "config")}, expanded=False)
    with st.expander("配置、环境、数据版本"):
        st.json({"config": report["config"], "environment": report["environment"]}, expanded=False)
    st.download_button("下载运行 JSON", path.read_bytes(), file_name=path.name, mime="application/json")
    if st.checkbox("准备逐条结果下载"):
        rows = path.with_name(report["per_query_file"])
        st.download_button("下载逐条结果 JSONL", rows.read_bytes(), file_name=rows.name, mime="application/jsonl")
    st.caption("历史 schema 1 报告可在性能对比及实验分析页面查看。")
