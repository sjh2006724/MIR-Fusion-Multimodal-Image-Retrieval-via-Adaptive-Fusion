"""Explore cached gallery structure and overlay real retrieval traces."""

from collections import Counter, defaultdict
from math import log

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from atlas.structure import atlas_revision, load_atlas
from evaluation.grounded import read_rows
from retrieval.bm25 import tokenize
from utils.cache import Embeddings, available_caches, read_json
from utils.data_loader import thumbnail
from web.adaptive_views import images_for
from web.common import page_heading

STOP = frozenset("the a an to of in is are on with and at for by from as one their his her two some wearing standing".split())


def community_names(records, labels):
    terms = defaultdict(Counter)
    for record, label in zip(records, labels, strict=True):
        terms[int(label)].update(word for caption in record.captions for word in tokenize(caption)
                                 if len(word) > 2 and word not in STOP)
    frequency = Counter(word for counts in terms.values() for word in counts)
    return {label: ", ".join(sorted(counts, key=lambda term: (-counts[term] * log(1 + len(terms) / frequency[term]), term))[:3])
            for label, counts in terms.items()}


@st.cache_resource(show_spinner=False, max_entries=3)
def atlas_data(index_root, path, revision):
    del revision  # Invalidate the Streamlit resource when the cache changes on disk.
    bundle = Embeddings.load(path)
    atlas = load_atlas(index_root, bundle)
    names = community_names(bundle.records, atlas.community) if atlas else {}
    return bundle, atlas, names


def _trace_sources(settings, gallery):
    sources, statistics = {}, []
    live = st.session_state.get("vecto-trace")
    if live and live["trace"]["gallery_id"] == gallery:
        label = "最近回放" if live.get("replay") else "最近查询"
        sources[f"{label} · {live['trace']['query']}"] = live
    for path in sorted(settings.results.glob("v2-*.json")):
        report = read_json(path)
        if report.get("kind") not in ("grounded", "router-eval"):
            continue
        if report["config"]["gallery"]["key"] != gallery:
            continue
        diagnostics = report.get("community_diagnostics", [])
        statistics.extend({"run_id": report["run_id"], **row} for row in diagnostics)
        if report["kind"] == "grounded":
            _, rows = read_rows(path)
            sources.update({f"回放 · {report['run_id']} · {row['query']}": row["result"] for row in rows})
    return sources, statistics


def _overlays(fig, atlas, selected, lookup):
    if not selected:
        return
    for name, items, color, symbol in (
        ("初召回", selected["trace"]["baseline"], "#254565", "diamond-open"),
        ("最终结果", selected["items"], "#d03f69", "diamond"),
    ):
        rows = [lookup[item["image_id"]] for item in items if item["image_id"] in lookup]
        if not rows:
            continue
        points = atlas.xy[rows]
        fig.add_trace(go.Scattergl(x=points[:, 0], y=points[:, 1], mode="markers", name=name,
            customdata=atlas.image_ids[rows], marker=dict(color=color, symbol=symbol, size=10),
            hovertemplate="%{customdata}<extra>" + name + "</extra>"))
        center = np.average(points, axis=0, weights=1 / (1 + np.arange(len(points))))
        fig.add_trace(go.Scattergl(x=[center[0]], y=[center[1]], mode="markers", name=f"{name}候选中心",
                                   marker=dict(color=color, symbol="x", size=15), hoverinfo="name"))


def atlas_page(settings):
    page_heading("Semantic Atlas", "视觉语义图谱", "探索高维近邻社区，查看检索前后的候选分布。")
    galleries = [info for info in available_caches(settings)
                 if any((settings.indexes / info["key"]).glob("atlas-v*-*.npz"))]
    if not galleries:
        st.info("当前没有图谱缓存。")
        st.code("python -m atlas.build --profile smoke")
        return
    live = st.session_state.get("vecto-trace")
    active = live["trace"]["gallery_id"] if live else None
    idx = next((i for i, info in enumerate(galleries) if info["key"] == active), 0)
    selected = st.selectbox("图谱图库", galleries, index=idx, format_func=lambda g: f"{g['split']} · {g['count']:,} 张")
    gallery = selected["key"]
    bundle, atlas, names = atlas_data(settings.indexes, settings.embeddings / gallery, atlas_revision(settings.indexes, gallery))
    if atlas is None:
        st.warning("没有兼容的图谱缓存。")
        return
    lookup = {identity: i for i, identity in enumerate(atlas.image_ids)}
    traces, diagnostics = _trace_sources(settings, gallery)
    left, right = st.columns([1, 2])
    communities = sorted(set(map(int, atlas.community)))
    community = left.selectbox("社区筛选", [None, *communities], format_func=lambda c: "全部" if c is None else f"{c} · {names[c]}")
    trace_key = right.selectbox("查询轨迹", [None, *traces], index=int(bool(traces)), format_func=lambda key: key or "无")
    trace = traces.get(trace_key)
    default_rows = np.flatnonzero(atlas.representative & ((atlas.community == community) if community is not None else True))
    default = (trace["items"][0]["image_id"] if trace and trace["items"] else atlas.image_ids[default_rows[0]])
    state_key = f"atlas-focus-{gallery}"
    focus_id = st.session_state.get(state_key, default)
    inspect_id = st.text_input("定位图片 ID", value=focus_id, key=f"atlas-id-{gallery}-{focus_id}")
    if inspect_id not in lookup:
        st.caption("该 ID 不在当前图库。")
    focus = lookup.get(inspect_id, lookup[default])
    fig = go.Figure()
    for cluster in communities:
        if community is not None and cluster != community:
            continue
        rows = np.flatnonzero(atlas.community == cluster)
        fig.add_trace(go.Scattergl(x=atlas.xy[rows, 0], y=atlas.xy[rows, 1], mode="markers", name=str(cluster),
                                  customdata=atlas.image_ids[rows], marker=dict(size=5, opacity=.58),
                                  hovertemplate="%{customdata}<extra>社区 " + str(cluster) + "</extra>"))
    _overlays(fig, atlas, trace, lookup)
    edges_x, edges_y = [], []
    for row in atlas.neighbors[focus]:
        edges_x.extend([float(atlas.xy[focus, 0]), float(atlas.xy[row, 0]), None])
        edges_y.extend([float(atlas.xy[focus, 1]), float(atlas.xy[row, 1]), None])
    fig.add_trace(go.Scattergl(x=edges_x, y=edges_y, mode="lines", name="选中图的高维近邻", hoverinfo="skip",
                              line=dict(width=1, color="rgba(14,92,105,0.32)")))
    fig.update_layout(height=540, clickmode="event+select", margin=dict(t=10, b=10, l=0, r=0),
                      xaxis_title=f"{atlas.layout_method} 1", yaxis_title=f"{atlas.layout_method} 2")
    event = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points", key=f"atlas-plot-{gallery}")
    if event.selection.points and (point := event.selection.points[-1].get("customdata")) in lookup:
        if point != st.session_state.get(state_key):
            st.session_state[state_key] = point
            st.rerun()
    main, aside = st.columns([1, 2])
    record = bundle.records[focus]
    main.image(thumbnail(images_for(settings.data, (record,))[record.id]), caption=record.id, use_container_width=True)
    with aside:
        st.write(f"**社区 {atlas.community[focus]}** · {names[int(atlas.community[focus])]}")
        st.write(f"局部密度 {atlas.density[focus]:.3f}　跨社区邻居比例 {atlas.boundary[focus]:.3f}")
        st.caption(f"{atlas.community_method} · k={atlas.k} · {atlas.layout_method} 用于展示。主题词来自演示图库的人工描述。")
        if trace:
            st.json({"path": trace["trace"]["applied_action"], "timing_ms": trace["timing"]["total_ms"],
                     "features": trace["trace"]["features"], "model_evidence": trace["trace"]["evidence_states"]}, expanded=False)
    if diagnostics:
        st.subheader("社区诊断")
        st.caption("配对结果按目标社区聚合。模型约束证据按候选社区聚合。样本少时请查看支持数。")
        st.dataframe([row for row in diagnostics if community is None or row["community_id"] == community], hide_index=True)
