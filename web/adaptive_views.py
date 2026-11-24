"""Search comparison and per-candidate visual evidence."""

import json
from dataclasses import asdict

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from evaluation.runs import json_text
from utils.data_loader import decode_image, fetch_images, thumbnail

MODES = ("Adaptive", "Grounded")
BUDGETS = {"Fast": 100, "Balanced": 6000, "Quality": 11500}
STATE_COLOR = {"SATISFIED": "#08917d", "VIOLATED": "#d23d58", "UNKNOWN": "#e59127"}


@st.cache_data(show_spinner=False, max_entries=80)
def images_for(data, records):
    return fetch_images(data, list(records))


def _choose_candidate(key, identity):
    st.session_state[key] = identity


def _gallery(label, items, records, data, inspector_key=None):
    st.subheader(label)
    known = tuple(records[item["image_id"]] for item in items)
    images = images_for(data, known)
    for i in range(0, len(items), 3):
        for column, item in zip(st.columns(3), items[i:i+3]):
            image = item["image_id"]
            before = item["base_rank"]
            caption = f"#{item['rank']}  {records[image].filename}"
            if inspector_key:
                caption += f" · 原 #{before}" if before else " · 补召回"
            column.image(thumbnail(images[image], (320, 215)), caption=caption, use_container_width=True)
            if inspector_key and item["evidence"]:
                column.button("查看证据", key=f"{inspector_key}-{image}", on_click=_choose_candidate,
                              args=(inspector_key, image))


def evidence_inspector(result, records, data, key):
    items = {item["image_id"]: item for item in result["items"] + result["trace"]["evidence_candidates"]}
    if not items:
        return
    st.subheader("证据检查")

    def label(identity):
        item = items[identity]
        violated = sum(e["state"] == "VIOLATED" for e in item["evidence"] or [])
        return f"#{item['rank']} · {records[identity].filename}" + (f" · {violated} 项模型判为违反" if violated else "")

    identity = st.selectbox("结果或被降权候选", list(items), format_func=label, key=key)
    item = items[identity]
    if item["evidence"] is None:
        st.info("未验证视觉约束。")
        return
    st.caption(f"初召回名次 {item['base_rank'] or '未进入初始候选'} → 最终名次 {item['rank']}　社区 {item['community_id']}")
    left, right = st.columns([1.6, 1])
    with right:
        states = item["evidence"]
        chosen = st.selectbox("高亮约束", ["全部", *[e["id"] for e in states]])
        show = st.checkbox("显示边界框", value=True)
        for e in states:
            with st.expander(f"{e['id']} · {e['state']}", expanded=e["id"] == chosen):
                st.write(e["reason"])
                st.json({"method": e["method"], "score": e["score"], "boxes (normalized xyxy)": e["boxes"]})
        st.json(item["score_terms"], expanded=True)
    with left:
        image = decode_image(images_for(data, (records[identity],))[identity])
        image.thumbnail((900, 700))
        fig = go.Figure(go.Image(z=np.asarray(image)))
        if show:
            for e in states:
                if chosen != "全部" and e["id"] != chosen:
                    continue
                for box in e["boxes"]:
                    x0, y0, x1, y1 = box["xyxy"]
                    color = STATE_COLOR[e["state"]]
                    fig.add_shape(type="rect", x0=x0*image.width, x1=x1*image.width,
                                  y0=y0*image.height, y1=y1*image.height, line={"color": color, "width": 3})
                    fig.add_annotation(x=x0*image.width, y=y0*image.height, text=f"{box['label']} {box['score']:.2f}",
                                       showarrow=False, bgcolor=color, font_color="white", xanchor="left", yanchor="top")
        fig.update_layout(height=465, margin=dict(l=0, r=0, t=0, b=0), xaxis_visible=False, yaxis_visible=False)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("框为检测器输出，框内数字为检测分数。UNKNOWN 表示证据不足。")


def show_adaptive(settings, bundle, result, *, replay=False):
    if not isinstance(result, dict):
        result = asdict(result)
    trace = result["trace"]
    st.session_state["vecto-trace"] = result | {"replay": replay}
    records = {record.id: record for record in bundle.records}
    if replay:
        st.info("离线回放。下方耗时来自原始运行。")
    if trace["fallback"]:
        st.warning(f"已返回初召回结果。{trace['fallback']}")
    elif result["status"] == "unconfirmed":
        st.info("当前候选中未能确认满足全部必需条件。可以查看各项证据。")
    summary = st.columns(4)
    summary[0].metric("实际路径", trace["applied_action"])
    summary[1].metric("实测耗时", f"{result['timing']['total_ms']:.0f} ms",
                      help="统计检索管线。前置资源准备与页面渲染单独计。")
    summary[2].metric("预计耗时", f"{trace['predicted_cost_ms'][trace['chosen_action']]:.0f} ms")
    summary[3].metric("重排候选", trace["candidate_counts"]["reranked"])
    if trace["query_spec"]["unsupported"]:
        st.caption("解析范围外 · " + "、".join(trace["query_spec"]["unsupported"]))
    with st.expander("执行轨迹", expanded=True):
        left, right = st.columns(2)
        with left:
            st.write((trace["decision"] or {}).get("reason", "固定动作"))
            st.json({"features": trace["features"], "decision": trace["decision"],
                     "positive_query": trace["positive_query"], "new_candidates": trace["new_candidates"]}, expanded=1)
        with right:
            st.json({"stages": trace["stages"], "timing_ms": result["timing"], "candidate_counts": trace["candidate_counts"],
                     "cache_hits": trace["ground_cache_hits"], "atlas": trace["structure"]}, expanded=1)
        if trace["structure"] is None:
            st.caption("该图库尚无 Atlas 缓存。当前路由使用已观测的查询和初召回特征。")
    first, second = st.tabs(["最终结果", "初召回对照"])
    inspector_key = f"inspect-{trace['run_id']}"
    with first:
        _gallery("最终排名", result["items"], records, settings.data, inspector_key=inspector_key)
    with second:
        _gallery("初召回排名", trace["baseline"], records, settings.data)
    evidence_inspector(result, records, settings.data, inspector_key)
    st.download_button("下载检索轨迹", json_text(result), file_name=f"trace-{trace['query_id']}.json", mime="application/json")


def latest_policy(root, gallery, atlas):
    if atlas is None:
        return None
    for path in sorted(root.glob("v2-router-policy*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            config = report["config"]
            if (report["kind"] == "router-policy" and config["gallery"] == gallery and config["protocol"] == "image-only"
                    and config["atlas"]["k"] == atlas.k and config["atlas"]["seed"] == atlas.seed
                    and config["atlas"]["method"] == atlas.community_method):
                return report
        except (OSError, ValueError, KeyError):
            continue
    return None
