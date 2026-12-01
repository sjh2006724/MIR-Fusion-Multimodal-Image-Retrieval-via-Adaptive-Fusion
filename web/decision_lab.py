"""Walk through the frozen MIR-Fusion ranking decision for a query."""

import numpy as np
import streamlit as st

from cuelens.cir_bpl.data import Scores
from cuelens.comir.decision_lab import REPORTS
from cuelens.comir.runtime import explain, frozen_policy
from web.cir_experiments import demo_data, photo
from .comir_common import CATEGORIES, heading, numpy_file, query_for, read

REASONS = {
    "negative_risk": "预测负收益概率达到风险上限",
    "utility_below_floor": "预计收益未超过门槛",
    "preference_below_floor": "预测偏好未超过门槛",
}
DEMO_CASES = {
    "有候选通过提升门槛 · shirt-val-1377": "shirt-val-1377",
    "无候选通过提升门槛 · dress-val-1230": "dress-val-1230",
}


@st.cache_resource(show_spinner=False)
def policy_cache():
    return frozen_policy()


@st.cache_resource(show_spinner=False,max_entries=1)
def scores_cache(settings):
    return Scores(settings)


@st.cache_data(show_spinner=False,max_entries=20)
def scores_for(settings, query, role):
    return scores_cache(settings)(query,role)


def case_controls(settings, catalog):
    cases = catalog["cases"]
    choice = st.selectbox("决策示例", list(DEMO_CASES), key="lab-demo-case")
    case_id = DEMO_CASES[choice]
    row = cases[case_id]
    q = query_for(row)
    path = REPORTS/"scores"/f"{case_id}.npz"
    if path.is_file():
        blob = {**numpy_file(path),"query":q}
    else:
        try:
            ids,csm,qwen = scores_for(settings,q,row["role"])
            blob = {"ids":ids,"csm":csm,"qwen":qwen,"query":q}
        except (OSError, ValueError, KeyError) as exc:
            st.info(f"该查询的双路分数缓存不可读取。可切换到随代码发布的回放案例。{exc}")
            return row,None
    return row,blob


def query_card(data, row, blob):
    query = blob["query"]
    left, middle, right = st.columns([1, 3, 1], gap="medium")
    with left:
        if blob.get("uploaded_image") is not None:
            st.image(blob["uploaded_image"], caption="参考图", width=160)
        else:
            st.html(f'<div style="max-width: 160px">{photo(data, query.reference_id, "参考图")}</div>')
    with middle:
        st.caption(f"{CATEGORIES[query.category]} · {query.id}")
        st.markdown("**修改指令**")
        st.text(query.edit)
    with right:
        if row:
            st.html(f'<div style="max-width: 160px">{photo(data, row["target"], "官方目标 · 仅用于评价")}</div>')
        else:
            st.caption("工作台查询没有官方目标。")


def show_decision(records, policy):
    st.subheader("候选决策")
    st.caption("先融合 CSMCIR 和 Qwen 的检索分数，再由 BPL 评估候选能否进入 Top-10 或 Top-50。")
    if not records:
        st.info("当前查询没有可评估的提升动作。")
        return

    selected = next((record for record in records if record["selected"]), None)
    candidate = selected or max(records, key=lambda record: record["utility"])
    move = f"{candidate['id']} · 第 {candidate['before']} → {candidate['boundary']} 名"
    if selected:
        st.success(f"执行提升 · {move}")
    else:
        st.info("没有动作通过门控，保留融合排序。")
        st.markdown(f"**最高预计收益动作** · {move}（{REASONS[candidate['reason']]}）")

    utility, risk = policy[-2:]
    st.caption(f"评估 {len(records)} 个动作 · 候选原始排名 CSMCIR #{candidate['csm_rank']}、"
               f"Qwen #{candidate['qwen_rank']}。")
    st.caption(f"预计收益 {candidate['utility']:+.4f}（须大于 {utility:.4f}）"
               + (f" · 负收益概率 {candidate['probability_negative']:.1%}（须低于 {risk:.1%}）"
                  if "probability_negative" in candidate else ""))


def show_result(ids, before, after, chosen, target):
    st.subheader("排序结果")
    if chosen:
        start = max(0, chosen.boundary - 3)
        st.caption(f"对比 Top-{chosen.boundary} 边界附近的排序。受提升影响的候选依次顺延。")
    else:
        start = 0
        st.caption("前五名在 BPL 决策后保持原序。")

    st.table([
        {"名次": position + 1, "融合排序": str(ids[before[position]]),
         "MIR-Fusion": str(ids[after[position]])}
        for position in range(start, min(start + 5, len(before)))
    ])

    if target:
        matches = np.flatnonzero(ids == target)
        if len(matches):
            index = matches[0]
            previous = int(np.flatnonzero(before == index)[0]) + 1
            current = int(np.flatnonzero(after == index)[0]) + 1
            st.caption(f"官方目标 · 第 {previous} → {current} 名")


def lab(settings, *, embedded=False):
    if not embedded:
        heading("Ranking Decision Lab", "跨模型融合与排序决策实验室")
    path = REPORTS / "catalog.json"
    if not path.is_file():
        st.info("实验室回放清单待生成。运行 python -m cuelens.comir.decision_lab。")
        return

    st.caption("先将 CSMCIR 与 Qwen 排名融合，再由 BPL 评估边界候选。只有预计收益超过阈值、且负收益风险低于阈值时，才将候选提升。以下两个案例使用同一冻结策略。")
    st.subheader("查询输入")
    row, blob = case_controls(settings, read(path))
    if blob is None:
        return
    query_card(demo_data(settings), row, blob)

    policy = policy_cache()
    ctx, result, chosen, records, _ = explain(blob["query"], blob["ids"], blob["csm"], blob["qwen"], policy)
    show_decision(records, policy)
    show_result(blob["ids"], ctx.ranking(policy[2]), result, chosen, row["target"] if row else None)
