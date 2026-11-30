"""MIR-Fusion refinement from a selected Studio result."""

import streamlit as st

from cuelens.comir.experimental_inputs import Reference
from cuelens.comir.visual_journey import search_round
from web.cir_experiments import photo

from .comir_common import CATEGORIES, REFINEMENT, engine, remember_live_query
from .comir_experimental import SEARCH_ERRORS, show_reference

STATE_KEY = "comir-visual-journey"
EDIT_KEY = "journey-edit"


def _start(image_id, query):
    st.session_state[STATE_KEY] = {
        "root": image_id, "query": query, "rounds": {}, "picked": {}, "active": None, "draft": (None, image_id),
    }
    st.session_state.pop(EDIT_KEY, None)


def request_reference(image_id, query):
    state = st.session_state.get(STATE_KEY)
    if state and "root" in state:
        state["pending"] = (image_id, query)
    else:
        _start(image_id, query)


def _show_round(state, node_id):
    root = state["root"]
    state.update(active=node_id, draft=None if node_id is not None else (None, root))
    st.session_state.pop(EDIT_KEY, None)


def _draft_inputs(data, settings, state):
    parent_id, image_id = state["draft"]
    parent = state["rounds"].get(parent_id)
    category = state["query"].category
    reference = Reference(image_id)
    picture, control = st.columns([1, 3], gap="large")
    with picture:
        show_reference(data, reference, f"当前参考图 · {image_id}")
    with control:
        st.subheader(f"第 {parent.depth + 1 if parent else 1} 轮")
        st.caption(f"服装类别 · {CATEGORIES[category]}")
        edit = st.text_area("这一轮想怎么改？", key=EDIT_KEY, persist_state="session",
                            placeholder="例如：Make the sleeves longer.")
        clicked = st.button("继续检索", type="primary", key="journey-submit", width="stretch")
    if not clicked:
        return
    try:
        with st.spinner("正在检索 FashionIQ 图库…"):
            result = search_round(
                engine(settings), node_id=len(state["rounds"]) + 1, parent=parent,
                category=category, reference=reference, edit=edit,
                on_result=lambda run: remember_live_query(REFINEMENT, run),
            )
    except SEARCH_ERRORS as error:
        st.error(str(error))
        return
    state["rounds"][result.node_id] = result
    state.update(active=result.node_id, draft=None)
    st.rerun()


def _results(data, state, result, top_k):
    picture, summary = st.columns([1, 3], gap="large")
    with picture:
        show_reference(data, result.reference, f"本轮参考图 · {result.reference.image_id}")
    with summary:
        st.subheader(f"第 {result.depth} 轮 · {CATEGORIES[result.category]}")
        st.write(result.edit)
        st.caption(f"本次检索 {result.elapsed_ms:,.0f} ms")
    st.subheader(f"MIR-Fusion · 当前轮 Top-{top_k}")
    top = result.ranked_ids[:top_k]
    for start in range(0, len(top), 3):
        for rank, (column, image_id) in enumerate(zip(st.columns(3), top[start:start + 3]), start + 1):
            with column:
                st.html(photo(data, image_id, f"第 {rank} 名"))
                if st.button("选择并继续", key=f"journey-pick-{result.node_id}-{rank}", width="stretch"):
                    state.setdefault("picked", {})[result.node_id] = image_id
                    state.update(active=None, draft=(result.node_id, image_id))
                    st.session_state.pop(EDIT_KEY, None)
                    st.rerun()


def _history(data, state):
    rounds = state["rounds"]
    active = state["active"]
    draft_parent = state["draft"][0] if state["draft"] else None
    cursor = active if active is not None else draft_parent
    path = []
    while cursor is not None:
        node = rounds[cursor]
        path.append(node)
        cursor = node.parent
    path.reverse()

    st.markdown("**迭代历史**")
    trail = [(None, state["root"], "起始参考图", state["query"].edit)]
    for i, node in enumerate(path):
        picked = path[i + 1].reference.image_id if i + 1 < len(path) else state.get("picked", {}).get(node.node_id)
        trail.append((node.node_id, picked or node.reference.image_id, f"第 {node.depth} 轮", node.edit))
    for start in range(0, len(trail), 4):
        for column, (node_id, image_id, title, edit) in zip(st.columns(4), trail[start:start + 4]):
            with column, st.container(border=True):
                current = active == node_id if node_id is not None else active is None and draft_parent is None
                st.html(photo(data, image_id, f"{title}{' · 当前' if current else ''}"))
                if edit:
                    st.caption(edit)
                if st.button("恢复本轮" if node_id is not None else "回到起始图",
                             key=f"journey-restore-{node_id}", disabled=current, width="stretch"):
                    _show_round(state, node_id)
                    st.rerun()
    path_ids = {node.node_id for node in path}
    other = {node_id: node for node_id, node in rounds.items() if node_id not in path_ids}
    if other:
        with st.expander("其他历史分支"):
            selected = st.selectbox("恢复历史节点", tuple(other),
                                    format_func=lambda i: f"第 {other[i].depth} 轮 · {other[i].edit}")
            if st.button("恢复所选节点", key="journey-restore-branch"):
                _show_round(state, selected)
                st.rerun()


def visual_journey(settings, data):
    with st.container(key="studio-refinement"):
        st.subheader("多轮迭代检索 / Iterative Refinement")
        st.caption("从检索结果中选择最满意的图片，并通过新的修改指令逐步细化视觉需求。")
        state = st.session_state.get(STATE_KEY)
        if not state or "root" not in state:
            st.info("从上方 MIR-Fusion 结果选择「以此图继续检索」，即可开始。")
            return

        if pending := state.get("pending"):
            st.info(f"用图片 {pending[0]} 开始新探索会替换当前路径。")
            replace, cancel = st.columns(2)
            if replace.button("替换当前路径", key="journey-replace", type="primary"):
                _start(*pending)
                st.rerun()
            if cancel.button("保留当前路径", key="journey-keep"):
                state.pop("pending")
                st.rerun()

        st.caption("每轮只使用当前参考图和本轮指令。需要保留的细节可在新指令里说明。")
        round_id = state["active"]
        previous_id = state["rounds"][round_id].parent if round_id is not None else state["draft"][0]
        back, reset, amount = st.columns([1, 1, 2], vertical_alignment="center")
        if back.button("返回上一轮", disabled=round_id is None and previous_id is None, key="journey-back"):
            _show_round(state, previous_id)
            st.rerun()
        if reset.button("重新开始", key="journey-reset"):
            _start(state["root"], state["query"])
            st.rerun()
        top_k = amount.slider("迭代结果数量", 3, 12, 6, 3, key="journey-top-k", persist_state="session")

        _history(data, state)
        if round_id is None:
            _draft_inputs(data, settings, state)
        else:
            _results(data, state, state["rounds"][round_id], top_k)
