"""Multi-reference query mode for the FashionIQ Studio."""

from collections import OrderedDict
from itertools import combinations

import numpy as np
import streamlit as st

from cuelens.comir.experimental_inputs import Reference
from cuelens.comir.multi_reference import ASPECTS, TEXT, TEXT_WEIGHT, encode_evidence, joint_rank
from web.cir_experiments import photo
from web.comir_common import CATEGORIES, engine, image_cards
from web.comir_experimental import SEARCH_ERRORS, reference_upload, show_reference

SLOTS = ("A", "B", "C")
PRESETS = {
    "连衣裙 · 深色、碎花、长袖": ("dress", ("B008QVZT3I", "B00EYSAIPG", "B005DRAVT0")),
    "衬衫 · 浅色、格纹、短袖翻领": ("shirt", ("B00AESNT5Q", "B005O76QW0", "B003TMYVMO")),
}
STATE_KEY = "comir-multi-reference"
CACHE_LIMIT = 40


def _reset(preset=None):
    before = st.session_state.get(STATE_KEY, {})
    st.session_state[STATE_KEY] = {
        "generation": before.get("generation", -1) + 1,
        "preset": preset, "cleared": {}, "cache": OrderedDict(), "uploads": {}, "searched": False,
    }


def _slot(data, category, slots, letter, initial, state):
    revision = state["cleared"].get(letter, 0)
    key = f"mr-slot-{state['generation']}-{letter}-{revision}"
    st.subheader(f"Reference {letter}")
    initial = initial if not revision and initial in data.files else ""
    existing = st.session_state.get(f"{key}-gallery", initial)
    options = slots
    if existing in data.files and existing not in slots:
        options = ("", existing, *slots[1:])
    image_id = st.selectbox(
        f"图库图片 {letter}", options, index=options.index(initial) if initial in options else 0,
        format_func=lambda value: value or "请选择", key=f"{key}-gallery", persist_state="session",
    )
    uploads = state.setdefault("uploads", {})
    payload = reference_upload(f"上传图片 {letter}", f"{key}-upload", uploads, letter)
    if st.button("清除此图", key=f"{key}-clear", width="stretch"):
        state["cleared"][letter] = revision + 1
        uploads.pop(letter, None)
        st.rerun()
    if payload:
        reference = Reference.from_upload(data, category, payload)
    else:
        reference = Reference(image_id) if image_id else None
    if reference:
        show_reference(data, reference, f"参考图 {letter}")
    return reference


def _controls(data, state):
    generation = state["generation"]
    category, examples = PRESETS.get(state["preset"], ("dress", ("", "", "")))
    category = st.selectbox(
        "目标服装类别", tuple(CATEGORIES), index=tuple(CATEGORIES).index(category),
        format_func=CATEGORIES.get, key=f"mr-category-{generation}", persist_state="session",
    )
    slots = ("", *data.ids(category, "full"))
    references = {}
    for column, letter, initial in zip(st.columns(3), SLOTS, examples, strict=True):
        with column:
            references[letter] = _slot(data, category, slots, letter, initial, state)

    sources = {}
    for column, (aspect, (label, _)), letter in zip(st.columns(3), ASPECTS.items(), SLOTS, strict=True):
        sources[aspect] = column.selectbox(
            f"{label}参考来源", ("不指定", *SLOTS), index=SLOTS.index(letter) + 1,
            key=f"mr-source-{generation}-{aspect}", persist_state="session",
        )
    text = st.text_input("补充要求（可选）", key=f"mr-text-{generation}", persist_state="session").strip()

    weights = {}
    with st.expander("调整条件权重"):
        for column, (aspect, (label, _)) in zip(st.columns(3), ASPECTS.items(), strict=True):
            weight = column.slider(label, 0.25, 3.0, 1.0, 0.25,
                                   key=f"mr-weight-{generation}-{aspect}", persist_state="session")
            if sources[aspect] != "不指定":
                weights[aspect] = weight
        if text:
            st.caption("补充文字作为独立匹配条件，权重为 0.25。")
            weights[TEXT] = TEXT_WEIGHT
    return category, references, sources, text, weights


def _render_ranking(data, ranking, sources):
    st.subheader("联合检索结果")
    st.caption("证据条将校准分映射到 0–100，表示相对匹配程度。")
    top = ranking.order[:6]
    for start in range(0, len(top), 3):
        for rank, (column, index) in enumerate(zip(st.columns(3), top[start:start + 3]), start + 1):
            with column:
                st.html(photo(data, str(ranking.ids[index]), f"第 {rank} 名"))
                for aspect, (label, _) in ASPECTS.items():
                    if aspect in ranking.calibrated:
                        scaled = float(np.clip((ranking.calibrated[aspect][index] + 3) / 6, 0, 1))
                        st.progress(scaled, text=f"{label} · {sources[aspect]} · {scaled:.0%}")
                if TEXT in ranking.calibrated:
                    st.caption(f"文字校准分 {ranking.calibrated[TEXT][index]:+.2f}")

    for aspect, (label, _) in ASPECTS.items():
        if aspect in ranking.individual:
            with st.expander(f"仅参考{label} · {sources[aspect]} · Top-3"):
                image_cards(data, ranking.ids[ranking.individual[aspect][:3]])


def _same_reference_evidence(keys, branches, ranking):
    pairs = [
        (a, b) for a, b in combinations(ASPECTS, 2)
        if a in keys and b in keys and keys[a][-1] == keys[b][-1]
    ]
    if pairs:
        with st.expander("同一张图的属性指令对照"):
            for a, b in pairs:
                cosine = float(np.dot(branches[a].vector, branches[b].vector))
                match = len(set(ranking.individual[a][:10]) & set(ranking.individual[b][:10]))
                st.caption(f"{ASPECTS[a][0]}／{ASPECTS[b][0]} · 向量余弦 {cosine:.3f} · Top-10 重合 {match}/10")


def multi_reference_search(settings, data):
    st.subheader("多参考图联合检索")
    if STATE_KEY not in st.session_state:
        _reset(next(iter(PRESETS)))
    left, load, reset = st.columns([3, 1, 1], vertical_alignment="bottom")
    selected = left.selectbox("参考组合预设", tuple(PRESETS), key="mr-preset-picker", persist_state="session")
    if load.button("载入预设", width="stretch", key="mr-load"):
        _reset(selected)
        st.rerun()
    if reset.button("重置参考图", width="stretch", key="mr-reset"):
        _reset()
        st.rerun()

    state = st.session_state[STATE_KEY]
    category, references, sources, text, weights = _controls(data, state)
    active = {aspect: letter for aspect, letter in sources.items() if letter != "不指定"}
    clicked = st.button("联合检索", type="primary", key="mr-submit")
    unavailable = [letter for letter in active.values() if references[letter] is None]
    if not active or unavailable:
        if clicked:
            if active:
                st.error(f"请为参考图 {', '.join(dict.fromkeys(unavailable))} 选择图片，或关闭对应条件。")
            else:
                st.error("请至少指定一个视觉参考条件。")
        return

    requests = {aspect: (references[letter], "") for aspect, letter in active.items()}
    keys = {aspect: (category, aspect, reference.cache_key) for aspect, (reference, _) in requests.items()}
    if text:
        requests[TEXT] = (None, text)
        keys[TEXT] = (category, TEXT, text)

    cache = state["cache"]
    missing = {aspect: requests[aspect] for aspect, key in keys.items() if key not in cache}
    if clicked:
        try:
            if missing:
                with st.spinner("正在按参考条件匹配 FashionIQ 图库…"):
                    fresh = encode_evidence(engine(settings), category, missing)
                for aspect, evidence in fresh.items():
                    cache[keys[aspect]] = evidence
            for key in keys.values():
                cache.move_to_end(key)
            while len(cache) > CACHE_LIMIT:
                cache.popitem(last=False)
            state["searched"] = True
        except SEARCH_ERRORS as error:
            st.error(str(error))
            return
    elif missing or not state["searched"]:
        st.caption("选择参考来源后点击「联合检索」。")
        return

    branches = {aspect: cache[key] for aspect, key in keys.items()}
    excluded = {ref.image_id for ref in references.values() if ref is not None and ref.image_id}
    try:
        ranking = joint_rank(branches, weights, excluded)
    except ValueError as error:
        st.error(str(error))
        return
    _render_ranking(data, ranking, sources)
    _same_reference_evidence(keys, branches, ranking)
