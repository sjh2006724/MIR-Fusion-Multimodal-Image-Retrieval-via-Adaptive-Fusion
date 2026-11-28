"""Showcase search hub — CIR + Style only, no Flickr legacy mode."""
import streamlit as st

from cuelens.gallery import available_galleries
from web.common import page_heading
from web.cir_search import search as cir_search
from web.cuelens_search import examples, workbench

CIR = "属性修改 · CIR"
STYLE = "跨类别样式"


def showcase_search_hub(settings):
    """Search hub with only CIR and Style modes (Flickr legacy removed)."""
    page_heading(
        "MIR-Fusion Studio",
        "检索工作台",
        "组合图文搜索与跨类别样式参考 — 两种多模态检索模式。",
    )

    # Accept incoming navigation from home page cards
    requested = st.session_state.pop("studio-example", None)
    requested_mode = st.session_state.pop("studio-mode", None)
    if requested:
        st.session_state["cue-mode"] = CIR
        st.session_state["v9-input"] = requested
    elif requested_mode:
        st.session_state["cue-mode"] = requested_mode

    mode = st.radio("搜索模式", (CIR, STYLE), horizontal=True, key="cue-mode")

    if mode == CIR:
        cir_search(settings, show_text_baseline=False)
        return

    # Style mode
    galleries = available_galleries(settings.indexes / "cuelens")
    demos = examples(galleries)
    if demos:
        selection = st.selectbox(
            "图库示例", [case["label"] for case in demos]
        )
        if st.button("载入案例"):
            st.session_state["cue-replay"] = next(
                case for case in demos if case["label"] == selection
            )
            st.session_state["cue-source"] = "图库"
    if st.session_state.get("cue-replay") and st.button("清除案例"):
        st.session_state.pop("cue-replay")
    workbench(settings)
