"""Current CueLens pages and the two optional retrieval modes."""
import os
from dataclasses import replace
from pathlib import Path

import streamlit as st

from cuelens.gallery import available_galleries
from utils.cache import available_caches
from web.common import page_heading
from web.cir_experiments import overview as original_overview, experiments
from web.cir_dual_study import LATEST, experiments as dual_experiments, overview as dual_overview, replay
from web.bpl_research import BPL_EDITION, experiments as bpl_experiments
from web.ser_research import RESEARCH, edition, experiments as ser_experiments
from web.cir_search import search as cir_search
from web.cuelens_search import examples, workbench
from web.search import search_page

CIR = "属性修改 · CIR"
STYLE = "跨类别样式"
FLICKR = "传统文本 / 整图搜索"


def search_hub(settings):
    page_heading("MIR-Fusion Studio", "检索工作台", "组合图文搜索、跨类别样式参考与 Flickr30K 图文检索。")
    requested = st.session_state.pop("studio-example", None)
    requested_mode = st.session_state.pop("studio-mode", None)
    if requested:
        st.session_state["cue-mode"] = CIR
        st.session_state["v9-input"] = requested
    elif requested_mode:
        st.session_state["cue-mode"] = requested_mode
    mode = st.radio("搜索任务", (CIR, STYLE, FLICKR), horizontal=True, key="cue-mode")
    if mode == CIR:
        cir_search(settings)
        return
    if mode == FLICKR:
        configured = os.getenv("VECTO_FLICKR_ARTIFACTS") or os.getenv("VECTO_LEGACY_ARTIFACTS")
        root = Path(configured).resolve() if configured else settings.embeddings.parent
        current = replace(settings, indexes=root / "indexes", embeddings=root / "embeddings")
        if configured and current.checkpoint and not available_caches(current):
            previous = replace(current, checkpoint=None, model_cache=root / ".model-cache")
            if available_caches(previous):
                current = previous
        search_page(current)
        return
    galleries = available_galleries(settings.indexes / "cuelens")
    demos = examples(galleries)
    if demos:
        selection = st.selectbox("图库示例", [case["label"] for case in demos])
        if st.button("载入案例"):
            st.session_state["cue-replay"] = next(case for case in demos if case["label"] == selection)
            st.session_state["cue-source"] = "图库"
    if st.session_state.get("cue-replay") and st.button("清除案例"):
        st.session_state.pop("cue-replay")
    workbench(settings)


def overview(settings, search_page, replay_page):
    dual_overview(settings)
    original_overview(settings, search_page, replay_page)


def experiments_page(settings, search_page):
    selected = edition(settings, "original-experiment-edition")
    if selected == BPL_EDITION:
        bpl_experiments(settings)
        return
    if selected == RESEARCH:
        ser_experiments(settings)
        return
    if selected == LATEST:
        page_heading("双模型研究", "ACM 与 ICR 实验结果", "同类完整图库，独立留出查询")
        dual_experiments(settings)
        return
    page_heading("Experiments", "实验与结果分析", "在相同图库和查询上比较组合检索与条件排序。")
    experiments(settings)
