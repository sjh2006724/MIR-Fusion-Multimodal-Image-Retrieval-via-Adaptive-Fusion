"""MIR-Fusion showcase entry point."""

from functools import partial

import streamlit as st

from config import ROOT, Settings
from web.comir_common import BRAND, heading
from web.comir_dashboard import dashboard
from web.comir_interactive import explorer, replay
from web.comir_studio import MULTI, SINGLE, home, studio
from web.decision_lab import lab

EXPLORER_TABS = ("双语义空间 / Embedding Space", "案例回放 / Retrieval Replay", "排序决策实验室 / Decision Lab")


def exploration(settings):
    heading("检索探索 / Explorer", "分析单图 MIR-Fusion 查询和迭代轮次。多参考图的属性匹配证据可在 Studio 查看。")
    pending = st.session_state.pop("explorer-tab-pending", None)
    if pending:
        st.session_state["mir-explorer-tab"] = pending
    tabs = st.tabs(EXPLORER_TABS, key="mir-explorer-tab", on_change="rerun")
    for tab, render in zip(tabs, (explorer, replay, lab), strict=True):
        if tab.open:
            with tab:
                render(settings, embedded=True)


def jump(page, selection_key, selection):
    st.session_state[selection_key] = selection
    st.switch_page(page)


st.set_page_config(page_title=BRAND, page_icon="◐", layout="wide", initial_sidebar_state="auto")
st.html(f"<style>{(ROOT / 'assets' / 'showcase.css').read_text(encoding='utf-8')}</style>")

settings = Settings.from_env()
studio_page = st.Page(partial(studio, settings), title="Studio · 检索工作台", icon=":material/search:", url_path="search")
explorer_page = st.Page(partial(exploration, settings), title="Explorer · 检索探索",
                        icon=":material/scatter_plot:", url_path="explorer")
experiments_page = st.Page(partial(dashboard, settings), title="Experiments · 实验分析",
                           icon=":material/bar_chart:", url_path="experiments")
overview_page = st.Page(partial(home, settings, studio_page, explorer_page, EXPLORER_TABS[1], experiments_page),
                        title="Overview · 研究概览", icon=":material/storefront:", default=True)

# Existing bookmarks lead to the corresponding control in the new navigation.
aliases = [
    st.Page(partial(jump, explorer_page, "explorer-tab-pending", selection), title=selection,
            url_path=route, visibility="hidden")
    for route, selection in zip(("spaces", "replay", "decision"), EXPLORER_TABS, strict=True)
] + [
    st.Page(partial(jump, studio_page, "studio-mode-pending", selection), title=selection,
            url_path=route, visibility="hidden")
    for route, selection in (("visual-journey", SINGLE), ("multi-reference", MULTI))
]
st.navigation([overview_page, studio_page, explorer_page, experiments_page, *aliases]).run()
