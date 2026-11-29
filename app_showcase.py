"""MIR-Fusion showcase entry point."""

from functools import partial

import streamlit as st

from config import ROOT, Settings
from web.cir_dual_study import replay
from web.showcase_architecture import showcase_architecture
from web.showcase_experiments import showcase_experiments
from web.showcase_overview import showcase_overview
from web.showcase_search import showcase_search_hub


st.set_page_config(page_title="MIR-Fusion Studio", page_icon="◐", layout="wide",
                   initial_sidebar_state="auto")
st.html(f"<style>{(ROOT / 'assets' / 'showcase.css').read_text(encoding='utf-8')}</style>")

settings = Settings.from_env()
search_page = st.Page(partial(showcase_search_hub, settings), title="检索工作台",
                      icon=":material/search:", url_path="search")
replay_page = st.Page(partial(replay, settings, show_text_control=False), title="案例回放",
                      icon=":material/compare:", url_path="replay")
experiments_page = st.Page(partial(showcase_experiments, settings), title="实验结果",
                           icon=":material/bar_chart:", url_path="experiments")
architecture_page = st.Page(showcase_architecture, title="技术架构",
                            icon=":material/account_tree:", url_path="architecture")
home_page = st.Page(partial(showcase_overview, settings, search_page, replay_page, experiments_page), title="首页",
                    icon=":material/storefront:", default=True)

current = st.navigation([home_page, search_page, replay_page, experiments_page, architecture_page],
                        position="sidebar", expanded=True)
current.run()
