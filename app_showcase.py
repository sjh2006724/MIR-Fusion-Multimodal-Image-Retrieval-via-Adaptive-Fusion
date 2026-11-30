"""MIR-Fusion showcase entry point."""

from functools import partial

import streamlit as st

from config import ROOT, Settings
from web.comir_common import BRAND
from web.comir_dashboard import dashboard
from web.comir_interactive import explorer, replay
from web.decision_lab import lab
from web.comir_studio import home, search

st.set_page_config(page_title=BRAND,page_icon="◐",layout="wide",initial_sidebar_state="auto")
st.html(f"<style>{(ROOT / 'assets' / 'showcase.css').read_text(encoding='utf-8')}</style>")

settings = Settings.from_env()
search_page = st.Page(partial(search,settings),title="检索工作台",icon=":material/search:",url_path="search")
explorer_page = st.Page(partial(explorer,settings),title="双语义空间",icon=":material/scatter_plot:",url_path="spaces")
theater_page = st.Page(partial(lab,settings),title="排序决策实验室",icon=":material/tune:",url_path="decision")
replay_page = st.Page(partial(replay,settings),title="案例回放",icon=":material/compare:",url_path="replay")
experiments_page = st.Page(partial(dashboard,settings),title="实验结果",icon=":material/bar_chart:",url_path="experiments")
home_page = st.Page(partial(home,settings,search_page,replay_page,experiments_page),
                    title="首页",icon=":material/storefront:",default=True)

st.navigation({"工作台":[home_page,search_page],"检索证据":[explorer_page,theater_page,replay_page],
               "研究":[experiments_page]},position="sidebar",expanded=True).run()
