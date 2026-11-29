from functools import partial

import streamlit as st

from config import ROOT, Settings
from web.cuelens_pages import experiments_page, overview, replay, search_hub
from web.fashion200k import fashion200k

st.set_page_config(page_title="MIR-Fusion Studio", page_icon="🔎", layout="wide")
st.html(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>")
settings = Settings.from_env()
search = st.Page(partial(search_hub, settings), title="检索工作台", url_path="search")
experiments = st.Page(partial(experiments_page, settings, search), title="实验洞察", url_path="experiments")
fashion200k_page = st.Page(partial(fashion200k, settings), title="Fashion200K 实验结果", url_path="fashion200k")
replay_page = st.Page(partial(replay, settings), title="案例回放", url_path="replay")
index = st.Page(partial(overview, settings, search, replay_page), title="项目概览", default=True)
pages = [index, search, replay_page, experiments, fashion200k_page]
current = st.navigation(pages, position="hidden")
with st.container(key="studio-nav"):
    brand, home_link, search_link, replay_link, experiments_link, fashion_link = st.columns([1.7, 1, 1.2, 1.1, 1, 1.3])
    brand.markdown('<div class="top-brand"><span>M/F</span><b>MIR-Fusion</b></div>', unsafe_allow_html=True)
    home_link.page_link(index, label="Home", width="stretch")
    search_link.page_link(search, label="Search Studio", width="stretch")
    replay_link.page_link(replay_page, label="Retrieval Replay", width="stretch")
    experiments_link.page_link(experiments, label="Experiments", width="stretch")
    fashion_link.page_link(fashion200k_page, label="Fashion200K 实验", width="stretch")
current.run()
