from functools import partial

import streamlit as st

from config import ROOT, Settings
from web.cuelens_pages import experiments_page, overview, search_hub

st.set_page_config(page_title="CueLens", page_icon="🔎", layout="wide")
st.html(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>")

settings = Settings.from_env()
search = st.Page(partial(search_hub, settings), title="检索工作台", url_path="search")
experiments = st.Page(partial(experiments_page, settings, search), title="实验与结果分析", url_path="experiments")
index = st.Page(partial(overview, settings, search, experiments), title="CueLens 项目概览", default=True)
pages = [index, search, experiments]
current = st.navigation(pages, position="sidebar", expanded=True)
current.run()
