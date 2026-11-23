from functools import partial

import streamlit as st

from config import ROOT, Settings
from web.home import home
from web.search import search_page
from web.experiments import analysis_page, benchmark_page

st.set_page_config(page_title="VectoSearch", page_icon="🔎", layout="wide")
st.html(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>")

settings = Settings.from_env()
search = st.Page(partial(search_page, settings), title="图文搜索", url_path="search")
benchmark = st.Page(partial(benchmark_page, settings), title="性能对比", url_path="benchmark")
analysis = st.Page(partial(analysis_page, settings), title="实验分析", url_path="analysis")
index = st.Page(partial(home, settings, search, benchmark), title="VectoSearch", default=True)
pages = [index, search, benchmark, analysis]
current = st.navigation(pages, position="sidebar", expanded=True)
current.run()
