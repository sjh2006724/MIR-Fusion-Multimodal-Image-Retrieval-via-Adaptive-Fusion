"""CoMIR UI access to verified local artifacts and the shared live engine."""

from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from cuelens.cir.dataset import Query
from cuelens.comir.prepare import PORTABLE
from cuelens.comir.runtime import COMIR, Live, output
from utils.cache import read_json
from web.cir_experiments import demo_data, photo

BRAND_NAME = "MIR-Fusion"
BRAND_SUBTITLE = "Multimodal Image Retrieval via Adaptive Fusion"
BRAND = f"{BRAND_NAME}: {BRAND_SUBTITLE}"
COLORS = ("#ff9f1c","#2ebbad","#075f78","#d78230","#8576a7","#3f5680")
CATEGORIES = {"dress":"连衣裙","shirt":"衬衫","toptee":"上衣"}
READY = "先准备 FashionIQ 与双模型图库。生成回放和投影的命令见 README。"
COMPOSED = "工作台 · 原始单图查询"
REFINEMENT = "工作台 · 多轮迭代查询"


@st.cache_data(show_spinner=False)
def json_at(path, modified):
    return read_json(path)


def read(path):
    return json_at(path,path.stat().st_mtime_ns)


def analytics(settings):
    path = output(settings)/"analytics.json"
    if not path.is_file():
        path = PORTABLE
    return read(path) if path.is_file() else None


@st.cache_resource(show_spinner=False,max_entries=1)
def engine(settings):
    return Live(settings)


@st.cache_data(show_spinner=False,max_entries=20)
def arrays(path, modified):
    with np.load(path,allow_pickle=False) as source:
        return {key:source[key] for key in source}


def numpy_file(path):
    return arrays(path,path.stat().st_mtime_ns)


def method_name(method):
    return BRAND_NAME if method == COMIR else method


def heading(title, text):
    st.html(f'<header class="sc-section"><h1>{escape(title)}</h1><p>{escape(text)}</p></header>')


def image_cards(data, ids, titles=None, *, action=None):
    if not len(ids):
        return
    cols = st.columns(len(ids))
    for j,(col,iid) in enumerate(zip(cols,ids,strict=True),1):
        col.html(photo(data,str(iid),titles[j-1] if titles else f"第 {j} 名 · {iid}"))
        if action is not None:
            with col:
                action(str(iid))


def query_for(row):
    return Query(row["id"],row["category"],row["reference_id"],tuple(row["captions"]))


def short(row):
    return f"{CATEGORIES[row['category']]} · {row['id']} · {row['edit'][:64]}"


def live_queries():
    latest = st.session_state.get("comir-live-queries", {})
    if COMPOSED not in latest and (previous := st.session_state.get("comir-live")) is not None:
        return {COMPOSED: previous, **latest}
    return latest


def remember_live_query(source, result):
    latest = st.session_state.setdefault("comir-live-queries", {})
    latest.pop(source, None)
    latest[source] = result


def sample(settings, key, *, live=True):
    root = output(settings)/"replays"
    data = demo_data(settings)
    path = root/"manifest.json"
    cases = read(path) if path.is_file() else {}
    recent = live_queries() if live else {}
    names = [*reversed(recent), *cases]
    if not names:
        st.info(READY)
        return data,None,None
    selected = st.selectbox("查询案例",names,format_func=lambda s:short(cases[s]["row"]) if s in cases else s,key=key)
    if selected in recent:
        result = recent[selected]
        return data, {"row":None,"timing":result["timing"],"elapsed_ms":result["elapsed_ms"]}, result
    meta = cases[selected]
    blob = read_cached_replay(root,selected,meta)
    return data,meta,blob


def read_cached_replay(root,selected,meta):
    return {**numpy_file(root/f"{selected}.npz"),"query":query_for(meta["row"])}


def rank(ids, order, iid):
    found = np.flatnonzero(ids[order]==iid)
    return int(found[0])+1 if len(found) else None


def chart(fig, *, key=None, selectable=False):
    fig.update_layout(template="plotly_white",margin=dict(l=30,r=22,t=24,b=30))
    opts = {"on_select":"rerun","selection_mode":("points",)} if selectable else {}
    return st.plotly_chart(fig,width="stretch",key=key,**opts)


def selected_id(event):
    points = event.selection.points
    if points:
        return points[-1].get("customdata")
    return None
