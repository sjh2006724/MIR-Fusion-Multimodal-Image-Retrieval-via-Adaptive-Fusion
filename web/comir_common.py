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


def image_cards(data, ids, titles=None):
    if not len(ids):
        return
    cols = st.columns(len(ids))
    for j,(col,iid) in enumerate(zip(cols,ids,strict=True),1):
        col.html(photo(data,str(iid),titles[j-1] if titles else f"第 {j} 名 · {iid}"))


def query_for(row):
    return Query(row["id"],row["category"],row["reference_id"],tuple(row["captions"]))


def short(row):
    return f"{CATEGORIES[row['category']]} · {row['id']} · {row['edit'][:64]}"


def sample(settings, key, *, live=True):
    root = output(settings)/"replays"
    data = demo_data(settings)
    path = root/"manifest.json"
    cases = read(path) if path.is_file() else {}
    live_result = st.session_state.get("comir-live")
    names = ([f"用户工作台 · 最近一次 {BRAND_NAME}"] if live and live_result is not None else [])+list(cases)
    if not names:
        st.info(READY)
        return data,None,None
    selected = st.selectbox("查询案例",names,format_func=lambda s:short(cases[s]["row"]) if s in cases else s,key=key)
    if selected not in cases:
        return data, {"row":None,"timing":live_result["timing"],"elapsed_ms":live_result["elapsed_ms"]}, live_result
    meta = cases[selected]
    blob = read_cached_replay(root,selected,meta)
    return data,meta,blob


def read_cached_replay(root,selected,meta):
    return {**numpy_file(root/f"{selected}.npz"),"query":query_for(meta["row"])}


def rank(ids, order, iid):
    found = np.flatnonzero(ids[order]==iid)
    return int(found[0])+1 if len(found) else None


def case_detail(data,row,methods):
    if row is None:
        return
    st.markdown(f"**{short(row)}**")
    st.write(row["edit"])
    image_cards(data,[row["reference_id"],row["target"]],["参考图","FashionIQ 官方目标"])
    st.dataframe([{"方法":method_name(m),"官方目标排名":row["methods"][m]["target_rank"]}
                  for m in methods if m in row["methods"]],hide_index=True,width="stretch")


def chart(fig, *, key=None, selectable=False):
    fig.update_layout(template="plotly_white",margin=dict(l=30,r=22,t=24,b=30))
    opts = {"on_select":"rerun","selection_mode":("points",)} if selectable else {}
    return st.plotly_chart(fig,width="stretch",key=key,**opts)


def selected_id(event):
    points = event.selection.points
    if points:
        return points[-1].get("customdata")
    return None
