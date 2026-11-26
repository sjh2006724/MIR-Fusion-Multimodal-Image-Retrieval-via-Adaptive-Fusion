
from hashlib import sha256
from time import perf_counter
import streamlit as st
from cuelens.cir.dataset import CATEGORIES, Data, Query
from cuelens.cir.gallery import Gallery
from cuelens.cir.metrics import TEXT, exact
from cuelens.cir.retrieval import Ranker
from cuelens.cir.conditions import construction
from cuelens.cir.protocol import REPORTS
from models.clip_encoder import ClipEncoder
from utils.cache import read_json
from utils.data_loader import decode_image
from web.cir_widgets import CATEGORY, EXAMPLES, cards


@st.cache_resource(show_spinner=False,max_entries=1)
def engine_for(settings,name):
    return Ranker(settings,Data(settings),(name,))


@st.cache_resource(show_spinner=False,max_entries=3)
def text_for(settings,category):
    return ClipEncoder(settings),Gallery(Data(settings),category)


def first_hits(ids,ranking,k):
    order,scores=ranking
    return [{"rank":rank,"image_id":str(ids[index]),"score":float(scores[index])}
            for rank,index in enumerate(order[:k],1)]


def search(settings):
    try:
        data=Data(settings)
    except FileNotFoundError:
        st.info("请先准备 FashionIQ 数据和图库。实验页可直接查看冻结评测。")
        st.code("python -m cuelens.cir prepare")
        return
    from cuelens.cir.setup import missing_galleries
    if missing_galleries(settings):
        st.info("FashionIQ 图库索引待构建。")
        st.code("python -m cuelens.cir prepare")
        return
    config = {"base":read_json(REPORTS/"e5.json")["live_default"]}
    source_rows={x["id"]:x for x in read_json(REPORTS/"split.json")["queries"]["dev"]}
    examples=dict(EXAMPLES)
    source=st.selectbox("参考图片",("上传图片",*(q for q in examples if q in source_rows)),
                        format_func=lambda q:examples.get(q,q),key="v9-input")
    reference,q=None,None
    if source=="上传图片":
        img=st.file_uploader("上传参考图片",type=("png","jpg","jpeg","webp"),key="v9-upload")
        raw=img.getvalue() if img else None
        category=st.selectbox("目标服装类别",CATEGORIES,format_func=CATEGORY.get,key="v9-category")
        edit=st.text_area("修改指令",placeholder="例如 longer sleeves and a darker color",
                          max_chars=450,key="v9-edit")
    else:
        x=source_rows[source]
        q=Query(x["id"],x["category"],x["reference_id"],tuple(x["captions"]))
        reference=q.reference_id
        category=q.category
        raw=data.raw(reference)
        st.caption(f"目标类别 · {CATEGORY[category]}")
        edit=st.text_area("修改指令",value=q.edit,max_chars=450,key=f"v9-edit-{q.id}")
    if raw:
        try:
            st.image(decode_image(raw),width=160,caption="参考图")
        except (OSError,ValueError) as exc:
            st.error(f"参考图无法解码。{exc}")
            raw=None
    compare=st.checkbox("对比纯文字基线",key="v9-compare")
    name=config["base"]
    token=(sha256(raw).hexdigest() if raw else None,category,edit,compare,name)
    if st.button("检索服装",type="primary",disabled=not(raw and edit.strip()),key="v9-submit"):
        started=perf_counter()
        try:
            with st.spinner(f"正在检索 · {name}"):
                engine=engine_for(settings,name)
                ref=reference or next((i for i in data.ids(category,"full") if data.files[i]["sha256"]==token[0]),None)
                omitted=(ref,) if ref else ()
                captions=q.captions if q and edit==q.edit else (edit,)
                ids,raw_rank=engine.rank(decode_image(raw),captions,category,omitted,(name,))
                results=first_hits(ids,raw_rank[name],10)
                baseline=[]
                if compare:
                    encoder,gallery=text_for(settings,category)
                    baseline=first_hits(gallery.ids,exact(gallery,encoder.texts([edit])[0],omitted),10)
                st.session_state["v9-results"]=(token,{"method":name,"results":results,
                    "comparison":baseline,"elapsed":(perf_counter()-started)*1000,
                    "conditions":construction(category,captions),"timing":dict(engine.phase)})
        except (OSError,ValueError,RuntimeError,KeyError,ImportError) as exc:
            st.error(f"{name} 暂无法检索。{exc}")
    entry=st.session_state.get("v9-results")
    if not entry or entry[0]!=token:
        return
    row=entry[1]
    st.subheader("检索结果")
    st.caption(f"{row['method']} · 端到端 {row['elapsed']:.0f} ms")
    if compare:
        a,b=st.columns(2)
        with a:
            st.markdown("**组合检索**")
            cards(data,row["results"][:5],columns=3)
        with b:
            st.markdown("**纯文字**")
            cards(data,row["comparison"][:5],columns=3)
    else:
        cards(data,row["results"])
    with st.expander("高级详情"):
        st.json({"condition_construction":row["conditions"],"ranking_timing_ms":row["timing"]})
