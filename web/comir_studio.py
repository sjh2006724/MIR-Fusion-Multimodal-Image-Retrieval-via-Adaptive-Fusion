"""CoMIR storefront and live three-mode workbench."""

from hashlib import sha256
from base64 import b64encode

import streamlit as st

from config import ROOT
from cuelens.cir.dataset import Query
from cuelens.cir_bpl.actions import BASE, SIMPLE
from cuelens.comir.runtime import COMIR, IMAGE, MODES, TEXT
from utils.data_loader import decode_image
from web.cir_experiments import demo_data
from .comir_common import (BRAND_NAME, BRAND_SUBTITLE, CATEGORIES, COMPOSED, READY, analytics,
                           engine, heading, image_cards, method_name, remember_live_query, short)
from .comir_experimental import reference_upload
from .multi_reference_search import multi_reference_search
from .visual_journey import request_reference, visual_journey

SINGLE = "单图查询 / Single-Reference Search"
MULTI = "多图查询 / Multi-Reference Search"


def featured(report):
    if not report:
        return []
    rows = report["cohorts"]["modalities"]
    def score(r):
        m = r["methods"]
        return (m[COMIR]["target_rank"]<=10, m[IMAGE]["target_rank"]>10 and m[TEXT]["target_rank"]>10,
                -m[COMIR]["target_rank"],min(m[IMAGE]["target_rank"],m[TEXT]["target_rank"]))
    return [max((r for r in rows if r["category"]==c),key=score) for c in CATEGORIES]


def home(studio_page, explorer_page, experiments_page):
    assets = ROOT / "assets"
    st.html(f"<style>{(assets / 'lookbook.css').read_text(encoding='utf-8')}</style>")

    def look(image_id, label, alt):
        payload = (assets / "lookbook" / f"{image_id}.jpg").read_bytes()
        encoded = b64encode(payload).decode("ascii")
        return (f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="{alt}">'
                f'<figcaption>{label}</figcaption></figure>')

    with st.container(key="mir-lookbook"):
        with st.container(key="look-nav", horizontal=True, vertical_alignment="center", gap="small"):
            st.html('<span class="look-wordmark">Fashion Retrieval</span>', width="content")
            for page, label in ((studio_page, "Studio"), (explorer_page, "Explorer"),
                                (experiments_page, "Experiments")):
                st.page_link(page, label=label, width="content")
        copy, gallery = st.columns([1, 1.15], gap="large", vertical_alignment="center")
        with copy:
            st.html(f'<div class="look-copy" id="overview"><h1 lang="en">{BRAND_NAME}</h1>'
                    f'<p class="look-fullname" lang="en">{BRAND_SUBTITLE}</p>'
                    '<p class="look-intro">给一张穿搭参考图，写下想换的颜色、图案或剪裁，'
                    '在 FashionIQ 图库中寻找符合描述的款式。</p></div>')
            if st.button("进入检索工作台", icon=":material/arrow_forward:", icon_position="right",
                         type="primary", key="look-enter"):
                st.session_state["studio-mode-pending"] = SINGLE
                st.session_state["comir-preset-pending"] = "dress-val-1115"
                st.switch_page(studio_page)
        with gallery:
            reference = look("B00AAOY6W4", "参考穿搭", "模特身穿黑色前短后长礼服裙")
            result = look("B006W20H0I", "检索结果", "模特身穿白色无袖短裙")
            st.html(f'<section class="look-board" id="lookbook" aria-label="FashionIQ 图文检索案例">'
                    f'<div class="look-reference">{reference}</div>'
                    f'<div class="look-result">{result}</div>'
                    '<p class="look-prompt">“换成白色，裙摆再短一点。”</p>'
                    '<p class="look-credit" lang="en">FashionIQ / MIR-Fusion</p></section>')
        st.html('<section id="capabilities" class="look-capabilities" aria-label="检索工作台功能">'
                '<article><h2>图文组合检索</h2><p>用同一组输入，并排比较只看图、只看文字和图文融合的结果。</p></article>'
                '<article><h2>多轮细化</h2><p>从结果中选一件作为新参考，再加一句修改要求，逐轮缩小选择。</p></article>'
                '<article><h2>多参考图融合</h2><p>分别指定参考图里的配色、纹样或款式，调整各项权重后一起检索。</p></article>'
                '</section>')


def _set_example(row):
    st.session_state["comir-edit"] = row["edit"] if row else ""
    if row:
        st.session_state["comir-category"] = row["category"]


def _clear_upload():
    st.session_state["comir-uploads"] = {}
    st.session_state["comir-upload-revision"] = st.session_state.get("comir-upload-revision", 0) + 1


def studio(settings):
    heading("MIR-Fusion Studio", "在 FashionIQ 图库中比较单图图文检索，或组合多张参考图的视觉属性。")
    pending = st.session_state.pop("studio-mode-pending", None)
    if pending:
        st.session_state["studio-query-mode"] = pending
    mode = st.segmented_control(
        "查询模式", (SINGLE, MULTI), default=None if "studio-query-mode" in st.session_state else SINGLE,
        required=True, key="studio-query-mode", persist_state="session", label_visibility="collapsed",
    )
    data = demo_data(settings)
    if data is None:
        st.info(READY)
        return
    if mode == MULTI:
        with st.container(key="studio-multi"):
            multi_reference_search(settings, data)
        return
    st.subheader("图文检索与三路方法对比 / Composed Search")
    composed_search(settings, data)
    st.divider()
    visual_journey(settings, data)


def composed_search(settings, data):
    report = analytics(settings)
    cases = {r["id"]:r for r in (report or {}).get("cohorts",{}).get("modalities",[])}
    pending = st.session_state.pop("comir-preset-pending",None)
    if pending in cases:
        st.session_state["comir-example"] = pending
        _set_example(cases[pending])
        _clear_upload()
    compare = st.checkbox("并排比较三种方法", value=True, key="comir-compare", persist_state="session")
    mode = COMIR if compare else st.radio(
        "检索方式", MODES, index=2, format_func=method_name, horizontal=True,
        key="comir-method", persist_state="session",
    )
    control,result = st.columns([1,2.6] if compare else [1,2.35],gap="large")
    featured_ids = [r["id"] for r in featured(report)]
    use_image = compare or mode != TEXT
    use_text = compare or mode != IMAGE
    with control:
        choices = ["自行输入",*featured_ids,*[qid for qid in cases if qid not in featured_ids]]
        selected = st.selectbox("查询案例",choices,format_func=lambda k:short(cases[k]) if k in cases else k,
                                key="comir-example",persist_state="session",
                                on_change=lambda:_set_example(cases.get(st.session_state["comir-example"])))
        case = cases.get(selected)
        category = st.selectbox("服装类别",list(CATEGORIES),format_func=CATEGORIES.get,
                                key="comir-category",persist_state="session")
        revision = st.session_state.get("comir-upload-revision", 0)
        payload = reference_upload(
            "上传参考图片", f"comir-upload-{revision}", st.session_state.setdefault("comir-uploads", {}),
            "single", disabled=not use_image,
        )
        if payload:
            st.button("移除上传图片", key="comir-clear-upload", on_click=_clear_upload)
        text = st.text_area("要改成什么样？",key="comir-edit",disabled=not use_text,
                            persist_state="session",
                            placeholder="例如：Keep the floral print, but make the sleeves longer.")
        max_results = st.slider("结果数量",3,12,6,3,key="comir-top-k",persist_state="session")
        clicked = st.button("检索",type="primary",width="stretch",key="comir-submit")
    ref = case["reference_id"] if case and use_image and not payload else ""
    edit = text.strip() if use_text else ""
    digest = sha256(payload).hexdigest() if payload else ""
    signature = (mode,compare,category,edit,ref,digest)
    if payload or ref:
        with control, st.container(key="studio-query-reference"):
            if payload:
                st.image(payload,width=145,caption="上传的参考图")
            else:
                image_cards(data,[ref],["FashionIQ 参考图"])
    if clicked:
        st.session_state.pop("comir-search-results",None)
        try:
            if use_image and not (payload or ref):
                raise ValueError("请上传参考图片或选择一个案例。")
            if use_text and not edit:
                raise ValueError("请输入修改描述。")
            if payload:
                image = decode_image(payload)
                ref = next((iid for iid in data.ids(category,"full") if data.files[iid]["sha256"]==digest),"")
            else:
                if ref and ref not in data.ids(category,"full"):
                    raise ValueError("案例参考图与当前类别不同。请选择相同类别或上传新的图片。")
                image = data.image(ref) if ref else None
            case_match = bool(case and case["edit"]==edit and ref==case["reference_id"] and case["category"]==category)
            captions = tuple(case["captions"]) if case_match else (edit,"")
            live_id = f"live-comir-{digest[:12] or ref or 'text'}"
            q = Query(case["id"] if case_match else live_id,category,ref,captions)
            with st.spinner("正在编码查询并搜索图库…"):
                model = engine(settings)
                outputs = {m:model.search(q,image,m) for m in (MODES if compare else (mode,))}
            if COMIR in outputs:
                if payload:
                    outputs[COMIR]["uploaded_image"] = image
                remember_live_query(COMPOSED, outputs[COMIR])
            st.session_state["comir-search-results"] = (signature,outputs)
        except (OSError,ValueError,RuntimeError,ImportError,KeyError) as exc:
            result.error(str(exc))
    cached = st.session_state.get("comir-search-results")
    with result:
        if not cached or cached[0]!=signature:
            st.caption("选择输入后点击检索。")
            return
        outputs = cached[1]
        for col,(method,run) in zip(st.columns(len(outputs)),outputs.items(),strict=True):
            is_fusion = method == COMIR
            action = (lambda iid: _continue_from(iid, run["query"])) if is_fusion else None
            with col, st.container(key=f"studio-result-{method}"):
                st.subheader(method_name(method))
                st.caption(f"本次请求 {run['elapsed_ms']:,.0f} ms · 可搜索 {len(run['order']):,} 张")
                top = run["order"][:max_results]
                row_size = 2 if compare else 3
                for begin in range(0,len(top),row_size):
                    indexes = top[begin:begin+row_size]
                    image_cards(data,run["ids"][indexes],[f"第 {j+begin} 名" for j in range(1,len(indexes)+1)],
                                action=action)
                if is_fusion:
                    moved = next((x for x in run["decisions"] if x["selected"]),None)
                    st.caption(f"BPL 将 {moved['id']} 从第 {moved['before']} 名提升至第 {moved['boundary']} 名。"
                               if moved else "BPL 保留简单融合顺序。")
                    with st.expander("候选原始分数与各阶段排名"):
                        maps = {m:{int(i):j for j,i in enumerate(order,1)} for m,order in run["stages"].items()}
                        st.dataframe([{"图片":str(run["ids"][i]),"CSMCIR":maps[BASE][i],"Qwen":float(run["qwen"][i]),
                                       "MaxSim":float(run["csm"][i]),"融合排名":maps[SIMPLE][i]} for i in top],
                                     hide_index=True,width="stretch")


def _continue_from(image_id, query):
    st.button("以此图继续检索", key=f"comir-continue-{image_id}", width="stretch",
              on_click=request_reference, args=(image_id, query))
