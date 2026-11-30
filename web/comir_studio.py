"""CoMIR storefront and live three-mode workbench."""

from base64 import b64encode
from functools import partial
from hashlib import sha256

import streamlit as st

from config import ROOT
from cuelens.cir.dataset import Query
from cuelens.cir_bpl.actions import BASE, SIMPLE
from cuelens.comir.experimental_inputs import Reference
from cuelens.comir.runtime import COMIR, IMAGE, MODES, TEXT
from utils.data_loader import decode_image
from web.cir_experiments import demo_data
from .comir_common import (BRAND_NAME, BRAND_SUBTITLE, CATEGORIES, COMPOSED, READY, analytics,
                           engine, method_name, remember_live_query, short)
from .comir_experimental import SEARCH_ERRORS, reference_upload, result_tiles, show_reference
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


def _clear_upload():
    st.session_state["comir-uploads"] = {}
    st.session_state["comir-upload-revision"] = st.session_state.get("comir-upload-revision", 0) + 1


def studio(settings):
    st.html(ROOT / "assets" / "studio.css")
    with st.container(key="mir-studio"):
        st.html('<header class="studio-heading"><h1 lang="en">MIR-Fusion Studio</h1></header>')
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
        elif mode == MULTI:
            with st.container(key="studio-multi"):
                multi_reference_search(settings, data)
        else:
            composed_search(settings, data)
            visual_journey(settings, data)


def composed_search(settings, data):
    report = analytics(settings)
    cases = {row["id"]: row for row in (report or {}).get("cohorts", {}).get("modalities", [])}
    pending = st.session_state.pop("comir-preset-pending", None)
    if pending in cases:
        st.session_state["comir-example"] = pending
        _set_example(cases[pending])
        _clear_upload()
    featured_ids = [row["id"] for row in featured(report)]
    with st.container(key="studio-composed-layout"):
        left, right = st.columns([1, 2.15], gap="medium", wrap=False)
    with left, st.container(key="studio-query"):
        choices = ["自行输入", *featured_ids, *[case_id for case_id in cases if case_id not in featured_ids]]
        selected = st.selectbox(
            "查询案例", choices, format_func=lambda key: short(cases[key]) if key in cases else key,
            key="comir-example", persist_state="session",
            on_change=lambda: _set_example(cases.get(st.session_state["comir-example"])),
        )
        case = cases.get(selected)
        compare = st.checkbox("比较三种检索方法", value=True, key="comir-compare", persist_state="session")
        mode = COMIR if compare else st.radio(
            "检索方式", MODES, index=2, format_func=method_name, horizontal=True,
            key="comir-method", persist_state="session",
        )
        use_image = compare or mode != TEXT
        use_text = compare or mode != IMAGE
        revision = st.session_state.get("comir-upload-revision", 0)
        with st.container(key="studio-query-reference"):
            preview = st.empty()
        payload = reference_upload(
            "上传参考图", f"comir-upload-{revision}", st.session_state.setdefault("comir-uploads", {}),
            "single", disabled=not use_image,
        )
        ref = case["reference_id"] if case and use_image and not payload else ""
        if payload or ref:
            with preview.container():
                show_reference(data, Reference(ref, payload), "参考图")
        else:
            preview.html('<div class="studio-no-reference">参考图</div>')
        if payload:
            st.button("移除上传图片", key="comir-clear-upload", on_click=_clear_upload)
        text = st.text_area(
            "要改成什么样？", key="comir-edit", disabled=not use_text, persist_state="session",
            placeholder="例如：Keep the floral print, but make the sleeves longer.",
        )
        clicked = st.button("检索", type="primary", key="comir-submit", icon=":material/search:")

    with right, st.container(key="studio-comparison"):
        edit = text.strip() if use_text else ""
        digest = sha256(payload).hexdigest() if payload else ""
        signature = (mode, compare, selected, edit, ref, digest)
        if clicked:
            st.session_state.pop("comir-search-results", None)
            try:
                if use_image and not (payload or ref):
                    raise ValueError("请上传参考图片或选择一个案例。")
                if use_text and not edit:
                    raise ValueError("请输入修改描述。")
                image = decode_image(payload) if payload else data.image(ref) if ref else None
                category = case["category"] if case else None
                if payload:
                    # A known upload keeps its FashionIQ ID so the query image is excluded from ranking.
                    for candidate in ([category] if category else []) + [c for c in CATEGORIES if c != category]:
                        match = Reference.from_upload(data, candidate, payload).image_id
                        if match:
                            category, ref = candidate, match
                            break
                    else:
                        category = None
                case_match = bool(case and case["edit"] == edit and ref == case["reference_id"]
                                  and case["category"] == category)
                captions = tuple(case["captions"]) if case_match else (edit, "")
                live_id = f"live-comir-{digest[:12] or ref or 'text'}"
                with st.spinner("正在编码查询并搜索图库…"):
                    model = engine(settings)
                    if category is None:
                        category = model.infer_category(image, edit)
                    query = Query(case["id"] if case_match else live_id, category, ref, captions)
                    outputs = {method: model.search(query, image, method) for method in (MODES if compare else (mode,))}
                if COMIR in outputs:
                    if payload:
                        outputs[COMIR]["uploaded_image"] = image
                    remember_live_query(COMPOSED, outputs[COMIR])
                st.session_state["comir-search-results"] = (signature, outputs)
            except SEARCH_ERRORS as exc:
                st.error(str(exc))

        cached = st.session_state.get("comir-search-results")
        if not cached or cached[0] != signature:
            if not clicked:
                st.html('<p class="studio-results-empty">填写查询后点击检索，结果将在这里显示。</p>')
            return
        for method, run in cached[1].items():
            is_fusion = method == COMIR
            with st.container(key=f"studio-result-{method}"):
                st.html(
                    f'<header class="studio-lane-heading"><h2>{method_name(method)}</h2>'
                    f'<span>{run["elapsed_ms"]:,.0f} ms · {len(run["order"]):,} 张候选</span></header>'
                )
                top = run["order"][:3]
                ids = tuple(str(run["ids"][index]) for index in top)
                callback = partial(_continue_from, query=run["query"]) if is_fusion else None
                result_tiles(data, ids, key=f"compare-{method}", on_pick=callback)
                if is_fusion:
                    moved = next((item for item in run["decisions"] if item["selected"]), None)
                    with st.expander("查看排序证据"):
                        st.caption(
                            f"BPL 将 {moved['id']} 从第 {moved['before']} 名提升至第 {moved['boundary']} 名。"
                            if moved else "BPL 保留简单融合顺序。"
                        )
                        maps = {name: {int(i): j for j, i in enumerate(order, 1)}
                                for name, order in run["stages"].items()}
                        st.dataframe(
                            [{"图片": str(run["ids"][i]), "CSMCIR": maps[BASE][i], "Qwen": float(run["qwen"][i]),
                              "MaxSim": float(run["csm"][i]), "融合排名": maps[SIMPLE][i]} for i in top],
                            hide_index=True, width="stretch",
                        )


def _continue_from(image_id, *, query):
    message = request_reference(image_id, query)
    st.toast(message)
