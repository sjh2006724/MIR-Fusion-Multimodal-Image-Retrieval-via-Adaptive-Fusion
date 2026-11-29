"""FashionIQ composed search and optional live image/text comparisons."""
from gc import collect
from hashlib import sha256
from os import getenv
from threading import Lock
from time import perf_counter

import streamlit as st

from cuelens.cir.conditions import construction
from cuelens.cir.dataset import CATEGORIES, Data, Query
from cuelens.cir.gallery import Gallery
from cuelens.cir.metrics import SUP, exact
from cuelens.cir.protocol import REPORTS
from cuelens.cir.retrieval import DOM, EQUAL, MATURE, Ranker
from cuelens.cir_dual.live import QWEN, Live, available as available_dual
from models.clip_encoder import ClipEncoder
from utils.cache import read_json
from utils.data_loader import decode_image
from web.cir_experiments import DEMO_CASES
from web.cir_widgets import CATEGORY, EXAMPLES, cards, name as method_name


@st.cache_resource(show_spinner=False, max_entries=1)
def engine_for(settings):
    data = Data(settings)
    return Ranker(settings, data, (SUP, MATURE))


@st.cache_resource(show_spinner=False, max_entries=1)
def dual_workstation(settings):
    return Lock(), {}


def release_dual(settings):
    lock, state = dual_workstation(settings)
    with lock:
        if state:
            import torch
            state.clear()
            collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def retrieve_dual(settings, method, image, captions, category, excluded, count):
    import torch

    lock, state = dual_workstation(settings)
    with lock:
        if state.get("method") != method:
            state.clear()
            collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            base_device = getenv("VECTO_DUAL_QWEN_BASE_DEVICE") if method == QWEN else None
            if method == QWEN and base_device is None and torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info()
                if free_bytes < 8 * 1024**3:
                    base_device = "cpu"
            engine = Live(settings, Data(settings), method, base_device=base_device)
            state.update(method=method, engine=engine)
        engine = state["engine"]
        result = engine.rank(image, captions, category, excluded, count=count)
        result["devices"] = {"CSMCIR": str(engine.base.model.device), "辅助模型": engine.encoder.device}
        return result


@st.cache_resource(show_spinner=False, max_entries=3)
def text_for(settings, category):
    return ClipEncoder(settings), Gallery(Data(settings), category)


def first_hits(ids, ranking, count):
    order, scores = ranking
    return [{"rank": rank, "image_id": str(ids[index]), "score": float(scores[index])}
            for rank, index in enumerate(order[:count], 1)]


def source_ranks(ids, rankings, hits):
    row_by_id = {str(image_id): index for index, image_id in enumerate(ids)}
    places = {}
    for method, (order, _) in rankings.items():
        positions = [0] * len(ids)
        for rank, index in enumerate(order, 1):
            positions[int(index)] = rank
        places[method] = positions
    for hit in hits:
        index = row_by_id[hit["image_id"]]
        hit["source_ranks"] = {method: ranks[index] for method, ranks in places.items()}
    return hits


def retrieve(engine, image, category, text, excluded, method, count):
    started = perf_counter()
    engine.phase.clear()
    ids, rankings = engine.rank(image, (text,), category, excluded, (method,))
    hits = first_hits(ids, rankings[method], count)
    source_ranks(ids, {key: value for key, value in rankings.items() if key in (SUP, MATURE)}, hits)
    return {"hits": hits, "rankings": rankings, "elapsed": (perf_counter() - started) * 1000,
            "timing": dict(engine.phase)}


def image_choices(source_rows, category, current_raw, current_reference):
    options = {"当前输入": (current_raw, current_reference)}
    for query_id, label in DEMO_CASES.items():
        query = source_rows.get(query_id)
        if query and query["category"] == category and query["reference_id"] != current_reference:
            options[label] = (None, query["reference_id"])
    return options


def compare_texts(engine, image, category, prompts, excluded, method):
    return {text: retrieve(engine, image, category, text, excluded, method, 3) for text in prompts}


def compare_references(engine, data, options, chosen, category, text, method):
    results = {}
    for label in chosen:
        raw, reference = options[label]
        image = decode_image(raw) if raw else data.image(reference)
        excluded = (reference,) if reference else ()
        results[label] = retrieve(engine, image, category, text, excluded, method, 3)
    return results


def comparison_panel(data, result_sets, prompt):
    columns = st.columns(len(result_sets))
    for column, (label, result) in zip(columns, result_sets.items(), strict=True):
        with column:
            st.markdown(f"**{label}**")
            st.caption(prompt)
            for hit in result["hits"]:
                st.image(data.image(hit["image_id"]), width="stretch")
                st.caption(f"#{hit['rank']} · {hit['image_id']}")


def interaction_lab(settings, data, source_rows, image, raw, reference, category, edit,
                    selected_method):
    reference_for_upload = reference or next(
        (image_id for image_id in data.ids(category, "full")
         if data.files[image_id]["sha256"] == sha256(raw).hexdigest()), None)
    with st.expander("Explore the role of image & text"):
        st.caption("每组对照都在你点击运行后使用当前图库执行真实检索。")
        text_tab, image_tab = st.tabs(("固定参考图 · 改变文字", "固定文字 · 改变参考图"))
        with text_tab:
            text_choices = tuple(dict.fromkeys(
                source_rows[key]["captions"][0]
                for key in ("toptee-val-0915", "dress-val-0538", "shirt-val-0391")
                if key in source_rows
            ))
            prompts = st.multiselect(
                "选择 2–4 条修改指令",
                text_choices,
                default=text_choices[:min(2, len(text_choices))],
                max_selections=4,
                key="v11-text-prompts",
            )
            run_text = st.button("运行文字对照", key="v11-run-text", disabled=image is None)
            if run_text and len(prompts) < 2:
                st.warning("至少选择两条修改指令进行对照。")
            if run_text and len(prompts) >= 2:
                try:
                    with st.spinner(f"正在运行 {len(prompts)} 组真实检索"):
                        output = compare_texts(engine_for(settings), image, category, prompts,
                                               (reference_for_upload,) if reference_for_upload else (), selected_method)
                    st.session_state["v11-text-output"] = (
                        sha256(raw).hexdigest(), category, selected_method, tuple(prompts), output)
                except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
                    st.error(f"文字对照暂时无法运行。{exc}")
            output = st.session_state.get("v11-text-output")
            if output and output[:4] == (sha256(raw).hexdigest(), category, selected_method, tuple(prompts)):
                comparison_panel(data, output[4], "仅修改这条文字指令")

        with image_tab:
            options = image_choices(source_rows, category, raw, reference_for_upload)
            labels = tuple(options)
            selected = st.multiselect("选择用于对照的参考图片", labels,
                                      default=labels[:min(3, len(labels))], key="v11-image-refs")
            run_images = st.button("运行参考图对照", key="v11-run-images", disabled=len(selected) < 2)
            if run_images:
                try:
                    with st.spinner(f"正在运行 {len(selected)} 组真实检索"):
                        output = compare_references(engine_for(settings), data, options, selected,
                                                    category, edit, selected_method)
                    st.session_state["v11-image-output"] = (edit, category, selected_method, tuple(selected), output)
                except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
                    st.error(f"参考图片对照暂时无法运行。{exc}")
            output = st.session_state.get("v11-image-output")
            if output and output[:4] == (edit, category, selected_method, tuple(selected)):
                comparison_panel(data, output[4], edit)


def search(settings, *, show_text_baseline=True):
    try:
        data = Data(settings)
    except FileNotFoundError:
        st.info("请先准备 FashionIQ 数据和图库。实验页可直接查看冻结评测。")
        st.code("python -m cuelens.cir prepare")
        return
    from cuelens.cir.setup import missing_galleries
    if missing_galleries(settings):
        st.info("FashionIQ 图库索引待构建。")
        st.code("python -m cuelens.cir prepare")
        return

    config = read_json(REPORTS / "e5.json")
    released = read_json(REPORTS / "split.json")["queries"]
    source_rows = {row["id"]: row for row in (*released["dev"], *released["visual"])}
    examples = DEMO_CASES | dict(EXAMPLES)
    left, right = st.columns([.36, .64], gap="large")

    with left, st.container(border=True):
        st.markdown("#### Search Studio")
        source = st.selectbox("参考图片", ("上传图片", *(query for query in examples if query in source_rows)),
                              format_func=lambda query: examples.get(query, query), key="v9-input")
        reference, query = None, None
        if source == "上传图片":
            upload = st.file_uploader("上传参考图片", type=("png", "jpg", "jpeg", "webp"), key="v9-upload")
            raw = upload.getvalue() if upload else None
            category = st.selectbox("目标服装类别", CATEGORIES, format_func=CATEGORY.get, key="v9-category")
            edit = st.text_area("修改指令", placeholder="Make the color darker and the sleeves longer.",
                                max_chars=450, key="v9-edit")
        else:
            record = source_rows[source]
            query = Query(record["id"], record["category"], record["reference_id"], tuple(record["captions"]))
            reference, category = query.reference_id, query.category
            try:
                raw = data.raw(reference)
            except (OSError, KeyError):
                raw = None
                st.warning("本地缺少这张案例图片。可以换一个案例或上传参考图。")
            edit = st.text_area("修改指令", value=query.edit, max_chars=450, key=f"v9-edit-{query.id}")

        examples_for_edit = [source_rows[key]["captions"][0] for key in
                             ("toptee-val-0915", "dress-val-0538", "shirt-val-0391")
                             if key in source_rows]
        if source == "上传图片":
            st.caption("试试真实 FashionIQ 描述")
            prompt_columns = st.columns(len(examples_for_edit))
            for column, prompt in zip(prompt_columns, examples_for_edit, strict=True):
                column.button(prompt, key=f"v11-prompt-{sha256(prompt.encode()).hexdigest()[:8]}",
                              on_click=lambda value=prompt: st.session_state.__setitem__("v9-edit", value),
                              width="stretch")

        dual_methods = available_dual(settings)
        methods = (config["live_default"], MATURE, *dual_methods, SUP, EQUAL, DOM)
        selected_method = st.selectbox("排序方法", tuple(dict.fromkeys(methods)),
                                       format_func=method_name, key="v10-method")
        result_count = st.select_slider("显示结果数", options=(5, 10, 20), value=10, key="v10-count")
        compare_text = show_text_baseline and st.checkbox("同时显示纯文字基线", key="v9-compare")
        image = None
        if raw:
            try:
                image = decode_image(raw)
                st.image(image, width="stretch")
                st.caption(f"{CATEGORY[category]} · 参考图片会从结果中排除")
            except (OSError, ValueError) as exc:
                st.error(f"参考图无法解码。{exc}")

        token = (sha256(raw).hexdigest() if image is not None else None,
                 category, edit, compare_text, selected_method, result_count)
        submitted = st.button("Search images", type="primary", disabled=not (image is not None and edit.strip()),
                              key="v11-submit", width="stretch")

    with right:
        st.markdown('<div class="section-kicker">RESULTS · FASHIONIQ</div>', unsafe_allow_html=True)
        if submitted:
            started = perf_counter()
            try:
                with st.spinner(f"正在检索 · {method_name(selected_method)}"):
                    excluded_reference = reference or next(
                        (image_id for image_id in data.ids(category, "full")
                         if data.files[image_id]["sha256"] == token[0]), None)
                    excluded = (excluded_reference,) if excluded_reference else ()
                    captions = query.captions if query and edit == query.edit else (edit,)
                    detail = {}
                    if selected_method in dual_methods:
                        computed = retrieve_dual(settings, selected_method, image, captions, category, excluded, result_count)
                        results, timing = computed["hits"], computed["timing"]
                        detail = {"实际使用的查询视角": computed["views"], "反事实": computed["counterfactual"],
                                  "模型设备": computed["devices"],
                                  "候选证据": {hit["image_id"]: {k: v for k, v in hit.items()
                                                   if k in ("score_components", "auxiliary_routes", "in_reranking_pool",
                                                            "from_outside_base_window")} for hit in results}}
                        conditions = computed["conditions"]
                    else:
                        if dual_methods:
                            release_dual(settings)
                        engine = engine_for(settings)
                        engine.phase.clear()
                        ids, rankings = engine.rank(image, captions, category, excluded, (selected_method,))
                        results = first_hits(ids, rankings[selected_method], result_count)
                        source_ranks(ids, {key: value for key, value in rankings.items()
                                           if key in (SUP, MATURE)}, results)
                        timing, conditions = dict(engine.phase), construction(category, captions)
                    baseline = []
                    if compare_text:
                        encoder, gallery = text_for(settings, category)
                        baseline = first_hits(gallery.ids, exact(gallery, encoder.texts([edit])[0], excluded),
                                              result_count)
                st.session_state["v11-results"] = (
                    token,
                    {"method": selected_method, "results": results, "comparison": baseline,
                     "elapsed": (perf_counter() - started) * 1000,
                     "conditions": conditions, "timing": timing, "details": detail},
                )
            except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
                st.error(f"{method_name(selected_method)} 暂无法检索。{exc}")

        entry = st.session_state.get("v11-results")
        if entry and entry[0] == token:
            result = entry[1]
            st.markdown(f"### {method_name(result['method'])}")
            st.caption(f"{len(result['results'])} 张结果 · 本次实测 {result['elapsed']:.0f} ms")
            cards(data, result["results"], columns=4, prefix="composed")
            if compare_text:
                with st.expander("纯文字基线", expanded=True):
                    cards(data, result["comparison"], columns=4, prefix="text-baseline")
            with st.expander("检索计时与候选名次"):
                st.json({"阶段耗时_ms": result["timing"], "查询条件": result["conditions"],
                         "分支名次": {hit["image_id"]: hit.get("source_ranks", {})
                                      for hit in result["results"]}, **result.get("details", {})})
        else:
            st.markdown('<div class="search-empty"><span>01 — 02</span><h2>Start with an image.<br>Search with intent.</h2>'
                        '<p>上传或选择一张参考图，写下你希望改变的细节。检索结果会出现在这里。</p></div>',
                        unsafe_allow_html=True)

    if image is not None and edit.strip() and selected_method not in dual_methods:
        interaction_lab(settings, data, source_rows, image, raw, reference, category, edit, selected_method)
