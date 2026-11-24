from html import escape
import json
from time import perf_counter

import streamlit as st
from PIL import Image

from models.blip_reranker import BlipReranker, blip_options
from models.clip_encoder import ClipEncoder
from atlas.structure import atlas_revision, load_atlas
from constraints.compiler import QuerySpec, compile_query
from constraints.grounder import GroundingDino
from retrieval.adaptive import DEFAULT_COST, AdaptiveSearch, SearchRequest
from retrieval.bm25 import load_or_build_bm25
from retrieval.index_builder import ALGORITHMS, BuildOptions, QueryOptions, default_nlist
from retrieval.index_manager import load_or_build
from retrieval.search_engine import SearchEngine
from retrieval.text_search import (
    BLIP, BM25, HYBRID, MODES, DEFAULT_BLIP_BATCH, DEFAULT_DEPTH, DEFAULT_RRF_K, TextRetriever,
)
from utils.cache import Embeddings, available_caches, fingerprint
from utils.data_loader import fetch_images, thumbnail
from web.common import page_heading
from web.adaptive_views import BUDGETS, MODES as ADAPTIVE_MODES, latest_policy, show_adaptive

SAMPLES = (
    ("草地上的狗", "A dog running through a grassy field."),
    ("街头自行车", "A person riding a bicycle down a city street."),
    ("雪地场景", "People in colorful jackets standing in the snow."),
)


@st.cache_resource(show_spinner=False, max_entries=3)
def _bundle(path):
    return Embeddings.load(path)


@st.cache_resource(show_spinner=False, max_entries=3)
def _encoder(settings, model_version):
    del model_version  # Weight identity participates in the cache key.
    return ClipEncoder(settings)


@st.cache_resource(show_spinner=False, max_entries=12)
def _index(root, path, build):
    return load_or_build(root, _bundle(path), build)


@st.cache_resource(show_spinner=False, max_entries=3)
def _bm25(root, path):
    return load_or_build_bm25(root, _bundle(path))


@st.cache_resource(show_spinner=False, max_entries=1)
def _blip(settings, source, device):
    return BlipReranker(settings, source=source, device=device)


@st.cache_resource(show_spinner=False, max_entries=1)
def _grounder(settings):
    return GroundingDino(settings)


@st.cache_resource(show_spinner=False, max_entries=4)
def _atlas(root, path, revision):
    del revision  # Detect newly built atlas caches while the service is running.
    return load_atlas(root, _bundle(path))


@st.cache_data(show_spinner=False, max_entries=24)
def _tiles(root, key, records):
    del key  # A cache key changes when the Parquet files change.
    return {
        image_id: thumbnail(raw)
        for image_id, raw in fetch_images(root, list(records)).items()
    }


def _options(count, algorithm):
    nlist = st.number_input(
        "聚类数 nlist", 1, count, default_nlist(count), key=f"nlist-{count}",
        help="改变 nlist 会构建一个新索引。"
    ) if algorithm == "IVF-Flat" else 0
    if algorithm == "IVF-Flat":
        nprobe = st.number_input(
            "扫描簇数 nprobe", 1, nlist, max(1, nlist // 4), key=f"nprobe-{count}-{nlist}"
        )
        return BuildOptions(algorithm, nlist=nlist), QueryOptions(nprobe=nprobe)
    if algorithm == "HNSW":
        m = st.select_slider("图连接数 M", [8, 16, 24, 32, 48, 64], value=16)
        ef_construction = st.slider("构建搜索宽度 efConstruction", max(32, m), 256, max(80, m), 8)
        ef_search = st.slider("查询搜索宽度 efSearch", 16, 256, 64, 8)
        return BuildOptions(algorithm, m=m, ef_construction=ef_construction), QueryOptions(ef_search=ef_search)
    st.caption("Flat 扫描图库全部向量。")
    return BuildOptions(algorithm), QueryOptions()


def _label(info):
    sample = " · 子集" if info["limit"] is not None else ""
    return f"{info['split']} · {info['count']:,} 张{sample} · {info['key'][:6]}"


def _show_hits(settings, key, result, records, method, algorithm, detail, k, preview):
    st.subheader("检索结果")
    if method is None:
        hits = [(hit.record, hit.score, None) for hit in result.hits]
        timings = {"查询编码": result.encode_ms, "FAISS": result.index_ms}
        total = sum(timings.values())
    else:
        hits = [(records[hit.row], hit.score, hit) for hit in result.hits]
        timings = {
            label: result.timings[field] for field, label in (
                ("clip_encode_ms", "CLIP 编码"), ("faiss_ms", "FAISS"), ("bm25_ms", "BM25"),
                ("rrf_ms", "RRF"), ("image_fetch_ms", "候选图片读取"), ("rerank_ms", "BLIP 重排序"),
            ) if field in result.timings
        }
        total = result.timings["total_ms"]
    columns = st.columns(3)
    columns[0].metric("查询耗时", f"{total:.2f} ms", help="模型和索引初始化及结果渲染另计。")
    columns[1].metric("返回图片", f"{len(hits)} / {k}")
    columns[2].metric("检索模式", method or "CLIP 图片搜图")
    st.caption(" · ".join(f"{label} {ms:.2f} ms" for label, ms in timings.items()))
    description = f"{algorithm} · {detail}" if algorithm else detail
    st.html(f'<p class="vs-meta">{escape(description)}</p>')
    if preview:
        st.image(preview, caption="查询图片", width=250)
    if method is None and result.excluded:
        st.caption(f"已排除 {result.excluded} 张与查询图解码像素完全相同的图库图片。")
    if method == HYBRID:
        st.caption(f"CLIP 返回 {len(result.candidates)} 张候选 · BM25 返回 {result.lexical_count} 张去重候选")
    elif method == BLIP:
        st.caption(f"BLIP 对 {len(result.candidates)} 张 CLIP 候选图计算 ITM 匹配概率。")
    if len(hits) < k:
        st.info("当前有效结果少于 Top-K。可调整查询用词，或增加 IVF-Flat 的扫描簇数（nprobe）。")
    if not hits:
        return
    records = tuple(record for record, _, _ in hits)
    try:
        tiles = _tiles(settings.data, key, records)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"无法从 Parquet 读取结果图片。{exc}")
        return
    label = {BM25: "BM25 分数", HYBRID: "RRF 分数", BLIP: "ITM 匹配概率"}.get(method, "余弦相似度")
    for start in range(0, len(hits), 3):
        columns = st.columns(3)
        for offset, (column, (record, score, branch)) in enumerate(zip(columns, hits[start:start + 3])):
            with column.container(border=True):
                st.image(tiles[record.id], use_container_width=True)
                st.html(
                    '<div class="vs-result">'
                    f'<strong>第 {start + offset + 1} 名</strong>'
                    f'<span class="vs-score">{label} {score:.4f}</span></div>'
                    f'<div class="vs-meta">{escape(record.filename)} · {escape(record.split)}</div>'
                )
                if method in (HYBRID, BLIP):
                    ranks = []
                    if branch.clip_rank is not None:
                        ranks.append(f"CLIP 第 {branch.clip_rank} 名（{branch.clip_score:.3f}）")
                    if branch.bm25_rank is not None:
                        ranks.append(f"BM25 第 {branch.bm25_rank} 名（{branch.bm25_score:.2f}）")
                    st.caption(" · ".join(ranks))
                st.html(f'<p>{escape(record.captions[0])}</p>')
                with st.expander("五条原始描述"):
                    for caption in record.captions:
                        st.html(f'<p>{escape(caption)}</p>')


def search_page(settings):
    page_heading("Search", "智能图文搜索", "输入英文描述，或上传参考图片，在 Flickr30K 里查找语义相近的画面。")
    try:
        caches = available_caches(settings)
    except OSError as exc:
        st.error(f"无法读取模型配置。{exc}")
        return
    if not caches:
        st.warning("当前没有可用的图文向量缓存。")
        st.code("python prepare.py --split test", language="bash")
        st.caption("初始化完成后，刷新此页面。可通过 VECTO_DATA 指定已有 Parquet 的位置。")
        return

    mode = st.radio("查询类型", ["文本搜图", "图片搜图"], horizontal=True)
    controls, input_panel = st.columns([1, 2.3], gap="large")
    with controls.container(border=True):
        st.subheader("检索设置")
        selected = st.selectbox("图库", caches, format_func=_label)
        count, key = selected["count"], selected["key"]
        method = st.selectbox("检索模式", (*MODES, *ADAPTIVE_MODES)) if mode == "文本搜图" else None
        algorithm = st.selectbox("索引算法", ALGORITHMS) if method != BM25 else None
        k = st.select_slider(
            "Top-K", options=list(range(1, min(24, count) + 1)),
            value=min(9, count), key=f"top-k-{count}",
        )
        build, query = _options(count, algorithm) if algorithm else (None, None)
        depth, k0, batch_size = DEFAULT_DEPTH, DEFAULT_RRF_K, DEFAULT_BLIP_BATCH
        if method in (HYBRID, BLIP):
            depth = st.number_input(
                "候选数量" if method == BLIP else "每个分支的候选数量",
                k, min(count, 500), max(k, min(count, DEFAULT_DEPTH)),
                key=f"depth-{method}-{count}-{k}",
            )
        if method == HYBRID:
            k0 = st.number_input("RRF k₀", 1, 200, DEFAULT_RRF_K)
        if method == BLIP:
            batch_size = st.select_slider("BLIP 批量大小", [1, 2, 4, 8, 16, 32], DEFAULT_BLIP_BATCH)
        if method in ADAPTIVE_MODES:
            budget = st.select_slider("预计延迟档位", list(BUDGETS), value="Balanced")
            protocol = st.selectbox("图库元数据", ("demo-human-full", "image-only"),
                                    format_func=lambda name: "完整人工描述 · 演示" if name == "demo-human-full" else "仅图像")
            route = st.selectbox("路由策略", ("规则", "Learned Base+D")) if method == "Adaptive" and protocol == "image-only" else "规则"
        else:
            budget = protocol = route = None

    with input_panel.container(border=True):
        path = settings.embeddings / key
        if mode == "文本搜图":
            def set_sample(value):
                st.session_state["vecto-text"] = value

            st.caption("试试这些查询")
            for column, (label, value) in zip(st.columns(3), SAMPLES):
                column.button(label, on_click=set_sample, args=(value,), use_container_width=True)
            if method in ADAPTIVE_MODES:
                text = st.text_input("自然语言描述", placeholder="a dog left of a person", key="vecto-text", max_chars=500)
                spec_key = fingerprint({"query": text})
                with st.expander("编辑结构化约束"):
                    initial = json.dumps(compile_query(text).to_dict(), ensure_ascii=False, indent=2)
                    edited = st.text_area("约束 JSON", initial, key=f"query-spec-{spec_key}", height=240)
                submitted = st.button("搜索图片", type="primary", use_container_width=True)
            else:
                with st.form("text-search", border=False):
                    text = st.text_input("自然语言描述", placeholder=SAMPLES[0][1], key="vecto-text", max_chars=500)
                    submitted = st.form_submit_button("搜索图片", type="primary", use_container_width=True)
        else:
            with st.form("image-search", border=False):
                upload = st.file_uploader("参考图片", type=["jpg", "jpeg", "png", "webp"])
                image_mode = st.radio("图片匹配", ["语义相似", "近重复"], horizontal=True)
                sample = st.checkbox("使用图库首张图片")
                submitted = st.form_submit_button("搜索相似图片", type="primary", use_container_width=True)

    result_key = (key, mode, method, build, query, k, depth, k0, batch_size,
                  image_mode if mode == "图片搜图" else None, budget, protocol, route,
                  edited if method in ADAPTIVE_MODES else None)
    if submitted:
        st.session_state.pop("vecto-result", None)
        try:
            if mode == "文本搜图" and not text.strip():
                raise ValueError("请输入描述，或点击一个示例。")
            if mode == "图片搜图" and upload is None and not sample:
                raise ValueError("请上传图片，或勾选图库样例。")
            with st.spinner("正在准备检索资源并执行查询…"):
                started = perf_counter()
                bundle = _bundle(path)
                index = encoder = None
                if algorithm:
                    import faiss

                    faiss.omp_set_num_threads(1)
                    index = _index(settings.indexes, path, build)
                    encoder = _encoder(settings, repr(selected["model"]))
                preview = None
                if method in ADAPTIVE_MODES:
                    atlas = _atlas(settings.indexes, path, atlas_revision(settings.indexes, key))
                    bm25 = _bm25(settings.indexes, path) if protocol == "demo-human-full" else None
                    report = latest_policy(settings.results, key, atlas) if route == "Learned Base+D" and algorithm == "Flat" else None
                    policy = None
                    costs = dict(DEFAULT_COST)
                    if report:
                        options = report["config"]["budgets_ms"]
                        budget_key = str(max((value for value in options if value <= BUDGETS[budget]), default=options[0]))
                        policy = report["policies"][budget_key]["Learned Base+D"]
                        costs |= report["estimated_cost_ms"]
                    elif route == "Learned Base+D":
                        st.info("学习策略需要匹配的图库、仅图像协议和 Flat 索引。当前使用规则路由。")
                    searcher = AdaptiveSearch(bundle, TextRetriever(bundle.records, encoder, index, build, query, bm25),
                        lambda records: fetch_images(settings.data, records), atlas, lambda: _blip(settings, *blip_options(settings)),
                        lambda: _grounder(settings), costs=costs, policy=policy)
                    resources_ms = (perf_counter() - started) * 1000
                    result = searcher.search(SearchRequest(text, key, method, k, BUDGETS[budget], protocol,
                                                           QuerySpec.from_dict(json.loads(edited))))
                    result.timing["ui_resources_ms"] = resources_ms
                    detail = text.strip()
                elif mode == "文本搜图":
                    bm25 = _bm25(settings.indexes, path) if method in (BM25, HYBRID) else None
                    reranker = _blip(settings, *blip_options(settings)) if method == BLIP else None
                    result = TextRetriever(bundle.records, encoder, index, build, query, bm25).search(
                        text, method, k, depth=depth, k0=k0, reranker=reranker,
                        load_images=lambda records: fetch_images(settings.data, records),
                        batch_size=batch_size,
                    )
                    detail = text.strip()
                else:
                    engine = SearchEngine(bundle.records, encoder)
                    if sample:
                        record = bundle.records[0]
                        raw = fetch_images(settings.data, [record])[record.id]
                        detail = f"图库样例 {record.filename}"
                    else:
                        raw = upload.getvalue()
                        detail = upload.name
                    result = engine.image(raw, index, build, query, k, exclude_exact=image_mode == "语义相似")
                    preview = thumbnail(raw, (420, 270))
                st.session_state["vecto-result"] = (result_key, result, detail, preview)
        except (ImportError, OSError, RuntimeError, ValueError, Image.DecompressionBombError) as exc:
            st.error(f"检索失败。{exc}")
    saved = st.session_state.get("vecto-result")
    if saved and saved[0] == result_key:
        if method in ADAPTIVE_MODES:
            show_adaptive(settings, _bundle(path), saved[1])
        else:
            _show_hits(settings, key, saved[1], _bundle(path).records, method, algorithm, saved[2], k, saved[3])
