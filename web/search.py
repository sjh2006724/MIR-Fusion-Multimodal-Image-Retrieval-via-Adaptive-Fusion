from html import escape

import streamlit as st
from PIL import Image

from models.clip_encoder import ClipEncoder
from retrieval.index_builder import ALGORITHMS, BuildOptions, QueryOptions, default_nlist
from retrieval.index_manager import load_or_build
from retrieval.search_engine import SearchEngine
from utils.cache import Embeddings, available_caches
from utils.data_loader import fetch_images, thumbnail
from web.common import page_heading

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


def _show_hits(settings, key, result, algorithm, detail, k, preview):
    st.subheader("检索结果")
    columns = st.columns(3)
    columns[0].metric("查询编码", f"{result.encode_ms:.1f} ms", help="包含文字分词或图片解码及 CLIP 推理。")
    columns[1].metric("索引搜索", f"{result.index_ms:.3f} ms", help="FAISS 查询耗时，索引构建和图片加载另计。")
    columns[2].metric("返回图片", f"{len(result.hits)} / {k}")
    st.html(f'<p class="vs-meta">{escape(algorithm)} · {escape(detail)}</p>')
    if preview:
        st.image(preview, caption="查询图片", width=250)
    if result.excluded:
        st.caption(f"已排除 {result.excluded} 张与查询图解码像素完全相同的图库图片。")
    if len(result.hits) < k:
        st.info("当前索引的候选集少于所选 Top-K。IVF-Flat 可以增大 nprobe，或切换 Flat 查看整个图库。")
    if not result.hits:
        return
    records = tuple(hit.record for hit in result.hits)
    try:
        tiles = _tiles(settings.data, key, records)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"无法从 Parquet 读取结果图片。{exc}")
        return
    for start in range(0, len(result.hits), 3):
        columns = st.columns(3)
        for offset, (column, hit) in enumerate(zip(columns, result.hits[start:start + 3])):
            record = hit.record
            with column.container(border=True):
                st.image(tiles[record.id], use_container_width=True)
                st.html(
                    '<div class="vs-result">'
                    f'<strong>第 {start + offset + 1} 名</strong>'
                    f'<span class="vs-score">余弦相似度 {hit.score:.3f}</span></div>'
                    f'<div class="vs-meta">{escape(record.filename)} · {escape(record.split)}</div>'
                )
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

    controls, input_panel = st.columns([1, 2.3], gap="large")
    with controls.container(border=True):
        st.subheader("检索设置")
        selected = st.selectbox("图库", caches, format_func=_label)
        count, key = selected["count"], selected["key"]
        algorithm = st.selectbox("索引算法", ALGORITHMS)
        k = st.select_slider(
            "Top-K", options=list(range(1, min(24, count) + 1)),
            value=min(9, count), key=f"top-k-{count}",
        )
        build, query = _options(count, algorithm)

    with input_panel.container(border=True):
        mode = st.radio("查询类型", ["文本搜图", "图片搜图"], horizontal=True)
        path = settings.embeddings / key
        if mode == "文本搜图":
            def set_sample(value):
                st.session_state["vecto-text"] = value

            st.caption("试试这些查询")
            for column, (label, value) in zip(st.columns(3), SAMPLES):
                column.button(label, on_click=set_sample, args=(value,), use_container_width=True)
            with st.form("text-search", border=False):
                text = st.text_input("自然语言描述", placeholder=SAMPLES[0][1], key="vecto-text", max_chars=500)
                submitted = st.form_submit_button("搜索图片", type="primary", use_container_width=True)
        else:
            with st.form("image-search", border=False):
                upload = st.file_uploader("参考图片", type=["jpg", "jpeg", "png", "webp"])
                sample = st.checkbox("使用图库首张图片演示自身排除")
                submitted = st.form_submit_button("搜索相似图片", type="primary", use_container_width=True)

    if submitted:
        st.session_state.pop("vecto-result", None)
        try:
            if mode == "文本搜图" and not text.strip():
                raise ValueError("请输入描述，或点击一个示例。")
            if mode == "图片搜图" and upload is None and not sample:
                raise ValueError("请上传图片，或勾选图库样例。")
            with st.spinner("正在准备检索资源并执行查询…"):
                import faiss

                faiss.omp_set_num_threads(1)
                bundle = _bundle(path)
                index = _index(settings.indexes, path, build)
                encoder = _encoder(settings, repr(selected["model"]))
                engine = SearchEngine(bundle.records, encoder)
                preview = None
                if mode == "文本搜图":
                    result = engine.text(text, index, build, query, k)
                    detail = text.strip()
                else:
                    if sample:
                        record = bundle.records[0]
                        raw = fetch_images(settings.data, [record])[record.id]
                        detail = f"图库样例 {record.filename}"
                    else:
                        raw = upload.getvalue()
                        detail = upload.name
                    result = engine.image(raw, index, build, query, k)
                    preview = thumbnail(raw, (420, 270))
                st.session_state["vecto-result"] = (key, mode, result, algorithm, detail, k, preview)
        except (ImportError, OSError, RuntimeError, ValueError, Image.DecompressionBombError) as exc:
            st.error(f"检索失败。{exc}")
    saved = st.session_state.get("vecto-result")
    if saved and saved[:2] == (key, mode):
        _show_hits(settings, key, *saved[2:])
