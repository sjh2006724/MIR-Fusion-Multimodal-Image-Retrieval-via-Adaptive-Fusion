from base64 import b64encode
from io import BytesIO

import streamlit as st

from utils.cache import available_caches
from utils.data_loader import Flickr30k
from web.common import page_heading


@st.cache_data(max_entries=3, show_spinner=False)
def _preview(root, signature):
    del signature  # Included in the cache key for Parquet changes.
    from PIL import ImageOps

    dataset = Flickr30k(root, "test")
    photos = []
    for batch in dataset.batches(3, 3):
        for _, image in batch:
            tile = ImageOps.fit(image, (420, 320))
            output = BytesIO()
            tile.save(output, format="JPEG", quality=83)
            photos.append(b64encode(output.getvalue()).decode("ascii"))
    return photos


def home(settings, search, benchmark):
    try:
        sample = Flickr30k(settings.data, "test")
        photos = _preview(settings.data, sample.signature())
    except (OSError, ValueError, ImportError):
        photos = []
    if photos:
        images = "".join(f'<img src="data:image/jpeg;base64,{photo}" alt="Flickr30K 样例图片">' for photo in photos)
        preview = f'<div><div class="vs-mosaic">{images}</div><div class="vs-mosaic-label">Flickr30K · 测试集样例</div></div>'
    else:
        preview = (
            '<div class="vs-path"><div>文字描述 / 上传图片</div><span>↓</span>'
            '<div>CLIP 共享向量空间</div><span>↓</span><div>FAISS Top-K 图片</div></div>'
        )
    st.html(
        '<section class="vs-hero"><div>'
        '<div class="vs-eyebrow">数据挖掘课程项目</div>'
        '<h1>VectoSearch</h1><h2>跨模态语义图文检索</h2>'
        '<p>用一句描述寻找图片，或上传照片寻找语义相近的场景。'
        '结合语义与关键词，或用 BLIP 对候选图片重新排序。</p></div>'
        f'{preview}</section>'
    )
    first, second, _ = st.columns([1.15, 1.15, 3])
    first.page_link(search, label="开始检索", icon=":material/search:", use_container_width=True)
    second.page_link(benchmark, label="查看性能对比", icon=":material/monitoring:", use_container_width=True)
    try:
        caches = available_caches(settings)
    except OSError:
        caches = []
    if caches:
        st.caption(f"已就绪 · {len(caches)} 份图库缓存 · 默认图库 {caches[0]['count']:,} 张")
    else:
        st.info("首次使用请在项目目录运行 `python prepare.py --split test`，完成后打开图文搜索。")

    st.subheader("一次查询如何完成")
    tiles = (
        ("文字或图片", "自然语言描述和参考图片都可作为查询。"),
        ("CLIP 编码", "ViT-B-32 把文字和图片映射到同一个向量空间。"),
        ("FAISS 检索", "按照归一化向量的内积查找最相关的图片。"),
        ("图片结果", "查看余弦相似度、原始描述和各阶段耗时。"),
    )
    for column, (title, description) in zip(st.columns(4), tiles):
        column.html(f'<div class="vs-tile"><strong>{title}</strong><span>{description}</span></div>')
