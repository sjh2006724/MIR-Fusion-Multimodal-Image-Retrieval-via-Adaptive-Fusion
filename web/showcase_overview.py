"""Real FashionIQ cases presented as a shoppable-style editorial grid."""

from html import escape

import streamlit as st

from cuelens.cir.retrieval import EQUAL
from web.cir_experiments import DEMO_CASES, demo_data, photo, visual_rows
from web.cir_widgets import CATEGORY
from web.cir_dual_study import overview as dual_overview


def _pair(data, row):
    hit = row["methods"][f"{EQUAL} / correct"]["top"][0]
    return (
        '<div class="sc-pair">'
        + photo(data, row["reference"], "参考图")
        + '<span class="sc-pair-arrow" aria-hidden="true">→</span>'
        + photo(data, hit["image_id"], "等权 RRF · 第 1 名")
        + '</div>'
    )


def _open_case(row, search_page):
    st.session_state["studio-example"] = row["id"]
    st.switch_page(search_page)


def showcase_overview(settings, search_page, replay_page, experiments_page):
    rows = visual_rows(settings)
    data = demo_data(settings)
    cases = [(label, rows[query_id]) for query_id, label in DEMO_CASES.items()]
    featured_label, featured = cases[0]

    st.html(
        '<section class="sc-hero"><div class="sc-hero-copy">'
        '<h1 lang="en">MIR-Fusion: '
        '<span class="sc-title-description">Multimodal Image Retrieval via Feature Fusion</span></h1>'
        '<p>带上一张参考图，再说出你想改的颜色、图案或剪裁。'
        '检索会同时参考图片的视觉细节和你的修改意图。</p>'
        '<p class="sc-hero-source">FashionIQ · 真实服饰图库</p>'
        '</div><div class="sc-hero-gallery">'
        f'<h2>{escape(featured_label)}</h2>'
        f'{_pair(data, featured)}'
        f'<p class="sc-edit" lang="en">{escape(featured["edit"])}</p>'
        '</div></section>'
    )
    with st.container(key="sc-hero-actions"):
        launch, replay, _ = st.columns([1, 1, 1.45], gap="medium")
        if launch.button("试用图文检索", type="primary", width="stretch"):
            _open_case(featured, search_page)
        replay.page_link(replay_page, label="查看检索回放", icon=":material/compare:", width="stretch")

    dual_overview(settings, experiments_page)

    st.html(
        '<header class="sc-section"><h2>挑一个案例</h2>'
        '<p>Phase 11 等权 RRF 回放，展示不同服装与指令的真实第一名。</p></header>'
    )
    with st.container(key="sc-case-grid"):
        for column, (label, row) in zip(st.columns(3, gap="medium"), cases, strict=True):
            original = row["methods"][f"{EQUAL} / correct"]["target_rank"]
            alternate = row["methods"][f"{EQUAL} / wrong"]["target_rank"]
            category = CATEGORY[row["category"]].split(" · ")[0]
            with column, st.container(border=True):
                st.html(
                    '<article class="sc-case">'
                    f'<p class="sc-category">{escape(category)}</p>'
                    f'<h3>{escape(label)}</h3>{_pair(data, row)}'
                    f'<p class="sc-edit" lang="en">{escape(row["edit"])}</p>'
                    '<p class="sc-case-evidence">换图后，同一官方目标从'
                    f'<strong>第 {original:,} 名</strong>变为<strong>第 {alternate:,} 名</strong></p>'
                    '</article>'
                )
                if st.button("用这张图检索", key=f"sc-case-{row['id']}", width="stretch"):
                    _open_case(row, search_page)
    st.caption("Phase 11 的 60 条配对换图统计见「实验结果 → Phase 11 归档」。")

    st.html(
        '<section class="sc-motivation"><h2>为什么要把图片和文字一起用？</h2>'
        '<p>“更正式一些”是相对的。同一句话用在条纹衬衫和休闲上衣上，应该得到不同结果。'
        '参考图给出要延续的视觉信息，文字给出修改方向；检索需要在同一张候选图上兼顾两者。</p>'
        '</section>'
        '<header class="sc-section"><h2>适用场景</h2></header>'
    )
    for column, (title, description) in zip(
        st.columns(3, gap="medium"),
        (("找相似款", "从一件喜欢的衣服出发，找图案相近、袖长不同的替代款。"),
         ("选品与搭配", "用同一件参考商品测试不同配色或剪裁指令，快速扫一遍候选。"),
         ("跨品类找设计灵感", "框选参考图的图案或纹理，在另一个品类中查找相似视觉元素。")),
        strict=True,
    ):
        column.html(f'<article class="sc-scenario"><h3>{escape(title)}</h3>'
                    f'<p>{escape(description)}</p></article>')
