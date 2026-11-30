"""Fashionpedia reference cases and live retrieval replay."""

import streamlit as st

from cuelens.cir.fashionpedia import examples
from web.cir_search import (LIVE_ERRORS, PREPARE, available_methods, category_name,
                            result_columns, retrieve, workbench_data)
from web.cir_widgets import name as method_name, photo
from web.common import page_heading


def open_case(case_id, search_page):
    st.session_state["studio-example"] = case_id
    st.switch_page(search_page)


def overview(settings, search_page, replay_page):
    page_heading("MIR-Fusion Studio", "Fashionpedia 组合图像检索",
                 "选择一张参考图，再描述你想改变的颜色、图案或剪裁。")
    search, compare, style = st.columns(3)
    search.page_link(search_page, label="打开检索工作台", icon=":material/search:", width="stretch")
    compare.page_link(replay_page, label="比较两张参考图", icon=":material/compare:", width="stretch")
    if style.button("试用跨类别样式", width="stretch"):
        st.session_state["studio-mode"] = "跨类别样式"
        st.switch_page(search_page)
    data = workbench_data(settings)
    if data is None:
        return
    st.caption(f"Fashionpedia · {data.split} · {len(data.files):,} 张图片 · {len(data.categories)} 个服饰类别")
    cases = examples(data)
    if cases:
        for column, (case_id, case) in zip(st.columns(len(cases)), cases.items(), strict=True):
            with column, st.container(border=True):
                st.html(photo(data, case.reference, "参考图"))
                st.markdown(f"**{case.label}**")
                st.caption(case.edit)
                if st.button("用这张图检索", key=case_id, width="stretch"):
                    open_case(case_id, search_page)


def replay(settings):
    page_heading("Fashionpedia", "一条指令，两张参考图",
                 "使用同一候选池和修改指令，比较两张参考图的实时 Top-3 检索结果。")
    data = workbench_data(settings)
    if data is None:
        return
    cases = examples(data)
    if not cases:
        st.info("当前划分没有可用的配对演示图片。")
        return
    case_col, method_col = st.columns(2)
    case_id = case_col.selectbox("演示案例", tuple(cases), format_func=lambda key: cases[key].label)
    case = cases[case_id]
    labels = ("原参考图", "同类替换参考图")
    references = (case.reference, case.alternate)
    for col, label, image_id in zip(st.columns(2), labels, references, strict=True):
        col.html(photo(data, image_id, label))
    st.caption(f"{category_name(case.category)} · {len(data.ids(case.category, 'full')):,} 张候选图")
    edit = st.text_input("修改指令", value=case.edit, max_chars=450, key=f"{case_id}-replay-edit")
    methods = available_methods(data)
    if not methods:
        st.info("构建 Fashionpedia 向量索引后可运行对照。")
        st.code(PREPARE)
        return
    method = method_col.selectbox("排序方法", methods, format_func=method_name)
    token = (data.output, case_id, edit, method)
    if st.button("运行换图对照", type="primary", disabled=not edit.strip()):
        try:
            with st.spinner("正在检索两组结果"):
                groups = [(label, retrieve(settings, data, data.image(iid), case.category, edit,
                                           references, method, 3)[0])
                          for label, iid in zip(labels, references, strict=True)]
            st.session_state["fashionpedia-replay"] = (token, groups)
        except LIVE_ERRORS as exc:
            st.error(f"对照检索失败。{exc}")
    result = st.session_state.get("fashionpedia-replay")
    if result and result[0] == token:
        result_columns(data, result[1])
