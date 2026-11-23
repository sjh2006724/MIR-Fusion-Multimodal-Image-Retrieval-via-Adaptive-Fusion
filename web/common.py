from html import escape

import streamlit as st


def page_heading(label, title, subtitle):
    st.html(
        '<header class="vs-page">'
        f'<div class="vs-eyebrow">{escape(label)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></header>'
    )
