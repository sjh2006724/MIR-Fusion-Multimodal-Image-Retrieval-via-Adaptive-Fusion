"""Display FashionIQ and uploaded reference images in the Showcase style."""

import streamlit as st

from web.cir_experiments import photo

UPLOAD_TYPES = ("jpg", "jpeg", "png", "webp")
SEARCH_ERRORS = (OSError, ValueError, RuntimeError, ImportError, KeyError)


def _remember_upload(key, uploads, slot):
    file = st.session_state[key]
    if file is None:
        uploads.pop(slot, None)
    else:
        uploads[slot] = file.getvalue()


def reference_upload(label, key, uploads, slot, *, disabled=False):
    """Keep uploaded bytes when Streamlit removes a hidden uploader."""
    file = st.file_uploader(
        label, type=UPLOAD_TYPES, key=key, disabled=disabled,
        on_change=_remember_upload, args=(key, uploads, slot),
    )
    payload = uploads.get(slot)
    if payload is not None and file is None and not disabled:
        st.caption("已保留上传的参考图。")
    return payload if not disabled else None


def show_reference(data, reference, label):
    if reference.payload is None:
        st.html(photo(data, reference.image_id, label))
    else:
        try:
            st.image(reference.image(data), width="stretch", caption=label)
        except (ValueError, OSError):
            st.warning("无法读取上传图片。")
