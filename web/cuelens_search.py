from base64 import b64encode
from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import faiss
import streamlit as st
from PIL import Image, ImageDraw
from streamlit.components.v1 import declare_component

from config import ROOT
from constraints.grounder import GroundingDino, iou
from cuelens.evaluate import models
from cuelens.features import FACETS, crop
from cuelens.gallery import Gallery, available_galleries
from cuelens.regions import pixels
from cuelens.search import IMAGE, JOINT, TEXT, VISUAL_DEFAULTS, Calibration, Query, Search
from utils.cache import read_json
from utils.data_loader import decode_image

pick_box = declare_component("cuelens_box_picker", path=str(ROOT / "assets" / "box_picker"))


@st.cache_resource(max_entries=3, show_spinner=False)
def _gallery(path, algorithm):
    return Gallery.load(path, algorithm)


@st.cache_resource(max_entries=2, show_spinner=False)
def _models(settings, path):
    return models(settings, _gallery(path, None))[:2]


@st.cache_resource(max_entries=1, show_spinner=False)
def _grounder(settings):
    return GroundingDino(settings)


@st.cache_data(max_entries=128, show_spinner=False)
def _raw(path, key, row):
    return _gallery(path, None).raw(_gallery(path, None).photos[row])


def examples(galleries):
    file = ROOT / "assets" / "cuelens_cases.json"
    if not file.is_file():
        return []
    cases = []
    for case in read_json(file):
        matching = next((info for _, info in galleries if (
            info["dataset"], info["split"], info["limit"], info["protocol"]
        ) == (case["dataset"], case["split"], case["limit"], "grid-proposals")), None)
        if matching:
            cases.append(case | {"gallery_key": matching["key"]})
    return cases


def _chart_image(image, boxes):
    drawn = image.copy()
    draw = ImageDraw.Draw(drawn)
    for box, color in boxes:
        if box:
            draw.rectangle(box, outline=color, width=max(2, min(image.size) // 100))
    return drawn


def _reference(gallery, replay):
    source = st.radio("参考图来源", ("图库", "上传"), horizontal=True, key="cue-source")
    if source == "上传":
        upload = st.file_uploader("参考照片", type=["png", "jpg", "jpeg", "webp"], key="cue-upload")
        return (upload.getvalue(), None) if upload else (None, None)
    ids = [item.id for item in gallery.photos]
    selected = st.selectbox(
        "参考图", ids,
        index=ids.index(replay["reference_id"]) if replay and replay["reference_id"] in ids else 0,
        key=f"cue-reference-{gallery.info['key']}-{replay['id'] if replay else 'manual'}",
    )
    return _raw(gallery.path, gallery.info["key"], ids.index(selected)), selected


def _rectangle(image, initial):
    tile = image.copy()
    tile.thumbnail((740, 410))
    stream = BytesIO()
    tile.save(stream, format="JPEG", quality=88)
    src = "data:image/jpeg;base64," + b64encode(stream.getvalue()).decode("ascii")
    identity = sha256(stream.getvalue() + repr(initial).encode()).hexdigest()[:16]
    pointer = pick_box(
        src=src, width=image.width, height=image.height, box=initial,
        default=initial, key=f"cue-box-{identity}",
    )
    with st.expander("输入原图坐标"):
        fields = st.columns(4)
        key = f"{identity}-{pointer}"
        bounds = [image.width, image.height, image.width, image.height]
        box = tuple(field.number_input(label, 0, bound, int(value), key=f"{key}-{label}")
                    for field, label, bound, value in zip(fields, ("x1", "y1", "x2", "y2"), bounds, pointer))
    return box


def _evidence(settings, gallery, reference, query, results):
    candidates = [(method, rank, hit) for method, hits in results.items() for rank, hit in enumerate(hits, 1)]
    if not candidates:
        return
    choice = st.selectbox(
        "查看局部证据", range(len(candidates)),
        format_func=lambda i: f"{candidates[i][0]} · 第 {candidates[i][1]} 名 · {gallery.photos[candidates[i][2].photo].id}",
        key="cue-evidence",
    )
    method, rank, hit = candidates[choice]
    photo = gallery.photos[hit.photo]
    original = decode_image(_raw(gallery.path, gallery.info["key"], hit.photo))
    parent = gallery.regions[hit.object_row].box if hit.object_row is not None else None
    region = gallery.regions[hit.region_row].box if hit.region_row is not None else None
    left, center, right = st.columns(3)
    left.image(crop(reference, query.box), caption="参考区域", use_container_width=True)
    center.image(_chart_image(original, ((parent, "#ffb965"), (region, "#54dfb9"))),
                 caption="橙框为对象候选，绿框为最佳局部区域", use_container_width=True)
    if region:
        right.image(crop(original, region), caption="图库匹配区域", use_container_width=True)
    st.caption(
        f"{method} 第 {rank} 名 · 文字召回名次 {hit.text_rank or '—'} · "
        f"视觉召回名次 {hit.image_rank or '—'} · 对象证据 {hit.status}"
    )
    parts = {"类别语义": hit.text, "区域属性": hit.visual, "场景": hit.scene}
    st.caption(" · ".join(f"{name} {value:.3f}" for name, value in parts.items() if value is not None))
    if gallery.info.get("detector") and parent and st.button("用目标文字精查此对象"):
        try:
            with st.spinner("Grounding DINO 正在核验"):
                predictions = _grounder(settings).infer_phrase(original, query.target_text.strip(" .") + ".")
                overlap = [(iou(parent, pixels(item.xyxy, *original.size)), item) for item in predictions]
                verified = [item for score, item in overlap if score >= .5]
                if verified:
                    match = max(verified, key=lambda item: item.score)
                    st.success(f"预测目标框与候选对象重叠。{match.label} · 置信度 {match.score:.2f}")
                else:
                    st.info("Unknown · 没有足够的定位重叠证据")
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            st.warning(f"精查暂不可用。{exc}")


def _results(settings, gallery, reference, query, results, timing, calibration):
    st.divider()
    st.subheader("同一图库，三路搜索")
    titles = {TEXT: "只用目标文字", IMAGE: "只用参考区域与属性", JOINT: "文字与局部属性联合"}
    for column, (method, hits) in zip(st.columns(3), results.items()):
        with column.container(border=True):
            st.markdown(f"**{method}**")
            st.caption(titles[method])
            if not hits:
                st.caption("候选不足")
            for rank, hit in enumerate(hits, 1):
                image = decode_image(_raw(gallery.path, gallery.info["key"], hit.photo))
                image.thumbnail((330, 210))
                st.image(image, caption=f"#{rank} · {gallery.photos[hit.photo].id} · {hit.score:.3f}",
                         use_container_width=True)
    joint = results.get(JOINT, [])
    if joint and (joint[0].status == "Unknown" or min(joint[0].text, joint[0].visual) < .2):
        st.info("当前首位结果的对象或视觉证据有限。可缩小参考框、调整目标词，或增加候选数量。")
    with st.sidebar.expander("查询诊断", expanded=True):
        st.caption(f"文字 {timing['text_candidates']} · 视觉 {timing['visual_candidates']} · "
                   f"交集 {timing['overlap']} · 并集 {timing['union']}")
        st.caption(f"编码 {timing['encode_ms']:.1f} ms · 索引召回 {timing['recall_ms']:.1f} ms · "
                   f"排序 {timing['rank_ms']:.1f} ms")
        st.metric("检索流水线", f"{timing['total_ms']:.1f} ms")
        st.caption(f"同对象弱项融合 · α={calibration.alpha:g} β={calibration.beta:g} λ={calibration.penalty:g}")
    _evidence(settings, gallery, reference, query, results)


def workbench(settings):
    galleries = available_galleries(settings.indexes / "cuelens")
    if not galleries:
        st.info("暂无 CueLens 图库。可先构建 Flickr30K 小样本检索索引。")
        st.code("python -m cuelens.build --dataset flickr --split test --limit 96 --region-cap 2")
        return
    replay = st.session_state.get("cue-replay")
    gallery_index = next((i for i, (_, info) in enumerate(galleries)
                          if replay and info["key"] == replay["gallery_key"]), 0)
    try:
        path, info = st.selectbox(
            "图库", galleries, index=gallery_index, key=f"cue-gallery-{replay['id'] if replay else 'manual'}",
            format_func=lambda item: f"{item[1]['dataset']} · {item[1]['split']} · {item[1]['images']} 张 · {item[1]['protocol']}",
        )
        if replay and replay["gallery_key"] != info["key"]:
            replay = None
        if info["protocol"] == "grid-proposals":
            st.caption("当前图库使用网格定位。对象身份显示 Unknown。")
        left, right = st.columns((1.08, 1))
        with left:
            gallery = _gallery(path, None)
            raw, ref_id = _reference(gallery, replay)
            if not raw:
                return
            image = decode_image(raw)
            box = _rectangle(image, replay["bbox"] if replay and ref_id == replay["reference_id"]
                             else [0, 0, image.width, image.height])
            st.caption(f"拖动图片框选 · 原图像素 {tuple(box)}")
        with right:
            case_id = replay["id"] if replay else "manual"
            if replay and replay.get("note"):
                st.caption(replay["note"])
            target = st.text_input("目标物品（英文）", replay["target_text"] if replay else "",
                                   placeholder="a handbag", key=f"cue-target-{case_id}")
            scene = st.text_input("场景（可选，英文）", replay.get("scene_text", "") if replay else "",
                                  placeholder="on a wooden table", key=f"cue-scene-{case_id}")
            facets = list(FACETS)
            facet = st.selectbox("匹配维度", facets, index=facets.index(replay["facet"]) if replay else 0,
                                 format_func=FACETS.get, key=f"cue-facet-{case_id}")
            algorithm = st.selectbox("FAISS 索引", info["algorithms"], key=f"cue-index-{info['key']}")
            depth = st.slider("每路候选数量", 3, 100, 30, key="cue-depth")
            k = st.select_slider("每路展示图片数", (1, 2, 3, 4, 5, 6), value=3, key="cue-top-k")
            submitted = st.button("搜索", type="primary", key="cue-submit")
        calibration = Calibration(visual=VISUAL_DEFAULTS[facet])
        for report_file in sorted(settings.results.glob("v2-cuelens-quality-*.json"), reverse=True):
            try:
                config = read_json(report_file)["config"]
                if info["key"] in (config["gallery"]["key"], config["validation_key"]):
                    calibration = Calibration(**config["calibration"])
                    calibration = replace(calibration, visual=config["visual_bounds"].get(facet, VISUAL_DEFAULTS[facet]))
                    break
            except (OSError, KeyError, ValueError, TypeError):
                continue
        query = Query(box, facet, target, scene, ref_id,
                      tuple(replay.get("exclude_ids", [])) if replay and ref_id == replay["reference_id"] else ())
        token = (info["key"], algorithm, sha256(raw).hexdigest(), query, depth, k, repr(calibration))
        if submitted:
            with st.spinner("编码参考框并检索图库…"):
                encoder, appearance = _models(settings, path)
                faiss.omp_set_num_threads(1)
                engine = Search(_gallery(path, algorithm), encoder, appearance, algorithm)
                results, timing = engine.run(query, image, k, max(depth, k), calibration)
                st.session_state["cue-result"] = token, results, timing
        saved = st.session_state.get("cue-result")
        if saved and saved[0] == token:
            _results(settings, gallery, image, query, saved[1], saved[2], calibration)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, Image.DecompressionBombError) as exc:
        st.error(f"当前查询无法完成。{exc}")
