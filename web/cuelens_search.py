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
from cuelens.opt_rank import FINAL, FINAL_VERSION, Redetector
from cuelens.regions import pixels
from cuelens.search import IMAGE, JOINT, ROLE_CONFIDENCE, TEXT, VISUAL_DEFAULTS, Calibration, Match, Query, Search
from utils.cache import read_json
from utils.data_loader import decode_image
from web import phase5_views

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


def examples(galleries, settings=None):
    file = ROOT / "assets" / "cuelens_cases.json"
    if not file.is_file():
        return []
    cases = []
    for case in read_json(file):
        matching = next((info for _, info in galleries if (
            info["dataset"], info["split"], info.get("limit"), info["protocol"]
        ) == (case["dataset"], case["split"], case["limit"], "grid-proposals")), None)
        if matching:
            cases.append(case | {"gallery_key": matching["key"]})
    if settings:
        root = settings.results.parent / "data_paco"
        for file in (root / "val-reviewed.json", root / "val-compact-reviewed.json", root / "val-draft.json"):
            if not file.is_file():
                continue
            document = read_json(file)
            if not any(info["key"] == document["gallery_key"] for _, info in galleries):
                continue
            added = set()
            for item in document["queries"]:
                if item["reference_category"] == item["target_text"] or item["facet"] in added:
                    continue
                additions = {"gallery_key": document["gallery_key"],
                             "label": f"PACO-LVIS · {FACETS[item['facet']]} · {item['reference_category']} → {item['target_text']}",
                             "note": ("人工复核过的开发查询" if document["stage"] == "reviewed"
                                      else "开发查询预览 · 相关候选待人工复核")}
                cases.append(item | additions)
                added.add(item["facet"])
            break
    if settings:
        plan = phase5_views.report(settings, "split.json")
        if plan:
            selected = plan["splits"]["test"]
            gallery = next((info for path, info in galleries if path.name == selected["gallery"]), None)
            if gallery and selected["queries"]:
                case = selected["queries"][0]
                cases.append(case | {"gallery_key": gallery["key"],
                             "label": f"Fashionpedia 纹理试点 · {case['target_text']}",
                             "note": "可使用同一参考框输入其他服饰类别，检查真实排名变化及匹配证据。"})
    return sorted(cases, key=lambda item: not item["label"].startswith("Fashionpedia"))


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


def _rectangle(image, initial, namespace="primary"):
    tile = image.copy()
    tile.thumbnail((740, 410))
    stream = BytesIO()
    tile.save(stream, format="JPEG", quality=88)
    src = "data:image/jpeg;base64," + b64encode(stream.getvalue()).decode("ascii")
    identity = sha256(stream.getvalue() + repr((namespace, initial)).encode()).hexdigest()[:16]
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


def _frozen_for(settings, info):
    path = settings.results / "cuelens-opt-frozen.json"
    try:
        config = read_json(path)
        if (config["method_version"] == FINAL_VERSION
                and info["key"] in config["gallery_keys"].values()):
            return config
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def _show_ranked_evidence(key, index):
    st.session_state[key] = index



def _evidence(settings, gallery, reference, query, results, key="cue-evidence", extra_reference=None):
    candidates = [(method, rank, hit) for method, hits in results.items() for rank, hit in enumerate(hits, 1)]
    if not candidates:
        return
    if st.session_state.get(key) not in range(len(candidates)):
        st.session_state[key] = next((i for i, item in enumerate(candidates) if item[0] in (phase5_views.ALM, FINAL)), 0)
    choice = st.selectbox(
        "查看局部证据", range(len(candidates)),
        format_func=lambda i: f"{candidates[i][0]} · 第 {candidates[i][1]} 名 · {gallery.photos[candidates[i][2].photo].id}",
        key=key,
    )
    method, rank, hit = candidates[choice]
    photo = gallery.photos[hit.photo]
    original = decode_image(_raw(gallery.path, gallery.info["key"], hit.photo))
    parent = hit.object_box or (gallery.regions[hit.object_row].box if hit.object_row is not None else None)
    region = hit.region_box or (gallery.regions[hit.region_row].box if hit.region_row is not None else None)
    left, center, right = st.columns(3)
    left.image(crop(reference, query.box), caption="参考区域", use_container_width=True)
    caption = "橙框为对象候选，绿框为最佳局部区域" if parent or region else "候选原图"
    center.image(_chart_image(original, ((parent, "#ffb965"), (region, "#54dfb9"))),
                 caption=caption, use_container_width=True)
    if method == "Qwen-TV":
        st.caption(f"Qwen 原生相关分 {hit.score:.3f} · 整图评分")
    if region:
        right.image(crop(original, region), caption="图库匹配区域", use_container_width=True)
    if extra_reference is not None and hit.extra_region_row is not None:
        a, b = st.columns(2)
        a.image(crop(extra_reference, query.extra_box), caption="第二参考区域", use_container_width=True)
        extra_box = gallery.regions[hit.extra_region_row].box
        b.image(crop(original, extra_box), caption=f"同一对象内的第二匹配区域 · {hit.extra_visual:.3f}",
                use_container_width=True)
    st.caption(
        f"{method} 第 {rank} 名 · 文字召回名次 {hit.text_rank or '—'} · "
        f"视觉召回名次 {hit.image_rank or '—'} · 对象证据 {hit.status}"
    )
    parts = {"类别语义": hit.text, "区域属性": hit.visual, "场景": hit.scene}
    st.caption(" · ".join(f"{name} {value:.3f}" for name, value in parts.items() if value is not None))
    if hit.text_raw is not None or hit.feature_type:
        properties = {
            "文字原始分": hit.text_raw, "整图文字原始分": hit.global_text_raw,
            "类别匹配分": hit.category_score, "目标区域 CLIP 原始分": hit.category_text_raw,
            "属性原始相似度": hit.visual_raw, "属性校准分": hit.visual,
            "视觉残差": hit.visual_residual, "最终排序分": hit.score,
        }
        st.caption(" · ".join(f"{name} {value:.3f}" for name, value in properties.items() if value is not None)
                   + " · 分数表示相对匹配度")
        if hit.feature_type:
            st.caption(f"{hit.feature_type} · 区域 {hit.region_id or '—'} · 对象框 {tuple(parent) if parent else '—'}"
                       f" · 属性框 {tuple(region) if region else '—'} · 框内背景可能影响相似度")
        if hit.redetection_attempted:
            st.caption("已按目标词尝试重定位" + (" · 使用重定位框" if hit.redetected else " · 未使用重定位框"))
        if hit.unknown_reason:
            reasons = {
                "no reliable target region": "缺少可靠目标区域",
                "attribute feature unavailable": "属性特征不可用",
                "attribute branch not validated": "开发集未支持当前属性分支",
                "redetection unavailable": "重定位暂不可用",
                "facet not validated; text fallback": "此图库的该属性未通过开发门槛",
            }
            st.info(f"Unknown · {reasons.get(hit.unknown_reason, hit.unknown_reason)} · 使用文字分继续排序")
    phase5_views.patch_evidence(hit, reference, original, query, region)
    if gallery.info.get("detector") and parent and st.button("用目标文字精查此对象", key=f"{key}-confirm"):
        try:
            with st.spinner("Grounding DINO 正在核验"):
                predictions = _grounder(settings).infer_phrase(original, query.target_text.strip(" .") + ".")
                overlap = [(iou(parent, pixels(item.xyxy, *original.size)), item) for item in predictions]
                verified = [item for score, item in overlap if score >= .5 and item.score >= ROLE_CONFIDENCE]
                if verified:
                    match = max(verified, key=lambda item: item.score)
                    st.success(f"预测目标框与候选对象重叠。{match.label} · 置信度 {match.score:.2f}")
                else:
                    st.info("Unknown · 没有足够的定位重叠证据")
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            st.warning(f"精查暂不可用。{exc}")


def _results(settings, gallery, reference, query, results, timing, calibration, extra_reference=None):
    st.divider()
    st.subheader("同一图库，三路搜索")
    titles = {TEXT: "只用目标文字", IMAGE: "只用参考区域与属性", JOINT: "原版同对象联合",
              FINAL: "目标对象绑定与视觉残差", phase5_views.ALM: "按目标对象聚合 Patch 匹配",
              "Qwen-TV": "原生图文精排"}
    evidence_key = "cue-live-evidence"
    evidence_index = 0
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
                st.button("查看这张图的证据", key=f"{evidence_key}-open-{evidence_index}",
                          on_click=_show_ranked_evidence, args=(evidence_key, evidence_index))
                evidence_index += 1
    joint = results.get(phase5_views.ALM, results.get(FINAL, results.get(JOINT, [])))
    if joint and (joint[0].status == "Unknown" or
                  min((v for v in (joint[0].text, joint[0].visual) if v is not None), default=1.) < .2):
        st.info("当前首位结果的对象或视觉证据有限。可缩小参考框、调整目标词，或增加候选数量。")
    with st.sidebar.expander("查询诊断", expanded=True):
        st.caption(f"文字 {timing['text_candidates']} · 视觉 {timing['visual_candidates']} · "
                   f"交集 {timing['overlap']} · 并集 {timing['union']}")
        st.caption(f"编码 {timing['encode_ms']:.1f} ms · 索引召回 {timing['recall_ms']:.1f} ms · "
                   f"排序 {timing['rank_ms']:.1f} ms")
        st.metric("检索流水线", f"{timing['total_ms']:.1f} ms")
        if timing.get("phase5"):
            st.caption(f"精排候选 {timing['shortlist']} · Patch 提取和缓存 {timing.get('patch_io_and_extract_ms',0):.1f} ms"
                       f" · 局部匹配 {timing.get('local_match_ms',0):.1f} ms")
            if "qwen_ms" in timing:
                st.caption(f"Qwen 精排 {timing['qwen_ms']:.1f} ms · 模型准备 {timing['qwen_model_ready_ms']:.1f} ms")
        elif FINAL in results:
            st.caption(f"区域证据 {timing['cached_evidence_ms']:.1f} ms · "
                       f"重定位 {timing['redetect_ms']:.1f} ms · 融合 {timing['fusion_ms']:.1f} ms")
        else:
            st.caption(f"同对象弱项融合 · α={calibration.alpha:g} β={calibration.beta:g} λ={calibration.penalty:g}")
    _evidence(settings, gallery, reference, query, results, key=evidence_key, extra_reference=extra_reference)


def _report_replay(settings, gallery, replay):
    photos = {photo.id: photo for photo in gallery.photos}
    reference = decode_image(gallery.raw(photos[replay["reference_id"]]))
    query = Query(tuple(replay["bbox"]), replay["facet"], replay["target_text"], replay.get("scene_text", ""))
    history = replay["report_replay"]
    st.subheader("报告中的检索结果")
    size_label = "共同候选池" if history.get("review_protocol") in ("compact-fixed-pool", "paco-proxy-fixed", "phase5-proxy-fixed") else "每路候选"
    st.caption(f"{history['run_id']} · {history['protocol']} · {size_label} {history['depth']}")
    methods = list(history["rankings"])
    method = st.selectbox("报告方法", methods, index=methods.index(phase5_views.ALM) if phase5_views.ALM in methods else (methods.index(FINAL) if FINAL in methods else 0),
                          key=f"cue-report-method-{replay['id']}")
    fields = Match.__dataclass_fields__
    if method == "Qwen-TV":
        by_id = {photo.id: i for i, photo in enumerate(gallery.photos)}
        hits = [Match(by_id[row["image_id"]], row["score"], None, None, status="Qwen relevance score")
                for row in history["rankings"][method]]
    else:
        hits = [Match(**{field: row[field] for field in fields if field in row})
                for row in history["rankings"][method]]
    if not hits:
        st.info("该方法在本查询中没有返回结果。")
        return
    _evidence(settings, gallery, reference, query, {method: hits}, key=f"cue-report-evidence-{replay['id']}")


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
        frozen = _frozen_for(settings, info)
        phase5 = phase5_views.configuration(settings, path)
        if info["protocol"] == "grid-proposals":
            st.caption("当前图库使用网格定位。对象身份显示 Unknown。")
        if replay and replay.get("report_replay"):
            _report_replay(settings, _gallery(path, None), replay)
            st.divider()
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
            extra_image, extra_box, extra_facet, extra_hash = None, None, None, None
            with st.expander("第二视觉参考（可选）"):
                upload = st.file_uploader("第二张参考图", type=["png", "jpg", "jpeg", "webp"], key="cue-extra")
                if upload is not None:
                    data = upload.getvalue()
                    extra_image = decode_image(data)
                    extra_hash = sha256(data).hexdigest()
                    extra_box = _rectangle(extra_image, [0, 0, extra_image.width, extra_image.height], namespace="extra")
                    extra_facet = st.selectbox("第二张图的匹配维度", FACETS, format_func=FACETS.get, key="cue-extra-facet")
        with right:
            case_id = replay["id"] if replay else "manual"
            if replay and replay.get("note"):
                st.caption(replay["note"])
            target = st.text_input("目标物品（英文）", replay["target_text"] if replay else "",
                                   placeholder="a handbag", key=f"cue-target-{case_id}")
            scene = st.text_input("场景（可选，英文）", replay.get("scene_text", "") if replay else "",
                                  placeholder="on a wooden table", key=f"cue-scene-{case_id}")
            facets = list(FACETS)
            default_facet = replay["facet"] if replay else "pattern" if info["protocol"] == "catalog-image-only" else "color"
            facet = st.selectbox("匹配维度", facets, index=facets.index(default_facet),
                                 format_func=FACETS.get, key=f"cue-facet-{case_id}")
            pattern_color = facet == "pattern" and st.checkbox("纹理匹配同时考虑配色", key=f"cue-color-{case_id}")
            algorithm = st.selectbox("FAISS 索引", info["algorithms"], key=f"cue-index-{info['key']}")
            options = ((phase5_views.ALM, FINAL) if phase5 is not None and info["protocol"] == "catalog-image-only" else
                       (FINAL, JOINT, phase5_views.ALM) if phase5 is not None and frozen else
                       (FINAL, JOINT) if frozen else (JOINT,))
            if phase5 and phase5_views.qwen_available(settings):
                options += ("Qwen-TV",)
            joint_method = st.selectbox("联合排序", options, key=f"cue-joint-{info['key']}")
            if joint_method == phase5_views.ALM:
                chosen = phase5["facets"].get(facet)
                if not chosen or chosen["lambda"] == 0:
                    st.caption("此图库的该属性仅提供文字回退。")
            if frozen and joint_method == FINAL:
                branch = frozen["parameters"]
                st.caption(f"{branch['feature_choice'][facet]} · 视觉权重 {branch['lambda_by_facet'][facet]:.2f}"
                           + (" · 回退文字排序" if not branch["reliable"][facet] else ""))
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
                      tuple(replay.get("exclude_ids", [])) if replay and ref_id == replay["reference_id"] else (),
                      include_pattern_color=pattern_color, extra_box=extra_box, extra_facet=extra_facet)
        token = (info["key"], algorithm, sha256(raw).hexdigest(), extra_hash, query, depth, k,
                 repr(calibration), joint_method, repr(frozen["parameters"]) if frozen else None)
        if submitted:
            if not target.strip():
                st.info("请输入目标物品。")
                return
            with st.spinner("编码参考框并检索图库…"):
                encoder, appearance = _models(settings, path)
                faiss.omp_set_num_threads(1)
                redetector = None
                if joint_method == FINAL and frozen and frozen["redetect"] and frozen["parameters"]["reliable"][facet]:
                    try:
                        redetector = Redetector(settings, _grounder(settings))
                    except (OSError, ValueError, ImportError, RuntimeError):
                        st.info("当前环境无法加载目标重定位器。检索继续使用图库区域证据。")
                engine = Search(_gallery(path, algorithm), encoder, appearance, algorithm,
                                optimized=frozen["parameters"] if frozen else None, redetector=redetector)
                phase5_live = phase5 and (joint_method in (phase5_views.ALM, "Qwen-TV") or frozen is None)
                if phase5_live and extra_image is None and not scene.strip():
                    try:
                        results, timing = phase5_views.live(settings, engine, phase5, query, image, raw,
                                                           max(depth,k), k, joint_method)
                    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as phase5_error:
                        unavailable = "Qwen 精排" if joint_method == "Qwen-TV" else "局部证据"
                        st.warning(f"{unavailable}暂不可用，已改用基础检索。{phase5_error}")
                        fallback = FINAL if frozen else JOINT
                        results, timing = engine.run(query, image, k, max(depth,k), calibration,
                                                     methods=(TEXT,IMAGE,fallback))
                else:
                    selected = joint_method
                    if phase5_live:
                        selected = FINAL if frozen else JOINT
                        st.info("场景或第二参考图使用现有联合排序。")
                    results, timing = engine.run(query, image, k, max(depth,k), calibration,
                                                 methods=(TEXT, IMAGE, selected), extra_image=extra_image)
                st.session_state.pop("cue-live-evidence", None)
                st.session_state["cue-result"] = token, results, timing
        saved = st.session_state.get("cue-result")
        if saved and saved[0] == token:
            _results(settings, gallery, image, query, saved[1], saved[2], calibration, extra_image)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, Image.DecompressionBombError) as exc:
        st.error(f"当前查询无法完成。{exc}")
