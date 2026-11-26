"""Raw CueLens region evidence and the repaired fixed-fusion comparator."""

import math
import re
from functools import lru_cache
from time import perf_counter

import numpy as np

from constraints.grounder import suppress
from cuelens.features import DINO, HUE_VALUE, LBP, attribute_vector, crop, describe
from cuelens.regions import pixels
from evaluation.runs import atomic_json
from utils.cache import fingerprint, read_json
from utils.data_loader import decode_image

V1 = "Fixed Fusion (V1)"
FINAL = "ACBR"
FIXED = "Fixed Fusion"
VISUAL_ONLY = "Attribute Image-only"
NO_FEATURES, NO_BINDING = "ACBR w/o attribute features", "ACBR w/o binding"
ALTERNATIVES = {"color": HUE_VALUE, "pattern": LBP}
VERSION = "raw-role-v1"
FINAL_VERSION = "acbr-v2"
_SINGULAR = {"glasses": "glass", "dishes": "dish", "buses": "bus", "purses": "purse"}
_SYNONYMS = {"couch": "sofa", "purse": "handbag", "rucksack": "backpack"}


@lru_cache(maxsize=2048)
def tokens(text):
    words = re.findall(r"[a-z0-9]+", text.casefold())
    result = []
    for word in words:
        if word in ("a", "an", "the"):
            continue
        if word in _SINGULAR:
            word = _SINGULAR[word]
        elif word.endswith("ies") and len(word) >= 5:
            word = word[:-3] + "y"
        elif word.endswith(("ches", "shes", "xes", "zzes")):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "ous")):
            word = word[:-1]
        result.append(_SYNONYMS.get(word, word))
    return tuple(result)


def contains(words, phrase):
    return bool(phrase) and any(words[i:i + len(phrase)] == phrase
                                for i in range(len(words) - len(phrase) + 1))


def target_phrase(prompt, vocabulary):
    words = tokens(prompt)
    if words in {tokens(label) for label in vocabulary}:
        return words
    labels = {tokens(label) for label in vocabulary if contains(words, tokens(label))}
    longest = max(map(len, labels), default=0)
    specific = [label for label in labels if len(label) == longest]
    return specific[0] if len(specific) == 1 else words


def role(label, target, vocabulary=()):
    return contains(tokens(label), target_phrase(target, vocabulary)) if isinstance(target, str) else contains(
        tokens(label), target)


def fit(values, fallback=(.2, .04)):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return list(fallback)
    q1, center, q3 = np.quantile(values, [.25, .5, .75])
    return [float(center), max(.02, float((q3-q1) / 2.2))]


def relative(value, spec):
    center, spread = spec
    # An arctangent has no hard cutoff and retains rank throughout the reachable cosine range.
    return .5 + math.atan((float(value) - center) / spread) / math.pi


def text_score(record, config):
    return relative(record["text_raw"], config["text"])


def eligible(region, config):
    confidence = region["confidence"]
    if not region["lexical"] or confidence is None:
        return False
    return confidence >= config["confidence_strong"] or (
        confidence >= config["confidence_min"] and region["text_raw"] >= config["local_floor"]
    )


def support(region, config):
    return .5 * (region["confidence"] + relative(region["text_raw"], config["local"]))


def base_config(records):
    local = [r["text_raw"] for p in records for r in p["regions"]]
    text = fit([p["text_raw"] for p in records])
    visual = {}
    for facet in ("color", "pattern", "appearance"):
        values = [v for p in records if p["facet"] == facet for r in p["regions"] for v in r["visual_raw"]]
        visual[facet] = fit(values, (.30, .08) if facet != "pattern" else (.85, .04))
    return {
        "text": text, "local": fit(local), "local_floor": fit(local)[0],
        "confidence_min": .25, "confidence_strong": .45,
        "redetect_limit": 5, "redetect_floor": text[0],
        "visual": visual, "fixed_weight": .5, "neutral": .5,
    }


def _scores(gallery, query, values, row):
    global_vector = gallery.vectors["global"][row]
    global_text = float(global_vector @ values["text"])
    scene = float(global_vector @ values["scene"]) if values["scene"] is not None else None
    target = target_phrase(query.target_text, gallery.info.get("vocabulary", ()))
    regions = []
    alternative = ALTERNATIVES.get(query.facet)
    ref_alternative = (attribute_vector(values["attribute"], alternative)
                       if alternative and (values["attribute"].shape[-1] in (152, 26)) else None)
    for parent in gallery.roots[row]:
        item = gallery.regions[parent]
        children = gallery.children[parent]
        local_text = float(gallery.vectors["semantic"][parent] @ values["text"])
        cached = gallery.vectors[query.facet][children]
        visual = cached @ values["attribute"]
        alternative_raw = ((attribute_vector(cached, alternative) @ ref_alternative).tolist()
                           if ref_alternative is not None else [])
        dino = (gallery.vectors["appearance"][children] @ values["dino"]).tolist() if values.get("dino") is not None else []
        color = (gallery.vectors["color"][children] @ values["pattern_color"]).tolist() if values.get("pattern_color") is not None else []
        extra = (gallery.vectors[query.extra_facet][children] @ values["extra_attribute"]).tolist() if values.get("extra_attribute") is not None else []
        regions.append({
            "row": parent, "id": item.id, "box": item.box, "confidence": item.confidence, "label": item.label,
            "lexical": role(item.label, target), "text_raw": local_text, "visual_raw": visual.tolist(),
            "dino_raw": dino, "alternative_raw": alternative_raw, "color_raw": color, "extra_raw": extra,
            "child_rows": children, "child_ids": [gallery.regions[i].id for i in children],
            "child_boxes": [gallery.regions[i].box for i in children], "redetected": False,
        })
    return {"photo": row, "image_id": gallery.photos[row].id, "facet": query.facet,
            "text_global_raw": global_text, "text_raw": max([global_text, *(r["text_raw"] for r in regions)]),
            "scene_raw": scene, "regions": regions, "redetection_attempted": False}


class Redetector:
    """Cache target-prompt detections and crop embeddings per image, prompt and feature version."""

    def __init__(self, settings, grounder, *, persist=True):
        self.grounder = grounder
        self.root = settings.indexes / "cuelens-redetect"
        self.memo = {}
        self.persist = persist
        self.errors = []
        self.hits = self.lookups = 0

    def get(self, search, row, target, need_appearance=True):
        g = search.gallery
        photo = g.photos[row]
        key = fingerprint({"version": VERSION, "gallery": g.info["key"], "photo": photo.id,
                           "target": target, "detector": self.grounder.identity, "device": self.grounder.device,
                           "box_threshold": self.grounder.box_threshold, "text_threshold": self.grounder.text_threshold,
                           "feature_version": g.info["feature_version"], "appearance": g.info["appearance_model"],
                           "dino": need_appearance})
        self.lookups += 1
        if key in self.memo:
            self.hits += 1
            return self.memo[key]
        path = self.root / f"{key}.json"
        if self.persist and path.is_file():
            self.hits += 1
            return self._remember(key, read_json(path))
        try:
            image = decode_image(g.raw(photo))
            found = [(p, pixels(p.xyxy, *image.size)) for p in suppress(
                self.grounder.infer_phrase(image, " ".join(target) + ".")) if contains(tokens(p.label), target)]
            found = [(p, box) for p, box in found if min(box[2]-box[0], box[3]-box[1]) >= 16][:2]
            tiles = [crop(image, box) for _, box in found]
            regions = []
            if tiles:
                clips = search.encoder.images(tiles)
                appearances = search.appearance.encode(tiles) if search.appearance and need_appearance else clips
                regions = [{
                    "id": f"redetect:{photo.id}:{i}", "box": box, "label": detected.label,
                    "confidence": detected.score, "semantic": clip.tolist(),
                    "appearance": appearance.tolist(),
                    "color": describe(tile, "color", g.info["feature_version"] >= 3).tolist(),
                    "pattern": describe(tile, "pattern").tolist(),
                } for i, ((detected, box), tile, clip, appearance) in enumerate(
                    zip(found, tiles, clips, appearances, strict=True))]
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            if not self.errors:
                self.errors.append(f"{type(exc).__name__}: {exc}")
            return None
        try:
            if self.persist:
                atomic_json(path, regions)
        except OSError as exc:
            if not self.errors:
                self.errors.append(f"cache: {type(exc).__name__}: {exc}")
        return self._remember(key, regions)

    def _remember(self, key, regions):
        if len(self.memo) >= 512:
            self.memo.pop(next(iter(self.memo)))
        self.memo[key] = regions
        return regions


def collect(search, query, values, candidates, config=None):
    clock = perf_counter()
    rows = [_scores(search.gallery, query, values, row) for row in sorted(candidates)]
    cached_ms = (perf_counter() - clock) * 1000
    alternative = ALTERNATIVES.get(query.facet)
    clock = perf_counter()
    detector = getattr(search, "redetector", None)
    target = target_phrase(query.target_text, search.gallery.info.get("vocabulary", ()))
    if config and detector and target:
        needs_dino = query.facet == "appearance" or query.extra_facet == "appearance" or values.get("dino") is not None
        for photo in sorted(rows, key=lambda r: (-r["text_raw"], r["photo"]))[:config["redetect_limit"]]:
            if photo["text_raw"] < config["redetect_floor"] or any(eligible(r, config) for r in photo["regions"]):
                continue
            photo["redetection_attempted"] = True
            detections = detector.get(search, photo["photo"], target, needs_dino)
            photo["redetection_error"] = detections is None
            for region in detections or ():
                def score(facet, feature):
                    return [float(np.asarray(region[facet], dtype="f") @ values[feature])] if values.get(feature) is not None else []

                def alternative_score():
                    left = attribute_vector(region[query.facet], alternative)
                    right = attribute_vector(values["attribute"], alternative)
                    return [float(left @ right)]

                photo["regions"].append({
                    "row": None, "id": region["id"], "box": region["box"], "confidence": region["confidence"],
                    "label": region["label"], "lexical": True, "text_raw": score("semantic", "text")[0],
                    "visual_raw": score(query.facet, "attribute"), "dino_raw": score("appearance", "dino"),
                    "alternative_raw": alternative_score() if alternative else [],
                    "color_raw": score("color", "pattern_color"), "extra_raw": (
                        score(query.extra_facet, "extra_attribute") if query.extra_facet else []),
                    "child_rows": [None], "child_ids": [region["id"]], "child_boxes": [region["box"]],
                    "redetected": True,
                })
    return rows, {"cached_evidence_ms": cached_ms, "redetect_ms": (perf_counter() - clock) * 1000}


def match(row, region, index, score, text, visual, config, raw, delta, query, ranks, extra=None, visual_type=None):
    from cuelens.search import Match

    if region is None:
        missing = "redetection unavailable" if row.get("redetection_error") else "no reliable target region"
        if any(eligible(item, config) for item in row["regions"]):
            missing = "attribute feature unavailable"
        if visual_type:
            missing = visual_type
        return Match(row["photo"], score, None, None, text, None, text_rank=ranks[0], image_rank=ranks[1],
                     text_raw=row["text_raw"], global_text_raw=row["text_global_raw"], unknown_reason=missing,
                     visual_residual=0., redetection_attempted=row["redetection_attempted"])
    return Match(
        row["photo"], score, region["row"], region["child_rows"][index], text, visual,
        text_rank=ranks[0], image_rank=ranks[1], status="evaluated",
        text_raw=row["text_raw"], global_text_raw=row["text_global_raw"], visual_raw=raw,
        category_score=support(region, config), category_text_raw=region["text_raw"],
        object_id=region["id"], region_id=region["child_ids"][index], object_box=region["box"],
        region_box=region["child_boxes"][index], feature_type=visual_type or query.facet, visual_residual=delta,
        redetection_attempted=row["redetection_attempted"], redetected=region["redetected"],
        extra_region_row=region["child_rows"][extra] if extra is not None else None,
        extra_visual=relative(region["extra_raw"][extra], config["visual"][query.extra_facet]) if extra is not None else None,
    )


def attribute(region, query, config, key="visual_raw", spec=None):
    values = region.get(key, [])
    if not values:
        return None
    calibrated = [relative(v, spec or config["visual"][query.facet]) for v in values]
    if region["color_raw"] and key != "dino_raw":
        calibrated = [.7*v + .3*relative(c, config["visual"]["color"]) for v, c in zip(
            calibrated, region["color_raw"], strict=True)]
    index = max(range(len(calibrated)), key=calibrated.__getitem__)
    extra = max(range(len(region["extra_raw"])), key=region["extra_raw"].__getitem__, default=None)
    value = calibrated[index]
    if extra is not None:
        value = math.sqrt(value * relative(region["extra_raw"][extra], config["visual"][query.extra_facet]))
    return index, values[index], value, extra


def feature_spec(config, facet, method):
    if method == V1:
        return "visual_raw", config["visual"][facet], facet
    if method == NO_FEATURES:
        return "dino_raw", config["generic"][facet], DINO
    choice = config["feature_choice"][facet]
    key = "alternative_raw" if choice == ALTERNATIVES.get(facet) else "visual_raw"
    return key, config["selected_visual"][facet], choice


def rank_one(photo, query, config, method, context, t, ranks):
    if method == FINAL and not config["reliable"][query.facet]:
        return match(photo, None, None, t + context, t, None, config, None, 0., query, ranks,
                     visual_type="attribute branch not validated")
    key, spec, representation = feature_spec(config, query.facet, method)
    regions = photo["regions"]
    visual = [(region, *result) for region in regions
              if (result := attribute(region, query, config, key, spec)) is not None]
    reliable = [(region, i, raw, v, extra) for region, i, raw, v, extra in visual if eligible(region, config)]
    if method == VISUAL_ONLY:
        # No retrieval or scoring by text. Target-conditioned redetections are excluded.
        eligible_visual = [item for item in visual if not item[0]["redetected"]]
        if not eligible_visual:
            return None
        from cuelens.search import Match

        region, i, raw, v, extra = max(eligible_visual, key=lambda item: item[3])
        return Match(photo["photo"], v, None, region["child_rows"][i], visual=v, image_rank=ranks[1],
                     status="visual only", region_id=region["child_ids"][i], region_box=region["child_boxes"][i],
                     visual_raw=raw, feature_type=representation)
    if not reliable:
        return match(photo, None, None, t + context, t, None, config, None, 0., query, ranks)
    if method in (V1, FIXED):
        region, i, raw, v, extra = max(reliable, key=lambda item: item[3])
        weight = config["fixed_weight"] if method == V1 else config["fixed_final_weight"]
        delta = weight * (v - t)
    else:
        if method == NO_BINDING:
            target_region = max(reliable, key=lambda item: support(item[0], config))[0]
            region, i, raw, v, extra = max(visual, key=lambda item: item[3])
            p = support(target_region, config)
        else:
            region, i, raw, v, extra = max(reliable, key=lambda item: support(item[0], config) * item[3])
            p = support(region, config)
        delta = config["lambda_by_facet"][query.facet] * p * (v - config["neutral"])
    result = match(photo, region, i, t + delta + context, t, v, config, raw, delta, query, ranks, extra, representation)
    if method == NO_BINDING:
        from dataclasses import replace

        result = replace(result, object_row=target_region["row"], object_id=target_region["id"],
                         object_box=target_region["box"], category_score=p, category_text_raw=target_region["text_raw"])
    return result


def rerank(query, records, config, methods, k, calibration, text_order=(), image_order=(), stats=None):
    from cuelens.search import scale

    start = perf_counter()
    text_ranks = {row: rank for rank, row in enumerate(text_order, 1)}
    image_ranks = {row: rank for rank, row in enumerate(image_order, 1)}
    output = {m: [] for m in methods}
    for photo in records:
        ranks = text_ranks.get(photo["photo"]), image_ranks.get(photo["photo"])
        t = text_score(photo, config)
        context = (scale(photo["scene_raw"], calibration.scene) * calibration.gamma
                   if photo["scene_raw"] is not None else 0.)
        for method in output:
            hit = rank_one(photo, query, config, method, context, t, ranks)
            if hit is not None:
                output[method].append(hit)
    if stats is not None:
        stats["fusion_ms"] = (perf_counter() - start) * 1000
    return {m: sorted(hits, key=lambda h: (-h.score, h.photo))[:k] for m, hits in output.items()}
