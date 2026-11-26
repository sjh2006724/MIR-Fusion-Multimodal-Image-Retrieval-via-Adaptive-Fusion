from dataclasses import dataclass
from time import perf_counter

import numpy as np

from cuelens.features import FACETS, crop, describe, normalized
from cuelens.gallery import build_options
from retrieval.index_builder import QueryOptions
from retrieval.search_engine import search_vectors

TEXT, IMAGE, JOINT = "Text-only", "Image-only", "Joint"
EARLY, LATE, GEO = "Early Fusion", "Weighted Sum", "Geometric Mean"
UNBOUND, GLOBAL, REGION_CLIP, REGION_DINO = "Unbound", "Whole image", "Region CLIP", "Region DINOv2"
REWRITE = "Caption Rewrite"
VISUAL_DEFAULTS = {"color": (.05, 1.), "pattern": (.75, 1.), "appearance": (.25, 1.)}
ROLE_CONFIDENCE = .45


@dataclass(frozen=True)
class Query:
    box: tuple[int, int, int, int]
    facet: str
    target_text: str
    scene_text: str = ""
    reference_id: str | None = None
    exclude_ids: tuple[str, ...] = ()
    include_pattern_color: bool = False
    extra_box: tuple[int, int, int, int] | None = None
    extra_facet: str | None = None


@dataclass(frozen=True)
class Calibration:
    text: tuple[float, float] = (.12, .32)
    visual: tuple[float, float] = (.25, .95)
    scene: tuple[float, float] = (.12, .32)
    alpha: float = .5
    beta: float = .3
    penalty: float = .25
    gamma: float = .15
    whole_visual: tuple[float, float] = (.25, 1.)
    clip_visual: tuple[float, float] = (.25, 1.)
    dino_visual: tuple[float, float] = (.25, 1.)


@dataclass(frozen=True)
class Match:
    photo: int
    score: float
    object_row: int | None
    region_row: int | None
    text: float | None = None
    visual: float | None = None
    scene: float | None = None
    text_rank: int | None = None
    image_rank: int | None = None
    status: str = "Unknown"
    extra_region_row: int | None = None
    extra_visual: float | None = None
    text_raw: float | None = None
    global_text_raw: float | None = None
    visual_raw: float | None = None
    category_score: float | None = None
    category_text_raw: float | None = None
    object_id: str | None = None
    region_id: str | None = None
    object_box: tuple | None = None
    region_box: tuple | None = None
    feature_type: str | None = None
    visual_residual: float | None = None
    unknown_reason: str | None = None
    redetection_attempted: bool = False
    redetected: bool = False
    local_evidence: dict | None = None


def scale(value, bounds):
    low, high = bounds
    if low >= high:
        raise ValueError("校准区间下界必须低于上界")
    return float(np.clip((value - low) / (high - low), 0, 1))


def fuse(text, visual, calibration, method, violates=False):
    weighted = calibration.alpha * text + (1 - calibration.alpha) * visual
    if method == GEO:
        return text**calibration.alpha * visual ** (1 - calibration.alpha)
    if method == JOINT:
        return (weighted + calibration.beta * min(text, visual) -
                calibration.penalty * float(violates)) / (1 + calibration.beta)
    return weighted


def name(value):
    return " ".join(value.casefold().replace("_", " ").strip(" .").split())


def matches_role(label, prompt):
    return name(prompt).removeprefix("an ").removeprefix("a ").removeprefix("the ") == name(label)


class Search:
    def __init__(self, gallery, encoder, appearance=None, algorithm="Flat", *, optimized=None, redetector=None):
        self.gallery = gallery
        self.encoder = encoder
        self.appearance = appearance
        self.algorithm = algorithm
        self.optimized = optimized
        self.redetector = redetector

    def features(self, query, image, captioner=None, compare_appearance=False, extra_image=None):
        if not query.target_text.strip() or query.facet not in FACETS:
            raise ValueError("请输入目标物品，并选择有效的视觉属性")
        selected = crop(image, query.box)
        phrases = [query.target_text]
        if query.scene_text:
            phrases.append(query.scene_text)
        if captioner:
            caption = captioner.generate([selected])[0]
            phrases.append(f"{query.target_text}. {caption}")
        vectors = self.encoder.texts(phrases)
        global_ref, region_ref = self.encoder.images([image, selected])
        dino = (self.appearance.encode([selected])[0]
                if self.appearance and (query.facet == "appearance" or compare_appearance) else None)
        appearance = dino if dino is not None else region_ref
        foreground = self.gallery.info.get("feature_version", 1) >= 3
        attributes = appearance if query.facet == "appearance" else describe(selected, query.facet, foreground)
        extra_attribute = None
        if query.extra_box is not None:
            if extra_image is None or query.extra_facet not in FACETS:
                raise ValueError("请选择第二张参考图的区域和匹配维度")
            extra_crop = crop(extra_image, query.extra_box)
            if query.extra_facet == "appearance":
                extra_attribute = (self.appearance.encode([extra_crop])[0] if self.appearance
                                   else self.encoder.images([extra_crop])[0])
            else:
                extra_attribute = describe(extra_crop, query.extra_facet, foreground)
        return {
            "global_ref": global_ref, "region_ref": region_ref, "attribute": attributes,
            "text": vectors[0], "scene": vectors[1] if query.scene_text else None,
            "rewrite": vectors[-1] if captioner else None, "dino": dino,
            "pattern_color": describe(selected, "color", foreground)
            if query.facet == "pattern" and query.include_pattern_color else None,
            "extra_attribute": extra_attribute,
        }

    def recall(self, space, vector, depth, excluded=frozenset()):
        index = self.gallery.indexes[space]
        build = build_options(self.algorithm, index.ntotal)
        options = QueryOptions(nprobe=max(1, build.nlist // 4), ef_search=64)
        selected = {}
        request = min(index.ntotal, max(depth, depth * (2 if space == "global" else 4)))
        while request:
            ranked = search_vectors(vector[None], index, build, options, request)
            for item, score in ranked:
                photo = item if space == "global" else self.gallery.regions[item].image
                if photo not in excluded and photo not in selected:
                    selected[photo] = score
                if len(selected) >= depth:
                    return selected
            if request >= index.ntotal or len(ranked) < request:
                break
            request = min(index.ntotal, request * 2)
        return selected

    def _text_candidates(self, vector, depth, excluded):
        semantic = self.recall("semantic", vector, depth, excluded)
        global_text = self.recall("global", vector, depth, excluded)
        merged = {}
        for branch in (semantic, global_text):
            for rank, row in enumerate(branch, 1):
                merged[row] = min(rank, merged.get(row, rank))
        return sorted(merged, key=lambda row: (merged[row], row not in semantic, row))[:depth]

    def candidates(self, query, features, depth):
        excluded_ids = {query.reference_id, *query.exclude_ids}
        excluded = {i for i, photo in enumerate(self.gallery.photos) if photo.id in excluded_ids}
        text = self._text_candidates(features["text"], depth, excluded)
        image = list(self.recall(query.facet, features["attribute"], depth, excluded))
        branches = [(image, 1.)]
        if features.get("pattern_color") is not None:
            colors = self.recall("color", features["pattern_color"], depth, excluded)
            branches = [(image, .7), (colors, .3)]
        if features.get("extra_attribute") is not None:
            extra = self.recall(query.extra_facet, features["extra_attribute"], depth, excluded)
            branches.append((extra, 1.))
        if len(branches) > 1:
            scores = {}
            for branch, weight in branches:
                for rank, row in enumerate(branch, 1):
                    scores[row] = scores.get(row, 0.) + weight / (10 + rank)
            image = sorted(scores, key=lambda row: (-scores[row], row))[:depth]
        return text, image

    def rewrite_candidates(self, query, features, depth):
        excluded_ids = {query.reference_id, *query.exclude_ids}
        excluded = {i for i, photo in enumerate(self.gallery.photos) if photo.id in excluded_ids}
        return self._text_candidates(features["rewrite"], depth, excluded)

    def _rank(self, query, features, methods, candidates, calibration, text_order, image_order, k):
        gallery = self.gallery
        clip = gallery.vectors["semantic"]
        attributes = gallery.vectors[query.facet]
        text_rank = {row: rank for rank, row in enumerate(text_order, 1)}
        image_rank = {row: rank for rank, row in enumerate(image_order, 1)}
        early_vector = normalized(features["text"] + features["region_ref"])
        vocabulary = {label for label in gallery.info["vocabulary"] if matches_role(label, query.target_text)}
        output = {method: [] for method in methods}
        for row in candidates:
            global_vector = gallery.vectors["global"][row]
            scene = (scale(global_vector @ features["scene"], calibration.scene)
                     if features["scene"] is not None else None)
            context = (scene or 0) * calibration.gamma
            per_object = []
            extra_hits = {}
            for parent in gallery.roots[row]:
                region = gallery.regions[parent]
                children = gallery.children[parent]
                visual_values = attributes[children] @ features["attribute"]
                if features.get("pattern_color") is not None:
                    low, high = calibration.visual
                    visuals = np.clip((visual_values - low) / (high - low), 0., 1.)
                    low, high = VISUAL_DEFAULTS["color"]
                    colors = (gallery.vectors["color"][children] @ features["pattern_color"] - low) / (high - low)
                    visuals = .7 * visuals + .3 * np.clip(colors, 0., 1.)
                    best_child = int(np.argmax(visuals))
                    visual = float(visuals[best_child])
                else:
                    best_child = int(np.argmax(visual_values))
                    visual = scale(visual_values[best_child], calibration.visual)
                if features.get("extra_attribute") is not None:
                    extra_values = gallery.vectors[query.extra_facet][children] @ features["extra_attribute"]
                    extra_row = int(np.argmax(extra_values))
                    extra_score = scale(extra_values[extra_row], VISUAL_DEFAULTS[query.extra_facet])
                    extra_hits[parent] = (children[extra_row], extra_score)
                    visual = (visual * extra_score)**.5
                text = scale(clip[parent] @ features["text"], calibration.text)
                confident = region.confidence is not None and region.confidence >= ROLE_CONFIDENCE
                conflict = bool(vocabulary and confident and region.label not in vocabulary)
                status = ("匹配目标" if confident and region.label in vocabulary else
                          "预测为其他对象" if conflict else "Unknown")
                per_object.append((parent, children[best_child], text, visual, conflict, status))
            if not per_object:
                continue
            text_best = max(per_object, key=lambda item: item[2])
            visual_best = max(per_object, key=lambda item: item[3])
            for method in methods:
                if method == TEXT:
                    best = text_best
                    score = max(best[2], scale(global_vector @ features["text"], calibration.text)) + context
                elif method == IMAGE:
                    best = visual_best
                    score = best[3]
                elif method == EARLY:
                    best = max(per_object, key=lambda item: clip[item[0]] @ early_vector)
                    score = float(clip[best[0]] @ early_vector) + context
                elif method == REWRITE:
                    best = max(per_object, key=lambda item: clip[item[0]] @ features["rewrite"])
                    score = float(max(clip[best[0]] @ features["rewrite"], global_vector @ features["rewrite"])) + context
                elif method == UNBOUND:
                    best = text_best
                    score = fuse(best[2], visual_best[3], calibration, LATE) + context
                elif method == GLOBAL:
                    best = text_best
                    score = fuse(scale(global_vector @ features["text"], calibration.text),
                                 scale(global_vector @ features["global_ref"], calibration.whole_visual),
                                 calibration, LATE) + context
                elif method == REGION_CLIP:
                    visual_scores = {item[0]: scale(clip[item[0]] @ features["region_ref"], calibration.clip_visual)
                                     for item in per_object}
                    best = max(per_object, key=lambda item: fuse(item[2], visual_scores[item[0]], calibration, LATE))
                    score = fuse(best[2], visual_scores[best[0]], calibration, LATE) + context
                    best = (best[0], best[0], best[2], visual_scores[best[0]], best[4], best[5])
                elif method == REGION_DINO:
                    visual_scores = {
                        item[0]: scale(gallery.vectors["appearance"][item[0]] @ features["dino"],
                                       calibration.dino_visual) for item in per_object
                    }
                    best = max(per_object, key=lambda item: fuse(item[2], visual_scores[item[0]], calibration, LATE))
                    score = fuse(best[2], visual_scores[best[0]], calibration, LATE) + context
                    best = (best[0], best[0], best[2], visual_scores[best[0]], best[4], best[5])
                else:
                    best = max(per_object, key=lambda item: fuse(item[2], item[3], calibration, method, item[4]))
                    score = fuse(best[2], best[3], calibration, method, best[4]) + context
                parent, region, text, visual, _, status = best
                if method == UNBOUND:
                    region, visual = visual_best[1], visual_best[3]
                if method == GLOBAL:
                    parent = region = None
                    status = "Unknown"
                output[method].append(Match(
                    row, float(score), parent, region, text, visual, scene,
                    text_rank.get(row), image_rank.get(row), status,
                    *(extra_hits.get(parent, (None, None)) if method != TEXT else (None, None)),
                ))
        return {method: sorted(rows, key=lambda item: (-item.score, item.photo))[:k] for method, rows in output.items()}

    def rank_optimized(self, query, features, candidates, calibration, methods, k, text_order=(), image_order=()):
        from cuelens.opt_rank import FINAL, VISUAL_ONLY, collect, rerank

        if self.optimized is None:
            raise ValueError("优化排序需要已冻结配置")
        locate = tuple(methods) != (VISUAL_ONLY,) and not (
            tuple(methods) == (FINAL,) and not self.optimized["reliable"][query.facet])
        records, timing = collect(self, query, features, candidates, self.optimized if locate else None)
        return rerank(query, records, self.optimized, methods, k, calibration, text_order, image_order, timing), timing

    def rank_pool(self, query, features, candidates, calibration, methods, k):
        started = perf_counter()
        rankings = self._rank(query, features, methods, sorted(candidates), calibration, (), (), k)
        rank_ms = (perf_counter() - started) * 1000
        return rankings, {"pool_size": len(candidates), "rank_ms": rank_ms}

    def run(self, query, image, k=6, depth=50, calibration=None, methods=(TEXT, IMAGE, JOINT),
            fixed=False, captioner=None, prepared=None, extra_image=None):
        from cuelens.opt_rank import FINAL, FIXED, NO_BINDING, NO_FEATURES, V1, VISUAL_ONLY

        if depth < k or k < 1:
            raise ValueError("候选深度须不小于有效的 Top-K")
        if calibration is None:
            calibration = Calibration(visual=VISUAL_DEFAULTS[query.facet])
        start = perf_counter()
        features = (prepared if prepared is not None else
                    self.features(query, image, captioner, REGION_DINO in methods or NO_FEATURES in methods, extra_image))
        encoded = perf_counter()
        text, visual = self.candidates(query, features, depth)
        rewrite = self.rewrite_candidates(query, features, depth) if REWRITE in methods else []
        union = sorted(set(text) | set(visual))
        recalled = perf_counter()
        optimized_methods = tuple(method for method in methods
                                  if method in (FINAL, FIXED, NO_BINDING, NO_FEATURES, V1, VISUAL_ONLY))
        legacy_methods = tuple(method for method in methods if method not in optimized_methods)
        output = {}
        optimized_stats = {}
        if fixed:
            fixed_candidates = sorted(set(union) | set(rewrite))
            if legacy_methods:
                output.update(self._rank(query, features, legacy_methods, fixed_candidates, calibration, text, visual, k))
        else:
            for group, candidates in (((TEXT,), text), ((IMAGE,), visual), ((REWRITE,), rewrite),
                                      (tuple(m for m in legacy_methods if m not in (TEXT, IMAGE, REWRITE)), union)):
                selected = [m for m in group if m in legacy_methods]
                if selected:
                    output.update(self._rank(query, features, selected, candidates, calibration, text, visual, k))
        shared_methods = [method for method in optimized_methods if fixed or method != VISUAL_ONLY]
        if shared_methods:
            subset = fixed_candidates if fixed else union
            optimized_hits, optimized_stats = self.rank_optimized(
                query, features, subset, calibration, shared_methods, k, text, visual)
            output.update(optimized_hits)
        if not fixed and VISUAL_ONLY in optimized_methods:
            visual_hits, visual_stats = self.rank_optimized(
                query, features, visual, calibration, (VISUAL_ONLY,), k, image_order=visual)
            output.update(visual_hits)
            if not shared_methods:
                optimized_stats = visual_stats
        output = {method: output[method] for method in methods}
        ranked = perf_counter()
        return output, {
            "text_candidates": len(text), "visual_candidates": len(visual), "union": len(union),
            "overlap": len(set(text) & set(visual)), "text_rows": text, "visual_rows": visual,
            "rewrite_candidates": len(rewrite),
            "encode_ms": (encoded - start) * 1000, "recall_ms": (recalled - encoded) * 1000,
            "rank_ms": (ranked - recalled) * 1000, "total_ms": (ranked - start) * 1000,
        } | optimized_stats
