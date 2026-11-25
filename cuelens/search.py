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


@dataclass(frozen=True)
class Query:
    box: tuple[int, int, int, int]
    facet: str
    target_text: str
    scene_text: str = ""
    reference_id: str | None = None
    exclude_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Calibration:
    text: tuple[float, float] = (.12, .32)
    visual: tuple[float, float] = (.25, .95)
    scene: tuple[float, float] = (.12, .32)
    alpha: float = .5
    beta: float = .3
    penalty: float = .25
    gamma: float = .15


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
    def __init__(self, gallery, encoder, appearance=None, algorithm="Flat"):
        self.gallery = gallery
        self.encoder = encoder
        self.appearance = appearance
        self.algorithm = algorithm

    def features(self, query, image, captioner=None, compare_appearance=False):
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
        attributes = appearance if query.facet == "appearance" else describe(selected, query.facet)
        return {
            "global_ref": global_ref, "region_ref": region_ref, "attribute": attributes,
            "text": vectors[0], "scene": vectors[1] if query.scene_text else None,
            "rewrite": vectors[-1] if captioner else None, "dino": dino,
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

    def candidates(self, query, features, depth):
        excluded_ids = {query.reference_id, *query.exclude_ids}
        excluded = {i for i, photo in enumerate(self.gallery.photos) if photo.id in excluded_ids}
        semantic = self.recall("semantic", features["text"], depth, excluded)
        global_text = self.recall("global", features["text"], depth, excluded)
        # Merge global and local results by best rank, with preference for local ties.
        merged = {}
        for branch in (semantic, global_text):
            for rank, row in enumerate(branch, 1):
                merged[row] = min(rank, merged.get(row, rank))
        text = sorted(merged, key=lambda row: (merged[row], row not in semantic, row))[:depth]
        image = list(self.recall(query.facet, features["attribute"], depth, excluded))
        return text, image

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
            for parent in gallery.roots[row]:
                region = gallery.regions[parent]
                children = gallery.children[parent]
                raw_visuals = attributes[children] @ features["attribute"]
                best_child = int(np.argmax(raw_visuals))
                visual = scale(raw_visuals[best_child], calibration.visual)
                text = scale(clip[parent] @ features["text"], calibration.text)
                conflict = bool(vocabulary and region.confidence is not None and region.confidence >= .45
                                and region.label not in vocabulary)
                status = ("匹配目标" if region.confidence is not None and region.label in vocabulary else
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
                                 scale(global_vector @ features["global_ref"], calibration.visual),
                                 calibration, LATE) + context
                elif method == REGION_CLIP:
                    visual_scores = {item[0]: scale(clip[item[0]] @ features["region_ref"], VISUAL_DEFAULTS["appearance"])
                                     for item in per_object}
                    best = max(per_object, key=lambda item: fuse(item[2], visual_scores[item[0]], calibration, LATE))
                    score = fuse(best[2], visual_scores[best[0]], calibration, LATE) + context
                    best = (best[0], best[0], best[2], visual_scores[best[0]], best[4], best[5])
                elif method == REGION_DINO:
                    visual_scores = {
                        item[0]: scale(gallery.vectors["appearance"][item[0]] @ features["dino"],
                                       VISUAL_DEFAULTS["appearance"]) for item in per_object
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
                ))
        return {method: sorted(rows, key=lambda item: (-item.score, item.photo))[:k] for method, rows in output.items()}

    def run(self, query, image, k=6, depth=50, calibration=None, methods=(TEXT, IMAGE, JOINT),
            fixed=False, captioner=None, prepared=None):
        if depth < k or k < 1:
            raise ValueError("候选深度须不小于有效的 Top-K")
        if calibration is None:
            calibration = Calibration(visual=VISUAL_DEFAULTS[query.facet])
        start = perf_counter()
        features = prepared if prepared is not None else self.features(query, image, captioner, REGION_DINO in methods)
        encoded = perf_counter()
        text, visual = self.candidates(query, features, depth)
        union = sorted(set(text) | set(visual))
        recalled = perf_counter()
        if fixed:
            output = self._rank(query, features, methods, union, calibration, text, visual, k)
        else:
            output = {}
            for group, candidates in (((TEXT,), text), ((IMAGE,), visual),
                                      (tuple(m for m in methods if m not in (TEXT, IMAGE)), union)):
                selected = [m for m in group if m in methods]
                if selected:
                    output.update(self._rank(query, features, selected, candidates, calibration, text, visual, k))
        ranked = perf_counter()
        return output, {
            "text_candidates": len(text), "visual_candidates": len(visual), "union": len(union),
            "overlap": len(set(text) & set(visual)), "text_rows": text, "visual_rows": visual,
            "encode_ms": (encoded - start) * 1000, "recall_ms": (recalled - encoded) * 1000,
            "rank_ms": (ranked - recalled) * 1000, "total_ms": (ranked - start) * 1000,
        }
