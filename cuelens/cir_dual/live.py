"""Live retrieval and timing using the frozen study's evidence and ranking."""

from dataclasses import replace
from threading import Lock
from time import perf_counter

import numpy as np

from cuelens.cir.dataset import Query
from utils.cache import read_json
from .acm import AttributeSpace, measure_rows, plan_for
from .assets import ASSETS, model_dir
from .base import MaxSim
from .cache import encode_views, gallery
from .models import FashionSigLIP, QwenEmbedding
from .protocol import output
from .query import specs
from .rank import Config, acm, baseline, icr

BASE, FASHION, QWEN = "CSMCIR MaxSim", "Ours-F · ACM", "Ours-Q · ICR"
MODELS = {FASHION: FashionSigLIP, QWEN: QwenEmbedding}


def available(settings):
    root = output(settings)
    if not (root / "frozen.json").is_file():
        return ()
    methods = []
    for method, encoder in MODELS.items():
        asset = ASSETS[encoder.name]
        weight = model_dir(settings, encoder.name) / asset["file"]
        receipt = root / "gallery" / encoder.name / "full" / "gallery.json"
        if receipt.is_file() and weight.is_file() and weight.stat().st_size == asset["bytes"]:
            methods.append(method)
    return tuple(methods)


class Live:
    def __init__(self, settings, data, method, *, base_device=None):
        if method not in (BASE, *MODELS):
            raise ValueError(f"Unknown retrieval method: {method}")
        self.settings, self.data, self.method = settings, data, method
        self.base = MaxSim(replace(settings, device=base_device) if base_device else settings, data)
        self.categories = {}
        self.lock = Lock()
        self.load_ms = 0.
        self.encoder = None
        self.config = Config()
        if method == BASE:
            return
        root = output(settings)
        frozen = read_json(root / "frozen.json")
        self.config = Config(**frozen["methods"][method]["config"])
        cls = MODELS[method]
        self.index, self.vectors, self.receipt = gallery(settings, cls.name)
        if self.receipt["vectors_sha256"] != frozen["gallery_sha256"][cls.name]:
            raise ValueError("Live gallery does not share the frozen ranking fingerprint")
        if method == FASHION:
            with np.load(root / "prototypes.npz", allow_pickle=False) as values:
                self.prototypes = AttributeSpace(dict(values.items()))
        self.encoder = cls(settings)
        if self.encoder.identity != self.receipt["config"]["model"]:
            raise ValueError("Live encoder and gallery use different preprocessing or model versions")
        self.load_ms = self.encoder.load_ms

    def matrix(self, category, ids):
        if category not in self.categories:
            self.categories[category] = self.vectors[[self.index[i] for i in ids]]
        return self.categories[category]

    def rank(self, image, captions, category, excluded=(), *, count=10):
        with self.lock:
            return self._rank(image, captions, category, excluded, count)

    def _rank(self, image, captions, category, excluded, count):
        query = Query("adhoc", category, excluded[0] if excluded else "", tuple(captions))
        start = perf_counter()
        ids, original, timing = self.base.rank_scores(query, uploaded=image)
        plan, reverse, used_views = None, None, []
        auxiliary_ms, evidence_ms = 0., 0.
        signals_by_id = {}
        if self.method == FASHION:
            plan = plan_for(query)
            tick = perf_counter()
            ref = self.encoder.images([image])[0]
            auxiliary_ms = (perf_counter() - tick) * 1000
            tick = perf_counter()
            signals = measure_rows(self.matrix(category, ids), ref, self.prototypes, plan, self.config.style)
            signals_by_id = {c["id"]: line for c, line in signals}
            evidence_ms = (perf_counter() - tick) * 1000
            tick = perf_counter()
            result = acm(original, ids, excluded, signals, self.config)
            n_aux = 1
        elif self.method == QWEN:
            proposed, plan, counter = specs(query)
            used_views = [v for v in proposed if v[0] == "full" or not self.config.full_only and (
                v[0].startswith("condition:") and "views" in self.config.permitted
                or v[0] == "counter" and "contrast" in self.config.permitted)]
            reverse = counter if any(v[0] == "counter" for v in used_views) else None
            tick = perf_counter()
            vectors = encode_views(self.encoder, image, used_views)
            auxiliary_ms = (perf_counter() - tick) * 1000
            tick = perf_counter()
            matrix = self.matrix(category, ids)
            evidence_ms = (perf_counter() - tick) * 1000
            tick = perf_counter()
            result = icr(original, ids, excluded, matrix, vectors, self.config)
            n_aux = len(used_views)
        else:
            tick = perf_counter()
            result = baseline(original, ids, excluded, self.config.budget)
            n_aux = 0
        dot_ms = result.detail.get("auxiliary_match_ms", 0.)
        ranking_ms = max(0., (perf_counter() - tick) * 1000 - dot_ms)
        base_order = baseline(original, ids, excluded, self.config.budget).order
        positions = {int(i): rank for rank, i in enumerate(base_order, 1)}
        pool = set(result.pool.tolist())
        entries = []
        detail = result.detail
        routes = detail.get("aux_orders", [detail["aux_order"]] if "aux_order" in detail else [])
        aux_sources = [set(order[:self.config.budget].tolist()) for order in routes]
        for rank, index in enumerate(result.order[:count], 1):
            signals = {"baseline_maxsim": float(original[index])}
            if "evidence" in detail:
                signals["normalized_attributes"] = {
                    c["id"]: float(v[index]) for c, v in zip(detail["conditions"], detail["evidence"], strict=True)}
                signals["raw_attribute_evidence"] = {c["id"]: float(signals_by_id[c["id"]][index])
                                                      for c in detail["conditions"]}
            if "raw_cosines" in detail:
                signals["query_cosines"] = {n: float(v[index]) for n, v in detail["raw_cosines"].items()}
            for key in ("full", "condition", "contrast"):
                if detail.get(key) is not None:
                    signals[key] = float(detail[key][index])
            entries.append({"rank": rank, "image_id": str(ids[index]), "score": float(result.scores[index]),
                            "source_ranks": {BASE: positions[int(index)]},
                            "in_reranking_pool": int(index) in pool,
                            "from_outside_base_window": int(index) in pool and positions[int(index)] > self.config.budget,
                            "auxiliary_routes": [i for i, route in enumerate(aux_sources, 1) if int(index) in route],
                            "score_components": signals})
        return {"hits": entries, "conditions": plan or {}, "views": used_views,
                "counterfactual": reverse, "elapsed": (perf_counter() - start) * 1000,
                "timing": {"base_encode_ms": timing["encode_ms"], "base_match_ms": timing["match_ms"],
                           "aux_encode_ms": auxiliary_ms, "evidence_ms": evidence_ms,
                           "auxiliary_match_ms": dot_ms, "ranking_ms": ranking_ms,
                           "base_encodings": 1, "auxiliary_encodings": n_aux}}
