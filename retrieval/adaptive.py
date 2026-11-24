"""Budget-aware search that consumes Atlas features and invokes visual verification."""

from collections import Counter
from dataclasses import asdict, dataclass
from time import perf_counter
from uuid import uuid4

import numpy as np

from constraints.compiler import QuerySpec, compile_query
from constraints.verifier import EXCLUDE_MIN, OBJECT_MIN, SATISFIED, score_terms, verify
from retrieval.bm25 import tokenize
from retrieval.probe import normalized_scores, prefix_rerank, run_probe
from utils.cache import fingerprint
from utils.data_loader import decode_image

FAST, SEMANTIC20, SEMANTIC50, GROUND10, GROUND20 = "F", "S20", "S50", "G10", "G20"
SEMANTIC = (SEMANTIC20, SEMANTIC50)
GROUNDED = (GROUND10, GROUND20)
ACTION_DEPTH = {FAST: 0, SEMANTIC20: 20, SEMANTIC50: 50, GROUND10: 10, GROUND20: 20}
DEFAULT_COST = {FAST: 30., SEMANTIC20: 540., SEMANTIC50: 1200., GROUND10: 5300., GROUND20: 10600.}
BASE_FEATURES = ("token_count", "mean_idf", "object_count", "constraint_count", "unsupported_count",
                 "dense_top", "dense_margin", "dense_std", "sparse_top", "sparse_margin", "sparse_std",
                 "branch_jaccard", "has_sparse")


@dataclass(frozen=True)
class SearchRequest:
    query: str
    gallery_id: str
    mode: str = "Adaptive"
    top_k: int = 10
    budget: float = 1500.
    protocol: str = "demo-human-full"
    optional_query_spec: QuerySpec | None = None


@dataclass(frozen=True)
class SearchResult:
    items: list[dict]
    trace: dict
    timing: dict[str, float]
    status: str


@dataclass(frozen=True)
class Prepared:
    request: SearchRequest
    spec: QuerySpec
    probe: object
    features: dict[str, float]
    timing: dict[str, float]


def observable_features(text, spec, probe, bm25):
    tokens = tokenize(text)
    idf = []
    if bm25 is not None:
        for token in tokens:
            term = bm25.terms.get(token)
            size = bm25.offsets[term + 1] - bm25.offsets[term] if term is not None else 0
            idf.append(np.log1p((len(bm25.owners) - size + .5) / (size + .5)))

    def score_stats(branch):
        scores = [score for _, score in branch[:10]]
        if not scores:
            return (0., 0., 0.)
        return (scores[0], scores[0] - scores[1] if len(scores) > 1 else 0., float(np.std(scores)))

    dense = {row for row, _ in probe.dense[:10]}
    sparse = {row for row, _ in probe.sparse[:10]}
    return dict(zip(BASE_FEATURES, map(float, (
        len(tokens), np.mean(idf) if idf else 0., len(spec.objects), spec.explicit_constraints, len(spec.unsupported),
        *score_stats(probe.dense), *score_stats(probe.sparse),
        len(dense & sparse) / len(dense | sparse) if dense or sparse else 0., bm25 is not None,
    )), strict=True))


def uncertainty(features):
    dense_close = 1 - min(1., max(0., features["dense_margin"]) / .04)
    inputs = [dense_close]
    if features["has_sparse"]:
        inputs.append(1 - features["branch_jaccard"])
    if "community_entropy" in features:
        inputs.extend((features["community_entropy"], features["candidate_boundary"]))
    return float(np.mean(inputs))


def predicted_utilities(features, policy):
    names = policy["features"]
    value = (np.asarray([features[name] for name in names]) - policy["mean"]) / policy["scale"]
    return {action: float(np.clip(np.dot(value, coefficients[1:]) + coefficients[0], 0, 1))
            for action, coefficients in policy["weights"].items()}


def decide(request, spec, features, actions, costs=DEFAULT_COST, policy=None, rule_threshold=.48):
    affordable = [action for action in actions if action == FAST or costs[action] <= request.budget]
    u = uncertainty(features)
    ground = [a for a in GROUNDED if a in affordable]
    semantic = [a for a in SEMANTIC if a in affordable]
    prediction = {}
    if request.mode in ("Adaptive", "Grounded") and ground:
        chosen = ground[-1] if u >= rule_threshold else ground[0]
        return chosen, affordable, "explicit visual constraints; budget and uncertainty set candidate depth", u, prediction
    if request.mode == "Grounded":
        return FAST, affordable, "grounding unavailable, inapplicable, or exceeds estimated budget", u, prediction
    if request.mode == "Semantic" and semantic:
        return semantic[-1], affordable, "manual semantic reranking", u, prediction
    if request.mode == "Adaptive" and policy and all(name in features for name in policy["features"]):
        prediction = predicted_utilities(features, policy)
        choices = [action for action in (FAST, *semantic) if action in prediction]
        if choices:
            chosen = max(choices, key=lambda a: (prediction[a] - policy["lambda"] * costs[a] / 1000, -costs[a]))
            return chosen, affordable, "predicted reciprocal rank minus estimated latency penalty", u, prediction
    if request.mode == "Adaptive" and semantic and u >= rule_threshold:
        return (semantic[-1] if u >= rule_threshold + .17 else semantic[0], affordable,
                "shared-probe uncertainty exceeds the rule threshold", u, prediction)
    return FAST, affordable, "budget, requested mode or shared-probe confidence selects fast retrieval", u, prediction


class AdaptiveSearch:
    def __init__(self, bundle, retriever, load_images, atlas=None, blip_factory=None, grounder_factory=None,
                 costs=None, policy=None, batch_size=8, use_ground_cache=True, rule_threshold=.48, exclusion_threshold=EXCLUDE_MIN):
        if not OBJECT_MIN <= exclusion_threshold <= 1:
            raise ValueError("Exclusion threshold must be within the detector's retained score range")
        self.bundle = bundle
        self.retriever = retriever
        self.load_images = load_images
        self.atlas = atlas
        self.blip_factory = blip_factory
        self.grounder_factory = grounder_factory
        self.costs = DEFAULT_COST if costs is None else costs
        self.policy = policy
        self.batch_size = batch_size
        self.use_ground_cache = use_ground_cache
        self.rule_threshold = rule_threshold
        self.exclusion_threshold = exclusion_threshold

    def prepare(self, request, vector=None):
        start = perf_counter()
        if (request.gallery_id != self.bundle.manifest["key"] or not request.query.strip()
                or not 1 <= request.top_k <= 100 or not np.isfinite(request.budget) or request.budget < 0
                or request.mode not in ("Adaptive", "Grounded", "Fast", "Semantic")):
            raise ValueError("Invalid query, gallery, mode, Top-K or budget")
        if (request.protocol == "image-only") != (self.retriever.bm25 is None):
            raise ValueError("Search protocol does not match presence of caption metadata")
        spec = request.optional_query_spec or compile_query(request.query)
        compile_ms = (perf_counter() - start) * 1000
        began = perf_counter()
        probe = run_probe(self.retriever, request.query, vector=vector)
        stage_ms = (perf_counter() - began) * 1000
        began = perf_counter()
        features = observable_features(request.query, spec, probe, self.retriever.bm25)
        if self.atlas is not None:
            features |= self.atlas.features(self.bundle.images, [hit.row for hit in probe.hits], probe.vector)
        return Prepared(request, spec, probe, features, probe.timing | {
            "query_compile_ms": compile_ms, "probe_ms": stage_ms, "features_ms": (perf_counter() - began) * 1000,
            "shared_ms": (perf_counter() - start) * 1000,
        })

    def legal(self, prepared):
        actions = [FAST]
        if self.blip_factory is not None:
            actions.extend(SEMANTIC)
        if self.grounder_factory is not None and prepared.spec.labels and (
            prepared.spec.explicit_constraints or prepared.request.mode == "Grounded"
        ):
            actions.extend(GROUNDED)
        return actions

    def search(self, request):
        return self.dispatch(self.prepare(request))

    def dispatch(self, prepared):
        request = prepared.request
        actions = self.legal(prepared)
        began = perf_counter()
        action, affordable, reason, u, utilities = decide(
            request, prepared.spec, prepared.features, actions, self.costs, self.policy, self.rule_threshold,
        )
        decision_ms = (perf_counter() - began) * 1000
        return self.execute(prepared, action, {"legal_actions": actions, "within_budget": affordable,
                            "reason": reason, "uncertainty": u, "predicted_utility": utilities,
                            "decision_ms": decision_ms})

    def _serialize(self, hit, rank, base_ranks, final_score=None, evidence=None, terms=None):
        return {"image_id": self.bundle.records[hit.row].id, "rank": rank,
                "base_rank": base_ranks.get(hit.row), "base_score": hit.score,
                "final_score": hit.score if final_score is None else float(final_score),
                "branch": {"clip_rank": hit.clip_rank, "clip_score": hit.clip_score,
                           "bm25_rank": hit.bm25_rank, "bm25_score": hit.bm25_score},
                "community_id": int(self.atlas.community[hit.row]) if self.atlas is not None else None,
                "evidence": evidence, "score_terms": terms}

    def _rewrite(self, prepared, depth):
        base = prepared.probe.hits
        positive = prepared.spec.positive_query
        if not positive:
            return base, [], [], 0.
        began = perf_counter()
        extra = run_probe(self.retriever, positive)
        pinned = base[:(depth + 1) // 2]
        seen = {hit.row for hit in pinned}
        merged = list(pinned)
        for hit in (*extra.hits, *base):
            if len(merged) == depth:
                break
            if hit.row not in seen:
                seen.add(hit.row)
                merged.append(hit)
        merged.extend(hit for hit in base if hit.row not in seen)
        initial = {hit.row for hit in base[:depth]}
        added = [self.bundle.records[hit.row].id for hit in merged[:depth] if hit.row not in initial]
        positive_ids = [self.bundle.records[hit.row].id for hit in extra.hits[:depth]]
        return merged, added, positive_ids, (perf_counter() - began) * 1000

    def execute(self, prepared, action, decision=None, *, allow_rewrite=True):
        if action not in self.legal(prepared):
            raise ValueError(f"Action {action} is inapplicable")
        started = perf_counter()
        request, spec = prepared.request, prepared.spec
        baseline = prepared.probe.hits
        base_ranks = {hit.row: rank for rank, hit in enumerate(baseline, 1)}
        ranking, applied = baseline, action
        timing = dict(prepared.timing)
        timing["router_ms"] = (decision or {}).get("decision_ms", 0.)
        status, fallback = "ok", None
        if action == FAST and request.mode == "Grounded" and decision:
            status, fallback = "deferred", decision["reason"]
        scores, evidence, terms = {}, {}, {}
        added, positive_ids, evaluated = [], [], []
        cache_hits = 0
        detector_name = None
        detector_identity = None
        blip_source = None
        stages = {"compiler": "completed", "probe": "completed", "atlas": "completed" if self.atlas else "unavailable",
                  "positive_probe": "skipped", "blip": "skipped", "grounding": "skipped"}
        depth = ACTION_DEPTH[action]
        if action != FAST:
            stage = "blip" if action in SEMANTIC else "grounding"
            try:
                pool = baseline
                if action in GROUNDED and allow_rewrite:
                    pool, added, positive_ids, rewrite_ms = self._rewrite(prepared, depth)
                    if spec.positive_query:
                        stages["positive_probe"] = "completed"
                        timing["positive_probe_ms"] = rewrite_ms
                prefix = pool[:depth]
                records = [self.bundle.records[hit.row] for hit in prefix]
                if not records:
                    raise ValueError("Probe returned no candidates")
                began = perf_counter()
                images = self.load_images(records)
                timing["candidate_fetch_ms"] = (perf_counter() - began) * 1000
                began = perf_counter()
                if action in SEMANTIC:
                    model = self.blip_factory()
                    blip_source = model.source
                    timing["blip_factory_ms"] = (perf_counter() - began) * 1000
                    values, process_ms, inference_ms = model.score(request.query, [images[rec.id] for rec in records], self.batch_size)
                    scores = {hit.row: score for hit, score in zip(prefix, values, strict=True)}
                    timing |= {"blip_preprocess_ms": process_ms, "blip_inference_ms": inference_ms}
                else:
                    model = self.grounder_factory()
                    detector_name = model.source
                    timing["grounder_factory_ms"] = (perf_counter() - began) * 1000
                    for hit, record, global_score in zip(prefix, records, normalized_scores([h.score for h in prefix]), strict=True):
                        began = perf_counter()
                        image = decode_image(images[record.id])
                        timing["ground_decode_ms"] = timing.get("ground_decode_ms", 0.) + (perf_counter() - began) * 1000
                        boxes, detected = model.detect(record, image, spec.labels, use_cache=self.use_ground_cache)
                        cache_hits += int(detected["cache_hit"])
                        for field in ("model_loading_ms", "inference_ms"):
                            name = f"ground_{field}"
                            timing[name] = timing.get(name, 0.) + detected[field]
                        began = perf_counter()
                        evidence[hit.row] = verify(spec, image, boxes, detector_name, self.exclusion_threshold)
                        terms[hit.row] = score_terms(evidence[hit.row], float(global_score))
                        scores[hit.row] = sum(terms[hit.row].values())
                        timing["verify_ms"] = timing.get("verify_ms", 0.) + (perf_counter() - began) * 1000
                    detector_identity = model.identity
                ranking = prefix_rerank(pool, [scores[hit.row] for hit in prefix])
                evaluated = [self.bundle.records[hit.row].id for hit in prefix]
                stages[stage] = "completed"
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                scores, evidence, terms = {}, {}, {}
                applied = FAST
                status, fallback = "fallback", str(exc).splitlines()[0]
                stages[stage] = "failed"
        items = [self._serialize(hit, i, base_ranks, scores.get(hit.row), evidence.get(hit.row), terms.get(hit.row))
                 for i, hit in enumerate(ranking[:request.top_k], 1)]
        evidence_items = [self._serialize(hit, i, base_ranks, scores.get(hit.row), evidence[hit.row], terms.get(hit.row))
                          for i, hit in enumerate(ranking, 1) if hit.row in evidence]
        states = Counter(item["state"] for row in evidence_items for item in row["evidence"])
        top_states = Counter(item["state"] for row in items for item in row["evidence"] or [])
        confirmed = any(row["evidence"] and all(item["state"] == SATISFIED for item in row["evidence"] if item["required"])
                        for row in items) and not spec.unsupported
        if applied in GROUNDED and not confirmed:
            status = "unconfirmed"
        timing["action_ms"] = (perf_counter() - started) * 1000
        timing["total_ms"] = timing["shared_ms"] + timing["router_ms"] + timing["action_ms"]
        trace = {"schema_version": 1, "run_id": uuid4().hex, "query_id": fingerprint({
            "gallery": request.gallery_id, "text": request.query, "spec": spec.to_dict(), "protocol": request.protocol,
        }), "query": request.query, "gallery_id": request.gallery_id, "protocol": request.protocol,
            "model": self.bundle.manifest["model"], "index": asdict(self.retriever.build), "grounder": detector_name,
            "grounder_identity": detector_identity, "blip_source": blip_source,
            "status": status, "mode": request.mode, "budget_ms": request.budget, "query_spec": spec.to_dict(),
            "features": prepared.features, "chosen_action": action, "applied_action": applied,
            "predicted_cost_ms": self.costs, "cost_kind": "warm point estimate; not a deadline",
            "decision": decision, "fallback": fallback, "stages": stages,
            "structure": {"k": self.atlas.k, "seed": self.atlas.seed, "community": self.atlas.community_method} if self.atlas else None,
            "baseline": [self._serialize(hit, i, base_ranks) for i, hit in enumerate(baseline[:request.top_k], 1)],
            "positive_query": spec.positive_query if allow_rewrite else "", "positive_only_candidates": positive_ids, "new_candidates": added,
            "evaluation_candidates": evaluated, "evidence_candidates": evidence_items, "evidence_states": dict(states),
            "top_k_evidence_states": dict(top_states), "fully_confirmed_result": confirmed,
            "candidate_counts": {"clip": len(prepared.probe.dense), "bm25": len(prepared.probe.sparse),
                                 "shared": len(baseline), "reranked": len(evaluated)}, "ground_cache_hits": cache_hits}
        return SearchResult(items, trace, timing, status)
