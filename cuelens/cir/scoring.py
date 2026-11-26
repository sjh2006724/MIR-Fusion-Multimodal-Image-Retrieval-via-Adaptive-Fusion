"""The original RER used as the direct comparison for Phase 11."""
import numpy as np
from cuelens.cir.metrics import SUP, fused_order
from cuelens.cir.retrieval import EQUAL, MATURE
from cuelens.cir.responses import stable_order, statistics


RER = "CSMCIR + RER"


RER_CROSS = "RER cross evidence only"


RER_MULTI = "RER token evidence only"


FIXED = "CSMCIR + CLIP4Cir fixed score blend"


SHORTLIST = 50


def robust(scores, allowed):
    q25, q50, q75 = np.quantile(scores[allowed], [.25, .50, .75])
    scale = max(float(q75 - q25), .005)
    return (scores - q50) / scale, scale


def evidence(raw, clip, ids, excluded, words, conditions):
    stats = statistics(raw)
    maxsim = stats["max"]
    order = stable_order(maxsim, ids, excluded)
    clip_order = stable_order(clip, ids, excluded)
    csm, csm_scale = robust(maxsim, order)
    auxiliary, _ = robust(clip, clip_order)
    places, clip_places = (np.full(len(ids), len(ids) + 1, dtype=np.int32) for _ in range(2))
    places[order] = clip_places[clip_order] = np.arange(1, len(order) + 1)
    overlap10 = len(np.intersect1d(order[:10], clip_order[:10])) / min(10, len(order))
    overlap50 = len(np.intersect1d(order[:50], clip_order[:50])) / min(50, len(order))
    base_gap = float(csm[order[0]] - csm[order[min(1, len(order) - 1)]])
    shape = (len(ids),)
    values = np.column_stack((csm, auxiliary, (stats["top4"] - maxsim) / csm_scale, stats["gap"] / csm_scale,
                              stats["std"] / csm_scale, stats["high_fraction"],
                              1 / np.log2(places + 1), 1 / np.log2(clip_places + 1),
                              (places - clip_places) / len(order), np.full(shape, words),
                              np.full(shape, conditions), np.full(shape, overlap10),
                              np.full(shape, overlap50), np.full(shape, base_gap)))
    return {"stats": stats, "order": order, "clip_order": clip_order, "places": places, "clip_places": clip_places,
            "overlap10": overlap10, "overlap50": overlap50, "base_gap": base_gap,
            "features": values, "csm_scale": csm_scale}


def residual(ev, weight, branch="both"):
    base = ev["features"][:, 0]
    scores = base.copy()
    # The query needs observable agreement. Edits and target labels are not inputs to this rule.
    active = ev["overlap10"] >= .2 and ev["overlap50"] >= .2
    if active and weight:
        head = ev["order"][:SHORTLIST]
        mutual = ev["clip_places"][head] <= SHORTLIST
        # Relative to the CSM head, reward distributed support; clip score cannot act on its own outside mutual candidates.
        coherence = ev["features"][head, 2]
        token_signal = coherence - np.median(coherence)
        aux = ev["features"][head, 1]
        cross_signal = np.where(mutual, (aux - np.median(aux)) * ev["overlap50"], 0.)
        signal = {"both": token_signal + cross_signal, "multi": token_signal, "cross": cross_signal}[branch]
        delta = np.clip(weight * signal, -.20, .20)
        # A clear CSM leader cannot exchange places due to a small correction.
        if ev["base_gap"] > .4:
            delta[0] = 0.
        # Restrict permutations to the common CSM candidate head.
        floor = base[ev["order"][SHORTLIST]] if len(ev["order"]) > SHORTLIST else -np.inf
        scores[head] = np.maximum(base[head] + delta, np.nextafter(floor, np.inf))
    return scores


def rerank_methods(ev, raw_clip, ids, excluded, weight):
    orders = {MATURE: ev["order"], SUP: ev["clip_order"]}
    rrf, rrf_score, _ = fused_order(orders, {MATURE: .5, SUP: .5}, len(ids), k=60)
    mix = .5 * ev["features"][:, 0] + .5 * ev["features"][:, 1]
    fits = {EQUAL: (rrf, rrf_score), FIXED: (stable_order(mix, ids, excluded), mix)}
    for name, branch in ((RER, "both"), (RER_CROSS, "cross"), (RER_MULTI, "multi")):
        scores = residual(ev, weight, branch)
        fits[name] = stable_order(scores, ids, excluded), scores
    fits[SUP] = ev["clip_order"], raw_clip
    return fits
