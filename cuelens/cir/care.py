"""Matched conditional retrieval controls, CCM, and fixed-budget candidate discovery."""
import numpy as np

from cuelens.cir.metrics import fused_order
from cuelens.cir.retrieval import MATURE
from cuelens.cir.scoring import robust
from cuelens.cir.responses import stable_order

from .ranking import candidate_pool, partition_rank

VECTOR = "Query vector mean"
MEAN = "Condition score mean"
COND_RRF = "Condition score RRF"
FULL_MEAN = "Full + condition mean"
SIMPLE = (VECTOR, MEAN, COND_RRF, FULL_MEAN)
BASE_CONDITION_MEAN = "Base-RER + condition mean"
WEIGHTS = (.15, .35)
BETAS = (0., .25, .5)
CCM_BOUND = .2
CCM_GATE_COSINE = .985
RECALL_PARAMS = (.25, .15)


def ccm_name(beta, weight):
    return BASE_CONDITION_MEAN if beta == 0 and weight == WEIGHTS[0] else f"Base-RER + CCM beta={beta:g}, lambda={weight:g}"


def recall_name(k, mode, sort):
    return f"{mode}@{k} + {sort}"


def calibrated(score, order):
    return np.clip(robust(score, order)[0], -6., 6.)


def condition_statistics(raw, vectors, full, ev, query, ids, excluded, plan):
    if raw.ndim != 3 or raw.shape[1:] != (len(ids), 32) or vectors.shape != (len(raw), 256):
        raise ValueError("Expected condition × gallery image × token responses")
    if not np.isfinite(raw).all() or not np.isfinite(vectors).all():
        raise ValueError("Conditional scores must be finite")
    maxima = raw.max(axis=2)
    corders = [stable_order(score, ids, excluded) for score in maxima]
    eligible = ev["order"]
    standardized = np.array([calibrated(x, eligible) for x in maxima])
    both = len(standardized) >= 2
    cosine = float(vectors[0] @ vectors[1]) if both else None
    active = both and plan["complementary"] and cosine < CCM_GATE_COSINE
    if len(raw):
        mean = standardized.mean(axis=0)
        weakest = standardized.min(axis=0)
        routes = {f"condition {j}": order for j,order in enumerate(corders)}
        rrf, rr_scores, _ = fused_order(routes, {m: 1 / len(routes) for m in routes}, len(ids), k=60)
        sum_vector = np.concatenate((query[None, :], vectors)).mean(axis=0)
        norm = np.linalg.norm(sum_vector)
        direction = sum_vector / norm if norm > 1e-8 else query
    else:
        mean = weakest = calibrated(full, eligible)
        rrf, rr_scores, direction = eligible, full, query
    return {"raw_max": maxima, "orders": corders, "means": mean, "minima": weakest, "rrf": (rrf, rr_scores),
            "direction": direction.astype(np.float32), "active": active, "cosine": cosine,
            "count": len(raw), "condition_scores": standardized}


def combine_qualified(stats, beta):
    mean = stats["means"]
    return mean + (beta if stats["active"] else 0.) * (stats["minima"] - mean)


def corrected(ev, ids, base_rank, base_scores, pool, stats, beta, strength):
    if not stats["count"] or not strength:
        return base_rank, base_scores
    condition = combine_qualified(stats, beta)
    adjusted = base_scores.copy()
    adjusted[pool] += np.clip(strength * (condition[pool] - np.median(condition[pool])), -CCM_BOUND, CCM_BOUND)
    return partition_rank(ev["order"], ids, pool, adjusted), adjusted


def recall_pools(ev, stats, k):
    full, clip = ev["order"], ev["clip_order"]
    if k % 5:
        raise ValueError("Conditional candidate budget must admit the registered quotas")
    head_condition = stats["rrf"][0]
    dual = candidate_pool((full, clip), (4 * k // 5, k // 5), k)
    by_condition = candidate_pool((full, head_condition), (4 * k // 5, k // 5), k) if stats["count"] else full[:k]
    care = candidate_pool((full, clip, head_condition), (3 * k // 5, k // 5, k // 5), k) if stats["count"] else dual
    return {"CSM": full[:k], "Dual": dual, "CSM + conditions": by_condition, "CARE": care}


def conditional_variants(stats, ev, ids, excluded, vector_score, base, grid, budget):
    base_rank, base_scores, pool = base
    f = ev["stats"]["max"]
    full = calibrated(f, ev["order"])
    if not stats["count"]:
        orders = {name: (ev["order"], f) for name in SIMPLE}
    else:
        scores = {VECTOR: vector_score, MEAN: stats["means"], FULL_MEAN: (full + stats["means"]) / 2}
        orders = {m: (stable_order(score, ids, excluded), score) for m,score in scores.items()}
        orders[COND_RRF] = stats["rrf"]
    all_pools = {name: ev["order"] for name in SIMPLE}
    for (beta, weight) in grid:
        label = ccm_name(beta, weight)
        orders[label] = corrected(ev, ids, base_rank, base_scores, pool, stats, beta, weight)
        all_pools[label] = pool
    beta, weight = RECALL_PARAMS
    for mode, selected in recall_pools(ev, stats, budget).items():
        label = recall_name(budget, mode, "base")
        rank = partition_rank(ev["order"], ids, selected, base_scores)
        orders[label] = (rank, base_scores)
        all_pools[label] = selected
        if mode in ("Dual", "CARE"):
            for tag, b in (("mean", 0.), ("CCM", beta)):
                m = recall_name(budget, mode, tag)
                orders[m] = corrected(ev, ids, rank, base_scores, selected, stats, b, weight)
                all_pools[m] = selected
    return orders, all_pools
