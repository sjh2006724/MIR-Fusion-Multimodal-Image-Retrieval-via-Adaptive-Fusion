"""RER extensions keep Phase 10 calibration and isolate changes in candidate scope."""
import numpy as np

from cuelens.cir.metrics import SUP
from cuelens.cir.retrieval import EQUAL, MATURE
from cuelens.cir.scoring import FIXED, RER, evidence, rerank_methods, robust
from cuelens.cir.responses import stable_order

BUDGETS = (100, 300)
ALLOCS = (.75, .5)
BASELINES = (MATURE, RER, EQUAL, FIXED)
MAX_AMENDMENT = .20


def single_name(k):
    return f"RER@{k}"


def union_name(k, share, blend=False):
    if share is None:
        text = f"each-{k}, untruncated"
    else:
        text = f"K={k}, CSM {int(share * 100)}%"
    return f"Union-{'fixed' if blend else 'RER'} ({text})"


def candidate_pool(routes, quotas, k):
    if len(routes) != len(quotas) or sum(quotas) != k:
        raise ValueError("Candidate quotas must sum to the requested budget")
    initial = [int(item) for route, quota in zip(routes, quotas, strict=True) for item in route[:quota]]
    pool = dict.fromkeys(initial)
    for route in routes:
        for item in route:
            if len(pool) == k:
                return np.fromiter(pool, dtype=np.int32, count=k)
            pool.setdefault(int(item), None)
    if len(pool) != k:
        raise ValueError("The gallery is smaller than the requested budget")
    return np.fromiter(pool, dtype=np.int32, count=k)


def partition_rank(base_order, ids, pool, scores):
    # Scores control order within the declared pool; the unselected tail uses CSMCIR order.
    selected = pool[np.lexsort((ids[pool], -scores[pool]))]
    rest = base_order[~np.isin(base_order, pool)]
    return np.concatenate((selected, rest))


def window_scores(ev, pool, weight, mutual_depth):
    base = ev["features"][:, 0]
    scores = base.copy()
    if not weight or ev["overlap10"] < .2 or ev["overlap50"] < .2:
        return scores
    coherence = ev["features"][pool, 2]
    auxiliary = ev["features"][pool, 1]
    shared = ev["clip_places"][pool] <= mutual_depth
    cross = np.where(shared, (auxiliary - np.median(auxiliary)) * ev["overlap50"], 0.)
    delta = np.clip(weight * (coherence - np.median(coherence) + cross), -MAX_AMENDMENT, MAX_AMENDMENT)
    if ev["base_gap"] > .4:
        delta[pool == ev["order"][0]] = 0.
    scores[pool] += delta
    return scores


def ordered_window(ev, ids, pool, weight, mutual_depth):
    scores = window_scores(ev, pool, weight, mutual_depth)
    return partition_rank(ev["order"], ids, pool, scores), scores


def candidate_variants(values, ids, excluded, clauses, conditions, weight):
    ev = evidence(values["responses"], values["clip"], ids, excluded, clauses, conditions)
    old = rerank_methods(ev, values["clip"], ids, excluded, weight)
    out = {n: old[n] for n in (SUP, RER, EQUAL, FIXED)}
    out[MATURE] = (ev["order"], ev["stats"]["max"])
    pools = {RER: ev["order"][:50], MATURE: ev["order"], SUP: ev["clip_order"]}
    fixed = old[FIXED][1]
    for k in BUDGETS:
        head = ev["order"][:k]
        name = single_name(k)
        out[name] = ordered_window(ev, ids, head, weight, 50)
        pools[name] = head
        base = f"Single fixed@{k}"
        out[base] = (partition_rank(ev["order"], ids, head, fixed), fixed)
        pools[base] = head
        for share in (*ALLOCS, None):
            if share is None:
                pool = np.union1d(ev["order"][:k], ev["clip_order"][:k])
            else:
                csm = int(k * share)
                pool = candidate_pool((ev["order"], ev["clip_order"]), (csm, k - csm), k)
            name, simple = union_name(k, share), union_name(k, share, True)
            out[name] = ordered_window(ev, ids, pool, weight, k)
            out[simple] = (partition_rank(ev["order"], ids, pool, fixed), fixed)
            pools[name] = pools[simple] = pool
    return ev, out, pools


def prescored_base(name, ev, methods, pools):
    order, scores = methods[name]
    return order, scores, pools[name]
