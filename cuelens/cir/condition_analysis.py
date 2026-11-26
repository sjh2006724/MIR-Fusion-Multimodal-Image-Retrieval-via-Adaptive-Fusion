"""Diagnose complementarity and freeze one candidate using development-only results."""
from collections import Counter

import numpy as np

from cuelens.cir.retrieval import MATURE

from .care import (BETAS, RECALL_PARAMS, SIMPLE, WEIGHTS, ccm_name, condition_statistics, conditional_variants,
                   recall_name, recall_pools)
from .encoding import MODES, query_plan, read_conditional
from .protocol import output
from .ranking import candidate_variants, prescored_base
from .windows import load_base

GRID = tuple((beta, WEIGHTS[0]) for beta in BETAS) + ((0., WEIGHTS[1]), (.25, WEIGHTS[1]))
GROUP_FOCUS = ("multiple", "relative", "structure")


def single_case(settings, q, role, ids, tokens, mode, spec, alt=None, excluded=None, grid=GRID, budget=100):
    values = load_base(settings, q, role, alt)
    if excluded is None:
        excluded = (alt or q.reference_id,)
    cached, plan = read_conditional(output(settings), q, mode, alt)
    ev, methods, pools = candidate_variants(values, ids, excluded, len(q.edit.split()),
                                            len(plan["parsed_conditions"]), spec["rer_weight"])
    st = condition_statistics(cached["responses"], cached["vectors"], ev["stats"]["max"], ev,
                              values["query"], ids, excluded, plan)
    direction = st["direction"]
    scores = ((tokens.reshape(-1, 256) @ direction).reshape(-1, 32)).max(axis=1) if st["count"] else ev["stats"]["max"]
    base = prescored_base(spec["base_rer"], ev, methods, pools)
    added, added_pools = conditional_variants(st, ev, ids, excluded, scores, base, grid, budget)
    return values, cached, plan, ev, st, methods | added, pools | added_pools


def rank_of(order, index):
    return int(np.flatnonzero(order == index)[0]) + 1


def diagnose_case(q, values, cached, plan, ev, stats, target):
    target_rank = rank_of(ev["order"], target)
    order = ev["order"]
    base_ranks = np.arange(len(order), dtype=np.int64)
    matches = []
    for v, ordering, score in zip(cached["vectors"], stats["orders"], stats["raw_max"], strict=True):
        positions = np.empty(len(values["clip"]), dtype=np.int64)
        positions[ordering] = base_ranks
        differences = positions[order] - base_ranks
        spearman = 1 - 6 * np.dot(differences, differences) / (len(order) * (len(order) ** 2 - 1))
        matches.append({"q0_cosine": float(values["query"] @ v), "rank_correlation": float(spearman),
                        "overlap": {str(k): len(np.intersect1d(order[:k], ordering[:k])) / k for k in (10,50,100)},
                        "target_rank": rank_of(ordering, target),
                        "target_score": float(score[target]), "base_leader_score": float(score[order[0]])})
    matched_pool = recall_pools(ev, stats, 100)
    return {"id": q.id, "category": q.category, "target_rank_full": target_rank, "traits": plan["traits"],
            "conflict": plan["conflict"], "condition_texts": plan["texts"], "ccm_gate": bool(stats["active"]),
            "q1_q2_cosine": stats["cosine"], "matches": matches,
            "coverage100": {name: bool(target in pool) for name,pool in matched_pool.items()}}


def complementarity(rows, quality=None):
    matches = [x for r in rows for x in r["matches"]]
    sims = [r["q1_q2_cosine"] for r in rows if r["q1_q2_cosine"] is not None]
    values = lambda key: [x[key] for x in matches]
    def distribution(x):
        return dict(zip(("p05", "median", "p95"), np.quantile(x, [.05, .50, .95]).tolist(), strict=True)) if x else {}
    stats = {"n": len(rows), "counts_by_arms": dict(Counter(len(r["matches"]) for r in rows)),
             "conflict": sum(r["conflict"] for r in rows), "ccm_gate_active": sum(r["ccm_gate"] for r in rows),
             "q0_cosine": distribution(values("q0_cosine")), "q1_q2_cosine": distribution(sims),
             "rank_spearman": distribution(values("rank_correlation")),
             "target_recoveries": {str(k): sum(r["target_rank_full"] > k and any(m["target_rank"] <= k for m in r["matches"])
                                              for r in rows) for k in (10,50,100)},
             "condition_hits": {str(k): sum(any(m["target_rank"] <= k for m in r["matches"]) for r in rows) for k in (10,50,100)},
             "condition_misses_on_full_hits": {str(k): sum(r["target_rank_full"] <= k and
                                                          not any(m["target_rank"] <= k for m in r["matches"])
                                                          for r in rows) for k in (10,50,100)},
             "overlap": {str(k): distribution([m["overlap"][str(k)] for m in matches]) for k in (10,50,100)},
             "target_above_csm_leader": sum(x["target_score"] > x["base_leader_score"] for x in matches),
             "coverage100": {name: float(np.mean([r["coverage100"][name] for r in rows]))
                             for name in rows[0]["coverage100"]} if rows else {}}
    if quality:
        stats["simple_m"] = {m: quality[m]["M"] for m in (MATURE, *SIMPLE)}
    return stats
