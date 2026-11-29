"""Fixed-budget candidate selection, bounded residuals, and matched ACM/ICR controls."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from cuelens.cir.ranking import candidate_pool, partition_rank
from cuelens.cir.responses import stable_order
from .acm import family


@dataclass(frozen=True)
class Config:
    budget: int = 100
    expand: bool = False
    beta: float = 0
    strength: float = .15
    bound: float = .20
    eta: float = .5
    gamma: float = .25
    style: str = "contrast"
    permitted: tuple = ()
    full_only: bool = False


@dataclass(frozen=True)
class Ranking:
    order: np.ndarray
    pool: np.ndarray
    scores: np.ndarray
    detail: dict


def calibrated(scores, eligible):
    q25, center, q75 = np.quantile(scores[eligible], [.25, .5, .75])
    return np.clip((scores - center) / max(float(q75-q25), .005), -6, 6)


def normalized_attribute(condition, signal, eligible, simple):
    if not simple and condition["operation"] in ("increase", "decrease"):
        # A monotone cosine difference alone loses the reference offset in robust centering.
        # Preserve the zero-change boundary with a smooth saturating transform.
        lower, upper = np.quantile(signal[eligible], [.25, .75])
        return 3 * np.tanh(signal / max(float(upper - lower), .02))
    return calibrated(signal, eligible)


def baseline(scores, ids, excluded, budget):
    rng = stable_order(scores, ids, excluded)
    return Ranking(rng, rng[:budget], scores, {})


def residual(ids, order, matched, pool, config, detail):
    if matched is None:
        return Ranking(order, order[:len(pool)], detail["baseline_scores"], detail)
    base = calibrated(detail["baseline_scores"], order)
    score = base.copy()
    centered = matched[pool] - np.median(matched[pool])
    delta = np.clip(config.strength * centered, -config.bound, config.bound)
    score[pool] += delta
    return Ranking(partition_rank(order, ids, pool, score), pool, score, {**detail, "residual": delta})


def _same_budget(order, others, k, quotas):
    k = min(k, len(order))
    if not others:
        return order[:k]
    counts = tuple(int(p*k) for p in quotas)
    return candidate_pool((order, *others), (k-sum(counts), *counts), k)


def acm(scores, ids, excluded, signals, config, *, simple=False, recall=False):
    base = baseline(scores, ids, excluded, config.budget)
    selected = [(c, s) for c,s in signals if simple or family(c) in config.permitted]
    detail = {"baseline_scores": scores, "conditions": [c for c,_ in selected], "mode": "ACM"}
    if not selected:
        return Ranking(base.order, base.pool, scores, detail)
    matrix = np.stack([normalized_attribute(c, s, base.order, simple) for c,s in selected])
    mean = matrix.mean(axis=0)
    distinct = {c["attribute"] for c,_ in selected}
    beta = config.beta if len(distinct) > 1 and not simple else 0.
    match = (1-beta)*mean + beta*matrix.min(axis=0)
    use_recall = not simple and (recall or config.expand)
    auxiliary = stable_order(calibrated(scores, base.order) + match, ids, excluded)
    pool = _same_budget(base.order, [auxiliary] if use_recall else [], config.budget, (.2,))
    return residual(ids, base.order, match, pool, config, {**detail, "evidence":matrix, "aux_order":auxiliary})


def icr(scores, ids, excluded, gallery, views, config, *, control=None, recall=False):
    base = baseline(scores, ids, excluded, config.budget)
    match_begin = perf_counter()
    relevant = [name for name in views if name in {"full", "counter"} or name.startswith("condition:")]
    raw = dict(zip(relevant, (gallery @ np.stack([views[name] for name in relevant], axis=1)).T, strict=True))
    full = calibrated(raw["full"], base.order)
    names = [name for name in views if name.startswith("condition:")]
    evidence = [calibrated(raw[name], base.order) for name in names]
    if "counter" in views:
        contrast = calibrated(gallery @ (views["full"]-views["counter"]), base.order)
    else:
        contrast = None
    match_ms = (perf_counter() - match_begin) * 1000
    mean = np.mean(evidence,axis=0) if evidence else full
    if control == "full":
        combined = full
    elif control == "same-budget":
        without_direction = [full, *evidence]
        if "counter" in raw:
            without_direction.append(calibrated(raw["counter"], base.order))
        combined = np.mean(without_direction, axis=0)
    elif not config.permitted:
        combined = None
    elif config.full_only:
        combined = full
    else:
        use = contrast is not None and "contrast" in config.permitted
        gamma = config.gamma if use else 0.
        conditional = mean if "views" in config.permitted else full
        enhanced = (1-gamma)*conditional + gamma*contrast if use else conditional
        combined = config.eta*full + (1-config.eta)*enhanced
    full_order = stable_order(raw["full"], ids, excluded)
    advanced = not config.full_only and (bool(evidence) and "views" in config.permitted
                                           or contrast is not None and "contrast" in config.permitted)
    others, quotas = [], ()
    if not control and combined is not None and (recall or config.expand):
        others, quotas = [full_order], (.2,)
        if advanced:
            route = contrast if contrast is not None and "contrast" in config.permitted else mean
            others.append(stable_order(route, ids, excluded))
            quotas = (.2,.1)
    pool = _same_budget(base.order, others, config.budget, quotas)
    return residual(ids, base.order, combined, pool, config, {
        "baseline_scores": scores, "mode":"ICR", "views":list(views),
        "full":full, "condition":mean, "contrast":contrast, "aux_orders":others,
        "auxiliary_match_ms":match_ms, "raw_cosines":raw,
    })
