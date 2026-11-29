"""Label-free candidate promotions for both SER branches."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .evidence import order, pool_for, positions


@dataclass(frozen=True)
class Policy:
    mode: str
    aux_gap: float
    rank_gap: float
    base_limit: float
    challengers: int = 3
    aux_top: int = 10
    max_local_steps: int = 24
    share: float = .2
    budget: int = 100
    interval_min: float = 1.
    max_rescues: int = 1
    joint: bool = False


def rerank(ids, base, bz, az, aux, profile, *, enabled=True):
    start = perf_counter()
    k = profile.budget
    if not enabled or aux is None:
        return base.copy(), {"pool":base[:k], "changed":False, "moves":[], "comparisons":0,
                             "log":[], "time_ms":{"pool":0., "gates":0., "local":0., "rescue":0., "total":0.},
                             "replaced":[], "aux_top5_gap":None}
    has_rescue = profile.mode == "rescue"
    build = perf_counter()
    pool = pool_for(base, aux[:20], k, profile.share) if has_rescue else base[:k]
    pool_ms = (perf_counter() - build) * 1000
    base_r = positions(base, len(ids))
    aux_r = positions(aux, len(ids))
    aux_top5_gap = float(az[aux[0]] - az[aux[4]])
    ranking = pool.tolist()
    head = set(map(int, base[:k]))
    pool_set = set(ranking)
    trace, moves = [], []
    comparisons = 0
    gate_ms = 0.
    local_ms = rescue_ms = 0.

    def check(b, a, stage, boundary, location):
        nonlocal comparisons, gate_ms
        tick = perf_counter()
        comparisons += len(a)
        fg = az[b] - az[a]
        rg = np.log1p(aux_r[a]) - np.log1p(aux_r[b])
        bg = bz[a] - bz[b]
        cap = profile.base_limit * np.where(a == base[0], .5, 1.)
        supported = (fg > profile.aux_gap) & (rg > profile.rank_gap) & (bg < cap)
        minimum = 1. if stage == "local" else profile.interval_min
        protect = bool(np.all(bg < cap))
        passes = bool(supported[-1] and protect and supported.mean() >= minimum)
        opposed = np.flatnonzero(bg >= cap)
        unsupported = np.flatnonzero(~supported)
        witness = (int(opposed[0]) if opposed.size else len(a) - 1 if not supported[-1]
                   else int(unsupported[0]) if unsupported.size else 0)
        entry = {"stage":stage,"boundary":boundary, "from_rank":location, "candidate":str(ids[b]),
                 "comparisons":len(a), "pass_fraction":float(supported.mean()),"passed":passes,
                 "aux_rank_b":int(aux_r[b]), "base_rank_b":int(base_r[b]), "witness_a":str(ids[a[witness]]),
                 "aux_rank_a":int(aux_r[a[witness]]), "base_rank_a":int(base_r[a[witness]]),
                 "aux_gap":float(fg[witness]),"rank_gap":float(rg[witness]),"base_gap":float(bg[witness]),
                 "base_gap_limit":float(cap[witness]),"maximum_base_gap":float(bg.max()),
                 "boundary_candidate":str(ids[a[-1]]),"boundary_base_gap":float(bg[-1]),
                 "boundary_aux_gap":float(fg[-1]),"boundary_rank_gap":float(rg[-1]),
                 "reason":"accepted" if passes else "main_protection" if not protect else
                          "insufficient_auxiliary_support"}
        trace.append(entry)
        gate_ms += (perf_counter() - tick) * 1000
        return passes

    if profile.mode == "local" or profile.joint:
        tick = perf_counter()
        challengers = [int(b) for b in aux[:profile.aux_top] if b in pool_set and b in head][:profile.challengers]
        for b in challengers:
            before = ranking.index(b)
            at = before
            for _ in range(profile.max_local_steps):
                if at == 0 or not check(b, np.asarray([ranking[at-1]]), "local", at, at+1):
                    break
                ranking[at-1], ranking[at] = b, ranking[at-1]
                at -= 1
            if at < before:
                moves.append({"stage":"local","image":str(ids[b]),"from":before+1,"to":at+1})
        local_ms = (perf_counter() - tick) * 1000
    if has_rescue:
        tick = perf_counter()
        challengers = [int(b) for b in aux[:profile.aux_top] if b in pool_set and b not in head][:profile.challengers]
        for b in challengers:
            if sum(m["stage"] == "rescue" for m in moves) == profile.max_rescues:
                break
            at = ranking.index(b)
            for boundary in (5, 10, 50):
                if at < boundary or boundary > k:
                    continue
                crossed = np.asarray(ranking[boundary-1:at][::-1])
                if check(b, crossed, "rescue", boundary, at+1):
                    ranking.insert(boundary-1, ranking.pop(at))
                    moves.append({"stage":"rescue","image":str(ids[b]),"from":at+1,"to":boundary})
                    break
        rescue_ms = (perf_counter() - tick) * 1000
    final = np.asarray(ranking, dtype=np.int32)
    result = np.concatenate((final, base[~np.isin(base, final)])) if moves else base.copy()
    return result, {"pool":pool,"changed":bool(moves),"moves":moves,"comparisons":comparisons,"log":trace,
                    "replaced":[str(ids[i]) for i in base[:k] if i not in pool_set],
                    "aux_top5_gap":aux_top5_gap,"time_ms":{"pool":pool_ms,"gates":gate_ms,"local":local_ms,
                    "rescue":rescue_ms,"total":(perf_counter()-start)*1000}}


def simple(ids, base, bz, az, pool):
    middle = order(bz + .15 * az, ids, pool)
    return np.concatenate((middle, base[~np.isin(base, pool)]))
