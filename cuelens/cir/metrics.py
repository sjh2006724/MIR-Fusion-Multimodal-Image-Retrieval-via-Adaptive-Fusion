"""Metrics, serialization and stable ranking shared by the live and experimental paths."""
import json
from statistics import median
import numpy as np
from cuelens.cir.dataset import CATEGORIES

SUP = "CLIP4Cir"
TEXT = "Text-only"
KS = (1,5,10,50)
RRF_K = 60
SEED = 104729


def metrics(rows,method):
    ranks = [r["methods"][method]["target_rank"] for r in rows]
    by = {}
    for category in CATEGORIES:
        group = [r["methods"][method]["target_rank"] for r in rows if r["category"]==category]
        if group:
            by[category] = {f"r{k}":sum(r<=k for r in group)/len(group) for k in KS}|{"n":len(group),"median_rank":median(group)}
    stats = {f"r{k}":float(np.mean([group[f"r{k}"] for group in by.values()])) for k in KS}
    return stats|{"M":(stats["r10"]+stats["r50"])/2,"median_rank":median(ranks),"by_category":by,"n":len(rows)}


def exact(gallery,vector,excluded=()):
    scores = gallery.vectors@vector
    mask = ~np.isin(gallery.ids,excluded)
    rows = gallery.all_rows[mask]
    ranked = rows[np.lexsort((gallery.ids[rows],-scores[rows]))]
    return ranked,scores


def block(ids,order,scores,target,depth=50):
    rank = np.flatnonzero(ids[order]==target)
    if len(rank)!=1:
        raise ValueError("Official target not present exactly once in the full ranking")
    return {"target_rank":int(rank[0])+1,
            "top":[{"image_id":str(ids[i]),"score":float(scores[i]),"rank":j}
                   for j,i in enumerate(order[:depth],1)]}



def measures(rows):
    names = rows[0]["methods"]
    result = {m: metrics(rows, m) for m in names}
    for m, value in result.items():
        for c, line in value["by_category"].items():
            rr = [1 / r["methods"][m]["target_rank"] for r in rows if r["category"] == c]
            line["mrr"] = float(np.mean(rr))
        value["mrr"] = float(np.mean([a["mrr"] for a in value["by_category"].values()]))
    return result



def paired(rows, left, right):
    a = np.array([r["methods"][left]["target_rank"] for r in rows])
    b = np.array([r["methods"][right]["target_rank"] for r in rows])
    categories = np.array([r["category"] for r in rows])
    keys = ("M", "r1", "r5", "r10", "r50", "mrr")
    ev = lambda v: np.column_stack((((v <= 10) * .5 + (v <= 50) * .5),
                                    v <= 1, v <= 5, v <= 10, v <= 50, 1 / v))
    deltas = ev(a) - ev(b)
    rng = np.random.default_rng(SEED)
    samples, observed = [], []
    for c in CATEGORIES:
        i = np.flatnonzero(categories == c)
        if len(i):
            observed.append(deltas[i].mean(axis=0))
            samples.append(deltas[rng.choice(i, (2000, len(i)), replace=True)].mean(axis=1))
    ci = np.quantile(np.mean(samples, axis=0), [.025, .975], axis=0)
    return {"left": left, "right": right, "n": len(a),
            "delta": dict(zip(keys, np.mean(observed, axis=0).tolist(), strict=True)),
            "bootstrap95": {k: ci[:, j].tolist() for j, k in enumerate(keys)},
            "wins": int((a < b).sum()), "ties": int((a == b).sum()), "losses": int((a > b).sum()),
            "median_rank_left_minus_right": float(median(a - b)),
            "gained_lost": {str(k): [int(((a <= k) & (b > k)).sum()), int(((b <= k) & (a > k)).sum())] for k in (1,5,10,50)}}



def fused_order(orders,weights,size,k=RRF_K):
    values = np.zeros(size,dtype=np.float64)
    included = np.zeros(size,dtype=bool)
    inverse = {}
    for branch,weight in weights.items():
        order = orders[branch]
        heights = np.arange(1,len(order)+1,dtype=np.int32)
        ranks = np.zeros(size,dtype=np.int32)
        ranks[order] = heights
        inverse[branch] = ranks
        values[order] += weight/(k+heights)
        included[order] = True
    candidates = np.flatnonzero(included)
    # All gallery indices already run in stable ID order.
    return candidates[np.lexsort((candidates,-values[candidates]))],values,inverse



def jsonl(path):
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]
