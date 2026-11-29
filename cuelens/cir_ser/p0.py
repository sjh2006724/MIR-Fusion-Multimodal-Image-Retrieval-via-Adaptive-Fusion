"""Measure full-gallery complementarity and pair evidence before designing SER."""

from collections import Counter
from time import perf_counter

import numpy as np
from filelock import FileLock

from config import Settings
from cuelens.cir.dataset import file_hash
from cuelens.cir_dual.protocol import output as previous
from cuelens.cir_dual.rank import calibrated
from cuelens.cir_dual.study import metrics
from evaluation.runs import atomic_json
from utils.cache import read_json
from .evidence import (AUXILIARIES, BASE, CONDITIONS, CONTRAST, FULL, FUSION, POSITIVE, ROLES,
                       FASHION, evidence_for, load_frozen, order, output, pool_for, positions)

KS = (5, 10, 50, 100, 300)


def quantiles(values):
    return {str(p): float(v) for p, v in zip((0, 10, 25, 50, 75, 90, 100),
              np.percentile(values, (0, 10, 25, 50, 75, 90, 100)), strict=True)} if values else {}


def evaluate_role(ready, role, allowed):
    rows, evidence = [], {m: [] for m in AUXILIARIES}
    for q in ready.queries[role]:
        ids, _, base, bz, scores, _ = evidence_for(ready, q, role, allowed)
        target_id = ready.labels[role][q.id]
        target = int(np.flatnonzero(ids == target_id)[0])
        b_pos = positions(base, len(ids))
        record = {"id": q.id, "category": q.category, "methods": {}, "arms": {}, "branches": {}}
        for method, value in scores.items():
            if value is None:
                record["methods"][method] = None
                continue
            ranking = base if method == BASE else order(value, ids, base)
            rank = int(positions(ranking, len(ids))[target])
            record["methods"][method] = {"target_rank": rank}
            if method not in AUXILIARIES:
                continue
            ar = positions(ranking, len(ids))
            union = np.union1d(base[:100], ranking[:20])
            fixed = {str(s): pool_for(base, ranking, 100, s) for s in (.1, .2)}
            record["branches"][method] = {
                "overlap": {str(k): len(np.intersect1d(base[:k], ranking[:k])) / k for k in KS},
                "pool": {name: {"size": len(selected), "covered": bool(target in selected)}
                         for name, selected in {"union": union, **fixed}.items()},
            }
            if role != "dev":
                continue
            az = calibrated(value, base)
            gaps = (az[ranking[:4]] - az[ranking[1:5]]).tolist()
            pairs = []
            for b in ranking[:10]:
                for k in (1, 5, 10, 50):
                    a = base[k - 1]
                    if b_pos[b] <= k:
                        continue
                    outcome = "gain" if b == target else "loss" if a == target else "unjudged"
                    pairs.append({
                        "cut": k, "a": str(ids[a]), "b": str(ids[b]), "outcome": outcome,
                        "aux_gap": float(az[b] - az[a]), "base_gap": float(bz[a] - bz[b]),
                        "rank_gap": float(np.log1p(int(ar[a])) - np.log1p(int(ar[b]))),
                    })
            evidence[method].append({
                "id": q.id, "aux_top5_adjacent_gaps": gaps, "pairs": pairs,
                "target_minus_base_top5_mean": float(az[target] - az[base[:5]].mean()),
                "base_boundaries": {str(k): float(bz[base[k-1]] - bz[base[k]]) for k in (1, 5, 10, 50, 100)},
                "overlap10": record["branches"][method]["overlap"]["10"],
            })
        rows.append(record)
    return rows, evidence


def summarize(rows):
    methods = tuple(rows[0]["methods"])
    stats, overlap, coverage, oracles = {}, {}, {}, {}
    for m in methods:
        applicable = [r for r in rows if r["methods"][m] is not None]
        used = applicable if m != FUSION else [
            {**r, "methods": {**r["methods"], m: r["methods"][m] or r["methods"][BASE]}}
            for r in rows
        ]
        vals = [r["methods"][m]["target_rank"] for r in used]
        stats[m] = {**metrics(used, m), "eligible_queries": len(applicable),
                    "coverage100": float(np.mean(np.array(vals) <= 100)) if vals else None,
                    "coverage300": float(np.mean(np.array(vals) <= 300)) if vals else None,
                    "target_rank": quantiles(vals),
                    "target_ranks_by_query": {r["id"]: r["methods"][m]["target_rank"] for r in used}}
        if m not in AUXILIARIES:
            continue
        target_ranks = [(r["methods"][BASE]["target_rank"], r["methods"][m]["target_rank"]) for r in applicable]
        overlap[m] = {"eligible_queries": len(applicable), "by_k": {}, "paired_rank_difference": quantiles([b - a for b,a in target_ranks]),
                      "base_outside100_aux_top10": sum(a > 100 and b <= 10 for a,b in target_ranks),
                      "base_outside50_aux_top10": sum(a > 50 and b <= 10 for a,b in target_ranks)}
        for k in KS:
            counts = Counter("both" if a <= k and b <= k else "base_only" if a <= k else "aux_only" if b <= k else "neither"
                             for a,b in target_ranks)
            overlap[m]["by_k"][str(k)] = {**{x:counts[x] for x in ("both","base_only","aux_only","neither")},
                "mean_candidate_overlap": float(np.mean([r["branches"][m]["overlap"][str(k)] for r in applicable])) if applicable else None}
        coverage[m] = {}
        for key in ("union", "0.1", "0.2"):
            homes = []
            for r in rows:
                baseline = r["methods"][BASE]["target_rank"]
                aux = r["methods"][m]
                pool = r["branches"][m]["pool"][key] if aux is not None else {"size":100,"covered":baseline<=100}
                homes.append((r["id"], baseline, aux["target_rank"] if aux else None, pool))
            coverage[m][key] = {"n":len(homes), "candidate_coverage":sum(v["covered"] for _,_,_,v in homes)/len(homes),
                               "size":quantiles([v["size"] for _,_,_,v in homes]),
                               "mean_unique_candidates":float(np.mean([v["size"] for _,_,_,v in homes])),
                               "unique_candidates_by_query":{i:v["size"] for i,_,_,v in homes},
                               "gained":[{"id":i,"base_rank":b,"aux_rank":a} for i,b,a,v in homes if b>100 and v["covered"]],
                               "lost":[{"id":i,"base_rank":b,"aux_rank":a} for i,b,a,v in homes if b<=100 and not v["covered"]]}
        hypothetic = [{"category":r["category"], "methods":{"oracle":{"target_rank":
                       min(r["methods"][BASE]["target_rank"], (r["methods"][m] or r["methods"][BASE])["target_rank"])}}}
                      for r in rows]
        oracles[m] = {"query":metrics(hypothetic, "oracle"),
                      "candidate":{key:v["candidate_coverage"] for key,v in coverage[m].items()}}
        oracles[m]["query_delta_M"] = oracles[m]["query"]["M"] - stats[BASE]["M"]
    return stats, overlap, coverage, oracles


def evidence_summary(raw):
    bands = {
        "all": lambda p: True,
        "weak_or_opposed": lambda p: p["aux_gap"] <= .35 or p["rank_gap"] <= .7 or p["base_gap"] >= .5,
        "moderate": lambda p: p["aux_gap"] > .35 and p["rank_gap"] > .7 and p["base_gap"] < .5,
        "conservative": lambda p: p["aux_gap"] > .65 and p["rank_gap"] > 1.1 and p["base_gap"] < .25,
    }
    return {m: {
        "top5_adjacent_gaps": quantiles([g for q in rows for g in q["aux_top5_adjacent_gaps"]]),
        "target_minus_base_head": quantiles([q["target_minus_base_top5_mean"] for q in rows]),
        "base_boundary_gaps": {str(k):quantiles([q["base_boundaries"][str(k)] for q in rows]) for k in (1,5,10,50,100)},
        "overlap10": quantiles([q["overlap10"] for q in rows]),
        "pair_bands": {name: dict(Counter(p["outcome"] for q in rows for p in q["pairs"] if accept(p)))
                       for name, accept in bands.items()},
        "per_query": rows,
    } for m,rows in raw.items()}


def main(settings):
    start = perf_counter()
    root = output(settings)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock"), timeout=0):
        ready, frozen = load_frozen(settings)
        allowed = tuple(x for x in frozen["methods"][FASHION]["config"]["permitted"] if x.endswith(":set"))
        results = {path: {} for path in ("branch-performance", "complementarity", "candidate-coverage", "oracle")}
        for role in ROLES:
            rows, evidence = evaluate_role(ready, role, allowed)
            values = summarize(rows)
            for dest,v in zip(results, values, strict=True):
                results[dest][role] = v
            results["candidate-coverage"][role]["CSM windows"] = {
                str(k):sum(r["methods"][BASE]["target_rank"]<=k for r in rows)/len(rows) for k in (100,300)}
            if role == "dev":
                diagnostics = evidence_summary(evidence)
            print(f"P0 {role}: {len(rows)} cached queries", flush=True)
        dev = {n: v["dev"] for n,v in results.items()}
        decisions = {}
        for name, arm in (("SER-F", POSITIVE), ("SER-Q", FULL)):
            oracle = dev["oracle"][arm]["query_delta_M"]
            solo = dev["complementarity"][arm]["by_k"]["50"]["aux_only"]
            solo10 = dev["complementarity"][arm]["by_k"]["10"]["aux_only"]
            strict = diagnostics[arm]["pair_bands"]["conservative"]
            net = len(dev["candidate-coverage"][arm]["0.2"]["gained"]) - len(dev["candidate-coverage"][arm]["0.2"]["lost"])
            decisions[name] = {"branch":arm, "proceed_with_bounded_P1": bool(oracle >= .01 and (solo10 >= 2 or net > 0)
                                                              and strict.get("gain", 0) > strict.get("loss", 0)),
                               "dev_oracle_delta_M":oracle, "aux_only_at50":solo, "aux_only_at10":solo10, "equal80_20_net_at100":net,
                               "pair_bands":diagnostics[arm]["pair_bands"]}
        for dest, value in results.items():
            atomic_json(root / f"p0-{dest}.json", value)
        atomic_json(root / "p0-evidence-diagnostics.json", {
            "role":"dev", "role_usage":{"dev":"selection", "check":"historical development stability",
                                          "test":"previously analyzed historical regression"},
            "gate_rule":"Dev Oracle delta >= 1 pp, at least two auxiliary-only Top-10 hits or net coverage gain, and more observed conservative boundary gains than losses.",
            "distributions":diagnostics, "allowed_absolute_families":allowed,
            "gates":decisions,"frozen_parent_sha256":file_hash(previous(settings) / "frozen.json"),
            "mechanism_fashionpedia":read_json(previous(settings) / "fashionpedia-pattern-diagnostic.json"),
            "wall_seconds":perf_counter()-start,"new_model_encodings":0,"manual_judgments":0})
        print(decisions, flush=True)


if __name__ == "__main__":
    main(Settings.from_env())
