"""Compute action supply and the exact one-action Oracle on frozen role caches."""

from collections import Counter
from time import perf_counter

import numpy as np

from config import Settings
from cuelens.cir_dual.study import metrics
from evaluation.runs import atomic_json
from utils.cache import read_json
from .actions import BASE, SIMPLE, ROUTES, CUTS, Context, acted_rank, hit_score
from .data import Scores, output

ROLES = ("train","dev","check","test")
QWEN = "Qwen full"
QORACLE = "CSM or full Qwen Oracle"


def contexts(scores, role):
    for q in scores.queries[role]:
        ids, base, qwen = scores(q,role)
        context = Context(q,ids,base,qwen)
        target, = np.flatnonzero(ids == scores.labels[role][q.id])
        yield context,int(target)


def audit_role(scores, role):
    records, per_query = [], []
    distributions = {f"{start}/{route}":{str(k):Counter() for k in CUTS}
                     for start in (BASE,SIMPLE) for route in ROUTES}
    pos_queries = {key:set() for key in distributions}
    neg_queries = {key:set() for key in distributions}
    pair_counts = Counter()
    all_nonzero = set()
    for ctx,target in contexts(scores,role):
        q = ctx.query
        br,qr = int(ctx.br[target]),int(ctx.qr[target])
        ranks = {BASE:br, SIMPLE:int(np.flatnonzero(ctx.fused==target)[0])+1, QWEN:qr, QORACLE:min(br,qr)}
        actions_for_q = {}
        pair_count = set()
        for start in (BASE,SIMPLE):
            for route in ROUTES:
                label = f"{start}/{route}"
                before = ranks[start]
                trace = []
                candidates = ctx.propose(start,route)
                for a in candidates:
                    after = acted_rank(a,target,before)
                    gain = hit_score(after)-hit_score(before)
                    flag = "positive" if gain>0 else "negative" if gain<0 else "zero"
                    distributions[label][str(a.boundary)][flag] += 1
                    if gain>0:
                        pos_queries[label].add(q.id)
                    elif gain<0:
                        neg_queries[label].add(q.id)
                    if gain:
                        all_nonzero.add(q.id)
                    if target in (a.candidate,a.anchor):
                        pair_count.add((start,a.boundary,a.anchor,a.candidate))
                    trace.append({"candidate":str(ctx.ids[a.candidate]),"boundary":a.boundary,
                                  "before":before,"after":after, "delta_M":gain})
                ranks[label] = min([before,*(a["after"] for a in trace)])
                actions_for_q[label] = {"total":len(trace),"positive":sum(a["delta_M"]>0 for a in trace),
                                       "negative":sum(a["delta_M"]<0 for a in trace)}
        if pair_count:
            pair_counts[q.id]=len(pair_count)
        records.append({"id":q.id,"category":q.category,"methods":{m:{"target_rank":v} for m,v in ranks.items()}})
        per_query.append({"id":q.id,"base_rank":br,"qwen_rank":qr,"actions":actions_for_q})
    values = {m:metrics(records,m) for m in records[0]["methods"]}
    q_rows = len(records)
    return {"metrics":values,"n":q_rows,"qwen_coverage":{str(k):sum(r["qwen_rank"]<=k for r in per_query)/q_rows for k in (10,20,50)},
            "base_coverage100":sum(r["base_rank"]<=100 for r in per_query)/q_rows,
            "qwen_only":{str(k):sum(r["qwen_rank"]<=k<r["base_rank"] for r in per_query) for k in CUTS},
            "confirmed_boundary_pairs":sum(pair_counts.values()),"queries_with_boundary_pairs":len(pair_counts),
            "nonzero_distinct_queries":len(all_nonzero),
            "action_summaries":{k:{"by_boundary":{b:{c:counter[c] for c in ("positive","zero","negative")}
                                                  for b,counter in d.items()},
                                    "queries_with_positive":len(pos_queries[k]),"queries_with_negative":len(neg_queries[k]),
                                    "nonzero_queries":len(pos_queries[k]|neg_queries[k])} for k,d in distributions.items()},
            "per_query":per_query}


def main(settings):
    started = perf_counter()
    root = output(settings)
    scores = Scores(settings)
    roles = {name:audit_role(scores,name) for name in ROLES}
    dev,train = roles["dev"],roles["train"]
    choices = [k for k in dev["metrics"] if "/" in k]
    headroom = max(dev["metrics"][k]["M"]-dev["metrics"][SIMPLE]["M"] for k in choices)
    positives = max(t["queries_with_positive"] for t in train["action_summaries"].values())
    # Treat the sparse-label warning separately. Stop only when it coincides with weak reachable headroom.
    proceed = train["nonzero_distinct_queries"]>=30 and positives>=8 and headroom>=.005
    audit = {"roles":{n:{k:v for k,v in r.items() if k not in ("action_summaries","per_query")} for n,r in roles.items()},
             "gate":{"continue_minimal_training":bool(proceed),"nonzero_warning_count":30,
                     "min_positive_support_queries":8,"minimum_dev_oracle_over_simple":.005,
                     "maximum_dev_oracle_over_simple":headroom,"max_positive_queries_per_action_arm":positives},
             "encoding":read_json(root/"encoding.json"),"wall_seconds":perf_counter()-started}
    atomic_json(root/"training-audit.json",audit)
    atomic_json(root/"action-distribution.json",{n:{"summary":r["action_summaries"],"per_query":r["per_query"]} for n,r in roles.items()})
    atomic_json(root/"e0-oracle.json",{n:r["metrics"] for n,r in roles.items()})
    for name,r in roles.items():
        print(name,r["n"],r["nonzero_distinct_queries"],{k:round(v["M"]*100,2) for k,v in r["metrics"].items()},flush=True)
    print(audit["gate"],flush=True)


if __name__ == "__main__":
    main(Settings.from_env())
