"""Recorded FashionIQ decisions and label-free interactive ranking for the Decision Lab."""

from dataclasses import dataclass

import numpy as np

from config import ROOT, Settings
from cuelens.cir.dataset import file_hash
from cuelens.cir_bpl.actions import BASE, FEATURES, SIMPLE, acted_rank, hit_score
from cuelens.cir_bpl.data import Scores, output
from cuelens.cir_dual.cache import _save
from cuelens.cir_ser.evidence import positions
from evaluation.runs import atomic_json
from utils.cache import read_json
from .runtime import COMIR, QWEN, explain, frozen_policy

REPORTS = ROOT/"reports"/"decision-lab"
ROLES = {"test":"历史复盘","dev":"开发集","check":"历史校验"}
FILES = {"test":"historical","dev":"development","check":"check"}
PREFERRED = ("dress-val-1230","dress-val-1022","dress-val-1846")
TYPES = ("跨模型分歧","融合改善排名","遗漏机会","候选证据冲突","候选池限制","模型实际执行","目标排名下降")
METHODS = (BASE,QWEN,SIMPLE,COMIR)
DISTRIBUTION = ("boundary","image_id","utility","probability_negative","actual_delta_M","accepted","selected")


@dataclass(frozen=True)
class Parameters:
    alpha: float
    utility: float
    risk: float


def action_key(action):
    return f"{action['boundary']}:{action['id']}"


def describe(blob, policy, params, target=None):
    ctx, result, selected, entries, _ = explain(blob["query"],blob["ids"],blob["csm"],blob["qwen"],policy,
                                                 alpha=params.alpha,utility=params.utility,risk=params.risk)
    actions = ctx.propose(policy[2],policy[3])
    ranks = positions(ctx.ranking(policy[2]),len(ctx.ids))
    matches = np.flatnonzero(ctx.ids==target) if target else []
    target_idx = int(matches[0]) if len(matches) else None
    start = int(ranks[target_idx]) if target_idx is not None and ranks[target_idx]<=len(ctx.fused) else None
    outcome = {}
    for act, entry in zip(actions,entries,strict=True):
        actual_rank = acted_rank(act,target_idx,start) if start else None
        outcome[action_key(entry)] = {**entry,"action":act,"features":dict(zip(FEATURES,act.features,strict=True)),
                                     "actual_rank":actual_rank,
                                     "actual":hit_score(actual_rank)-hit_score(start) if start else None}
    return ctx,result,selected,outcome


def fixed_pair(ctx, anchor, candidate, alpha):
    dc = float(ctx.bz[candidate]-ctx.bz[anchor])
    dq = float(ctx.qz[candidate]-ctx.qz[anchor])
    crossing = -dc/dq if abs(dq)>1e-12 else None
    return dc,dq,dc+alpha*dq,crossing


def contribution(model, features):
    pos = list(model.classes).index(1)
    neg = list(model.classes).index(-1)
    values = np.asarray([features[k] for k in list(FEATURES)[:len(model.mean)]])
    scaled = (values-model.mean)/model.scale
    weights = np.asarray(model.coef)
    return dict(zip(FEATURES, (weights[pos]-weights[neg])*scaled))


def case_types(ranks, actions):
    c,q,f,b = (ranks[m] for m in METHODS)
    flags = (abs(c-q)>=20 or max(c,q)>=2*min(c,q), f<c,
             c<=100 and any(a["actual_delta_M"]>0 and not a["selected"] for a in actions),
             any(a["features"]["csm_delta"]*a["features"]["qwen_delta"]<0 for a in actions),
             c>100, any(a["selected"] for a in actions), b>f or f>c)
    return [t for t,flag in zip(TYPES,flags,strict=True) if flag]


def priority(row):
    c,q,f,_ = (row["ranks"][m] for m in METHODS)
    return (c<=100 and q<c and row["gain"]>0,
            row["id"] in PREFERRED,
            c<=100 and q<c and row["has_actions"],
            row["gain"], int(q<c), c-q)


def build(settings):
    """Export small score snapshots and frozen log projections from existing caches."""
    source = output(settings)
    profile = read_json(ROOT/"reports/cir-bpl/frozen.json")["chosen"]
    scores = Scores(settings)
    policy = frozen_policy()
    query_map = {q.id:(q,role) for role in ROLES for q in scores.queries[role]}
    cases,distribution = {},{}
    for role, path in FILES.items():
        rows = read_json(source/f"{path}-rows.json")
        population = {q.id:q for q in scores.queries[role]}
        flat = []
        for row in rows:
            q = population[row["id"]]
            actions = row["profiles"][profile]["actions"]
            ranks = {BASE:row["methods"][BASE]["target_rank"],QWEN:row["qwen_target_rank"],
                     SIMPLE:row["methods"][SIMPLE]["target_rank"],COMIR:row["methods"]["BPL-Action"]["target_rank"]}
            cases[q.id] = {"id":q.id,"category":q.category,"role":role,"reference_id":q.reference_id,
                           "captions":q.captions,"edit":q.edit,"target":row["official_target"],"ranks":ranks,
                           "types":case_types(ranks,actions),"has_actions":bool(actions),
                           "gain":max([0,*[v["actual_delta_M"] for v in actions]])}
            flat.extend([[q.id,*[a[k] for k in DISTRIBUTION]] for a in actions])
        distribution[role] = flat

    showcase = set(PREFERRED) & cases.keys()
    ranked = sorted(cases.values(),key=priority,reverse=True)
    for category in ("dress","shirt","toptee"):
        for kind in TYPES:
            hit = next((r for r in ranked if r["role"]=="test" and r["category"]==category and kind in r["types"]),None)
            if hit:
                showcase.add(hit["id"])
    root = REPORTS/"scores"
    root.mkdir(parents=True,exist_ok=True)
    for iid in sorted(showcase):
        q,role = query_map[iid]
        ids,csm,qwen = scores(q,role)
        blob = {"query":q,"ids":ids,"csm":csm,"qwen":qwen}
        ctx,final,_,actions = describe(blob,policy,Parameters(.15,*policy[-2:]),cases[iid]["target"])
        indices=[np.flatnonzero(ids[order]==cases[iid]["target"])[0]+1 for order in (ctx.base,ctx.qwen,ctx.fused,final)]
        if list(cases[iid]["ranks"].values())!=indices:
            raise ValueError(f"Frozen ranks drifted for {iid}")
        if max([0,*[a["actual"] for a in actions.values()]])!=cases[iid]["gain"]:
            raise ValueError(f"Frozen action outcomes drifted for {iid}")
        _save(root/f"{iid}.npz",ids=ids,csm=csm,qwen=qwen)
        print(iid,indices,flush=True)
    paths = [source/f"{p}-rows.json" for p in FILES.values()]
    atomic_json(REPORTS/"catalog.json",{"cases":cases,"distribution":distribution,
                                       "snapshots":sorted(showcase),"profile":profile,
                                       "source_sha256":{p.name:file_hash(p) for p in paths}})


if __name__=="__main__":
    build(Settings.from_env())
