"""Select on development roles, then produce paired FashionIQ reports from frozen caches."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from filelock import FileLock

from config import Settings
from cuelens.cir.dataset import CATEGORIES, object_hash, file_hash
from cuelens.cir.metrics import paired
from evaluation.runs import atomic_json, now
from utils.cache import read_json
from .acm import AttributeSpace, family, measure_rows, plan_for
from .cache import gallery
from .materialize import base_cache, read_query, require_smoke, seal_for
from .models import FashionSigLIP, QwenEmbedding
from .protocol import load, output
from .rank import Config, acm, baseline, icr


BASE, FASHION, QWEN = "CSMCIR MaxSim", "Ours-F · ACM", "Ours-Q · ICR"
F_SIMPLE, Q_SIMPLE = "FashionSigLIP · simple", "Qwen · full query"
MAIN = (BASE, FASHION, QWEN)
KS = (1, 5, 10, 50)


class Evidence:
    def __init__(self, settings):
        self.settings = settings
        self.queries, self.labels, self.split, self.data = load(settings)
        self.findex, self.fmatrix, self.freceipt = gallery(settings, FashionSigLIP.name)
        self.qindex, self.qmatrix, self.qreceipt = gallery(settings, QwenEmbedding.name)
        self.category_vectors = {}
        with np.load(output(settings)/"prototypes.npz",allow_pickle=False) as receipt:
            self.space = AttributeSpace(dict(receipt.items()))

    def query(self, q, role, alt=None):
        ids, scores = base_cache(self.settings, self.data, None, q, alt)
        ref = alt or q.reference_id
        if q.category not in self.category_vectors:
            self.category_vectors[q.category] = (
                self.fmatrix[[self.findex[i] for i in ids]],
                self.qmatrix[[self.qindex[i] for i in ids]],
            )
        fv, qv = self.category_vectors[q.category]
        query, _, counter = read_query(self.settings, self.qreceipt, self.data, q, role, alt)
        return ids,scores,fv,self.fmatrix[self.findex[ref]],qv,query,counter

    def audit(self, role):
        outcomes = {}
        qcolumns = []
        for q in self.queries[role]:
            ids,scores,fv,ref,qv,mixed,counter = self.query(q,role)
            target = self.labels[role][q.id]
            row = int(np.flatnonzero(ids==target)[0])
            plan = plan_for(q)
            observations = measure_rows(np.vstack((ref, fv[row])),ref,self.space,plan)
            for cond,values in observations:
                key = family(cond)
                outcomes.setdefault(key,[]).append((q.category,float(values[1]-values[0])))
            order = baseline(scores,ids,(q.reference_id,),100).order
            ranks, fronts = {}, {}
            for name, vec in mixed.items():
                ranked = baseline(qv@vec,ids,(q.reference_id,),100).order
                ranks[name] = int(np.flatnonzero(ranked==row)[0])+1
                fronts[name] = set(ranked[:100])
            if counter:
                ranked = baseline(qv@(mixed["full"]-mixed["counter"]),ids,(q.reference_id,),100).order
                ranks["contrast"] = int(np.flatnonzero(ranked==row)[0])+1
            qcolumns.append({
                "id":q.id,"category":q.category,"ranks":ranks,
                "baseline_rank":int(np.flatnonzero(order==row)[0])+1,
                "full_image_cosine":float(mixed["full"]@mixed["image"]),
                "full_text_cosine":float(mixed["full"]@mixed["text"]),
                "full_counter_cosine":float(mixed["full"]@mixed["counter"]) if counter else None,
                "image_top100_overlap":len(fronts["full"]&fronts["image"]),
                "text_top100_overlap":len(fronts["full"]&fronts["text"]),
                "conditional_top100_overlaps":{n:len(fronts["full"]&v) for n,v in fronts.items() if n.startswith("condition:")},
            })
        audit = {key:{"n":len(items),
                      "positive":sum(x>0 for _,x in items),
                      "by_category":{cat:{"n":sum(c==cat for c,_ in items), "positive":sum(c==cat and x>0 for c,x in items)}
                                     for cat in CATEGORIES}}
                 for key,items in outcomes.items()}
        # No positive targets from the benchmark are treated as ground truth for arbitrary gallery items.
        accepted = [key for key,stats in audit.items() if stats["n"]>=6
                    and stats["positive"]/stats["n"]>=2/3
                    and all(v["n"]<4 or v["positive"]/v["n"]>=.5 for v in stats["by_category"].values())
                    and not key.endswith(":preserve")]
        contrast_rows = [x for x in qcolumns if "contrast" in x["ranks"]]
        good = sum(x["ranks"]["full"] < x["ranks"]["counter"] for x in contrast_rows)
        improvements = sum(x["ranks"]["contrast"] < x["ranks"]["full"] for x in contrast_rows)
        contrasts = len(contrast_rows)>=6 and good/len(contrast_rows)>=2/3 and improvements/len(contrast_rows)>=.5
        novel = sum(x["baseline_rank"]>100 and x["ranks"]["full"]<=100 for x in qcolumns)
        return {"acm":{"families":audit,"allowed":accepted},
                "icr":{"n_contrast":len(contrast_rows),"positive_rank_better":good,"contrast_rank_better":improvements,
                       "contrast_allowed":contrasts,"complementary_full_targets":novel,"rows":qcolumns}}

    def variants(self,q,role,fc,qc,alt=None):
        ids,scores,images,ref,qgallery,views,counter = self.query(q,role,alt)
        excluded = (q.reference_id,alt) if alt else (q.reference_id,)
        plan = plan_for(q)
        base = baseline(scores,ids,excluded,100)
        variants = {BASE:base}
        for style, label in (("positive",F_SIMPLE),("contrast","ACM · attribute contrast"),
                             ("direction","ACM · normalized directions")):
            values = measure_rows(images,ref,self.space,plan,style)
            c = replace(fc,expand=False,beta=0,permitted=tuple(family(x) for x,_ in values) if style=="positive" else fc.permitted)
            # The simple control uses all parseable attributes and no reliability gate or candidate expansion.
            variants[label] = acm(scores,ids,excluded,values,c,simple=(style=="positive"))
        signals = measure_rows(images,ref,self.space,plan,fc.style)
        variants["ACM · absolute only"] = acm(scores,ids,excluded,
                                              [(c,s) for c,s in signals if not family(c).endswith(":relative")],
                                              replace(fc,expand=False,beta=0))
        variants["ACM · ungated"] = acm(scores,ids,excluded,signals,
            replace(fc,expand=False,beta=0,permitted=tuple(family(c) for c,_ in signals)))
        variants["ACM · fixed pool"] = acm(scores,ids,excluded,signals,replace(fc,expand=False))
        variants[FASHION] = acm(scores,ids,excluded,signals,fc)
        variants[Q_SIMPLE] = icr(scores,ids,excluded,qgallery,views,replace(qc,expand=False),control="full")
        variants["ICR · same encoded views mean"] = icr(scores,ids,excluded,qgallery,views,replace(qc,expand=False),control="same-budget")
        variants["ICR · no counterfactual"] = icr(scores,ids,excluded,qgallery,views,
                                                replace(qc,expand=False,permitted=("full","views"),gamma=0))
        variants["ICR · contrast fixed"] = icr(scores,ids,excluded,qgallery,views,
            replace(qc,expand=False,full_only=False,permitted=("full","views","contrast")))
        variants["ICR · fixed pool"] = icr(scores,ids,excluded,qgallery,views,replace(qc,expand=False))
        variants[QWEN] = icr(scores,ids,excluded,qgallery,views,qc)
        return ids, variants, plan, counter

    def rows(self,role,fc,qc):
        rows=[]
        for q in self.queries[role]:
            ids, methods, plan, counter = self.variants(q,role,fc,qc)
            target = self.labels[role][q.id]
            idx = int(np.flatnonzero(ids==target)[0])
            ranks = {}
            for name,result in methods.items():
                position = int(np.flatnonzero(result.order==idx)[0])+1
                ranks[name] = {"target_rank":position,"pool_size":len(result.pool),
                               "covered":bool(idx in result.pool),"top10":ids[result.order[:10]].tolist()}
            rows.append({"id":q.id,"category":q.category,"target":target,"reference":q.reference_id,
                         "edit":q.edit,"traits":{**plan["traits"],"unparsed":not bool(plan["conditions"])},
                         "conditions":plan["conditions"],"counterfactual":counter,"methods":ranks})
        return rows


def metrics(rows, key):
    stats={}
    for category in CATEGORIES:
        ranks = np.asarray([r["methods"][key]["target_rank"] for r in rows if r["category"]==category])
        if len(ranks):
            stats[category] = {"n":len(ranks),"median_rank":float(np.median(ranks)),"mrr":float(np.mean(1/ranks)),
                               **{f"r{k}":float((ranks<=k).mean()) for k in KS}}
    if not stats:
        return {"n":0}
    macro = {f:float(np.mean([x[f] for x in stats.values()])) for f in ("r1","r5","r10","r50","mrr")}
    return {"n":len(rows),**macro,"M":(macro["r10"]+macro["r50"])/2,
            "median_rank":float(np.median([r["methods"][key]["target_rank"] for r in rows])),"by_category":stats}


def summary(rows):
    return {name:metrics(rows,name) for name in rows[0]["methods"]}


def is_better(candidate, matched, minimum=0):
    return (candidate["M"] > matched["M"] + minimum and candidate["r5"] >= matched["r5"]
            and candidate["r10"] >= matched["r10"] and candidate["r1"] >= matched["r1"]-.012)


def freeze(settings):
    require_smoke(settings)
    root=output(settings)
    target=root/"frozen.json"
    with FileLock(str(target.with_suffix(".lock")),timeout=0):
        if target.is_file():
            raise ValueError("The algorithm configuration is already frozen")
        ready=Evidence(settings)
        diagnostic={role:ready.audit(role) for role in ("dev","check")}
        atomic_json(root/"mechanism-dev-check.json",diagnostic)
        families=tuple(sorted(set(diagnostic["dev"]["acm"]["allowed"]) & set(diagnostic["check"]["acm"]["allowed"])))
        contrast=all(d["icr"]["contrast_allowed"] for d in diagnostic.values())
        fstart=Config(permitted=families)
        qstart=Config(permitted=("full","views","contrast") if contrast else ("full","views"))
        variants = {
            "base":(fstart,qstart),
            "wider":(replace(fstart,budget=300),replace(qstart,budget=300)),
            "acm-consistency":(replace(fstart,beta=.25),qstart),
            "acm-expand":(replace(fstart,expand=True),qstart),
            "icr-expand":(fstart,replace(qstart,expand=True)),
            "icr-full-only":(fstart,replace(qstart,permitted=("full",),full_only=True)),
            "icr-no-views":(fstart,replace(qstart,permitted=tuple(p for p in qstart.permitted if p!="views"))),
            "weak-residual":(replace(fstart,strength=.075),replace(qstart,strength=.075)),
        }
        choices={}
        for name, (fc,qc) in variants.items():
            print("Development candidate:", name, flush=True)
            choices[name] = {role:summary(ready.rows(role,fc,qc)) for role in ("dev","check")}
        chosen={}
        for index, (name, simple) in enumerate(((FASHION,F_SIMPLE),(QWEN,Q_SIMPLE))):
            def passes(k):
                return all(is_better(choices[k][r][name],choices[k][r][BASE]) and
                           is_better(choices[k][r][name],choices[k][r][simple]) for r in ("dev","check"))
            qualified=[k for k in variants if passes(k)]
            winner=max(qualified,key=lambda k:choices[k]["dev"][name]["M"]) if qualified else "base"
            chosen[name]={"variant":winner,"passed":bool(qualified),"config":asdict(variants[winner][index])}
        results={"created_at":now(),"split_sha256":object_hash(ready.split),"methods":chosen,
                 "gallery_sha256":{FashionSigLIP.name:ready.freceipt["vectors_sha256"],QwenEmbedding.name:ready.qreceipt["vectors_sha256"]},
                 "model":{FashionSigLIP.name:ready.freceipt["config"]["model"],QwenEmbedding.name:ready.qreceipt["config"]["model"]},
                 "code_sha256":{p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                 "status":"frozen_before_independent_queries"}
        atomic_json(root/"development.json",choices)
        atomic_json(target,results)
        print("Frozen selections:",chosen,flush=True)


def interval(rows,left,right):
    rng=np.random.default_rng(120629)
    effects=[]
    for c in CATEGORIES:
        group=[r for r in rows if r["category"]==c]
        values=np.array([[int(r["methods"][m]["target_rank"]<=10)/2+
                          int(r["methods"][m]["target_rank"]<=50)/2 for m in (left,right)] for r in group])
        diff=values[:,0]-values[:,1]
        effects.append(diff[rng.integers(len(diff),size=(10_000,len(diff)))].mean(axis=1))
    return np.quantile(np.mean(effects,axis=0),[.0125,.9875]).tolist()


def evaluate(settings):
    seal_for(settings,"test")
    root=output(settings)
    ready=Evidence(settings)
    frozen=read_json(root/"frozen.json")
    if frozen["gallery_sha256"] != {FashionSigLIP.name:ready.freceipt["vectors_sha256"],QwenEmbedding.name:ready.qreceipt["vectors_sha256"]}:
        raise ValueError("Evaluation cache differs from frozen gallery")
    fc,qc=[Config(**frozen["methods"][name]["config"]) for name in (FASHION,QWEN)]
    with FileLock(str(root/"evaluation.lock"),timeout=0):
        rows=ready.rows("test",fc,qc)
        all_metrics=summary(rows)
        atomic_json(root/"e1.json",{"methods":{k:all_metrics[k] for k in MAIN},
                                    "n":len(rows),"frozen_sha256":file_hash(root/"frozen.json")})
        atomic_json(root/"e2.json",{"methods":all_metrics,"n":len(rows),
            "pairs":[paired(rows,name,base) for name,base in [(FASHION,F_SIMPLE),(QWEN,Q_SIMPLE),
                                     ("ACM · fixed pool","ACM · ungated"),
                                     ("ICR · contrast fixed","ICR · same encoded views mean"),
                                     ("ICR · fixed pool","ICR · same encoded views mean")]]})
        recall={}
        for k in (100,300):
            b_rows=ready.rows("test",replace(fc,budget=k,expand=True),replace(qc,budget=k,expand=True))
            report={}
            for name in MAIN:
                records=[r["methods"][name] for r in b_rows]
                report[name]={"covered":sum(x["covered"] for x in records)/len(records),
                    "candidate_count": float(np.mean([x["pool_size"] for x in records])),
                    "auxiliary_only": sum(r["methods"][name]["covered"] and
                                           r["methods"][BASE]["target_rank"]>k for r in b_rows)}
                report[name]["rank_metrics"] = metrics(b_rows,name)
                if name!=BASE:
                    report[name]["retained_vs_baseline"]={str(cut):{
                        "gained":sum(r["methods"][name]["target_rank"]<=cut<r["methods"][BASE]["target_rank"] for r in b_rows),
                        "lost":sum(r["methods"][BASE]["target_rank"]<=cut<r["methods"][name]["target_rank"] for r in b_rows)}
                        for cut in (10,50)}
            report[BASE]["covered"]=sum(r["methods"][BASE]["target_rank"]<=k for r in b_rows)/len(b_rows)
            report[BASE]["candidate_count"]=k
            recall[str(k)]=report
        atomic_json(root/"e3.json",{"n":len(rows),"coverage":recall,
                    "frozen":{"metrics":{m:all_metrics[m] for m in MAIN},
                    "fixed_pool":{"ACM":all_metrics["ACM · fixed pool"],"ICR":all_metrics["ICR · fixed pool"]}}})
        traits={}
        for trait in ("color","structure","pattern","relative","multiple","short","unparsed"):
            group=[r for r in rows if r["traits"].get(trait)]
            traits[trait]={name:metrics(group,name) for name in MAIN}
        atomic_json(root/"e4.json",{"traits":traits,"n":len(rows)})
        e7=[]
        for method, control in ((FASHION,F_SIMPLE),(QWEN,Q_SIMPLE)):
            base=paired(rows,method,BASE)
            base["primary_interval_97.5_M"]=interval(rows,method,BASE)
            gained=next((r["id"] for r in rows if r["methods"][method]["target_rank"]<=10<r["methods"][BASE]["target_rank"]),None)
            lost=next((r["id"] for r in rows if r["methods"][BASE]["target_rank"]<=10<r["methods"][method]["target_rank"]),None)
            failures = Counter()
            for row in rows:
                result = row["methods"][method]
                if result["target_rank"] <= 10:
                    continue
                if not result["covered"]:
                    failures["outside_candidate_window"] += 1
                elif row["methods"][BASE]["target_rank"] <= 10:
                    failures["demoted_existing_hit"] += 1
                else:
                    failures["covered_but_below_cutoff"] += 1
            e7.append({"method":method,"primary":base,"matched":paired(rows,method,control),
                       "failure_breakdown_at10":dict(failures),
                       "example_first_gain":gained,"example_first_loss":lost})
        atomic_json(root/"e7.json",{"pairs":e7,"n":len(rows),"multiple_comparisons":"Two primary M tests, Bonferroni 97.5% paired CIs."})
        atomic_json(root/"evaluation-rows.json",rows)
        print("Formal results:", {name:all_metrics[name]["M"] for name in MAIN}, flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("freeze","evaluate"))
    args=parser.parse_args()
    (freeze if args.task=="freeze" else evaluate)(Settings.from_env())
