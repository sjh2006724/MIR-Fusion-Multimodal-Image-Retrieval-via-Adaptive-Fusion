"""Run frozen-split E0 and dev ranking without reading final labels during tuning."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from statistics import mean
from collections import defaultdict

import numpy as np

from config import Settings
from cuelens.evaluate import models
from cuelens.features import crop,attribute_vector,HUE_VALUE
from cuelens.gallery import Gallery
from cuelens.metrics import quality
from cuelens.opt_experiments import jsonl
from cuelens.opt_rank import fit
from cuelens.phase5.attribute_ranking import (ALM,CAPTION,FIXED,IMAGE,METHODS,TEXT,Matcher,rank,raw_match)
from cuelens.phase5.patch_matching import PatchCache,calibrated,local_raw,DINO_SCALE,PREPROCESS
from cuelens.search import Search
from evaluation.runs import Run,atomic_json
from utils.cache import read_json

METHOD_VERSION="ACBR-ALM-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(settings):
    out=settings.results/"cuelens-phase5"
    doc=read_json(out/"split.json")
    sources={"primary":(out,doc)}
    if doc.get("auxiliary_color"):
        aux=out/doc["auxiliary_color"]
        sources["paco-color"]=(aux.parent,read_json(aux))
    return out,sources


def branch(settings, desc, out, size=DINO_SCALE, captions=False, algorithm=None, *, persist=True):
    g=Gallery.load(settings.indexes/"cuelens"/desc["gallery"],algorithm)
    try:
        encoder,dino,captioner=models(settings,g,captions=captions)
    except (OSError,ValueError,RuntimeError) as exc:
        if not captions: raise
        encoder,dino,captioner=models(settings,g,captions=False)
        print("Caption model blocked:",str(exc),flush=True)
    engine=Search(g,encoder,dino,algorithm or "Flat")
    cache=PatchCache(dino,g.info["appearance_model"],out/"patch-cache",size,persist=persist)
    cfg=read_json(settings.results/"cuelens-opt-frozen.json")["parameters"]
    return Matcher(engine,cache,cfg,captioner)


def report_config(engine,domain,split,entries,extra):
    return {"model_version":METHOD_VERSION,"data_protocol":"image-only; complementary category text",
            "gallery_key":engine.g.info["key"],"model":engine.g.info["appearance_model"],
            "patch_preprocess":PREPROCESS,"patch_resolution":engine.cache.size,"domain":domain,"split":split,"seed":42,
            "threads":engine.search.encoder.torch.get_num_threads(),"entries":[r["id"] for r in entries]}|extra


def pending(path,resume):
    return resume and path.with_suffix(".checkpoint").exists()


def patch_requests(engine,triplets):
    requests={}
    keys={}
    for t in triplets:
        for side in ("anchor","positive","negative"):
            o=t[side]
            box=tuple(o["box"])
            h,im=engine.read(engine.ids[o["image_id"]])
            key=engine.cache.key(h,box)
            if key not in requests: requests[key]=crop(im,box)
            keys[t["id"],side]=key
    return requests,keys


def e0(engine,domain,split,items,out,tag,resume):
    target=out/f"e0-{split}-{domain}{tag}.json"
    if target.is_file():
        return jsonl(target.with_suffix(".jsonl"))
    config=report_config(engine,domain,split,items,{"protocol":"annotation triplets; oracle object crop for PACO E0"})
    with Run(out,"cuelens-phase5-e0",config,target,pending(target,resume)) as run:
        for index in range(0,len(items),12):
            group=[t for t in items[index:index+12] if t["id"] not in run.rows]
            req,keys=patch_requests(engine,group)
            bundle=engine.cache.gather(req)
            for entry in group:
                q,p,n=[bundle[keys[entry["id"],side]] for side in ("anchor","positive","negative")]
                shapes=[req[keys[entry["id"],side]].size for side in ("anchor","positive","negative")]
                r=[raw_match(q,x,entry["facet"],shapes[0],s,False) for x,s in zip((p,n),shapes[1:],strict=True)]
                if all(x is not None for x in r):
                    for x,v in zip(r,(p,n),strict=True):
                        x["hue"]=float(attribute_vector(q.hsv,HUE_VALUE)@attribute_vector(v.hsv,HUE_VALUE))
                run.add(entry["id"],facet=entry["facet"],positive=r[0],negative=r[1],
                        group=entry["anchor"].get("group",entry["anchor"]["image_id"]),
                        attribute=entry.get("attribute"),input=entry)
        rows=list(run.rows.values())
        run.finish(status="completed",sample_count=len(rows),summaries=e0_summary(rows),
                   cache_hits=engine.cache.hits,cache_calls=engine.cache.calls)
    return rows


def raw_points(r,weighted):
    if weighted:return r | {"maxima":np.asarray(r["maxima"],dtype="f"),"weights":np.asarray(r["weights"],dtype="f")}
    return r | {"forward":r["unweighted_topk"],"maxima":np.asarray(r["maxima"],dtype="f"),
                "weights":np.full(r["q_n"],1/r["q_n"],dtype="f")}


def simple_spec(rows,facet):
    usable=[r for r in rows if r["positive"] and r["negative"]]
    if not usable: raise ValueError("No usable dev patch pairs")
    scores=[r[k] for r in usable for k in ("positive","negative")]
    specs={name:fit([r[name] for r in scores]) for name in ("maxsim","mean","cls","lab","gabor","hsv","lbp","hue")}
    tau=float(np.quantile([x for q in usable for x in q["negative"]["maxima"]],.75))
    def evaluate(w,rho,beta):
        raw_values=[local_raw(raw_points(s,w),rho) for s in scores]
        fit_params=fit(raw_values)
        cfg={"weighted":w,"rho":rho,"beta":beta,"tau":tau,"patch":fit_params}
        accurate=pair_acc([(calibrated(raw_points(q["positive"],w),cfg)[0],
                            calibrated(raw_points(q["negative"],w),cfg)[0]) for q in usable])[0]
        return accurate,cfg
    w=facet=="pattern"
    base=[evaluate(w,rho,0.) for rho in (0.,.2)]
    first=max(base,key=lambda pair:pair[0])
    trials=base+[evaluate(w,first[1]["rho"],.2)]
    chosen=max(trials,key=lambda result:result[0])
    spec=specs|chosen[1]
    raw_summary=e0_summary(rows,spec=spec)
    data=raw_summary[facet]["methods"]
    candidate="lab" if facet=="color" else "patch"
    previous="hue" if facet=="color" else "lbp"
    control=data[previous]["accuracy"]
    performance=data[candidate]["accuracy"]
    pass_gate=(performance>=.55 and performance-control>=.03 and
               raw_summary[facet]["groups"]>=8)
    spec.update(visual_weights={candidate:1.},neutral=.5,**{"lambda":0.},
                passed=bool(pass_gate),gate={"selected_method":candidate,"baseline":previous,"dev_accuracy":performance,
                                            "baseline_accuracy":control,"groups":raw_summary[facet]["groups"],
                                            "rho_beta":[{"accuracy":a,"rho":x["rho"],"beta":x["beta"]} for a,x in trials]})
    return spec


def pair_acc(pairs):
    votes=[.5 if abs(p-n)<=1e-7 else float(p>n) for p,n in pairs]
    return (mean(votes),votes.count(.5),votes) if votes else (None,0,[])


def cluster_interval(values,groups):
    clustered=defaultdict(list)
    for v,g in zip(values,groups,strict=True):
        clustered[g].append(v)
    if len(clustered)<2: return None
    samples=np.array([mean(v) for v in clustered.values()])
    rng=np.random.default_rng(42)
    loc=rng.integers(0,len(samples),size=(1000,len(samples)))
    return np.quantile(samples[loc].mean(axis=1),(.025,.975)).tolist()


def e0_summary(rows,spec=None):
    output={}
    for f in sorted({r["facet"] for r in rows}):
        all_rows=[r for r in rows if r["facet"]==f]
        items=[r for r in all_rows if r["positive"] and r["negative"]]
        result={}
        methods=("cls","mean","hsv","hue","lab","lbp","gabor","maxsim","patch")
        def value(method,r):
            if method!="patch":return r[method]
            if spec is None:return local_raw(r,.2)
            return calibrated(raw_points(r,spec["weighted"]),spec)[0]
        for m in methods:
            values=[tuple(value(m,r[k]) for k in ("positive","negative")) for r in items]
            a,t,votes=pair_acc(values)
            result[m]={"accuracy":a,"ties":t,"95_interval_by_reference":cluster_interval(votes,[r["group"] for r in items]),
                       "mean_positive":mean(value[0] for value in values) if values else None,
                       "mean_negative":mean(value[1] for value in values) if values else None}
        output[f]={"n":len(all_rows),"valid":len(items),"groups":len({r["group"] for r in items}),"methods":result}
    return output


def raw_pool(engine,domain,role,queries,out,tag,resume):
    path=out/f"pool-{role}-{domain}{tag}.json"
    if path.is_file():return jsonl(path.with_suffix(".jsonl"))
    cfg=report_config(engine,domain,role,queries,{"goal":"shared pre-label candidate feature cache"})
    with Run(out,"cuelens-phase5-raw",cfg,path,pending(path,resume)) as run:
        for q in queries:
            if q["id"] in run.rows:continue
            query,img,h=engine.query_input(q)
            candidates=[engine.ids[i] for i in q["candidate_ids"]]
            records,timing=engine.collect(query,img,h,candidates)
            run.add(q["id"],facet=q["facet"],scores=records,timing=timing)
        run.finish(status="completed",sample_count=len(run.rows),caption_available=engine.captioner is not None)
    return list(run.rows.values())


def ranked_rows(raw,labels,config,methods=METHODS):
    results=[]
    for source in raw:
        qid=source["id"]
        grade=labels[qid]["judgments"]
        candidate={row["photo"]:row["image_id"] for row in source["scores"]}
        ranked=rank(source["scores"],source["facet"],config,methods)
        by_method={m:[asdict(h)|{"image_id":candidate[h.photo],"rank":i} for i,h in enumerate(hits,1)]
                   for m,hits in ranked.items() if hits}
        for hits in by_method.values():
            assert {h["image_id"] for h in hits}==set(grade) and len(hits)==len(grade)
        stats={m:measures(hits,grade) for m,hits in by_method.items()}
        results.append({"id":qid,"facet":source["facet"],"rankings":by_method,"metrics":stats})
    return results


def measures(ranking,pool):
    scores=quality(ranking,pool,3)
    conservative=quality(ranking,{i:(v if v["grade"] is not None else v|{"grade":0}) for i,v in pool.items()},3)
    return {"ndcg3":scores["ndcg3"],"positive3":scores["precision3_judged"],
            "coverage3":1-scores["unknown_rate"],"conservative_ndcg3":conservative["ndcg3"],
            "conservative_positive3":conservative["precision3_judged"],"binding_intrusion":scores["binding_intrusion"],
            "visual_active":mean(h.get("visual_residual") not in (None,0.) for h in ranking)}


def averages(rows):
    metrics=defaultdict(lambda:defaultdict(list))
    for row in rows:
        for method,fields in row["metrics"].items():
            for k,v in fields.items():
                metrics[method][k]
                if v is not None: metrics[method][k].append(v)
    return {m:{k:mean(v) if v else None for k,v in x.items()} for m,x in metrics.items()}


def stage_dev(settings,smoke,resume):
    out,sources=paths(settings)
    f=out/"dev_config.json"
    if f.is_file() and not smoke:
        print("Dev already completed; configuration retained")
        return
    final={}
    for domain,(folder,doc) in sources.items():
        desc=doc["splits"]["dev"]
        case=desc["queries"][:2] if smoke else desc["queries"]
        pairs=desc["triplets"][:3] if smoke else desc["triplets"]
        tag="-smoke" if smoke else ""
        facet=case[0]["facet"]
        engine=branch(settings,desc,out,captions=True)
        raw0=e0(engine,domain,"dev",pairs,out,tag,resume)
        spec=simple_spec(raw0,facet)
        trials={"224":spec["gate"]}
        used_size=224
        if not smoke and facet=="pattern" and not spec["passed"]:
            alt=branch(settings,desc,out,336,captions=True)
            more=e0(alt,domain,"dev",pairs,out,"-336",resume)
            alternative=simple_spec(more,facet)
            trials["336"]=alternative["gate"]
            if alternative["passed"]:
                raw0=more
                engine=alt
                spec=alternative
                used_size=336
        raw=raw_pool(engine,domain,"dev",case,out,tag,resume)
        labels=read_json(folder/"dev-qrels.json")["queries"]
        t_raw=[r["text_raw"] for q in raw for r in q["scores"]]
        c_raw=[b["text_local"] for q in raw for r in q["scores"] for b in r["branches"]]
        config={"text":fit(t_raw),"category":fit(c_raw),"category_floor":float(np.quantile(c_raw,.25)) if c_raw else 0.,
                "facets":{facet:spec},"image_only":True,"resolution":used_size}
        sweep=[]
        for weight in ((0.,.15,.30) if spec["passed"] else (0.,)):
            spec["lambda"]=weight
            summary=averages(ranked_rows(raw,labels,config,(TEXT,CAPTION,FIXED,ALM)))
            sweep.append({"lambda":weight,"summaries":summary})
        picked=max(sweep,key=lambda r:(r["summaries"][ALM]["ndcg3"] or 0.,-r["lambda"]))
        spec["lambda"]=picked["lambda"]
        methods=picked["summaries"]
        strongest=max((m for m in (TEXT,CAPTION) if m in methods),key=lambda m:methods[m]["ndcg3"] or 0.)
        result=ranked_rows(raw,labels,config)
        final[domain]={"config":config,"e0_selection":trials,"e0_dev":e0_summary(raw0,spec=spec),"e1_sweep":sweep,
                       "strongest_text":strongest,"caption_available":CAPTION in methods,"dataset":doc["dataset"]}
        report=out/f"e1-dev-{domain}{tag}.json"
        atomic_json(report,{"status":"completed","domain":domain,"rows":result,"summaries":averages(result),
                            "sample_count":len(result),"config":config})
        print(domain,facet,"E0",trials,"lambda",spec["lambda"],"caption",CAPTION in methods,flush=True)
    atomic_json(out/("dev_config-smoke.json" if smoke else "dev_config.json"),
                {"version":METHOD_VERSION,"domains":final,"seed":42,"split_hash":digest(out/"split.json")})


def main():
    import torch
    import faiss
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("dev",))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    stage_dev(Settings.from_env(),args.smoke,args.resume)


if __name__=="__main__":
    main()
