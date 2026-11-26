"""Freeze and evaluate Phase 5 using only the separately registered final inputs."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from config import Settings
from cuelens.features import crop
from cuelens.phase5.attribute_ranking import (ALM,CAPTION,FIXED,IMAGE,METHODS,MEAN,OLD,TEXT,UNBOUND,UNIFORM,rank)
from cuelens.phase5.evaluate import (METHOD_VERSION,averages,branch,cluster_interval,digest,e0,e0_summary,measures,
                                   paths,pending,ranked_rows,raw_pool,report_config)
from cuelens.phase5.multimodal import Reranker
from cuelens.phase5.patch_matching import PatchCache
from cuelens.search import Calibration,VISUAL_DEFAULTS
from evaluation.runs import Run,atomic_json,duration_stats,now
from utils.cache import read_json

TOP_K=12
DEPTH=30
QWEN="Qwen-TV"


def freeze(settings):
    out,sources=paths(settings)
    dest=out/"frozen.json"
    if dest.is_file():
        return validated(settings)[2]
    fitted=read_json(out/"dev_config.json")
    qwen=read_json(out/"qwen.json")
    if fitted["split_hash"]!=digest(out/"split.json"):
        raise ValueError("The development split differs from the frozen candidate plan")
    files={"dev_config.json":digest(out/"dev_config.json"),"qwen.json":digest(out/"qwen.json")}
    scopes={}
    rng=np.random.default_rng(42)
    for domain,(folder,doc) in sources.items():
        if not set(doc["splits"]["dev"]["ids"]).isdisjoint(doc["splits"]["test"]["ids"]):
            raise ValueError("An image crosses dev and test")
        for p in (folder/"split.json",folder/"dev-qrels.json",folder/"test-qrels.json"):
            files[p.relative_to(out).as_posix()]=digest(p)
        for name in ("dev","test"):
            d=doc["splits"][name]
            key=d["gallery"]
            scopes[f"{domain}/{name}"]={"name":key,"manifest_sha256":digest(
                settings.indexes/"cuelens"/key/"manifest.json")}
        ids=[q["id"] for q in doc["splits"]["test"]["queries"]]
        scopes[domain]={"query_ids":ids,"efficiency_ids":[ids[i] for i in rng.permutation(len(ids))[:12]],
                        "qwen_modal_ids":ids[:min(12,len(ids))],
                        "review_ids":doc.get("review_query_ids",[]),"counter_ids":doc.get("test_counterfactual_ids",[])}
    compiled={p.name:digest(p) for p in (Path(__file__).parent/name for name in
                                      ("evaluate.py","patch_matching.py","attribute_ranking.py","multimodal.py"))}
    record={"status":"frozen","version":METHOD_VERSION,"created_at":now(),"seed":42,"parameters":fitted["domains"],
            "input_sha256":files,"source_sha256":compiled,"scopes":scopes,
            "qwen_status":qwen["status"],"vlm_status":qwen["vlm"]["status"],
            "protocol":"image-only candidates; complementary text; fixed pool separate from retrieval",
            "depth":DEPTH,"shortlist":TOP_K}
    atomic_json(dest,record)
    return record


def validated(settings):
    out,sources=paths(settings)
    frozen=read_json(out/"frozen.json")
    for relative,expected in frozen["input_sha256"].items():
        if digest(out/relative)!=expected:
            raise ValueError(f"Frozen input changed: {relative}")
    for scope,config in frozen["scopes"].items():
        if "manifest_sha256" in config and digest(
                settings.indexes/"cuelens"/config["name"]/"manifest.json")!=config["manifest_sha256"]:
            raise ValueError(f"Frozen gallery changed: {scope}")
    for filename,expected in frozen["source_sha256"].items():
        if digest(Path(__file__).with_name(filename))!=expected:
            raise ValueError(f"Frozen method source changed: {filename}")
    return out,sources,frozen


def paired(rows,by_id,method):
    selected=[]
    for r in rows:
        values=r["metrics"]
        a=values[ALM]["ndcg3"]
        b=values.get(method,{}).get("ndcg3")
        if a is not None and b is not None:
            selected.append((r["id"],a-b))
    if not selected:
        return None
    vals=[delta for _,delta in selected]
    return {"wins":sum(v>1e-9 for v in vals),"ties":sum(abs(v)<=1e-9 for v in vals),
            "losses":sum(v< -1e-9 for v in vals),"mean_delta":mean(vals),
            "bootstrap95_group":cluster_interval(vals,[by_id[i]["reference_id"] for i,_ in selected]),
            "per_query":dict(selected)}


def shortlist_ids(hits):
    return [h["image_id"] for h in hits[:3]]


def counterfactual(engine,case,config,labels,row):
    query,im,h=engine.query_input(case,alternate=True)
    ids=[engine.ids[i] for i in case["candidate_ids"]]
    raw,_=engine.collect(query,im,h,ids,save_evidence=False)
    ordered=rank(raw,case["facet"],config,(TEXT,FIXED,ALM))
    groups={k:set(v) for k,v in labels.items()}
    before_order={}
    after_order={}
    diagnostics={}
    for method,items in ordered.items():
        before=[h["image_id"] for h in row["rankings"][method]]
        after=[engine.g.photos[h.photo].id for h in items]
        earlier={value:i for i,value in enumerate(before,1)}
        later={value:i for i,value in enumerate(after,1)}
        newer=groups["new_positive"]-groups["original_positive"]
        older=groups["original_positive"]-groups["new_positive"]
        diagnostics[method]={"same_order":before==after,"same_top3":before[:3]==after[:3],
                             "original_positive_demoted":mean([later[i]-earlier[i] for i in older]) if older else None,
                             "alternative_positive_promoted":mean([earlier[i]-later[i] for i in newer]) if newer else None}
        before_order[method]=before[:3];after_order[method]=after[:3]
    return {"alternate_reference":case["counterfactual"],"metrics":diagnostics,
            "top3_original":before_order,"top3_alternative":after_order}


def qwen_rows(settings,engine,rows,queries,qrels,scope,out,tag):
    configuration=read_json(out/"qwen.json")
    if configuration["status"]!="completed":
        return None
    ids=set(scope["qwen_modal_ids"])
    g=engine.g
    model=Reranker(configuration["model_dir"],engine.search.encoder.device)
    report=[]
    for row,q in zip(rows,queries,strict=True):
        query,im,h=engine.query_input(q)
        candidates=[engine.read(engine.ids[i])[1] for i in q["candidate_ids"]]
        record={"id":q["id"],"modes":{}}
        for mode in (("T","V","TV") if q["id"] in ids else ("TV",)):
            scores,timing=model.scores(mode,query.target_text,query.facet,crop(im,query.box),candidates)
            ranking=[{"image_id":i,"score":s} for s,i in sorted(zip(scores,q["candidate_ids"],strict=True),reverse=True)]
            metrics=measures(ranking,qrels[q["id"]]["judgments"])
            record["modes"][mode]={"metrics":metrics,"timing":timing,"rankings":ranking}
            if mode=="TV":
                row["metrics"][QWEN]=metrics
                row["rankings"][QWEN]=ranking
        report.append(record)
    comparison=[r for r in rows if r["id"] in ids]
    modal={m:[x["modes"][m]["metrics"] for x in report if x["id"] in ids] for m in ("TV","T","V")}
    metrics={m:{k:mean([row[k] for row in values if row[k] is not None])
                         if any(row[k] is not None for row in values) else None for k in values[0]}
             for m,values in modal.items() if values}
    result={"rows":report,"modal_subset_ids":sorted(ids),"qwen_metrics":metrics,
            "shared_subset_metrics":averages(comparison),"loading_ms":model.loading_ms,"revision":configuration["revision"]}
    atomic_json(out/f"qwen-test{tag}.json",result)
    return result


def stage_test(settings,smoke,resume):
    out,sources,frozen=validated(settings)
    phase="dev" if smoke else "test"
    tag="-smoke" if smoke else ""
    for domain,(folder,doc) in sources.items():
        desc=doc["splits"][phase]
        config=frozen["parameters"][domain]["config"]
        cases=desc["queries"][:2] if smoke else desc["queries"]
        pairs=desc["triplets"][:2] if smoke else desc["triplets"]
        e1path=out/f"e1-test-{domain}{tag}.json"
        e2path=out/f"e2-test-{domain}{tag}.json"
        if e1path.is_file():
            if not e2path.is_file():
                from cuelens.opt_experiments import jsonl

                saved=read_json(e1path)
                selected=(ALM,MEAN,UNIFORM,UNBOUND)
                recovered=jsonl(out/saved["per_query_file"])
                atomic_json(e2path,{"status":"completed","source":e1path.name,
                    "dataset":doc["dataset"],"frozen_sha256":digest(out/"frozen.json"),
                    "sample_count":len(recovered),"summaries":{m:saved["summaries"][m] for m in selected},
                    "per_query":[{"id":r["id"],"metrics":{m:r["metrics"][m] for m in selected}} for r in recovered]})
            continue
        engine=branch(settings,desc,out,config["resolution"],captions=True)
        accuracy=e0(engine,domain,phase,pairs,out,tag+"-frozen" if smoke else tag,resume)
        chosen=e0_summary(accuracy,spec=config["facets"][cases[0]["facet"]])
        atomic_json(out/f"e0-frozen-test-{domain}{tag}.json",{"status":"completed","domain":domain,
                    "dataset":doc["dataset"],"used_split":phase,"summaries":chosen})
        raw=raw_pool(engine,domain,phase,cases,out,tag,resume)
        all_qrels=read_json(folder/f"{phase}-qrels.json")
        labels=all_qrels["queries"]
        rows=ranked_rows(raw,labels,config)
        scope=frozen["scopes"][domain]
        if domain=="primary" and frozen["qwen_status"]=="completed" and not smoke:
            qwen_rows(settings,engine,rows,cases,labels,scope,out,tag)
        ids={q["id"]:q for q in cases}
        metrics=averages(rows)
        timings={r["id"]:r["timing"] for r in raw}
        frozen_id=digest(out/"frozen.json")
        cfg=report_config(engine,domain,phase,cases,{"dataset":doc["dataset"],"fixed_pool":True,
                "frozen_sha256":frozen_id,"qrels_sha256":digest(folder/f"{phase}-qrels.json"),
                "candidates":sum(len(q["candidate_ids"]) for q in cases),"parameters":config})
        counters={}
        for q in cases:
            if not smoke and q["id"] in scope["counter_ids"]:
                row=next(r for r in rows if r["id"]==q["id"])
                counters[q["id"]]=counterfactual(engine,q,config,all_qrels["counterfactual"][q["id"]],row)
        with Run(out,"cuelens-phase5-e1",cfg,e1path,pending(e1path,resume)) as run:
            for row in rows:
                qid=row["id"]
                if qid not in run.rows:
                    run.add(qid,query=ids[qid],facet=row["facet"],rankings=row["rankings"],metrics=row["metrics"],
                            label_counts=dict(Counter(str(v["grade"]) for v in labels[qid]["judgments"].values())),
                            counterfactual=counters.get(qid),timing=timings[qid])
            run.finish(status="completed",sample_count=len(rows),summaries=metrics,
                       by_facet={f:averages([r for r in rows if r["facet"]==f]) for f in sorted({r["facet"] for r in rows})},
                       paired={m:paired(rows,ids,m) for m in (TEXT,CAPTION,FIXED,OLD,QWEN) if m in metrics},
                       qwen_status=frozen["qwen_status"],counterfactual=counters,
                       changed_top3=sum(shortlist_ids(r["rankings"][ALM])!=shortlist_ids(r["rankings"][TEXT]) for r in rows),
                       note="Proxy labels; Unknown is retained and conservative original-rank scoring is reported.")
        ablation=(ALM,MEAN,UNIFORM,UNBOUND)
        atomic_json(e2path,{"status":"completed","source":e1path.name,
                    "dataset":doc["dataset"],"frozen_sha256":frozen_id,"sample_count":len(rows),
                    "summaries":{m:metrics[m] for m in ablation},
                    "per_query":[{"id":r["id"],"metrics":{m:r["metrics"][m] for m in ablation}} for r in rows]})
    if not smoke:
        from cuelens.phase5.human import export_review
        export_review(settings,out,sources,frozen)


def stage_efficiency(settings,smoke,resume):
    out,sources,frozen=validated(settings)
    phase="dev" if smoke else "test"
    tag="-smoke" if smoke else ""
    file=out/f"e3-test{tag}.json"
    if file.is_file():return
    folder,dataset=sources["primary"]
    doc=dataset["splits"][phase]
    cfg=frozen["parameters"]["primary"]["config"]
    scope=frozen["scopes"]["primary"]
    by_id={q["id"]:q for q in doc["queries"]}
    queries=doc["queries"][:2] if smoke else [by_id[i] for i in scope["efficiency_ids"]]
    label=read_json(folder/f"{phase}-qrels.json")["queries"]
    load=perf_counter()
    engine=branch(settings,doc,out,cfg["resolution"],algorithm="HNSW",persist=False)
    torch=engine.search.encoder.torch
    def synchronize():
        if engine.search.encoder.device=="cuda":torch.cuda.synchronize()
    synchronize()
    model_load_ms=(perf_counter()-load)*1000
    allowed=set(doc["ids"])

    def trial(case,mode):
        synchronize()
        if engine.search.encoder.device=="cuda":torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        query,image,h=engine.query_input(case,allowed)
        prepared=perf_counter()
        vectors=engine.search.features(query,image)
        enc=perf_counter()
        routes=engine.recall(query,vectors,allowed,DEPTH)
        chosen,union=engine.shortlist(routes,TOP_K)
        recalled=perf_counter()
        lookup=engine.cache.calls
        hits=engine.cache.hits
        if mode=="legacy":
            findings,_=engine.search.rank_optimized(query,vectors,chosen,Calibration(visual=VISUAL_DEFAULTS[query.facet]),
                                                      (OLD,),3)
            f=perf_counter()
            matches=findings[OLD]
            stats={"rank_ms":(f-recalled)*1000}
        else:
            records,stats=engine.collect(query,image,h,chosen,vectors=vectors,save_evidence=True)
            rank_start=perf_counter()
            matches=rank(records,query.facet,cfg,(ALM,),k=3)[ALM]
            stats["rank_ms"]=(perf_counter()-rank_start)*1000
        synchronize()
        end=perf_counter()
        ids=lambda subset:[engine.g.photos[i].id for i in subset]
        positives=set(label[case["id"]]["known_positive_ids"])
        def coverage(subset): return len(positives&set(ids(subset)))/len(positives) if positives else None
        return stats|{"query_decode_ms":(prepared-start)*1000,"query_features_ms":(enc-prepared)*1000,
                      "recall_ms":(recalled-enc)*1000,"total_ms":(end-start)*1000,
                      "cache_hits":engine.cache.hits-hits,"cache_requests":engine.cache.calls-lookup,
                      "union":len(union),"shortlist":len(chosen),"branch_recall":{k:coverage(v) for k,v in routes.items()},
                      "union_recall":coverage(union),"shortlist_recall":coverage(chosen),"shortlist_ids":ids(chosen),
                      "top3":ids([m.photo for m in matches]),
                      "peak_gpu_bytes":torch.cuda.max_memory_allocated() if engine.search.encoder.device=="cuda" else None}
    engine.search.optimized=engine.phase4
    trial(queries[0],"actual")
    configuration=report_config(engine,"primary",phase,queries,{"dataset":dataset["dataset"],"frozen_sha256":digest(out/"frozen.json"),
                                "index":"HNSW","depth":DEPTH,"shortlist":TOP_K,
                                "cold":"clear decoded and Patch memory; disk cache disabled; loaded model",
                                "warm":"exact same query and shortlist; reuse in-process features",
                                "timed_range":"image read/decoding, query feature extraction, shared ANN and reranking; no UI"})
    with Run(out,"cuelens-phase5-e3",configuration,file,pending(file,resume)) as run:
        for q in queries:
            if q["id"] in run.rows:continue
            legacy=trial(q,"legacy")
            engine.cache=PatchCache(engine.search.appearance,engine.g.info["appearance_model"],out/"patch-cache",cfg["resolution"],persist=False)
            engine._photos.clear()
            cold=trial(q,"actual")
            warm=trial(q,"actual")
            if not (legacy["shortlist_ids"]==cold["shortlist_ids"]==warm["shortlist_ids"]):
                raise ValueError("Shortlist mismatch between paired timing runs")
            run.add(q["id"],legacy=legacy,cold=cold,warm=warm)
        rows=list(run.rows.values())
        summary={}
        for mode in ("legacy","cold","warm"):
            collection=[x[mode] for x in rows]
            keys=[k for k in collection[0] if k.endswith("_ms")]
            summary[mode]={"times":{key:duration_stats([x[key] for x in collection]) for key in keys},
                           "union_recall":mean(x["union_recall"] for x in collection if x["union_recall"] is not None),
                           "shortlist_recall":mean(x["shortlist_recall"] for x in collection if x["shortlist_recall"] is not None),
                           "branch_recall":{key:mean(x["branch_recall"][key] for x in collection) for key in collection[0]["branch_recall"]},
                           "cache_hits":sum(x["cache_hits"] for x in collection),"cache_requests":sum(x["cache_requests"] for x in collection),
                           "peak_gpu_bytes":max(x["peak_gpu_bytes"] for x in collection) if engine.search.encoder.device=="cuda" else None}
        run.finish(status="completed",sample_count=len(rows),summaries=summary,model_load_ms=model_load_ms,
                   cache_bytes=sum(p.stat().st_size for p in (out/"patch-cache").glob("*.npz")),
                   index_build_ms=engine.g.info["index_build_ms"],index_bytes=engine.g.info["index_bytes"],
                   qwen_status=frozen["qwen_status"],vlm_status=frozen["vlm_status"],
                   actual_gallery_size=len(allowed),size_comparison="pilot only; no 1K catalog was authorised by the migration gate")


def main():
    import torch
    import faiss
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","test","efficiency"))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    settings=Settings.from_env()
    if args.stage=="freeze":freeze(settings)
    elif args.stage=="test":stage_test(settings,args.smoke,args.resume)
    else:stage_efficiency(settings,args.smoke,args.resume)


if __name__=="__main__":
    main()
