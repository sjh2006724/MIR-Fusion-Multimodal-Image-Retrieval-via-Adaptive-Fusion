"""Measure new online query encodes, dot products and ranking after model warm-up."""
from time import perf_counter

import numpy as np
from filelock import FileLock

from config import Settings
from cuelens.cir.dataset import CATEGORIES
from cuelens.cir.metrics import jsonl
from cuelens.cir.metrics import SUP
from cuelens.cir.retrieval import MATURE
from cuelens.cir.conditions import construction
from cuelens.cir.scoring import RER, evidence, residual
from cuelens.cir.responses import stable_order
from evaluation.runs import Run, duration_stats
from utils.cache import read_json

from .care import RECALL_PARAMS, condition_statistics, corrected, recall_name, recall_pools
from .protocol import freeze
from .encoding import Encoder, query_plan
from .experiment import tag
from .protocol import load, output
from .ranking import BUDGETS, candidate_pool, ordered_window, partition_rank, single_name, union_name
from .windows import pool_stats


def profiles(spec):
    out = {"CSMCIR@100": ("single",100), "CSMCIR@300": ("single",300),
           "Dual@100": ("dual",100), "Dual@300": ("dual",300),
           "Original RER": ("rer",50)}
    if spec["research"]:
        out |= {"CARE@100":("care",100), "CSM + conditions@100":("csm-conditions",100), "Research":("research",100)}
    return out


def rank_request(q, image, encoder, profile, spec, alt=None):
    style, k = profile
    conditional = style in ("care","csm-conditions","research")
    dual = style not in ("single","csm-conditions")
    mode = spec["selected_mode"] if conditional else None
    plan = query_plan(q, mode) if mode else None
    texts = plan["texts"] if plan else ()
    computed = encoder.query(image, q.category, q.captions, texts, full=True, with_clip=dual)
    before = perf_counter()
    ids = encoder.gallery(q.category).ids
    excluded = (alt or q.reference_id,)
    data = computed["full"]
    raw, clip_scores = data["responses"], data["clip"]
    if style in ("single", "csm-conditions"):
        scores = raw.max(axis=1)
        full = stable_order(scores, ids, excluded)
        pool = full[:k]
        rank = full
        if style == "csm-conditions":
            minimal = {"order": full, "clip_order": full}
            extra = computed["conditions"]
            st = condition_statistics(extra["responses"],extra["vectors"],scores,minimal,data["query"],ids,excluded,plan)
            pool = recall_pools(minimal,st,k)["CSM + conditions"]
            rank = partition_rank(full,ids,pool,scores)
    else:
        plan_size = len(plan["parsed_conditions"]) if plan else len(construction(q.category,q.captions)["conditions"])
        ev = evidence(raw,clip_scores,ids,excluded,len(q.edit.split()),plan_size)
        full = ev["order"]
        weight = spec["rer_weight"]
        if style == "dual":
            pool = candidate_pool((full,ev["clip_order"]),(k//2,k-k//2),k)
            rank,scores = ordered_window(ev,ids,pool,weight,k)
        else:
            scores = residual(ev,weight)
            rank = stable_order(scores,ids,excluded)
            pool = full[:50]
            if style == "research" and spec["base_rer"] != RER:
                found = spec["base_rer"]
                if found.startswith("RER@"):
                    base_k = int(found.split("@")[1])
                    pool = full[:base_k]
                    rank,scores = ordered_window(ev,ids,pool,weight,50)
                else:
                    k0, share0 = next((size,share) for size in BUDGETS for share in (.75,.5)
                                      if union_name(size,share)==found)
                    quota = int(k0*share0)
                    pool = candidate_pool((full,ev["clip_order"]),(quota,k0-quota),k0)
                    rank,scores = ordered_window(ev,ids,pool,weight,k0)
            if conditional:
                extra = computed["conditions"]
                st = condition_statistics(extra["responses"],extra["vectors"],ev["stats"]["max"],ev,data["query"],ids,excluded,plan)
                includes_conditions = style=="care" or (style=="research" and spec["research"].startswith("CARE@"))
                beta, strength = RECALL_PARAMS if style=="care" else spec["typed_params"]
                if includes_conditions:
                    pool = recall_pools(ev,st,k)["CARE"]
                    rank = partition_rank(full,ids,pool,scores)
                rank,scores = corrected(ev,ids,rank,scores,pool,st,beta,strength)
    elapsed = (perf_counter() - before) * 1000
    return ids,rank,scores,{"pool_size":len(pool),"text_fusions":1+len(texts),
                            "reference_forwards":1,"clip4cir_encodes":int(dual),"texts":texts,
                            "rank_ms":elapsed,**computed["timing"]}


def measure(settings,data,queries,frozen):
    root=output(settings)
    path=root / "e4.json"
    if path.is_file():
        return read_json(path)
    spec=frozen["method"]
    definitions=profiles(spec)
    with FileLock(str(root / "runtime.lock"),timeout=0):
        tick=perf_counter()
        encoder=Encoder(settings,data,dual=True)
        init_ms=(perf_counter()-tick)*1000
        gpu=encoder.csm.device.type=="cuda"
        torch=encoder.torch
        warm_gallery={}
        for c in CATEGORIES:
            tick=perf_counter()
            encoder.gallery(c)
            warm_gallery[c]=(perf_counter()-tick)*1000
        names=list(definitions)
        # One warm request per category and profile before measurement.
        for c in CATEGORIES:
            q=next(x for x in queries if x.category==c)
            image=data.image(q.reference_id)
            for p in definitions.values():
                rank_request(q,image,encoder,p,spec)
        cfg={"ids":[q.id for q in queries],"profiles":definitions,"warmup":"All profiles per category",
             "device":str(encoder.csm.device),"measure":"Fresh online encodes each run. Only gallery tensors resident."}
        with Run(root,"phase11-e4",cfg,path,path.with_suffix(".checkpoint").is_file()) as run:
            for j,q in enumerate(queries):
                if q.id in run.rows:
                    continue
                readings={}
                for name in names[j%len(names):]+names[:j%len(names)]:
                    if gpu:
                        torch.cuda.reset_peak_memory_stats()
                    tick=perf_counter()
                    image=data.image(q.reference_id)
                    decode_ms=(perf_counter()-tick)*1000
                    _,_,_,stats=rank_request(q,image,encoder,definitions[name],spec)
                    end_ms=(perf_counter()-tick)*1000
                    readings[name]=stats | {"decode_ms":decode_ms,"end_to_end_ms":end_ms,
                        "encode_ms":stats["reference_ms"]+sum(stats["text_fusion_ms"])+stats["clip_ms"],
                        "match_ms":sum(stats["token_match_ms"])+stats["clip_match_ms"],
                        "peak_allocated_gpu_bytes":torch.cuda.max_memory_allocated() if gpu else None}
                run.add(q.id,category=q.category,profiles=readings)
            by_profile={}
            for name in names:
                values=[r["profiles"][name] for r in run.rows.values()]
                by_profile[name]={k:duration_stats([g[k] for g in values])
                                  for k in ("end_to_end_ms","encode_ms","match_ms","rank_ms","decode_ms")}
                by_profile[name]["mean_csm_qformer_fusions"]=float(np.mean([g["text_fusions"] for g in values]))
                by_profile[name]["mean_reference_forwards"]=float(np.mean([g["reference_forwards"] for g in values]))
                by_profile[name]["mean_clip4cir_encodes"]=float(np.mean([g["clip4cir_encodes"] for g in values]))
                by_profile[name]["mean_runtime_pool"]=float(np.mean([g["pool_size"] for g in values]))
                by_profile[name]["peak_allocated_gpu_bytes"]=max(g["peak_allocated_gpu_bytes"] for g in values) if gpu else None
            recorded=jsonl(root / "e1.jsonl")
            all_coverage=pool_stats(recorded)
            coverage={}
            for k in BUDGETS:
                methods=[f"{MATURE}@{k}",f"{SUP}@{k}",single_name(k),
                         *[union_name(k,s) for s in (.5,.75,None)]]
                if k==100 and spec["research"]:
                    methods += [tag(spec["selected_mode"],recall_name(k,r,"base")) for r in ("Dual","CSM + conditions","CARE")]
                coverage[str(k)]={m:all_coverage[m] for m in methods}
            report=run.finish(status="completed",coverage=coverage,n_quality=len(recorded),n_efficiency=len(run.rows),
                              profiles=by_profile,model_load_ms=init_ms,first_gallery_transfer_ms=warm_gallery,
                              conditional_k300="Not run. Equal-budget K=100 condition coverage lacked consistent development gains.",
                              protocol="Official target coverage from new test queries; separately timed preregistered old dev queries, under fresh decode/vision/text/matching/ranking requests. No response-cache latency used.")
            return report


if __name__=="__main__":
    settings=Settings.from_env()
    if not (output(settings) / "frozen.json").is_file():
        raise ValueError("Freeze before measuring randomized online profiles")
    seal=freeze(settings)
    data,qs,_,_=load(settings)
    print("Phase 11 online runtime",measure(settings,data,qs["efficiency"],seal)["n_efficiency"],flush=True)
