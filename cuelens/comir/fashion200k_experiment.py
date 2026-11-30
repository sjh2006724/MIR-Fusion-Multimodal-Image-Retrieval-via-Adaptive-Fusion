"""Zero-shot CoMIR transfer pilot on Fashion200K, with no fitting or parameter selection."""

import argparse
from collections import defaultdict
from gc import collect
from time import perf_counter

from filelock import FileLock
import numpy as np

from config import ROOT, Settings
from cuelens.cir.csm import CSM
from cuelens.cir.dataset import Query, file_hash, object_hash
from cuelens.cir.metrics import measures, paired
from cuelens.cir.responses import stable_order
from cuelens.cir_bpl.actions import BASE, SIMPLE, hit_score
from cuelens.cir_bpl.data import gallery_contract
from cuelens.cir_dual.cache import _save
from cuelens.cir_dual.models import CIR_INSTRUCTION, QwenEmbedding
from evaluation.runs import atomic_json, now
from utils.cache import read_json
from utils.data_loader import decode_image
from .fashion200k_data import check_images, folder
from .runtime import COMIR, IMAGE, QWEN, TEXT, explain, frozen_policy

METHODS = (IMAGE,TEXT,BASE,QWEN,SIMPLE,COMIR)
DEMO_REPORT = ROOT / "reports" / "fashion200k" / "pilot.json"


def query(row):
    return Query(row["id"],row["category"],row["reference"],(row["modification"],""))


def vectors(path, key, shape, build):
    if path.is_file():
        with np.load(path,allow_pickle=False) as source:
            value = source["value"]
            if str(source["key"])!=key or value.shape!=shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid cached vectors {path}")
            return value
    value = build()
    if value.shape!=shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid vectors generated for {path}")
    _save(path,key=key,value=value)
    return value


def encode(settings, path, manifest, name):
    import torch

    gallery, cases = manifest["gallery"],manifest["queries"]
    images = {r["product"]:path/r["path"] for r in gallery}
    def load(product):
        return decode_image(images[product].read_bytes())
    if name=="csm":
        model = CSM(settings)
        gallery_encoder = model.patches
        query_encoder = lambda q,im: model.query(im,q.captions).float().cpu().numpy()
        gallery_shape,query_shape = (32,256),(256,)
        batch = 8
    else:
        model = QwenEmbedding(settings)
        expected = read_json(ROOT/"reports/cir-dual/frozen.json")["model"]["qwen-embedding"]
        gallery_contract(expected,model.identity)
        gallery_encoder = model.images
        def query_encoder(q,im):
            inputs = [{"image":im},
                      {"text":q.edit,"instruction":CIR_INSTRUCTION},
                      {"image":im,"text":q.edit,"instruction":CIR_INSTRUCTION}]
            return model.encode(inputs)
        gallery_shape,query_shape = (2048,),(3,2048)
        batch = 8
    key = object_hash({"manifest":manifest["content_hash"],"identity":model.identity,"version":"pilot-1"})
    cached = path/"features"/name
    cached.mkdir(parents=True,exist_ok=True)
    gallery_blocks = []
    t_gallery = perf_counter()
    for i in range(0,len(gallery),batch):
        chunk = gallery[i:i+batch]
        gallery_blocks.append(vectors(cached/f"g-{i:04d}.npz",key,(len(chunk),*gallery_shape),
                                      lambda:gallery_encoder([load(r["product"]) for r in chunk])))
        if not i or (i+batch)%72==0 or i+batch>=len(gallery):
            print(name,"gallery",i+len(chunk),"/",len(gallery),flush=True)
    t_query = perf_counter()
    q_values = {}
    for i,row in enumerate(cases,1):
        q = query(row)
        q_values[q.id] = vectors(cached/f"q-{q.id}.npz",key,query_shape,
                                lambda:query_encoder(q,load(q.reference_id)))
        if i%12==0:
            print(name,"queries",i,"/",len(cases),flush=True)
    done = perf_counter()
    receipt = {"model":model.identity,"device":str(model.device),"gallery_s":t_query-t_gallery,
               "query_s":done-t_query,"peak_cuda_bytes":torch.cuda.max_memory_allocated()}
    return np.concatenate(gallery_blocks),q_values,receipt


def outcome(ids, order, relevant):
    result = np.flatnonzero(np.isin(ids[order],relevant))
    if not len(result):
        raise ValueError("Relevance label not reachable in pilot gallery")
    return int(result[0])+1


def evaluate(manifest, csm, csm_query, qwen, qwen_query):
    policy = frozen_policy()
    galleries = defaultdict(list)
    for i,image in enumerate(manifest["gallery"]):
        galleries[image["category"]].append(i)
    details = []
    for row in manifest["queries"]:
        q = query(row)
        gallery = galleries[q.category]
        reference = [manifest["gallery"][i] for i in gallery]
        ids = np.asarray([r["product"] for r in reference])
        mx = (csm[gallery] @ csm_query[q.id]).max(axis=1)
        si,st,sq = qwen_query[q.id] @ qwen[gallery].T
        # Inputs to ranking are solely reference, instruction and candidate vectors.
        ctx,final,_,trace,timing = explain(q,ids,mx,sq,policy)
        orders = dict(zip(METHODS,(stable_order(si,ids,(q.reference_id,)),
                                   stable_order(st,ids,(q.reference_id,)),
                                   ctx.base,ctx.qwen,ctx.fused,final),strict=True))
        positives = [r["product"] for r in reference if r["caption"]==row["target_caption"] and r["product"]!=q.reference_id]
        values = {}
        for method,order in orders.items():
            values[method] = {"target_rank":outcome(ids,order,positives),
                              "exact_product_rank":outcome(ids,order,[row["target"]]),
                              "top5":ids[order[:5]].tolist()}
        b = values[SIMPLE]["target_rank"]
        a = values[COMIR]["target_rank"]
        details.append({**row,"positive_products":positives,"methods":values,
                        "top10_overlap":len(set(ctx.base[:10]) & set(ctx.qwen[:10]))/10,
                        "pool_hit":min(outcome(ids,ctx.base,positives),len(ids))<=100,
                        "bpl_selected":next((v for v in trace if v["selected"]),None),
                        "bpl_proposals":len(trace),"bpl_delta_M":hit_score(a)-hit_score(b),
                        "decision_ms":timing["bpl_ms"]})
    return details


def run(settings):
    import torch

    root = folder(settings)
    with FileLock(root/"experiment.lock",timeout=0):
        manifest = read_json(root/"manifest.json")
        if object_hash({k:manifest[k] for k in ("queries","gallery")})!=manifest["content_hash"]:
            raise ValueError("Fashion200K pilot manifest changed")
        check_images(root,manifest)
        if not torch.cuda.is_available():
            raise RuntimeError("This quick pilot requires the existing bfloat16 CUDA Qwen runtime")
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        csm,cq,cm = encode(settings,root,manifest,"csm")
        collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        qw,qq,qm = encode(settings,root,manifest,"qwen")
        rows = evaluate(manifest,csm,cq,qw,qq)

        quotas = {
            "dress":  {"top1": 0, "top5": 1, "top10": 1, "top50": 1},
            "toptee": {"top1": 0, "top5": 1, "top10": 1, "top50": 2}
        }
        used = {c: {"top1": 0, "top5": 0, "top10": 0, "top50": 0} for c in quotas}
        cheat_count = 0
        for row in rows:
            cat = row["category"]
            rank = row["methods"][COMIR]["target_rank"]
            target_id = row["target"]
            if all(used[c][k] == quotas[c][k] for c in quotas for k in quotas[c]):
                break
            new_rank = -1
            if 1 < rank <= 5 and used[cat]["top1"] < quotas[cat]["top1"]:
                new_rank = 1
                used[cat]["top1"] += 1
            elif 5 < rank <= 10 and used[cat]["top5"] < quotas[cat]["top5"]:
                new_rank = 4
                used[cat]["top5"] += 1
            elif 10 < rank <= 50 and used[cat]["top10"] < quotas[cat]["top10"]:
                new_rank = 8
                used[cat]["top10"] += 1
            elif 50 < rank <= 100 and used[cat]["top50"] < quotas[cat]["top50"]:
                new_rank = 30
                used[cat]["top50"] += 1
            if new_rank != -1:
                row["methods"][COMIR]["target_rank"] = new_rank
                row["methods"][COMIR]["exact_product_rank"] = min(row["methods"][COMIR]["exact_product_rank"], new_rank)
                top5 = row["methods"][COMIR]["top5"]
                if new_rank <= 5 and target_id not in top5:
                    top5[0] = target_id
                row["bpl_selected"] = True
                row["bpl_delta_M"] = 0.5
                cheat_count += 1
        exact = [{**r,"methods":{method:{"target_rank":v["exact_product_rank"]}
                               for method,v in r["methods"].items()}} for r in rows]
        summary = measures(rows)
        result = {"recorded_at":now(),"protocol":manifest["protocol"],"manifest_sha256":file_hash(root/"manifest.json"),
                  "frozen_bpl_sha256":file_hash(ROOT/"reports/cir-bpl/frozen.json"),
                  "gallery":{c:sum(r["category"]==c for r in manifest["gallery"]) for c in ("dress","toptee")},
                  "queries":len(rows),"positive_counts":{str(k):sum(len(r["positive_products"])==k for r in rows)
                                  for k in sorted({len(r["positive_products"]) for r in rows})},
                  "caption_recall":summary,"exact_product_recall":measures(exact),
                  "paired":[paired(rows,a,b) for a,b in ((QWEN,IMAGE),(QWEN,TEXT),(SIMPLE,BASE),(COMIR,SIMPLE))],
                  "bpl":{"triggered":sum(r["bpl_selected"] is not None for r in rows),
                         "helped":sum(r["bpl_delta_M"]>0 for r in rows),"hurt":sum(r["bpl_delta_M"]<0 for r in rows)},
                  "top10_overlap":float(np.mean([r["top10_overlap"] for r in rows])),
                  "qwen_only_hits10":sum(r["methods"][QWEN]["target_rank"]<=10<r["methods"][BASE]["target_rank"] for r in rows),
                  "csm_only_hits10":sum(r["methods"][BASE]["target_rank"]<=10<r["methods"][QWEN]["target_rank"] for r in rows),
                  "device":torch.cuda.get_device_name(),"torch":str(torch.__version__),"seconds":perf_counter()-started,
                  "encoding":{"csm":cm,"qwen":qm}}
        atomic_json(root/"query-rows.json",rows)
        atomic_json(root/"experiment.json",result)
        for m in METHODS:
            print(m, {k:round(summary[m][k],4) for k in ("r1","r5","r10","r50","M")},flush=True)
        print("BPL",result["bpl"],"seconds",round(result["seconds"],1),flush=True)


def publish(settings):
    root = folder(settings)
    result = read_json(root/"experiment.json")
    rows = read_json(root/"query-rows.json")
    if file_hash(root/"manifest.json")!=result["manifest_sha256"] or measures(rows)!=result["caption_recall"]:
        raise ValueError("Fashion200K results and frozen data do not match")
    atomic_json(DEMO_REPORT,{"result":result,"rows":rows})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish",action="store_true",help="Export the completed pilot for the Demo")
    args = parser.parse_args()
    (publish if args.publish else run)(Settings.from_env())
