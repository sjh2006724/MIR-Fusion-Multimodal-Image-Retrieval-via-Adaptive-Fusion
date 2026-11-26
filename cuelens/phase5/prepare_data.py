"""Record the completed data decision and build only the selected gallery."""

import argparse
from collections import Counter
from pathlib import Path

from config import ROOT, Settings
from cuelens.phase5.gallery import build_catalog
from cuelens.phase5.workload import paco_holdout,product_split
from evaluation.runs import atomic_json
from utils.cache import read_json


def choose(settings,out,seed,reconsider=False):
    if (out/"split.json").is_file():
        if not reconsider: return read_json(out/"split.json")
        if (out/"frozen.json").exists() or (out/"dev_config.json").exists():
            raise ValueError("The data cannot be reconsidered after beginning method selection")
    paths=(("ABO","abo-final-products.json"),("Fashionpedia","fashionpedia-products.json"))
    selected=None
    for dataset,filename in paths:
        path=out/filename
        if not path.is_file(): continue
        plan, products=product_split(read_json(path),out,seed,dataset,pilot_only=True)
        if plan:
            selected=plan
            for group, rows in products.items():
                solution=build_catalog(settings,dataset,group,rows)
                selected["splits"][group]["gallery"]=solution.name
                selected["splits"][group]["groups"]={p["item_id"]:p["duplicate_group"] for p in rows}
            break
    if selected is None:
        selected=paco_holdout(settings,out,seed)
    if selected.get("pilot_only"):
        selected["primary_gallery"] = "PACO-LVIS retained; catalog migration gate unmet"
        selected["auxiliary_color"] = "initial-paco-fallback/split.json"
    # The counterfactual and review query samples are fixed before Phase 5.2.
    test=selected["splits"]["test"]["queries"]
    labels=read_json(out/"test-qrels.json")
    counters=[q["id"] for q in test if q["id"] in labels["counterfactual"] and labels["counterfactual"][q["id"]]["new_positive"]]
    import numpy as np
    rng=np.random.default_rng(seed+819)
    selected["test_counterfactual_ids"]=[counters[i] for i in rng.permutation(len(counters))[:8]]
    sel=[]
    for facet in ("pattern","color"):
        ids=[q["id"] for q in test if q["facet"]==facet]
        cap=4 if facet=="pattern" and not any(q["facet"]=="color" for q in test) else 2
        sel.extend(ids[i] for i in rng.permutation(len(ids))[:cap])
    selected["review_query_ids"]=sel
    atomic_json(out/"split.json",selected)

    def read_optional(name):
        file=out/name
        return read_json(file) if file.is_file() else None

    p=read_json(out/"paco-audit.json")
    info={"selected":selected["dataset"],"selected_protocol":selected["status"],"migration_passed":selected.get("migration_passed",False),
          "primary_gallery":selected.get("primary_gallery",selected["dataset"]),"seed":seed,
          "selected_counts":{s:{"images":len(x["ids"]),"queries":dict(Counter(q["facet"] for q in x["queries"])),
                                "triplets":dict(Counter(t["facet"] for t in x["triplets"])),
                                "gallery":x["gallery"]} for s,x in selected["splits"].items()},
          "ABO":{"metadata":read_optional("abo-metadata.json"),"initial_pilot":read_optional("initial-abo-pilot.json"),
                 "supplement_pilot":"abo-supplement/abo-pilot.json","gate":read_optional("abo-gate.json"),
                 "qualitative":"catalog includes staged room views and paired product renders; strict foreground gate retained"},
          "Fashionpedia":{"metadata":read_optional("fashionpedia-metadata.json"),
                          "transfer":read_optional("fashionpedia-download.json"),"gate":read_optional("fashionpedia-gate.json")},
          "PACO":{"geometry":p["geometry"],"mask_comparison":p["mask_comparison"],"details":"paco-audit.json"},
          "image_only_roles":"catalog fields used only to construct this manifest and separate qrels; gallery metadata excludes categories",
          "sources":{"ABO":"https://amazon-berkeley-objects.s3.amazonaws.com/index.html",
                     "Fashionpedia":"https://fashionpedia.github.io/home/Fashionpedia_download.html"}}
    atomic_json(out/"data_audit.json",info)
    return selected


def main():
    import faiss
    import torch
    ps=argparse.ArgumentParser(description=__doc__)
    ps.add_argument("--seed",type=int,default=42)
    ps.add_argument("--threads",type=int,default=4)
    ps.add_argument("--reconsider",action="store_true",help="Rerun the data decision before model selection")
    args=ps.parse_args()
    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    settings=Settings.from_env()
    result=choose(settings,settings.results/"cuelens-phase5",args.seed,args.reconsider)
    print(result["dataset"],{k:(len(v["ids"]),len(v["queries"]),len(v["triplets"])) for k,v in result["splits"].items()})


if __name__=="__main__":
    main()
