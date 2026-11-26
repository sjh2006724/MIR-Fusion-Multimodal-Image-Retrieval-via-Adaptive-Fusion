"""Evaluate Phase 11 on frozen cohorts, preserving direct paired comparisons."""
import argparse
from pathlib import Path

import numpy as np

from config import Settings
from cuelens.cir.dataset import CATEGORIES, file_hash
from cuelens.cir.metrics import jsonl
from cuelens.cir.gallery import Gallery
from cuelens.cir.metrics import SUP, block, exact
from cuelens.cir.retrieval import EQUAL, MATURE
from cuelens.cir.conditions import construction
from cuelens.cir.metrics import TEXT
from cuelens.cir.metrics import measures
from cuelens.cir.metrics import paired
from cuelens.cir.protocol import GROUPS
from cuelens.cir.scoring import FIXED, RER
from cuelens.cir.responses import load_gallery
from evaluation.runs import Run, atomic_json, now
from models.clip_encoder import ClipEncoder
from utils.cache import read_json

from .care import SIMPLE, ccm_name, recall_name
from .condition_analysis import GRID, complementarity, diagnose_case, single_case
from .encoding import read_conditional
from .protocol import load, output, freeze
from .ranking import ALLOCS, BUDGETS, candidate_variants, single_name, union_name
from .windows import load_base, pool_stats

CORE = (TEXT, SUP, MATURE, EQUAL, FIXED, RER)
MODES = {"clauses": "双描述", "attributes": "显式属性"}
DETAIL_DEPTH = 5


def tag(mode, method):
    return f"{MODES[mode]} · {method}"


def assemble(settings, q, role, ids, tokens, spec, alternate=None, mask=None, modes=None):
    excluded = mask or (q.reference_id,)
    modes = spec["modes"] if modes is None else modes
    aux = {}
    if not modes:
        plan = construction(q.category, q.captions)
        values = load_base(settings, q, role, alternate)
        ev, definitions, pools = candidate_variants(values, ids, excluded, len(q.edit.split()), len(plan["conditions"]),
                                                      spec["rer_weight"])
    else:
        definitions, pools = {}, {}
        for i, mode in enumerate(modes):
            values, cache, plan, ev, stats, ranked, candidates = single_case(
                settings, q, role, ids, tokens, mode, spec, alternate, excluded)
            aux[mode] = (values, cache, plan, ev, stats)
            for name, record in ranked.items():
                conditional = name in SIMPLE or name.startswith("Base-RER +") or " + base" in name or " + mean" in name or " + CCM" in name
                if conditional:
                    definitions[tag(mode, name)] = record
                    pools[tag(mode, name)] = candidates[name]
                elif i == 0:
                    definitions[name] = record
            if i == 0:
                pools |= {n: p for n,p in candidates.items() if n in definitions}
        plan = construction(q.category, q.captions)
    return definitions, pools, aux, plan["traits"], ev


def presentables(spec):
    mode, picked = spec["selected_mode"], spec["research"]
    simple = tag(mode, spec["simple_control"]) if mode else None
    selected = tag(mode, picked) if picked else None
    final = tag(mode, spec["final_ours"]) if spec["final_ours"] else None
    return selected, simple, final


def e1(settings, data, q, labels, frozen):
    root = output(settings)
    path = root / "e1.json"
    if path.is_file():
        return read_json(path)
    spec = frozen["method"]
    research, simple, final = presentables(spec)
    union_control = union_name(100, .5)
    main = list(dict.fromkeys([*CORE, union_control, *[m for m in (simple, research) if m]]))
    gallery = {c: Gallery(data,c) for c in CATEGORIES}
    token_galleries = {c: load_gallery(settings,c) for c in CATEGORIES}
    for c in CATEGORIES:
        if not np.array_equal(gallery[c].ids, token_galleries[c][0]):
            raise ValueError("Gallery identities differ between OpenCLIP and CSMCIR")
    text = ClipEncoder(settings)
    cfg = {"frozen_sha256": file_hash(root / "frozen.json"), "query_ids": [x.id for x in q], "main": main,
           "protocol": "Complete same-category FashionIQ official validation gallery; only the evaluator receives target IDs."}
    with Run(root,"phase11-e1",cfg,path,path.with_suffix(".checkpoint").is_file()) as run:
        todo = [x for x in q if x.id not in run.rows]
        for begin in range(0, len(todo), 24):
            group = todo[begin:begin + 24]
            vectors = text.texts([x.edit for x in group])
            for query, vector in zip(group, vectors, strict=True):
                ids,tokens = token_galleries[query.category]
                methods,pools,aux,traits,ev = assemble(settings,query,"test",ids,tokens,spec)
                methods[TEXT] = exact(gallery[query.category], vector, (query.reference_id,))
                target = labels[query.id]
                target_i, = np.flatnonzero(ids == target)
                conditions = {mode: diagnose_case(query,*saved,target_i) for mode,saved in aux.items()}
                diagnostics = {name: {"size": len(p), "covered": bool(target_i in p)} for name,p in pools.items()}
                for size in BUDGETS:
                    for method, order in ((MATURE,ev["order"]), (SUP,ev["clip_order"])):
                        diagnostics[f"{method}@{size}"] = {"size": size,"covered": bool(target_i in order[:size])}
                rankings = {m:block(ids,rank,scores,target,DETAIL_DEPTH) for m,(rank,scores) in methods.items()}
                run.add(query.id,category=query.category,reference=query.reference_id,target=target,edit=query.edit,
                        traits=traits,candidates=diagnostics,methods=rankings,conditions=conditions,
                        gallery_size=len(ev["order"]), text_vector=vector.tolist())
            if len(run.rows) % 48 == 0 or len(run.rows) == len(q):
                print("New evaluation",len(run.rows),"/",len(q),flush=True)
        rows = list(run.rows.values())
        methods = measures(rows)
        anchor = spec["primary"]
        outcome = paired(rows, research, anchor) if research else None
        return run.finish(status="completed",dataset="FashionIQ",n=len(rows),main=main,methods=methods,primary=anchor,
                          research=research,simple=simple,final_ours=final,primary_pair=outcome,
                          gallery_counts={c:len(gallery[c].ids) for c in CATEGORIES},
                          paired=[paired(rows,name,anchor) for name in main if name!=anchor],manual_labels_added=0)


def e2(settings, frozen, report):
    root = output(settings)
    rows = jsonl(root / "e1.jsonl")
    spec = frozen["method"]
    anchor = spec["primary"]
    methods = report["methods"]
    windows = [MATURE, RER, *[single_name(k) for k in BUDGETS]]
    windows += [union_name(k,s,blend) for k in BUDGETS for s in (*ALLOCS,None) for blend in (False,True)]
    by_mode, controls = {}, {}
    for mode in spec["modes"]:
        fixed = {tag(mode,ccm_name(b,w)):tag(mode,ccm_name(0.,w)) for b,w in GRID if b}
        recall = {tag(mode,recall_name(100,"CARE","CCM")):tag(mode,recall_name(100,"CARE","mean"))}
        steps = [tag(mode,n) for n in (*SIMPLE,*[ccm_name(b,w) for b,w in GRID],
                  *[recall_name(100,name,sort) for name,sort in (("Dual","base"),("Dual","mean"),("Dual","CCM"),
                    ("CSM + conditions","base"),("CARE","base"),("CARE","mean"),("CARE","CCM"))])]
        by_mode[mode] = {n:methods[n] for n in steps}
        p = lambda n, m: paired(rows, tag(mode,n), tag(mode,m))
        controls[mode] = [paired(rows,left,right) for left,right in (fixed|recall).items()]
        controls[mode] += [p(recall_name(100,"CARE",stage),recall_name(100,"Dual",stage)) for stage in ("base","mean","CCM")]
        controls[mode] += [p(recall_name(100,"CARE",stage),recall_name(100,"CARE","base")) for stage in ("mean","CCM")]
        controls[mode] += [paired(rows,tag(mode, ccm_name(0.,GRID[0][1])),spec["base_rer"])]
    report2 = {"status":"completed","n":len(rows),"source_rows":"e1.jsonl","base_rer":spec["base_rer"],
               "windows":{m:methods[m] for m in windows},"coverage":pool_stats(rows),"window_pairs":[paired(rows,n,RER) for n in windows if n!=RER],
               "matched_extensions":[paired(rows,union_name(k,s),union_name(k,s, True)) for k in BUDGETS for s in (*ALLOCS,None)],
               "modes":by_mode,"matched_ccm_pairs":controls,
               "conditional_recall_gate":spec["recall_gate"],"final_ours":report["final_ours"],
               "attribute_vs_clauses":[paired(rows,tag("attributes",n),tag("clauses",n)) for n in SIMPLE] if len(spec["modes"])==2 else []}
    atomic_json(root / "e2.json",report2)
    return report2


def e3(settings,data,queries,labels,split,frozen):
    root = output(settings)
    path = root / "e3.json"
    if path.is_file():
        return read_json(path)
    spec = frozen["method"]
    research,simple,_ = presentables(spec)
    models = list(dict.fromkeys([MATURE,RER,EQUAL,*[m for m in (simple,research) if m]]))
    gallery = {c: Gallery(data,c) for c in CATEGORIES}
    tokens = {c: load_gallery(settings,c) for c in CATEGORIES}
    text = {r["id"]:r["text_vector"] for r in jsonl(root / "e1.jsonl")}
    selected = [spec["selected_mode"]] if spec["selected_mode"] else []
    cfg = {"frozen_sha256":file_hash(root / "frozen.json"),"query_ids":[q.id for q in queries],
           "mask":"Both reference IDs excluded for all conditions"}
    with Run(root,"phase11-e3",cfg,path,path.with_suffix(".checkpoint").is_file()) as run:
        for q in queries:
            if q.id in run.rows:
                continue
            alt = split["wrong_reference"][q.id]
            mask = (q.reference_id,alt)
            ids,vectors = tokens[q.category]
            methods = {}
            for name,reference in (("correct",None),("wrong",alt)):
                ranked,_,_,traits,_ = assemble(settings,q,"visual",ids,vectors,spec,reference,mask,selected)
                methods.update({m + " / " + name:block(ids,*ranked[m],labels[q.id],DETAIL_DEPTH) for m in models})
            methods[TEXT] = block(ids,*exact(gallery[q.category],np.asarray(text[q.id],dtype=np.float32),mask),labels[q.id],DETAIL_DEPTH)
            run.add(q.id,category=q.category,reference=q.reference_id,alternate=alt,target=labels[q.id],
                    edit=q.edit,traits=traits,gallery_size=len(ids)-2,methods=methods)
        rows=list(run.rows.values())
        def comparisons(cohort):
            return {m:{"correct_vs_wrong":paired(cohort,m+" / correct",m+" / wrong"),
                       "correct_vs_text":paired(cohort,m+" / correct",TEXT)} for m in models}
        groups={}
        for trait in GROUPS:
            subset=[r for r in rows if r["traits"][trait]]
            if subset:
                groups[trait]={"n":len(subset),"methods":measures(subset),"paired":comparisons(subset)}
        direct=paired(rows,research+" / correct",spec["primary"]+" / correct") if research and spec["primary"] in models else None
        return run.finish(status="completed",n=len(rows),methods=measures(rows),paired=comparisons(rows),groups=groups,
                          visual_methods=models,correct_primary_comparison=direct,
                          protocol="Same edit, original official target; no independent judgments for replacement images.")


def e5(settings,data,queries,frozen):
    root = output(settings)
    spec=frozen["method"]
    summary=read_json(root / "e1.json")
    rows=jsonl(root / "e1.jsonl")
    research,simple,_=presentables(spec)
    methods=[m for m in (research,simple,single_name(100),single_name(300),union_name(100,.5),union_name(300,.75)) if m]
    anchors=list(dict.fromkeys(m for m in (spec["primary"],MATURE,EQUAL,FIXED,RER,simple) if m))
    quality={trait:{"n":len(picked),"paired":paired(picked,research,spec["primary"]) if research else None}
             for trait in GROUPS if (picked:=[r for r in rows if r["traits"][trait]])}
    diagnostics={}
    for mode in spec["modes"]:
        samples=[r["conditions"][mode] for r in rows]
        diagnostics[mode]={"overall":complementarity(samples),
                           "groups":{trait: complementarity(group) for trait in GROUPS
                                      if (group:=[r for r in samples if r["traits"][trait]])}}
    cases=[]
    if research:
        qmap={q.id:q for q in queries}
        mode=spec["selected_mode"]
        ids={c:load_gallery(settings,c)[0] for c in CATEGORIES}
        for category in CATEGORIES:
            candidates=[r for r in rows if r["category"]==category and r["conditions"][mode]["matches"]]
            rank=lambda r,n:r["methods"][n]["target_rank"]
            comparator=spec["primary"]
            tracks=[("gained_top10",[r for r in candidates if rank(r,research)<=10<rank(r,comparator)]),
                    ("lost_top10",[r for r in candidates if rank(r,comparator)<=10<rank(r,research)]),
                    ("unresolved",[r for r in candidates if min(rank(r,research),rank(r,comparator))>50])]
            seen=set()
            for case,example in tracks:
                ex=next((r for r in example if r["id"] not in seen),None)
                if not ex:
                    continue
                seen.add(ex["id"])
                q=qmap[ex["id"]]
                full = load_base(settings,q,"test")["responses"]
                arm, plan = read_conditional(root,q,mode)
                chosen=ex["methods"][comparator]["top"][0]["image_id"]
                gallery_ids=ids[category]
                def matrix(image):
                    index,=np.flatnonzero(gallery_ids==image)
                    return np.concatenate((full[index][None,:],arm["responses"][:,index,:]),axis=0).tolist()
                cases.append({"id":q.id,"kind":case,"category":category,"reference":q.reference_id,"target":ex["target"],
                              "leader":chosen,"edit":q.edit,"conditions":plan["texts"],
                              "target_matrix":matrix(ex["target"]),"leader_matrix":matrix(chosen),
                              "ranks":{m:rank(ex,m) for m in dict.fromkeys([*anchors,research])}})
    e4=read_json(root / "e4.json")
    effect=summary["primary_pair"]
    increase=None
    if research:
        increase=e4["profiles"]["Research"]["end_to_end_ms"]["p95_ms"]-e4["profiles"]["Original RER"]["end_to_end_ms"]["p95_ms"]
    promote=bool(spec["final_ours"] and effect["bootstrap95"]["M"][0]>0 and increase<=60)
    payload={"status":"completed","created_at":now(),"n":len(rows),"paired":[paired(rows,m,b) for m in methods for b in anchors if m!=b],
             "primary":effect,"traits":quality,"conditions":diagnostics,"cases":cases,
             "case_rule":"First eligible hit gain, loss or unresolved case within each category, visible only if it exists. Other gallery items are unlabelled.",
             "promotion_pass":promote,"live_default":research if promote else EQUAL,
             "incremental_p95_ms":increase,"final_ours":summary["final_ours"],
             "decision":"Live promotion also requires the frozen primary paired interval above zero and deployment latency within budget."}
    atomic_json(root / "e5.json",payload)
    return payload


def audit(settings):
    root=output(settings)
    spec=freeze(settings)
    _,qs,ts,split=load(settings)
    for stage in ("e1","e2","e3","e4","e5"):
        doc=read_json(root / f"{stage}.json")
        if doc["status"]!="completed":
            raise ValueError(f"Missing or incomplete {stage}")
    for stage, set_name in (("e1", "test"),("e3","visual")):
        rows=jsonl(root / f"{stage}.jsonl")
        if [q.id for q in qs[set_name]] != [r["id"] for r in rows]:
            raise ValueError(f"Wrong cohort in {stage}")
        if any(r["target"]!=ts["test"][r["id"]] for r in rows):
            raise ValueError(f"Wrong labels in {stage}")
    fingerprints={p.name:file_hash(p) for p in root.glob("*.json*") if p.is_file() and p.name!="audit.json"}
    atomic_json(root / "audit.json",{"status":"passed","created_at":now(),"protocol":"Published Phase 11 release",
                                     "frozen_sha256":file_hash(root / "frozen.json"),"artifacts":fingerprints,"counts":split["counts"]})
    print("Phase 11 release audit passed",flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("e1","e2","e3","e5","audit"))
    a=cli.parse_args().stage
    settings=Settings.from_env()
    root=output(settings)
    if not (root / "frozen.json").is_file():
        raise ValueError("Freeze the experiment before evaluating")
    if a=="audit":
        audit(settings)
        return
    seal=freeze(settings)
    data,qs,ts,split=load(settings)
    if a=="e1":
        e1(settings,data,qs["test"],ts["test"],seal)
    elif a=="e2":
        e2(settings,seal,read_json(root / "e1.json"))
    elif a=="e3":
        e3(settings,data,qs["visual"],ts["test"],split,seal)
    else:
        e5(settings,data,qs["test"],seal)


if __name__=="__main__":
    main()
