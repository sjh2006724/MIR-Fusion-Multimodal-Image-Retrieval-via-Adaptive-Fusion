"""Produce image-only query manifests and separate proxy judgments."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from config import ROOT
from cuelens.gallery import Gallery
from cuelens.opt_data import gallery_paths, workload, _objects
from cuelens.paco import Paco
from evaluation.runs import atomic_json
from utils.cache import read_json

SEED=42
FACETS=("color","pattern")


def choose_groups(products, seed):
    rng=np.random.default_rng(seed)
    by_pair=defaultdict(list)
    for row in sorted(products,key=lambda r:r["item_id"]):
        by_pair[row["category"],tuple(row["attributes"]["pattern"])].append(row)
    grouped={"dev":[],"test":[]}
    for key, group in sorted(by_pair.items()):
        order=rng.permutation(len(group))
        cut=max(1, round(len(group)*.43)) if len(group)>=2 else int(rng.integers(0,2))
        grouped["dev"].extend(group[i] for i in order[:cut])
        grouped["test"].extend(group[i] for i in order[cut:])
    assert not ({x["duplicate_group"] for x in grouped["dev"]}&{x["duplicate_group"] for x in grouped["test"]})
    return grouped


def conflicts(facet, values, attribute):
    if len(values)!=1 or values[0]==attribute:
        return False
    return facet=="color" or (attribute=="solid")!=(values[0]=="solid")


def tag(grade, kind, evidence):
    return {"grade":grade,"joint":grade==2 if grade is not None else None,"hard_negative":kind,
            "label_source":"structured catalog metadata proxy","label_status":
            "positive" if grade==2 else "unknown" if grade is None else "negative","evidence":evidence}


def products_workload(products, split, count, seed, facets=FACETS, dataset="ABO"):
    rng=np.random.default_rng(seed)
    prefix="abo" if dataset=="ABO" else "fashion"
    catalog={p["item_id"]:p for p in products}
    rows=[p for p in products if p["foreground_reliable"]]
    groups=defaultdict(list)
    counts=Counter(p["category"] for p in rows)
    for p in rows:
        for f in facets:
            attrs=p["attributes"][f]
            if len(attrs)==1:
                groups[f,attrs[0],p["category"]].append(p["item_id"])
    def draw(values,n):
        values=sorted(values)
        return [values[i] for i in rng.permutation(len(values))[:n]]
    def region(item):
        p=catalog[item]
        return {"image_id":item,"box":p["box"],"group":p["duplicate_group"]}
    def grades(aid, f, attr, cat):
        result={}
        for item,p in catalog.items():
            if item==aid or not p["foreground_reliable"]:
                continue
            known=p["attributes"][f]
            if p["category"]!=cat:
                if known==[attr]:
                    result[item]=tag(0,"visual","declared different category; same declared attribute")
            elif known==[attr]:
                result[item]=tag(2,None,"same declared catalog category and single attribute")
            elif conflicts(f,known,attr):
                result[item]=tag(0,"text","different single declared color" if f=="color" else
                                 "declared solid versus named print")
            else:
                result[item]=tag(None,None,"not enough structured metadata to decide")
        return result
    queries,qrels,triplets,cf_labels={}, {}, [], {}
    study=defaultdict(Counter)
    for facet in facets:
        possible=[]
        for (f,attr,cat), pos in sorted(groups.items()):
            if f!=facet or attr=="solid" or len(pos)<2:
                continue
            anchors=[a for (ff,aa,cc), members in groups.items() if (ff,aa)==(f,attr) and cc!=cat for a in members]
            neg=[p["item_id"] for p in rows if p["category"]==cat and conflicts(f,p["attributes"][f],attr)]
            if len(neg)>=2 and anchors:
                possible.extend((a,attr,cat,pos,neg) for a in anchors)
                study[facet]["cross_category_attribute_target_pairs"]+=1
        chosen_references=set()
        query_uses=Counter()
        for i in rng.permutation(len(possible)):
            ref,attr,cat,pos,neg=possible[i]
            if ref in chosen_references or query_uses[cat]>=7:
                continue
            all_q=grades(ref,facet,attr,cat)
            pos_ids=draw(pos,3)
            neg_ids=draw(neg,3)
            visual_ids=draw([i for i,q in all_q.items() if q["hard_negative"]=="visual"],2)
            unknown_ids=draw([i for i,q in all_q.items() if q["grade"] is None],min(2,10-len(pos_ids+neg_ids+visual_ids)))
            pool=pos_ids+neg_ids+visual_ids+unknown_ids
            if len(pool)<8:
                continue
            qid=f"{prefix}-{split}-{len(queries)+1:03d}"
            q={"id":qid,"reference_id":ref,"bbox":catalog[ref]["box"],"target_text":cat,"facet":facet,
                "query_protocol":"complementary","candidate_ids":draw(pool,len(pool))}
            for alternate in neg_ids:
                other=catalog[alternate]["attributes"][facet]
                if len(other)!=1: continue
                alt=other[0]
                alternate_refs=[p for (f,a,c), ls in groups.items() if (f,a)==(facet,alt) and c!=cat
                                for p in ls if p not in pool]
                if alternate_refs:
                    alt_ref=draw(alternate_refs,1)[0]
                    q["counterfactual"]={"reference_id":alt_ref,"bbox":catalog[alt_ref]["box"]}
                    amended=grades(alt_ref,facet,alt,cat)
                    cf_labels[qid]={"original_positive":pos_ids,"new_positive":
                                    [i for i in pool if amended.get(i,{}).get("grade")==2]}
                    break
            queries[qid]=q
            qrels[qid]={"attribute":attr,"judgments":{k:all_q[k] for k in pool},
                        "known_positive_ids":[k for k,v in all_q.items() if v["grade"]==2]}
            chosen_references.add(ref);query_uses[cat]+=1
            if len(chosen_references)>=count//len(facets):
                break
        trip_counts=Counter()
        seen=set()
        added=0
        # At most two matches per anchor and four uses per product; pairs aren't duplicated.
        for i in rng.permutation(len(possible)):
            ref,attr,cat,pos,neg=possible[i]
            if trip_counts[ref]>=2:
                continue
            positives=draw([x for x in pos if trip_counts[x]<4],1)
            negatives=draw([x for x in neg if trip_counts[x]<4],1)
            if not positives or not negatives:
                continue
            p,n=positives[0],negatives[0]
            if (ref,p,n) in seen:
                continue
            seen.add((ref,p,n)); trip_counts.update((ref,p,n))
            triplets.append({"id":f"{prefix}-e0-{split}-{len(triplets)+1:03d}","facet":facet,"attribute":attr,
                             "anchor":region(ref),"positive":region(p),"negative":region(n),"target_category":cat})
            added+=1
            if added>=96:
                break
    if dataset!="ABO":
        for row in qrels.values():
            for evidence in row["judgments"].values():
                evidence["label_source"]="Fashionpedia annotated garment textile pattern proxy"
                evidence["evidence"]=evidence["evidence"].replace("declared catalog", "annotated garment").replace("declared","annotated")
    return {"ids":sorted(catalog),"gallery":None,"queries":list(queries.values()),"triplets":triplets}, {
        "queries":qrels,"counterfactual":cf_labels,"category_counts":dict(counts),"groups":{k:dict(v) for k,v in study.items()}}


def product_split(products, out, seed, dataset="ABO", pilot_only=False):
    facets=FACETS if dataset=="ABO" else ("pattern",)
    group=choose_groups(products,seed)
    data, labels={},{}
    for mode, count in (("dev",20),("test",28)):
        data[mode], labels[mode]=products_workload(group[mode],mode,count,seed,facets,dataset)
    qcounts={mode:dict(Counter(q["facet"] for q in d["queries"])) for mode,d in data.items()}
    passes=len({p["category"] for p in products if p["foreground_reliable"]})>=4 and all(
        len(data[mode]["queries"])>=n and all(qcounts[mode].get(f,0)>=n//3 for f in facets)
        for mode,n in (("dev",16),("test",24)))
    audit={"queries":qcounts,"triplets":{s:dict(Counter(q["facet"] for q in d["triplets"])) for s,d in data.items()},
           "known_positive_coverage":{s:[len(v["known_positive_ids"]) for v in d["queries"].values()]
                                      for s,d in labels.items()},"quality_categories":
                                      sorted({p["category"] for p in products if p["foreground_reliable"]}),
           "migration_gate":passes}
    atomic_json(out/("abo-gate.json" if dataset=="ABO" else "fashionpedia-gate.json"),audit)
    enough_for_probe = pilot_only and dataset=="Fashionpedia" and all(
        len(data[mode]["queries"])>=n for mode,n in (("dev",8),("test",12)))
    if passes or enough_for_probe:
        for s,d in data.items():
            atomic_json(out/f"{s}-qrels.json",labels[s])
        protocol = ("independent image-only" if dataset=="ABO" else
                    "independent garment masks preprocessed into image-only crops")
        return {"dataset":dataset,"seed":seed,"status":protocol,
                "migration_passed":bool(passes),"pilot_only":bool(not passes),"splits":data},group
    return None,group


def touched(work):
    ids={q["reference_id"] for q in work["queries"]}
    ids.update(i for q in work["queries"] for i in q["judgments"])
    ids.update(r[s]["image_id"] for r in work.get("triplets",[]) for s in ("anchor","positive","negative"))
    return ids


def paco_holdout(settings,out,seed):
    """New split on unscored PACO IDs, if the catalog migration gate could not be met."""
    original=settings.results
    split_map=read_json(original/"cuelens-opt-split.json")
    cache=gallery_paths(settings.indexes/"cuelens")
    data={}
    for split,role,desired in (("val","dev",20),("test","test",28)):
        photo_mask=set(split_map["included_ids"][split])
        prior=read_json(original/f"cuelens-opt-data-{split}.json")
        excluded=touched(prior)
        meta=ROOT/"data_paco"/f"{split}-compact-reviewed.json"
        excluded|=touched(read_json(meta))
        for group in split_map["near_duplicate_groups"]:
            if excluded.intersection(group):
                excluded.update(group)
        gallery=Gallery.load(cache[split],None)
        allowed=photo_mask-excluded
        paco=Paco(ROOT/"data_paco"/"annotations"/f"paco_lvis_v1_{split}.json",split)
        raw=workload(paco,gallery,allowed,desired,96,seed+1)
        grouped=_objects(paco,gallery,allowed)
        labels={}
        queries=[]
        counter={}
        for s in raw["queries"]:
            k=s["target_category_id"]
            attr=s["attribute_id"]
            facet=s["facet"]
            labs=s["judgments"]
            exact=[i for i,objects in grouped.items() if i!=s["reference_id"] and
                   any(o["category_id"]==k and attr in (o["attributes"][facet] or ()) for o in objects)]
            labels[s["id"]]={"attribute":s["attribute"],"judgments":labs,"known_positive_ids":sorted(exact)}
            q={k:s[k] for k in ("reference_id","bbox","target_text","facet","candidate_ids")}
            q["id"]="p5-"+s["id"]; q["query_protocol"]="complementary"
            labels[q["id"]]=labels.pop(s["id"])
            for candidate in s["candidate_ids"]:
                if labs[candidate]["hard_negative"]!="text":
                    continue
                alternative=next((a for ob in grouped.get(candidate,[]) if ob["category_id"]==k
                                  for a in ob["attributes"][facet] or () if a!=attr),None)
                if alternative is None:
                    continue
                alt_obj=next((ob for im in sorted(grouped) if im not in {s["reference_id"],*s["candidate_ids"]}
                              for ob in grouped[im] if ob["valid_crop"] and ob["category_id"]!=k and
                              alternative in (ob["attributes"][facet] or ())),None)
                if alt_obj:
                    q["counterfactual"]={"reference_id":alt_obj["image_id"],"bbox":alt_obj["box"]}
                    new_pos=[i for i in s["candidate_ids"] if any(o["category_id"]==k and
                             alternative in (o["attributes"][facet] or ()) for o in grouped.get(i,[]))]
                    counter[q["id"]]={"original_positive":[i for i,v in labs.items() if v["grade"]==2],
                                      "new_positive":new_pos}
                    break
            queries.append(q)
        assert not (allowed&excluded)
        data[role]={"ids":sorted(allowed),"excluded_prior_ids":len(excluded),"gallery":cache[split].name,
                    "queries":queries,"triplets":raw["triplets"]}
        atomic_json(out/f"{role}-qrels.json",{"queries":labels,"counterfactual":counter})
    return {"dataset":"PACO-LVIS new holdout","seed":seed,"status":"new official val/test image-group subset; historical scored IDs excluded",
            "splits":data}
