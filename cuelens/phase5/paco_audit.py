"""PACO foreground and proxy-label coverage, using historical artifacts for diagnosis."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from config import ROOT
from cuelens.features import _CENTER, _color, _pattern, crop, describe
from cuelens.gallery import Gallery
from cuelens.opt_data import gallery_paths
from cuelens.opt_experiments import jsonl
from cuelens.paco import Paco
from evaluation.runs import atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image

KINDS = ("color", "pattern_marking", "material")


def quantiles(values):
    return [float(x) for x in np.quantile(values, [0., .25, .5, .75, 1.])] if values else None


def bucket(fraction):
    return "small (<5%)" if fraction < .05 else "medium (5–20%)" if fraction < .2 else "large (>=20%)"


def mask_for(annotation, box):
    polygons = annotation.get("segmentation")
    if not isinstance(polygons, list) or not polygons:
        return None
    x1, y1, x2, y2 = box
    mask = Image.new("L", (x2 - x1, y2 - y1))
    drawer = ImageDraw.Draw(mask)
    for polygon in polygons:
        if len(polygon) >= 6:
            drawer.polygon(list(zip((x-x1 for x in polygon[::2]), (y-y1 for y in polygon[1::2]))), fill=255)
    return mask if mask.getbbox() else None


def geometry_and_coverage(paco, gallery):
    sizes = {item.id: (item.width, item.height) for item in gallery.photos}
    objects = defaultdict(list)
    image_counts, object_counts = defaultdict(set), Counter()
    missing = Counter()
    area, mask_box, lengths, boxes = [], [], [], []
    for row in paco.data["annotations"]:
        image_id = str(row["image_id"])
        if image_id not in sizes or ":" in paco.categories[row["category_id"]] or row.get("iscrowd"):
            continue
        objects[image_id].append(row)
        width, height = sizes[image_id]
        x, y, w, h = row["bbox"]
        lengths.append(min(w,h))
        if w > 0 and h > 0:
            boxes.append(w*h/(width*height))
            if row.get("segmentation"):
                # PACO's area field is the annotated segmentation area. The paired Oracle below uses pixels.
                area.append(row["area"]/(width*height))
                mask_box.append(min(1.,row["area"]/(w*h)))
        attributes = list(paco.attributes_for(row))
        name = paco.categories[row["category_id"]]
        missing.update(k for k in KINDS if not any(kind==k for _, kind in attributes))
        for attr, kind in attributes:
            if kind in KINDS:
                key = kind,name,attr
                image_counts[key].add(image_id)
                object_counts[key] += 1
    total = sum(map(len,objects.values()))
    result = {"images":len(sizes), "objects":total,"mask_objects":len(area),
              "quantile_levels":[0.,.25,.5,.75,1.],"mask_fraction":quantiles(area),
              "box_fraction":quantiles(boxes),"mask_to_box":quantiles(mask_box),
              "short_side_px":quantiles(lengths),"objects_per_image":quantiles([len(objects[i]) for i in sizes]),
              "missing":{k:{"objects":missing[k],"rate":missing[k]/total} for k in KINDS},
              "cross_category_attributes":{k:sum(len({c for kk,c,a in object_counts if kk==k and a==value})>=2
                                                  for value in {a for kk,_,a in object_counts if kk==k}) for k in KINDS}}
    coverage = [{"dataset":"PACO","split":paco.split,"facet":k,"category":c,"attribute":a,
                "images":len(image_counts[k,c,a]),"objects":n} for (k,c,a),n in sorted(object_counts.items())]
    return result, coverage, objects, sizes


def proxy_coverage(workload, paco, objects):
    target = {}
    for q in workload["queries"]:
        aid, cid = q["attribute_id"], q["target_category_id"]
        possibilities = sum(any(r["category_id"]==cid and any(a==paco.attributes[aid] for a,_ in
                                                               paco.attributes_for(r)) for r in group)
                            for image,group in objects.items() if image != q["reference_id"])
        target[q["id"]] = possibilities
    values = list(target.values())
    return {"query_count":len(values),"zero_rate":values.count(0)/len(values),
            "at_least_two_rate":sum(n>=2 for n in values)/len(values),"per_query_positives":target}


def mask_pairs(paco, gallery, data):
    images = {p.id:p for p in gallery.photos}
    descriptors = {}
    def features(region, facet):
        key = region["ann_id"],facet
        if key not in descriptors:
            photo = images[region["image_id"]]
            original = decode_image(gallery.raw(photo))
            box = tuple(region["box"])
            image = crop(original,box)
            truth = mask_for(paco.parents[region["ann_id"]],box)
            old = describe(image,facet,False)
            if facet == "color":
                heuristic = describe(image,facet,True)
            else:
                from cuelens.phase5.foreground import foreground
                estimate = foreground(image)
                heuristic = _mask_texture(image,estimate.mask) if estimate.reliable else old
            if truth is not None:
                if facet=="color":
                    hsv = np.asarray(image.resize((64,64),Image.Resampling.BILINEAR).convert("HSV"))
                    hard = np.asarray(truth.resize((64,64),Image.Resampling.NEAREST))>0
                    oracle = _color(hsv,_CENTER*hard) if hard.any() else None
                else:
                    oracle = _mask_texture(image,np.asarray(truth)>0)
            else:
                oracle = None
            descriptors[key]=(old,heuristic,oracle,image.width*image.height/(photo.width*photo.height))
        return descriptors[key]
    rows=[]
    for facet, limit in (("color",64),("pattern",24)):
        for t in [item for item in data["triplets"] if item["facet"]==facet][:limit]:
            anchor,pos,neg = [features(t[k],facet) for k in ("anchor","positive","negative")]
            if any(x[2] is None for x in (anchor,pos,neg)):
                continue
            similarities={m:[float(anchor[i]@pos[i]),float(anchor[i]@neg[i])]
                          for i,m in enumerate(("bbox","heuristic","oracle_mask"))}
            rows.append({"id":t["id"],"facet":facet,"pos_area_bin":bucket(pos[-1]),"similarities":similarities})
    return rows


def _mask_texture(image, mask):
    gray = np.asarray(image.convert("L")).copy()
    if not np.any(mask):
        return None
    gray[~mask] = np.median(gray[mask])
    tile = Image.fromarray(gray).resize((64,64),Image.Resampling.BILINEAR)
    return _pattern(np.asarray(tile))


def pair_summary(rows):
    return {facet:{"sample_count":len(used), "by_size":{
                g:{"n":len(group),"pair_accuracy":{m:sum((p>n)+.5*(p==n) for p,n in
                                                      (r["similarities"][m] for r in group))/len(group)
                                                 for m in ("bbox","heuristic","oracle_mask")}}
                for g,group in ((name,[r for r in used if r["pos_area_bin"]==name or name=="all"])
                                for name in ["all",*sorted({r["pos_area_bin"] for r in used})]) if group}}
            for facet,used in ((f,[r for r in rows if r["facet"]==f]) for f in ("color","pattern"))}


def historical_errors(settings, data_by_split, sizes):
    details=[]
    rows=jsonl(settings.results/"cuelens-opt-e1-test.jsonl")
    for row in rows:
        ranks={h["image_id"]:i for i,h in enumerate(row["rankings"]["ACBR"][:3],1)}
        for image, judge in row["query"]["judgments"].items():
            if judge["grade"]!=2 or not judge["boxes"]:
                continue
            w,h=sizes["test"][image]
            frac=max((b[2]-b[0])*(b[3]-b[1])/(w*h) for b in judge["boxes"])
            details.append((row["facet"],bucket(frac),image not in ranks))
    return [{"facet":f,"box_bin":g,"n":len(sub),"miss_top3":sum(sub)/len(sub)} for f,g in
            sorted({(f,g) for f,g,_ in details}) for sub in [[v for ff,gg,v in details if (f,g)==(ff,gg)]]]


def paco_audit(settings,out):
    paths=gallery_paths(settings.indexes/"cuelens")
    results, coverage, sizes, data={},[],{},{}
    for split in ("val","test"):
        p=Paco(ROOT/"data_paco"/"annotations"/f"paco_lvis_v1_{split}.json",split)
        g=Gallery.load(paths[split],None)
        geometry, rows, objects, sizes[split]=geometry_and_coverage(p,g)
        data[split]=read_json(settings.results/f"cuelens-opt-data-{split}.json")
        results[split] = geometry | {"known_proxy_coverage":proxy_coverage(data[split],p,objects)}
        coverage.extend(rows)
        if split=="val":
            pairs=mask_pairs(p,g,data[split])
    with (out/"paco-coverage.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(coverage[0])); writer.writeheader(); writer.writerows(coverage)
    atomic_json(out/"paco-mask-pairs.json",pairs)
    report={"dataset":"PACO-LVIS","role":"historical diagnostic only","geometry":results,
            "oracle":"mask from GT polygons; texture fills outside-mask gray with foreground median",
            "mask_comparison":pair_summary(pairs),"historical_e1_positive_misses":historical_errors(settings,data,sizes)}
    atomic_json(out/"paco-audit.json",report)
    return report
