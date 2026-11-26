"""ABO listings-first product audition. Product metadata stays outside the runtime index."""

import csv
import gzip
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np

from config import ROOT
from cuelens.phase5.foreground import foreground
from evaluation.near_duplicates import perceptual_hash
from evaluation.runs import atomic_json
from utils.data_loader import decode_image

BASE="https://amazon-berkeley-objects.s3.amazonaws.com"
LICENSE="https://creativecommons.org/licenses/by/4.0/"
CATEGORIES={
    "SHOES":"shoe","SANDAL":"sandal","BOOT":"boot","HANDBAG":"handbag","BACKPACK":"backpack",
    "SHIRT":"shirt","DRESS":"dress","SWEATER":"sweater","SCARF":"scarf","SKIRT":"skirt","RUG":"rug",
    "CURTAIN":"curtain","PILLOW":"pillow","BEDSHEET":"bed sheet","BEDDING_SET":"bedding set",
    "BLANKET":"blanket","CHAIR":"chair","SOFA":"sofa","TABLECLOTH":"tablecloth",
    "CELLULAR_PHONE_CASE":"phone case","OTTOMAN":"ottoman",
}
NODES={
    "area rugs":"rug","throw pillows":"pillow","throw pillow covers":"pillow","window curtain panels":"curtain",
    "sheet & pillowcase sets":"bed sheet","decorative pillows":"pillow","throw blankets":"blanket",
    "area rugs, runners & pads":"rug","women's handbags":"handbag",
}
COLORS={
    "black":"black","white":"white","red":"red","blue":"blue","navy":"blue","green":"green","gray":"gray",
    "grey":"gray","yellow":"yellow","orange":"orange","pink":"pink","purple":"purple","beige":"beige",
    "ivory":"beige","cream":"beige","brown":"brown","silver":"gray",
}
PATTERNS={
    "solid":"solid","plain":"solid","stripe":"striped","striped":"striped","stripes":"striped",
    "floral":"floral","flower":"floral","geometric":"geometric","plaid":"checked","checked":"checked",
    "checkered":"checked","polka dot":"dotted","polka dots":"dotted","dotted":"dotted",
    "animal print":"animal print","chevron":"chevron","herringbone":"herringbone","paisley":"paisley",
    "color block":"color block","colour block":"color block","floral print":"floral","floral pattern":"floral",
    "geometric pattern":"geometric","geometric design":"geometric","solid color":"solid","solid colour":"solid",
    "striped pattern":"striped","plaid pattern":"checked","check pattern":"checked","chevron pattern":"chevron",
}


def identity(v):
    return " ".join(re.findall(r"[a-z0-9]+",v.casefold()))


def values(row,key):
    vals=row.get(key) or []
    if not isinstance(vals,list): vals=[vals]
    out=[]
    for record in vals:
        if isinstance(record,str):
            out.append(record)
        elif str(record.get("language_tag","en")).startswith("en") and isinstance(record.get("value"),str):
            out.append(record["value"])
    return list(dict.fromkeys(v.strip() for v in out if v.strip()))


def normalized_field(row,key,vocab):
    raw=values(row,key)
    codes=[vocab.get(identity(v)) for v in raw]
    return sorted(set(codes)) if codes and None not in codes else []


def category(row):
    raw=values(row,"product_type")
    named={CATEGORIES[t] for t in raw if t in CATEGORIES}
    if len(named)==1: return named.pop()
    nodes={NODES[k] for n in row.get("node",[]) for k in [str(n.get("node_name","")).split("/")[-1].casefold()]
           if k in NODES}
    return nodes.pop() if len(nodes)==1 else None


def _variation(row, cat, title, brand):
    # Explicit family IDs and same model-number + brand can link source variants.
    primary=[str(row[k]) for k in ("parent_asin","variation_parent","parent_item_id") if row.get(k)]
    models=[identity(s) for s in values(row,"model_number")]
    model=next((x for x in models if len(x)>=6 and any(c.isdigit() for c in x)),None)
    sku=f"{cat}:{brand}:{model}" if model and brand else None
    stripped=" ".join(re.findall(r"[a-z]+",title.casefold()))
    stripped=" ".join(w for w in stripped.split() if w not in COLORS and w not in {"size","small","medium","large"})
    return primary+([f"model:{sku}"] if sku else [])+([f"title:{cat}:{brand}:{stripped}"] if brand and len(stripped)>=22 else [])


def read_listings(folder):
    files=sorted(folder.glob("listings_*.json.gz"))
    records={}
    unfiltered=Counter()
    for file in files:
        with gzip.open(file,"rt",encoding="utf-8") as stream:
            for line in stream:
                data=json.loads(line)
                unfiltered["raw"]+=1
                image=data.get("main_image_id")
                ident=data.get("item_id")
                cat=category(data)
                titles=values(data,"item_name")
                if not cat or not image or not ident or not titles:
                    continue
                attrs={"color":normalized_field(data,"color",COLORS),"pattern":normalized_field(data,"pattern",PATTERNS),
                       "material":[identity(x) for x in values(data,"material")],"style":[identity(x) for x in values(data,"style")]}
                brand=identity(next(iter(values(data,"brand")),""))
                row={"item_id":ident,"image_id":image,"category":cat,"title":titles[0],
                     "attributes":attrs,"raw":{key:values(data,key) for key in ("color","pattern","material","style","product_type")},
                     "other_views":data.get("other_image_id",[]),"variant_keys":_variation(data,cat,titles[0],brand),
                     "listing_source":file.name, "license":LICENSE}
                # Resolve duplicate localisations by prioritising more known structured fields.
                previous=records.get(ident)
                weight=sum(bool(attrs[k]) for k in ("color","pattern"))
                if previous is None or weight>sum(bool(previous["attributes"][k]) for k in ("color","pattern")):
                    records[ident]=row
    return sorted(records.values(),key=lambda row:row["item_id"]), {"listing_files":[f.name for f in files],**unfiltered}


def image_metadata(path, ids):
    with gzip.open(path,"rt",encoding="utf-8",newline="") as source:
        return {row["image_id"]:row for row in csv.DictReader(source) if row["image_id"] in ids}


def _usable_counts(rows):
    counts=Counter()
    for r in rows:
        for f,attrs in r["attributes"].items():
            for a in attrs:
                counts[f,r["category"],a]+=1
    return counts


def audit_metadata(folder, out):
    rows, summary=read_listings(folder)
    image_path=folder/"images.csv.gz"
    if not rows:
        raise ValueError("No fully downloaded official listing shards")
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    index=image_metadata(image_path,{r["image_id"] for r in rows})
    valid=[r|{"image_path":index[r["image_id"]]["path"],"source_width":int(index[r["image_id"]]["width"]),
              "source_height":int(index[r["image_id"]]["height"])} for r in rows if r["image_id"] in index]
    counts=_usable_counts(valid)
    available=defaultdict(set)
    for (facet,cat,attr),n in counts.items():
        if facet=="pattern" and attr!="solid" and n>=3 and counts.get(("pattern",cat,"solid"),0)>=3:
            available[attr].add(cat)
    shared={a for a,cats in available.items() if len(cats)>=2}
    category_score=Counter()
    for (f,c,a),n in counts.items():
        if f=="pattern" and a in shared and c in available[a]:
            category_score[c]+=min(n,14)
    selected=[c for c,_ in category_score.most_common(5)]
    colors=Counter()
    for (f,c,a),n in counts.items():
        if f=="color" and n>=8 and c not in selected:
            colors[c]+=min(n,24)
    selected+= [c for c,_ in colors.most_common(max(0,6-len(selected)))]
    audit=summary|{"images_joined":len(valid),"missing_image_metadata":len(rows)-len(valid),"category_choices":selected,
                   "eligible_shared_patterns":{a:sorted(available[a]) for a in sorted(shared)},
                   "attribute_fields":{f:{"missing":sum(not r["attributes"][f] for r in valid),
                                          "multi":sum(len(r["attributes"][f])>1 for r in valid)}
                                       for f in ("color","pattern","material","style")},
                   "raw_ambiguous":{f:sum(bool(r["raw"][f]) and not r["attributes"][f] for r in valid)
                                    for f in ("color","pattern")}}
    rows_coverage=[{"dataset":"ABO","split":"metadata","facet":f,"category":c,"attribute":a,"images":n,"objects":n}
                   for (f,c,a),n in sorted(counts.items())]
    with (out/"abo-coverage.csv").open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows_coverage[0]));w.writeheader();w.writerows(rows_coverage)
    atomic_json(out/"abo-metadata.json",audit)
    return valid,audit


def connected_groups(rows, images=False):
    parents=list(range(len(rows)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    keys={}
    for i,row in enumerate(rows):
        groups=[("photo",p) for p in [row["image_id"],*row["other_views"]]]
        groups += [("variant",v) for v in row["variant_keys"]]
        if images: groups.append(("sha256",row["sha256"]))
        for key in groups:
            if key in keys: parents[root(i)]=root(keys[key])
            else: keys[key]=i
    if images:
        hashes=np.stack([np.array(list(row["phash"]))=="1" for row in rows])
        for i in range(len(rows)):
            for j in np.flatnonzero(np.count_nonzero(hashes[:i]!=hashes[i],axis=1)<=6):
                parents[root(i)]=root(int(j))
    bins=defaultdict(list)
    for i,row in enumerate(rows):
        bins[root(i)].append(row)
    result=[]
    for group in bins.values():
        representative=min(group,key=lambda r:(not r.get("foreground_reliable",True), not bool(r["attributes"]["pattern"]),
                                                r["item_id"]))
        identity=min(r["item_id"] for r in group)
        result.append(representative|{"duplicate_group":identity,"duplicate_group_size":len(group)})
    return result


def planned(rows,audit,budget,seed):
    types=set(audit["category_choices"])
    subset=connected_groups([r for r in rows if r["category"] in types and
                             min(r["source_width"],r["source_height"])>=192])
    rng=np.random.default_rng(seed)
    rng.shuffle(subset)
    pat_groups=defaultdict(list)
    col_groups=defaultdict(list)
    for r in subset:
        attrs=r["attributes"]
        if len(attrs["pattern"])==1:
            if attrs["pattern"][0] in audit["eligible_shared_patterns"] or attrs["pattern"]==["solid"]:
                pat_groups[r["category"],attrs["pattern"][0]].append(r)
        if len(attrs["color"])==1:
            col_groups[r["category"],attrs["color"][0]].append(r)
    selected={}
    def add(groups, cap):
        for k in range(cap):
            for _, group in sorted(groups.items(),key=lambda pair:(len(pair[1]),pair[0])):
                if k<len(group):
                    row=group[k]
                    selected.setdefault(row["item_id"],row)
    add(pat_groups,22)
    add(col_groups,8)
    for row in subset: selected.setdefault(row["item_id"],row)
    return list(selected.values())[:budget]


def _download(row,folder,small):
    image_id=row["image_id"]
    relative=PurePosixPath(row["image_path"])
    if not re.fullmatch(r"[A-Za-z0-9+_-]+",image_id) or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid ABO image path")
    candidates=("small",) if small else ("original","small")
    problem=[]
    for size in candidates:
        url=f"{BASE}/images/{size}/{quote(relative.as_posix(),safe='/')}"
        dest=folder/f"{sha256(image_id.encode()).hexdigest()[:18]}-{size}.jpg"
        try:
            already=dest.is_file()
            if already:
                raw=dest.read_bytes()
            else:
                with urlopen(Request(url,headers={"User-Agent":"CueLens data research"}),timeout=13) as response:
                    raw=response.read(1_800_001)
            if len(raw)>1_800_000: raise ValueError("image exceeds bounded download limit")
            image=decode_image(raw)
            if min(image.size)<130: raise ValueError("decoded image too small")
            fg=foreground(image)
            if not already:
                stage=dest.with_suffix(".partial")
                stage.write_bytes(raw); stage.replace(dest)
            return row|{"path":dest.relative_to(ROOT).as_posix(),"source_url":url,"size":size,
                        "width":image.width,"height":image.height,"sha256":sha256(raw).hexdigest(),
                        "phash":"".join(str(int(x)) for x in perceptual_hash(image)),
                        "box":list(fg.box),"foreground_reliable":fg.reliable,"foreground_fraction":fg.fraction,
                        "dominance":fg.dominance,"bytes":len(raw)}, problem
        except (ValueError,OSError) as exc:
            problem.append({"item_id":row["item_id"],"url":url,"reason":str(exc)})
    return None,problem


def pilot(rows, folder, out, workers=20):
    folder.mkdir(parents=True,exist_ok=True)
    samples,errors=[],[]
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        small=[len(r["attributes"]["pattern"])!=1 or r["attributes"]["pattern"]==["solid"] for r in rows]
        for result, problems in executor.map(_download,rows,[folder]*len(rows),small):
            errors.extend(problems)
            if result: samples.append(result)
            if (len(samples)+sum(r is None for r in (result,)))%25==0 and samples:
                print(f"ABO readable images: {len(samples)}/{len(rows)}",flush=True)
    dedup=connected_groups(samples,True) if samples else []
    size_stats={q:np.quantile([min(r["width"],r["height"]) for r in dedup],float(q)).item()
                for q in ("0.0","0.5","1.0")} if dedup else {}
    report={"requested":len(rows),"decoded":len(samples),"unique_groups":len(dedup),
            "reliable_foregrounds":sum(r["foreground_reliable"] for r in dedup),"image_resolution_min_side":size_stats,
            "originals":sum(r["size"]=="original" for r in dedup),"bytes":sum(r["bytes"] for r in samples),
            "seconds":time.perf_counter()-started,"failed_attempts":len(errors),
            "metadata_attribution":"Amazon.com; Collins et al., ABO CVPR 2022","license":LICENSE}
    atomic_json(out/"abo-pilot.json",report)
    atomic_json(out/"abo-failures.json",errors)
    atomic_json(out/"abo-products.json",dedup)
    return dedup,report
