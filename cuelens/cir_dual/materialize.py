"""Build one model's incompatible GPU state at a time and persist inference outputs."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from filelock import FileLock

from config import ROOT, Settings
from cuelens.cir.csm import WEIGHT
from cuelens.cir.dataset import object_hash
from evaluation.runs import atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image
from .acm import AttributeSpace, VALUES, evidence
from .base import MaxSim
from .cache import gallery, gallery_cache, query_cache, _save
from .models import FashionSigLIP, QwenEmbedding
from .protocol import load, output
from .query import VERSION, conditions, reversed_query, specs


def require_smoke(settings):
    for name in (FashionSigLIP.name, QwenEmbedding.name):
        proof = output(settings) / f"smoke-{name}.json"
        if not proof.is_file():
            raise FileNotFoundError(f"Both model smoke receipts must exist before full gallery encoding: {proof}")


def _pattern_audit(settings, encoder, space):
    labels_path = settings.results / "cuelens-phase5" / "fashionpedia-products.json"
    if not labels_path.is_file():
        return {"n":0,"status":"missing_prior_annotations"}
    stored = read_json(labels_path)
    choices = tuple(x for x in VALUES["pattern"] if x in ("plain", "striped", "floral", "plaid", "checked", "polka dot"))
    name_map = {"solid":"plain", "stripe":"striped", "polka_dot":"polka dot"}
    labels, images, categories = [], [], []
    for row in stored:
        patterns = row["attributes"]["pattern"]
        if len(patterns) != 1:
            continue
        label = name_map.get(patterns[0], patterns[0])
        path = ROOT / row["path"]
        if label in choices and path.is_file():
            labels.append(label)
            categories.append(row["category"])
            images.append(path)
    if not images:
        return {"n":0,"status":"missing_prior_crops"}
    vectors = np.concatenate([encoder.images([decode_image(p.read_bytes()) for p in images[j:j+16]])
                              for j in range(0,len(images),16)])
    y = np.asarray(labels)
    result = {}
    for style in ("positive","contrast","direction"):
        features = np.stack([evidence(vectors, vectors[0], space,
                                      {"attribute":"pattern", "operation":"set", "target":label}, style)
                             for label in choices],axis=-1)
        predicted = np.asarray(choices)[features.argmax(axis=1)]
        result[style] = {"accuracy": float((y==predicted).mean()), "by_label":{
            label: {"n":int((y==label).sum()), "accuracy":float((predicted[y==label]==label).mean())}
            for label in choices if (y==label).any()}}
    return {"n":len(images),"status":"complete","metrics":result, "labels":dict(zip(*np.unique(y,return_counts=True), strict=True)),
            "scope":"Existing Fashionpedia garment pattern labels, mechanism check only. Categories are not retrieval queries."}


def prepare(settings, name):
    require_smoke(settings)
    _, _, _, data = load(settings)
    encoder = FashionSigLIP(settings) if name == FashionSigLIP.name else QwenEmbedding(settings)
    _, receipt = gallery_cache(settings, data, encoder, "full", data.files, batch=32 if name==FashionSigLIP.name else 4)
    root = output(settings)
    if name == FashionSigLIP.name:
        space = AttributeSpace.build(encoder)
        _save(root / "prototypes.npz", **space.vectors)
        audit = _pattern_audit(settings,encoder,space)
        audit["labels"] = {str(k):int(v) for k,v in audit.get("labels",{}).items()}
        atomic_json(root / "fashionpedia-pattern-diagnostic.json",audit)
        atomic_json(root / "prototypes.json",{"model":encoder.identity,"values":VALUES})
    print(f"Full gallery ready: {name}, {receipt['config']['rows']} distinct images", flush=True)


def seal_for(settings, role):
    if role not in {"test","visual"}:
        return
    out = output(settings)
    frozen = read_json(out / "frozen.json")
    split = read_json(out / "split.json")
    if frozen["split_sha256"] != object_hash(split):
        raise ValueError("Formal evaluation attempted with a different split than the frozen configuration")


def base_cache(settings, data, model, q, alt=None, *, reuse=False):
    meta = {"category":q.category,"ref":alt or q.reference_id,"captions":q.captions,
            "weight":WEIGHT,"image_registry":data.manifest["image_registry_sha256"],
            "gallery_ids":object_hash(data.ids(q.category,"full"))}
    key = object_hash(meta)
    root = output(settings) / "base"
    path = root / f"{key}.npz"
    root.mkdir(exist_ok=True)
    with FileLock(str(path.with_suffix(".lock")), timeout=0):
        if not path.is_file():
            if model is None:
                raise FileNotFoundError(path)
            ids, scores, perf = model.rank_scores(q,alt,reuse=reuse)
            _save(path, ids=ids, scores=scores, key=key)
            atomic_json(path.with_suffix(".json"), perf)
        with np.load(path,allow_pickle=False) as entry:
            ids, scores = entry["ids"], entry["scores"]
            if str(entry["key"])!=key or ids.tolist()!=data.ids(q.category,"full") or scores.shape != ids.shape:
                raise ValueError("Stored MaxSim response does not match exact gallery IDs")
    return ids,scores


def query_arms(q, role):
    views, plan, counter = specs(q,diagnostics=role in ("dev","check","visual"))
    return views,plan,counter


def extract(settings, name, role):
    require_smoke(settings)
    seal_for(settings,role)
    queries, _, split, data = load(settings)
    if name == "base":
        model = MaxSim(settings,data)
    else:
        model = QwenEmbedding(settings)
        _,_,receipt = gallery(settings,"qwen-embedding")
        if model.identity != receipt["config"]["model"]:
            raise ValueError("Query and Qwen gallery use different embedding configurations")
    root = output(settings)
    marker = root / f"extract-{name}-{role}.json"
    with FileLock(str(marker.with_suffix(".lock")), timeout=0):
        for i,q in enumerate(queries[role],1):
            refs = [None]
            if role == "visual":
                refs.append(split["wrong_reference"][q.id])
            inputs = [(q, alt) for alt in refs]
            if role == "visual":
                changed = reversed_query(q, conditions(q))
                if changed is not None:
                    inputs.append((changed, None))
            for incoming, alt in inputs:
                if name == "base":
                    base_cache(settings,data,model,incoming,alt,reuse=role in ("dev","check","smoke","efficiency"))
                else:
                    using, _, _ = query_arms(incoming,role)
                    query_cache(settings,model,data,alt or incoming.reference_id,using,role=role,version=VERSION)
            if i%10==0 or i==len(queries[role]):
                print(f"{name} {role}: {i}/{len(queries[role])}",flush=True)
        atomic_json(marker,{"role":role,"n":len(queries[role]),"model":name,
                            "load_ms":model.load_ms, "split":object_hash(split)})


def read_query(settings, receipt, data, q, role, alt=None):
    tag = SimpleNamespace(name=QwenEmbedding.name, identity=receipt["config"]["model"],
                          dimension=QwenEmbedding.dimension)
    views, plan, example = query_arms(q,role)
    vectors,_ = query_cache(settings,tag,data,alt or q.reference_id,views,role=role,version=VERSION,read_only=True)
    return vectors,plan,example


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    tasks=parser.add_subparsers(dest="action",required=True)
    build=tasks.add_parser("gallery")
    build.add_argument("model",choices=("fashion-siglip","qwen-embedding"))
    rows=tasks.add_parser("queries")
    rows.add_argument("model",choices=("base","qwen-embedding"))
    rows.add_argument("role",choices=("smoke","dev","check","efficiency","test","visual"))
    args=parser.parse_args()
    settings=Settings.from_env()
    if args.action=="gallery":
        prepare(settings,args.model)
    else:
        extract(settings,args.model,args.role)
