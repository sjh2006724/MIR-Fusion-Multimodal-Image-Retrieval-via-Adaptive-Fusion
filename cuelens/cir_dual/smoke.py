"""Probe real FashionIQ signals prior to extending either auxiliary method."""

import argparse
from time import perf_counter

import numpy as np

from config import Settings
from cuelens.cir.responses import stable_order
from evaluation.runs import atomic_json, now
from .base import MaxSim
from .cache import gallery_cache, gallery, query_cache
from .models import FashionSigLIP, QwenEmbedding
from .acm import AttributeSpace, measure_rows, plan_for
from .protocol import load, output
from .query import VERSION, specs


def ranked(score, ids, target, reference):
    order = stable_order(score, ids, (reference,))
    position, = np.flatnonzero(ids[order] == target)
    return int(position) + 1, order


def integrity(model, data, ids):
    images = [data.image(i) for i in ids[:2]]
    batch = model.images(images)
    single = np.vstack([model.images([image])[0] for image in images])
    return {"unit_norm_max_error": float(np.max(abs(np.linalg.norm(batch, axis=1) - 1))),
            "batch_single_cosine": np.sum(batch * single, axis=1).tolist()}


def siglip_probe(settings, data, model, split, queries, targets):
    space = AttributeSpace.build(model)
    rows = []
    index, matrix, _ = gallery(settings, model.name, "smoke")
    for q in queries:
        plan = plan_for(q)
        v0, v1 = matrix[[index[q.reference_id], index[targets[q.id]]]]
        pair = np.vstack((v0, v1))
        by_style = {style:{condition["id"]: (condition, vals) for condition, vals in measure_rows(pair, v0, space, plan, style)}
                    for style in ("positive", "contrast", "direction")}
        scores = []
        for key, (condition, _) in by_style["contrast"].items():
            evidence = {style: float(values[key][1][1] - values[key][1][0]) for style, values in by_style.items()
                        if key in values}
            scores.append({**condition, "target_minus_ref":evidence})
        rows.append({"id":q.id,"category":q.category,"conditions":scores})
    return rows


def qwen_probe(settings, data, model, split, queries, targets):
    baseline = MaxSim(settings, data)
    index, matrix, _ = gallery(settings, model.name, "smoke")
    rows = []
    for q in queries:
        views, _, counter = specs(q, diagnostics=True)
        vecs, encode_ms = query_cache(settings, model, data, q.reference_id, views, role="smoke", version=VERSION)
        ids = np.asarray(split["smoke_gallery"][q.category])
        images = matrix[[index[i] for i in ids]]
        csm_ids, csm, _ = baseline.rank_scores(q, reuse=True)
        selected = np.searchsorted(csm_ids, ids)
        if not np.array_equal(csm_ids[selected], ids):
            raise ValueError("CSMCIR gallery order changed")
        ranks, top = {}, {}
        ranks["baseline"], _ = ranked(csm[selected], ids, targets[q.id], q.reference_id)
        for name, vector in vecs.items():
            ranks[name], order = ranked(images @ vector, ids, targets[q.id], q.reference_id)
            top[name] = set(order[:20])
        if counter:
            ranks["contrast"], _ = ranked(images @ (vecs["full"]-vecs["counter"]), ids, targets[q.id], q.reference_id)
        rows.append({"id": q.id, "category":q.category, "target_ranks": ranks,
                     "full_image_cosine":float(vecs["full"]@vecs["image"]),
                     "full_text_cosine":float(vecs["full"]@vecs["text"]),
                     "full_image_top20_overlap":len(top["full"]&top["image"]),
                     "full_text_top20_overlap":len(top["full"]&top["text"]),
                     "full_counter_cosine":float(vecs["full"]@vecs["counter"]) if counter else None,
                     "encode_ms":encode_ms})
    return rows


def run(settings, name):
    started = perf_counter()
    queries, targets, split, data = load(settings)
    model = FashionSigLIP(settings) if name == FashionSigLIP.name else QwenEmbedding(settings)
    ids = sorted(set().union(*(set(rows) for rows in split["smoke_gallery"].values())))
    checks = integrity(model, data, ids)
    if name == FashionSigLIP.name and model.device == "cuda":
        before = model.images([data.image(ids[0])])[0]
        model.precision = "amp"
        after = model.images([data.image(ids[0])])[0]
        text_after = model.texts(["a red garment"])[0]
        model.precision = "fp32"
        text_before = model.texts(["a red garment"])[0]
        checks.update({"amp_fp32_cosine_image": float(before@after), "amp_fp32_cosine_text":float(text_before@text_after)})
    matrix, cache = gallery_cache(settings, data, model, "smoke", ids, batch=16 if name==FashionSigLIP.name else 4)
    probe = siglip_probe if name == FashionSigLIP.name else qwen_probe
    result = {"created_at": now(), "model": model.identity, "gallery": cache, "integrity": checks,
              "n":len(queries["smoke"]), "scope":"Sampled 150 same-category images each; official targets used only to evaluate evidence and rank.",
              "rows":probe(settings,data,model,split,queries["smoke"],targets["smoke"]),
              "wall_ms":(perf_counter()-started)*1000,
              "peak_gpu_bytes": model.torch.cuda.max_memory_allocated() if model.device=="cuda" else 0}
    path = output(settings)/f"smoke-{name}.json"
    atomic_json(path,result)
    print(f"Smoke complete: {name}, {len(matrix)} unique images, {result['n']} queries, {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=(FashionSigLIP.name,QwenEmbedding.name))
    run(Settings.from_env(),parser.parse_args().model)
