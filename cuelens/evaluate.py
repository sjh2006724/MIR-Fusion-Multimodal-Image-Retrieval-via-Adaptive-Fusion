"""Calibrate on validation and evaluate human-reviewed PACO candidate pools."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import numpy as np

from config import Settings
from cuelens.compact_review import CANDIDATES, CUTOFF, PROTOCOL as COMPACT_PROTOCOL
from cuelens.gallery import Gallery
from cuelens.metrics import _agreement, positive_coverage, quality
from cuelens.search import (
    EARLY, GEO, GLOBAL, IMAGE, JOINT, LATE, REGION_CLIP, REGION_DINO, REWRITE, TEXT, UNBOUND,
    VISUAL_DEFAULTS, Calibration, Query, Search, matches_role,
)
from evaluation.runs import Run, atomic_json, duration_stats
from models.captioner import Captioner
from models.clip_encoder import ClipEncoder
from utils.cache import fingerprint, read_json
from utils.data_loader import decode_image
from cuelens.features import DinoFeatures

METHODS = (TEXT, IMAGE, EARLY, LATE, GEO, JOINT, UNBOUND, GLOBAL, REGION_CLIP)


def models(settings, gallery, captions=False):
    if settings.model_key() != gallery.info["clip"]:
        raise ValueError("当前 CLIP 配置与图库索引不一致")
    encoder = ClipEncoder(settings)
    source = gallery.info["appearance"]
    dino = DinoFeatures(settings, source, encoder.device) if source != "clip" else None
    return encoder, dino, Captioner(settings) if captions else None


def queries(path, gallery, require_review):
    data = read_json(path)
    if (data["gallery_key"], data["split"], data["dataset"]) != (
        gallery.info["key"], gallery.info["split"], gallery.info["dataset"]
    ):
        raise ValueError("查询集与图库不一致")
    items = data["queries"]
    photos = {photo.id for photo in gallery.photos}
    if not items or len({q["id"] for q in items}) != len(items):
        raise ValueError("查询为空或 ID 重复")
    for item in items:
        if item["reference_id"] not in photos:
            raise ValueError(f"参考图不在图库中：{item['id']}")
        pool = item["judgments"]
        excluded = set(item.get("exclude_ids", [])) | {item["reference_id"]}
        if set(pool) - photos or set(pool) & excluded:
            raise ValueError(f"评测池含图库外图片、参考图或其近重复图片：{item['id']}")
        if require_review:
            if data.get("stage") != "reviewed" or not pool:
                raise ValueError(f"请先完成人工复核并整理 {item['id']} 的候选")
        for entry in pool.values():
            if entry.get("grade") not in (None, 0, 1, 2) or entry.get("joint") not in (None, True, False):
                raise ValueError(f"非法相关度或联合条件标签：{item['id']}")
            if len(entry.get("grades", [])) not in (0, 2) or any(v not in (None, 0, 1, 2) for v in entry.get("grades", [])):
                raise ValueError(f"双人标注需提供两个有效等级：{item['id']}")
    return items


def prepared(search, entries, captioner, compare_appearance=False):
    photos = {photo.id: photo for photo in search.gallery.photos}
    for row in entries:
        query = Query(tuple(row["bbox"]), row["facet"], row["target_text"],
                      row.get("scene_text", ""), row["reference_id"],
                      tuple(row.get("exclude_ids", [])))
        image = decode_image(search.gallery.raw(photos[query.reference_id]))
        features = search.features(query, image, captioner, compare_appearance)
        yield row, query, image, features


def annotated_hits(ranking, gallery):
    output = []
    for hit in ranking:
        box = hit.object_box or (gallery.regions[hit.object_row].box if hit.object_row is not None else None)
        region = hit.region_box or (gallery.regions[hit.region_row].box if hit.region_row is not None else None)
        output.append(asdict(hit) | {"image_id": gallery.photos[hit.photo].id, "object_box": box, "region_box": region})
    return output


def averages(rows):
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    output = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        output[key] = mean(values) if values else None
    return output


def calibrate(search, workload, depth):
    text_values, scene_values, visual_values = [], [], {}
    whole_values, clip_values, dino_values = [], [], []
    gallery = search.gallery
    for entry, query, image, features in workload:
        del entry, image
        text, visual = search.candidates(query, features, depth)
        for row in set(text) | set(visual):
            text_values.extend(gallery.vectors["semantic"][gallery.roots[row]] @ features["text"])
            whole_values.append(gallery.vectors["global"][row] @ features["global_ref"])
            clip_values.extend(gallery.vectors["semantic"][gallery.roots[row]] @ features["region_ref"])
            if features.get("dino") is not None:
                dino_values.extend(gallery.vectors["appearance"][gallery.roots[row]] @ features["dino"])
            if features["scene"] is not None:
                scene_values.append(gallery.vectors["global"][row] @ features["scene"])
            values = visual_values.setdefault(query.facet, [])
            for obj in gallery.roots[row]:
                values.append(float(np.max(gallery.vectors[query.facet][gallery.children[obj]] @ features["attribute"])))

    def bounds(values, default):
        if not values:
            return default
        low, high = map(float, np.quantile(values, (.05, .95)))
        return (low, high) if low + 1e-6 < high else default

    base = Calibration()
    common = replace(base, text=bounds(text_values, base.text), scene=bounds(scene_values, base.scene),
                     whole_visual=bounds(whole_values, base.whole_visual),
                     clip_visual=bounds(clip_values, base.clip_visual),
                     dino_visual=bounds(dino_values, base.dino_visual))
    by_facet = {facet: bounds(values, VISUAL_DEFAULTS[facet]) for facet, values in visual_values.items()}
    sweeps = []
    for alpha, beta, penalty in ((.5, .3, .25), (.35, .3, .25), (.65, .3, .25),
                                 (.5, .6, .25), (.5, .3, .1), (.5, .3, .0)):
        proposal = replace(common, alpha=alpha, beta=beta, penalty=penalty)
        scores = []
        for entry, query, image, features in workload:
            calibration = replace(proposal, visual=by_facet.get(query.facet, VISUAL_DEFAULTS[query.facet]))
            results, _ = search.run(query, image, 10, depth, calibration, (JOINT,), fixed=True, prepared=features)
            metric = quality(annotated_hits(results[JOINT], gallery), entry["judgments"])["ndcg10"]
            if metric is not None:
                scores.append(metric)
        sweeps.append({"alpha": alpha, "beta": beta, "penalty": penalty, "ndcg10": mean(scores) if scores else None})
    chosen = max(sweeps, key=lambda value: value["ndcg10"] if value["ndcg10"] is not None else -1)
    return replace(common, alpha=chosen["alpha"], beta=chosen["beta"], penalty=chosen["penalty"]), by_facet, sweeps


def official(args, settings):
    validation = Gallery.load(args.validation_gallery.resolve(), "Flat")
    test = Gallery.load(args.gallery.resolve(), "Flat")
    if validation.info["dataset"] != "PACO-LVIS" or test.info["dataset"] != "PACO-LVIS" or (
        validation.info["split"], test.info["split"]
    ) != ("val", "test"):
        raise ValueError("正式评测需要 PACO-LVIS 官方 val 与 test 图库")
    if set(photo.id for photo in validation.photos) & set(photo.id for photo in test.photos):
        raise ValueError("validation 与 test 图库存在重叠 COCO ID")
    for field in ("clip", "appearance", "appearance_model", "detector", "feature_version", "protocol", "region_cap",
                  "detector_batch", "detector_max_edge"):
        if validation.info.get(field) != test.info.get(field):
            raise ValueError(f"validation 与 test 的 {field} 特征配置不同")
    dev = queries(args.validation_queries, validation, True)
    tst = queries(args.queries, test, True)
    dev_meta, test_meta = read_json(args.validation_queries), read_json(args.queries)
    compact = test_meta.get("review_protocol") == COMPACT_PROTOCOL
    if dev_meta.get("review_protocol") != test_meta.get("review_protocol"):
        raise ValueError("开发集与测试集的人工复核协议须一致")
    if compact and (len(dev) != 3 or len(tst) != 6 or any(
        len(row["judgments"]) != CANDIDATES for row in (*dev, *tst)
    )):
        raise ValueError("小样本协议需要 3 条开发查询、6 条测试查询，每条 8 个复核候选")
    cutoff = CUTOFF if compact else 10
    ndcg_key = f"ndcg{cutoff}"
    protocols = ("fixed",) if compact else ("fixed", "end_to_end")
    encoder, dino, captioner = models(settings, validation, not args.no_caption)
    methods = METHODS + ((REGION_DINO,) if dino else ()) + ((REWRITE,) if captioner else ())
    dev_search, search = Search(validation, encoder, dino), Search(test, encoder, dino)
    if compact:
        calibration, facets, sweep = Calibration(), VISUAL_DEFAULTS, []
    else:
        calibration, facets, sweep = calibrate(
            dev_search, list(prepared(dev_search, dev, None, bool(dino))), args.depth)
    config = {
        "dataset": test.info["dataset"], "split": test.info["split"], "gallery": test.info,
        "validation_key": validation.info["key"], "queries": len(tst), "validation_queries": len(dev),
        "depth": CANDIDATES if compact else args.depth, "seed": args.seed, "methods": methods, "index": "Flat",
        "metric_k": cutoff, "review_protocol": test_meta.get("review_protocol"),
        "input_digest": fingerprint({"val": dev, "test": tst}), "branch_depth": None if compact else args.depth,
        "device": encoder.device, "threads": args.threads,
        "gpu": encoder.torch.cuda.get_device_name() if encoder.device == "cuda" else None,
        "caption_model": captioner.source if captioner else None,
        "protocol": COMPACT_PROTOCOL if compact else test.info["protocol"] + "-human-pool",
        "calibration": asdict(calibration), "visual_bounds": facets,
    }
    test_rows = {photo.id: row for row, photo in enumerate(test.photos)}
    with Run(settings.results, "cuelens-quality", config, args.output) as run:
        for entry, query, image, features in prepared(search, tst, captioner, bool(dino)):
            adjusted = replace(calibration, visual=facets.get(query.facet, VISUAL_DEFAULTS[query.facet]))
            grouped = {}
            for protocol in protocols:
                if compact:
                    candidates = [test_rows[key] for key in entry["judgments"]]
                    rankings, timing = search.rank_pool(query, features, candidates, adjusted, methods, cutoff)
                else:
                    rankings, timing = search.run(
                        query, image, cutoff, args.depth, adjusted, methods,
                        fixed=protocol == "fixed", captioner=captioner,
                        prepared=features if protocol == "fixed" else None,
                    )
                raw = {method: annotated_hits(ranking, test) for method, ranking in rankings.items()}
                grouped[protocol] = {"rankings": raw, "timing": timing, "scores": {
                    method: quality(hits, entry["judgments"], cutoff) for method, hits in raw.items()
                }}
            run.add(entry["id"], query=entry, cross_category=not matches_role(
                entry["reference_category"], entry["target_text"]), comparisons=grouped)
        rows = list(run.rows.values())
        summaries = {}
        selectors = {"全部": rows, "跨类别": [r for r in rows if r["cross_category"]],
                     "同类别": [r for r in rows if not r["cross_category"]]}
        for facet in ("color", "pattern", "appearance"):
            selectors[facet] = [r for r in rows if r["query"]["facet"] == facet]
        for pair in sorted({(row["query"]["reference_category"], row["query"]["target_text"]) for row in rows}):
            selectors[" → ".join(pair)] = [row for row in rows if (
                row["query"]["reference_category"], row["query"]["target_text"]) == pair]
        for group, subset in selectors.items():
            if subset:
                summaries[group] = {protocol: {method: averages([
                    row["comparisons"][protocol]["scores"][method] for row in subset
                ]) for method in methods} for protocol in protocols}
        strongest = max((TEXT, IMAGE), key=lambda method: summaries["全部"]["fixed"][method][ndcg_key] or 0)
        deltas = {row["id"]: row["comparisons"]["fixed"]["scores"][JOINT][ndcg_key] -
                  row["comparisons"]["fixed"]["scores"][strongest][ndcg_key] for row in rows
                  if row["comparisons"]["fixed"]["scores"][JOINT][ndcg_key] is not None and
                  row["comparisons"]["fixed"]["scores"][strongest][ndcg_key] is not None}
        official_models = captioner is not None and dino is not None and test.info["protocol"] == "detected-objects"
        latency_protocol = "fixed" if compact else "end_to_end"
        stages = ("rank_ms",) if compact else ("total_ms", "recall_ms")
        run.finish(
            status="completed" if official_models else "partial", summaries=summaries, validation_sweep=sweep,
            sample_count=len(rows), groups={name: len(subset) for name, subset in selectors.items()},
            strongest_single=strongest, **{f"paired_{ndcg_key}": deltas},
            agreement=_agreement(tst), validation_agreement=_agreement(dev),
            pool_size=sum(len(q["judgments"]) for q in tst),
            positive_coverage={"val": positive_coverage(dev), "test": positive_coverage(tst)},
            latency={stage: duration_stats([row["comparisons"][latency_protocol]["timing"][stage] for row in rows])
                     for stage in stages},
        )


def pool(args, settings):
    gallery = Gallery.load(args.gallery.resolve(), "Flat")
    entries = queries(args.queries, gallery, False)
    encoder, dino, captioner = models(settings, gallery, not args.no_caption)
    search = Search(gallery, encoder, dino)
    methods = METHODS + ((REGION_DINO,) if dino else ()) + ((REWRITE,) if captioner else ())
    for entry, query, image, features in prepared(search, entries, captioner, bool(dino)):
        candidates = set(entry.get("coarse_candidates", [])) | set(entry.get("independent_candidates", []))
        candidates.update(item for values in entry.get("hard_candidates", {}).values() for item in values)
        evidence = {}
        for fixed in (True, False):
            rankings, _ = search.run(query, image, 10, args.depth, methods=methods, fixed=fixed, prepared=features)
            for method, ranking in rankings.items():
                for hit in annotated_hits(ranking, gallery):
                    candidates.add(hit["image_id"])
                    evidence.setdefault(hit["image_id"], {})[f"{method}/{fixed}"] = hit["object_box"]
        candidates -= set(entry.get("exclude_ids", [])) | {entry["reference_id"]}
        entry["judgments"] = {key: entry["judgments"].get(key, {
            "grade": None, "joint": None, "attribute_grade": None, "hard_negative": None,
            "boxes": [], "grades": [],
        }) for key in sorted(candidates)}
        entry["pool_evidence"] = evidence
    atomic_json(args.output, read_json(args.queries) | {"stage": "needs-review", "queries": entries})
    print(f"共同标注池 · {args.output}")


def main():
    import faiss
    import torch

    parser = argparse.ArgumentParser(description="CueLens 共同标注池和正式 E1/E2 评测")
    parser.add_argument("--gallery", required=True, type=Path)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--validation-gallery", type=Path)
    parser.add_argument("--validation-queries", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-pool", action="store_true")
    parser.add_argument("--no-caption", action="store_true")
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.depth < 10 or args.threads < 1:
        parser.error("候选深度至少 10，线程数须为正数")
    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    try:
        if args.prepare_pool:
            if not args.output or args.output.resolve() == args.queries.resolve():
                raise ValueError("请为复核池指定独立的 --output 文件")
            pool(args, Settings.from_env())
        else:
            if not args.validation_gallery or not args.validation_queries:
                raise ValueError("正式评测需要 validation 图库和查询")
            official(args, Settings.from_env())
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"CueLens E1/E2 失败：{exc}\n")


if __name__ == "__main__":
    main()
