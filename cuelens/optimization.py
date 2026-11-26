"""Reproducible lightweight CueLens comparisons, separate from historical experiments."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from config import ROOT, Settings
from constraints.grounder import GroundingDino
from cuelens.evaluate import annotated_hits, averages, models, prepared
from cuelens.gallery import Gallery
from cuelens.metrics import quality
from cuelens.opt_data import SEED, gallery_paths, prepare
from cuelens.opt_rank import Redetector, V1, VERSION, base_config, collect, relative, rerank, role
from cuelens.search import JOINT, TEXT, VISUAL_DEFAULTS, Calibration, Search, scale
from evaluation.runs import Run, atomic_json
from utils.cache import read_json


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def engines(args, settings, splits, algorithm=None, use_redetector=True):
    paths = gallery_paths(settings.indexes / "cuelens")
    galleries = {split: Gallery.load(paths[split], algorithm) for split in splits}
    encoder, dino, _ = models(settings, next(iter(galleries.values())))
    detector = Redetector(settings, GroundingDino(settings)) if use_redetector and not args.no_redetect else None
    return {split: Search(g, encoder, dino, algorithm or "Flat", redetector=detector)
            for split, g in galleries.items()}


def inputs(search, entries):
    # Neither candidate labels, attribute names nor annotation regions reach the scorer.
    fields = ("id", "bbox", "facet", "target_text", "reference_id", "scene_text", "exclude_ids")
    return prepared(search, [{k: entry[k] for k in fields if k in entry} for entry in entries], None, True)


def gallery_rows(search):
    return {photo.id: i for i, photo in enumerate(search.gallery.photos)}


def hits(ranking, gallery):
    result = annotated_hits(ranking, gallery)
    for index, record in enumerate(result, 1):
        record["rank"] = index
    return result


def info(search, split, count, data_path, args, **extra):
    return {
        "version": VERSION, "dataset": "PACO-LVIS", "split": split, "seed": args.seed, "queries": count,
        "data_file": data_path.name, "data_sha256": digest(data_path), "gallery": search.gallery.info,
        "device": search.encoder.device, "threads": args.threads,
        "gpu": search.encoder.torch.cuda.get_device_name() if search.encoder.device == "cuda" else None,
        "redetector": search.redetector.grounder.identity if search.redetector else None,
    } | extra


def box_iou(left, right):
    x1, y1 = (max(left[i], right[i]) for i in (0, 1))
    x2, y2 = (min(left[i], right[i]) for i in (2, 3))
    area = max(0, x2-x1) * max(0, y2-y1)
    total = (left[2]-left[0])*(left[3]-left[1]) + (right[2]-right[0])*(right[3]-right[1]) - area
    return area / total if total else 0.


def diagnostic(photo, entry, config, calibration):
    grade = entry["judgments"][photo["image_id"]]
    for region in photo["regions"]:
        region["old_text"] = scale(region["text_raw"], calibration.text)
        region["old_text_clipped"] = not calibration.text[0] <= region["text_raw"] <= calibration.text[1]
        region["old_visual"] = [scale(v, calibration.visual) for v in region["visual_raw"]]
        region["old_visual_clipped"] = [not calibration.visual[0] <= v <= calibration.visual[1]
                                        for v in region["visual_raw"]]
        region["old_dino"] = [scale(v, calibration.dino_visual) for v in region["dino_raw"]]
        region["visual_distance"] = [1-v for v in region["visual_raw"]] if entry["facet"] != "appearance" else None
        region["visual_calibrated"] = [relative(v, config["visual"][entry["facet"]]) for v in region["visual_raw"]]
    gt = grade.get("boxes", [])
    photo["oracle_annotation"] = "compact-r2 human"
    photo["oracle_boxes"] = gt
    if gt:
        photo["max_iou_cached"] = max((box_iou(r["box"], b) for r in photo["regions"]
                                      if not r["redetected"] for b in gt), default=0.)
        photo["max_iou_after_redetect"] = max((box_iou(r["box"], b) for r in photo["regions"]
                                              for b in gt), default=0.)
    return photo


def history_diagnostics(rows):
    distribution = {}
    for facet in ("color", "pattern", "appearance", "dino"):
        distribution[facet] = {}
        for label, predicate in (("positive", lambda grade: grade in (1, 2)), ("negative", lambda grade: grade == 0)):
            raw, old, calibrated = [], [], []
            for q in rows:
                if facet != "dino" and q["query"]["facet"] != facet:
                    continue
                for p in q["scores_by_candidate"]:
                    if not predicate(q["query"]["judgments"][p["image_id"]]["grade"]):
                        continue
                    for r in p["regions"]:
                        if r["redetected"]:
                            continue
                        if facet == "dino":
                            raw.extend(r["dino_raw"][:1])
                            old.extend(r["old_dino"][:1])
                        else:
                            raw.extend(r["visual_raw"])
                            old.extend(r["old_visual"])
                            calibrated.extend(r["visual_calibrated"])
            distribution[facet][label] = {
                "count": len(raw), "raw_quantiles": np.quantile(raw, [0., .25, .5, .75, 1.]).tolist() if raw else [],
                "old_zero": old.count(0.), "old_one": old.count(1.),
                "old_unique": len(set(old)), "raw_unique": len(set(raw)), "calibrated_unique": len(set(calibrated)),
            }
    return distribution


def _exists_report(output, resume):
    return output.is_file() or (resume and output.with_suffix(".checkpoint").is_file())


def phase1(args, settings):
    out = settings.results
    output = out / "cuelens-opt-regression-v1.json"
    if output.is_file():
        print(f"Report already completed: {output}")
        return
    dev_file = out / "cuelens-opt-data-val.json"
    data = read_json(dev_file)
    regression_file = ROOT / "data_paco/test-compact-reviewed.json"
    regression = read_json(regression_file)
    dev, test = engines(args, settings, ("val", "test")).values()
    dev_rows = gallery_rows(dev)
    scores_path = out / "cuelens-opt-phase1-val.json"
    if not scores_path.is_file():
        cfg = info(dev, "val", len(data["queries"]), dev_file, args, label_source=data["label_source"],
                   purpose="fit raw score calibration on unretrieved fixed dev candidates")
        with Run(out, "cuelens-opt-raw-val", cfg, scores_path, _exists_report(scores_path, args.resume)) as run:
            candidates = {q["id"]: q["candidate_ids"] for q in data["queries"]}
            pending = [q for q in data["queries"] if q["id"] not in run.rows]
            for entry, query, _, vectors in inputs(dev, pending):
                qid = entry["id"]
                scores, timing = collect(dev, query, vectors, [dev_rows[i] for i in candidates[qid]])
                run.add(qid, scores_by_candidate=scores, timing=timing)
            records = [p for row in run.rows.values() for p in row["scores_by_candidate"]]
            config = base_config(records)
            from cuelens.opt_rank import fit
            config["visual"]["appearance"] = fit([v for p in records for r in p["regions"] for v in r["dino_raw"]])
            run.finish(status="completed", calibration=config, sample_count=len(run.rows))
    config = read_json(scores_path)["calibration"]
    test_rows = gallery_rows(test)
    by_id = {q["id"]: q for q in regression["queries"]}
    with Run(out, "cuelens-opt-regression-v1", info(
        test, "compact-r2 regression only", len(by_id), regression_file, args, label_source="existing human compact-r2",
        parameters=config, methods=[TEXT, JOINT, V1]), output, _exists_report(output, args.resume)) as run:
        pending = [row for row in regression["queries"] if row["id"] not in run.rows]
        for row, query, _, vectors in inputs(test, pending):
            qid = row["id"]
            entry = by_id[qid]
            calibration = Calibration(visual=VISUAL_DEFAULTS[query.facet])
            images = [test_rows[i] for i in entry["judgments"]]
            records, timing = collect(test, query, vectors, images, config)
            v1 = rerank(query, records, config, (V1,), len(images), calibration, stats=timing)
            legacy, _ = test.rank_pool(query, vectors, images, calibration, (TEXT, JOINT), len(images))
            rankings = {method: hits(items, test.gallery) for method, items in (legacy | v1).items()}
            metrics = {method: quality(items, entry["judgments"], 3) for method, items in rankings.items()}
            run.add(qid, query=entry, rankings=rankings, metrics=metrics, timing=timing,
                    scores_by_candidate=[diagnostic(p, entry, config, calibration) for p in records])
        rows = list(run.rows.values())
        oracle_candidates = [p for r in rows for p in r["scores_by_candidate"] if p["oracle_boxes"]]
        run.finish(
            status="completed", sample_count=len(rows), distribution=history_diagnostics(rows),
            summaries={m: averages([r["metrics"][m] for r in rows]) for m in (TEXT, JOINT, V1)},
            unknown=sum(h["status"] == "Unknown" for r in rows for h in r["rankings"][V1]),
            attempted=sum(p["redetection_attempted"] for r in rows for p in r["scores_by_candidate"]),
            redetections=sum(any(b["redetected"] for b in p["regions"]) for r in rows for p in r["scores_by_candidate"]),
            errors=test.redetector.errors if test.redetector else [],
            oracle={"label_source": "compact-r2 human target boxes", "candidates_with_boxes": len(oracle_candidates),
                    "negative_candidates_with_boxes": sum(
                        p["oracle_boxes"] != [] and row["query"]["judgments"][p["image_id"]]["grade"] == 0
                        for row in rows for p in row["scores_by_candidate"]),
                    "iou_at_least_half_cached": sum(p["max_iou_cached"] >= .5 for p in oracle_candidates),
                    "iou_at_least_half_with_redetection": sum(p["max_iou_after_redetect"] >= .5 for p in oracle_candidates),
                    "ranking": "omitted because negative candidates lack equivalent target boxes"},
        )


def main():
    import faiss
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "phase1", "dev", "test", "efficiency"))
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--no-redetect", action="store_true", help="Use the documented text fallback without loading a detector")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Small development or efficiency smoke test")
    parser.add_argument("--results-dir", type=Path, help="Separate reproducibility outputs; gallery/cache settings are unchanged")
    args = parser.parse_args()
    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    settings = Settings.from_env()
    if args.results_dir:
        settings = replace(settings, results=args.results_dir.resolve())
    if args.stage == "prepare":
        if (settings.results / "cuelens-opt-frozen.json").is_file():
            parser.exit(0, "Workload already frozen; use --results-dir for a separate reproduction.\n")
        prepare(settings.indexes / "cuelens", ROOT / "data_paco", settings.results, args.seed)
    elif args.stage == "phase1":
        phase1(args, settings)
    elif args.stage == "dev":
        from cuelens.opt_experiments import develop
        develop(args, settings)
    elif args.stage == "test":
        from cuelens.opt_final import final_test
        final_test(args, settings)
    else:
        from cuelens.opt_efficiency import efficiency
        efficiency(args, settings)


if __name__ == "__main__":
    main()
