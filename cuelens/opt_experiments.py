"""Phase 2 development and reusable fixed-pool/E0 evaluation."""

from collections import Counter, defaultdict
from itertools import islice
from statistics import mean

import numpy as np

from cuelens.features import DINO, HSV, LBP_GABOR, attribute_vector, crop, describe
from cuelens.metrics import quality
from cuelens.opt_rank import (
    ALTERNATIVES, FINAL, FINAL_VERSION, FIXED, NO_BINDING, NO_FEATURES, V1, VISUAL_ONLY, collect, fit, rerank,
)
from cuelens.optimization import _exists_report, digest, engines, gallery_rows, hits, info, inputs
from cuelens.search import IMAGE, JOINT, TEXT, VISUAL_DEFAULTS, Calibration, Query, scale
from evaluation.runs import Run, atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image

BASE_FEATURES = {"color": HSV, "pattern": LBP_GABOR, "appearance": DINO}
REVIEW_SEED_OFFSET = 817
MEASURES = ("ndcg3", "precision3_judged", "joint_rate", "unknown_rate", "binding_intrusion")
LEGACY_METHODS = (TEXT, IMAGE, JOINT)
METHODS = (*LEGACY_METHODS, VISUAL_ONLY, FIXED, FINAL, V1, NO_FEATURES, NO_BINDING)


def jsonl(path):
    import json

    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def batched(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def work_entries(entries, smoke=False):
    if not smoke:
        return entries
    return [next(row for row in entries if row["facet"] == facet)
            for facet in ("color", "pattern") if any(row["facet"] == facet for row in entries)]


def report_path(out, stem, args):
    return out / (stem + ("-smoke" if args.smoke else "") + ".json")


def e0(search, data, data_file, out, args, frozen=None):
    split = data["split"]
    output = report_path(out, f"cuelens-opt-e0-{split}", args)
    if output.is_file():
        return read_json(output)
    triplets = work_entries(data["triplets"], args.smoke)
    usage = {}
    for item in triplets:
        for role in ("anchor", "positive", "negative"):
            r = item[role]
            usage.setdefault(r["ann_id"], r)
    feature_path = report_path(out, f"cuelens-opt-e0-features-{split}", args)
    config = info(search, split, len(triplets), data_file, args, method_version=FINAL_VERSION,
                  label_source=data["label_source"], batch=24, feature_types=list(BASE_FEATURES.values()),
                  region_count=len(usage), box_source="PACO GT object bbox (E0 only)",
                  isolation="official splits plus PHASH and prior compact exclusions", smoke=args.smoke)
    if not feature_path.is_file():
        with Run(out, "cuelens-opt-e0-features", config, feature_path, _exists_report(feature_path, args.resume)) as run:
            photos = {p.id: p for p in search.gallery.photos}
            pending = [obj for aid, obj in sorted(usage.items()) if str(aid) not in run.rows]
            if search.appearance is None:
                raise ValueError("E0 requires the existing cached DINOv2 model")
            for group in batched(pending, 24):
                tiles = [crop(decode_image(search.gallery.raw(photos[obj["image_id"]])), obj["box"]) for obj in group]
                vectors = search.appearance.encode(tiles)
                for obj, tile, vector in zip(group, tiles, vectors, strict=True):
                    run.add(str(obj["ann_id"]), image_id=obj["image_id"], box=obj["box"],
                            color=describe(tile, "color", search.gallery.info["feature_version"] >= 3).tolist(),
                            pattern=describe(tile, "pattern").tolist(), dino=vector.tolist())
            run.finish(status="completed", sample_count=len(run.rows))
    features = {int(row["id"]): row for row in jsonl(feature_path.with_suffix(".jsonl"))}
    with Run(out, "cuelens-opt-e0", config | {"frozen_selection": frozen}, output,
             _exists_report(output, args.resume)) as run:
        for item in triplets:
            if item["id"] in run.rows:
                continue
            facet = item["facet"]
            a, p, n = [features[item[role]["ann_id"]] for role in ("anchor", "positive", "negative")]

            def similarities(field, representation):
                anchor, positive, negative = [attribute_vector(row[field], representation) for row in (a, p, n)]
                return [float(anchor @ positive), float(anchor @ negative)]

            dino = similarities("dino", DINO)
            raw = {
                DINO: dino, "DINOv2 legacy clipped": [scale(v, (.25, 1.)) for v in dino],
                BASE_FEATURES[facet]: similarities(facet, BASE_FEATURES[facet]),
                ALTERNATIVES[facet]: similarities(facet, ALTERNATIVES[facet]),
            }
            run.add(item["id"], triplet=item, similarities=raw)
        rows = list(run.rows.values())
        summaries = {facet: pair_summary([r for r in rows if r["triplet"]["facet"] == facet])
                     for facet in ("color", "pattern")}
        grouped = {facet: {kind: pair_summary([r for r in rows if r["triplet"]["facet"] == facet
                                               and r["triplet"]["negative_type"] == kind])
                           for kind in ("text", "binding")} for facet in ("color", "pattern")}
        run.finish(status="completed", sample_count=len(rows), summaries=summaries, negative_strata=grouped,
                   selected_representation=frozen, storage_bytes=feature_path.with_suffix(".jsonl").stat().st_size)
    return read_json(output)


def pair_summary(rows):
    scores = defaultdict(list)
    counts = Counter()
    for row in rows:
        counts[row["triplet"]["attribute"]] += 1
        for method, (positive, negative) in row["similarities"].items():
            scores[method].append(int(positive > negative) + .5 * int(positive == negative))
    return {
        "count": len(rows), "attributes": dict(sorted(counts.items())),
        "methods": {name: {"acc_pair": mean(result), "ties": result.count(.5),
                           "half_acc": [mean(half) if half else None for half in (result[::2], result[1::2])]}
                    for name, result in scores.items()},
    }


def pool_scores(search, data, data_file, raw_path, args, phase1):
    if raw_path.is_file():
        if read_json(raw_path)["config"]["data_sha256"] != digest(data_file):
            raise ValueError("候选缓存与当前数据清单的哈希不一致")
        return jsonl(raw_path.with_suffix(".jsonl"))
    entries = work_entries(data["queries"], args.smoke)
    choices = {q["id"]: q["candidate_ids"] for q in entries}
    by_image = gallery_rows(search)
    config = info(search, data["split"], len(entries), data_file, args, method_version=FINAL_VERSION,
                  label_source=data["label_source"], phase1_parameters=phase1, methods=LEGACY_METHODS,
                  candidates=sum(len(v) for v in choices.values()), protocol=data["protocol"], smoke=args.smoke)
    with Run(raw_path.parent, "cuelens-opt-pool-scores", config, raw_path,
             _exists_report(raw_path, args.resume)) as run:
        pending = [q for q in entries if q["id"] not in run.rows]
        for entry, query, _, vectors in inputs(search, pending):
            qid = entry["id"]
            photos = [by_image[image] for image in choices[qid]]
            legacy_cal = Calibration(visual=VISUAL_DEFAULTS[query.facet])
            records, timing = collect(search, query, vectors, photos, phase1)
            legacy, old_timing = search.rank_pool(query, vectors, photos, legacy_cal, LEGACY_METHODS, len(photos))
            run.add(qid, records=records, legacy={m: hits(v, search.gallery) for m, v in legacy.items()},
                    timing=timing | {"v0_rank_ms": old_timing["rank_ms"]})
        run.finish(status="completed", sample_count=len(run.rows),
                   redetection_errors=search.redetector.errors if search.redetector else [])
    return jsonl(raw_path.with_suffix(".jsonl"))


def proxy_metrics(ordered, judgments):
    measures = quality(ordered, judgments, 3)
    return {key: measures[key] for key in MEASURES}


def with_labels(search, pool, entries, config, methods=METHODS, full=False):
    by_id = {q["id"]: q for q in entries}
    for row in pool:
        entry = by_id[row["id"]]
        query = Query(tuple(entry["bbox"]), entry["facet"], entry["target_text"],
                      reference_id=entry["reference_id"])
        legacy = {m: v for m, v in row["legacy"].items() if m in methods}
        new_methods = [m for m in methods if m not in LEGACY_METHODS]
        calibration = Calibration(visual=VISUAL_DEFAULTS[query.facet])
        rankings = rerank(query, row["records"], config, new_methods, len(row["records"]) if full else 3,
                          calibration)
        combined = legacy | {m: hits(ranking, search.gallery) for m, ranking in rankings.items()}
        metrics = {m: proxy_metrics(ordered, entry["judgments"]) for m, ordered in combined.items()}
        yield {"id": row["id"], "facet": entry["facet"], "query": entry, "metrics": metrics, "rankings": combined}


def summarize(rows, methods=METHODS):
    result = {}
    for method in methods:
        metrics = [row["metrics"][method] for row in rows]
        value = {}
        for key in MEASURES:
            known = [m[key] for m in metrics if m[key] is not None]
            value[key] = mean(known) if known else None
            if key == "binding_intrusion":
                value["binding_queries"] = len(known)
        value["unknown_evidence_top3"] = sum(h["status"] == "Unknown" for r in rows for h in r["rankings"][method][:3])
        value["unknown_evidence_pool"] = sum(h["status"] == "Unknown" for r in rows for h in r["rankings"][method])
        value["evidence_pool_count"] = sum(len(r["rankings"][method]) for r in rows)
        result[method] = value
    return result


def paired(rows, which):
    diffs = [r["metrics"][FINAL]["ndcg3"] - r["metrics"][which]["ndcg3"] for r in rows]
    rng = np.random.default_rng(42)
    boot = np.asarray(diffs)[rng.integers(0, len(diffs), (1000, len(diffs)))].mean(axis=1)
    return {"wins": sum(v > 1e-12 for v in diffs), "ties": sum(abs(v) <= 1e-12 for v in diffs),
            "losses": sum(v < -1e-12 for v in diffs), "mean_delta": mean(diffs),
            "bootstrap95": np.quantile(boot, [.025, .975]).tolist(),
            "deltas": {r["id"]: v for r, v in zip(rows, diffs, strict=True)}}


def selected_config(e0_report, pool, base):
    choice, reliable, visual, generic = {}, {}, {}, {}
    for facet, representation in BASE_FEATURES.items():
        alternatives = [representation, ALTERNATIVES[facet]] if facet in ALTERNATIVES else [representation]
        values = e0_report["summaries"].get(facet, {"methods": {}, "count": 0})
        e0_methods = values["methods"]
        chosen = max(alternatives, key=lambda m: e0_methods.get(m, {}).get("acc_pair", 0))
        choice[facet] = chosen
        result = e0_methods.get(chosen, {})
        # A descriptive reliability threshold fixed before reading final test.
        reliable[facet] = values["count"] >= 40 and result.get("acc_pair", 0) >= .55 and all(
            half is not None and half >= .50 for half in result.get("half_acc", []))
        selected_key = "alternative_raw" if chosen == ALTERNATIVES.get(facet) else "visual_raw"
        regions = [r for row in pool for photo in row["records"] if photo["facet"] == facet
                   for r in photo["regions"] if not r["redetected"]]
        visual[facet] = fit([v for r in regions for v in r[selected_key]], base["visual"][facet])
        generic[facet] = fit([v for r in regions for v in r["dino_raw"]], base["visual"]["appearance"])
    return base | {
        "model_version": FINAL_VERSION, "feature_choice": choice, "reliable": reliable,
        "selected_visual": visual, "generic": generic, "fixed_final_weight": .5,
        "reliability_rule": "E0 dev >= 40 pairs and Acc_pair >= .55; both deterministic halves >= .50",
    }


def _select(config, search, pool, dev):
    by_id = dev["queries"]
    fixed_trials, lambda_trials = [], []
    for weight in (.25, .5):
        candidate = config | {"fixed_final_weight": weight}
        sample = list(with_labels(search, pool, by_id, candidate, (FIXED,)))
        fixed_trials.append({"weight": weight, **summarize(sample, (FIXED,))[FIXED]})
    fixed = max(fixed_trials, key=lambda item: (item["ndcg3"], -item["weight"]))
    config = config | {"fixed_final_weight": fixed["weight"]}
    for weight in (0., .1, .25, .5):
        lambda_by_facet = {facet: weight if config["reliable"][facet] else 0. for facet in BASE_FEATURES}
        candidate = config | {"lambda_by_facet": lambda_by_facet}
        sample = list(with_labels(search, pool, by_id, candidate, (FINAL,)))
        lambda_trials.append({"weight": weight, **summarize(sample, (FINAL,))[FINAL]})
    best = max(lambda_trials, key=lambda item: (round(item["ndcg3"], 12), -(item["binding_intrusion"] or 0), -item["weight"]))
    return config | {"lambda_by_facet": {name: best["weight"] if config["reliable"][name] else 0.
                                         for name in BASE_FEATURES}}, {"fixed": fixed_trials, "acbr": lambda_trials}


def review_queries(entries, seed):
    rng = np.random.default_rng(seed + REVIEW_SEED_OFFSET)
    return [part[int(i)] for facet in ("color", "pattern")
            if (part := sorted(q["id"] for q in entries if q["facet"] == facet))
            for i in rng.permutation(len(part))[:4]]


def develop(args, settings):
    out = settings.results
    if not args.smoke and (out / "cuelens-opt-frozen.json").is_file():
        print("Development configuration already frozen. Use --results-dir for another reproduction.")
        return
    dev_file = out / "cuelens-opt-data-val.json"
    dev = read_json(dev_file)
    phase1 = read_json(out / "cuelens-opt-phase1-val.json")["calibration"]
    search = engines(args, settings, ("val",))["val"]
    report = e0(search, dev, dev_file, out, args)
    pool = pool_scores(search, dev, dev_file, report_path(out, "cuelens-opt-raw-val", args), args, phase1)
    config, sweeps = _select(selected_config(report, pool, phase1), search, pool, dev)
    results = list(with_labels(search, pool, dev["queries"], config, full=True))
    output = report_path(out, "cuelens-opt-e1-val", args)
    if not output.is_file():
        with Run(out, "cuelens-opt-e1-val", info(search, "val", len(results), dev_file, args,
                                                parameters=config, methods=METHODS, label_source=dev["label_source"]),
                 output, _exists_report(output, args.resume)) as run:
            for query in results:
                qid = query["id"]
                if qid not in run.rows:
                    run.add(qid, **{k: v for k, v in query.items() if k != "id"})
            run.finish(status="completed", sample_count=len(results),
                       summaries=summarize(results), sweeps=sweeps, paired_text=paired(results, TEXT))
    if args.smoke:
        return
    test_file = out / "cuelens-opt-data-test.json"
    if not (out / "cuelens-opt-frozen.json").is_file():
        test_plan = read_json(test_file)
        frozen = {
            "method_version": FINAL_VERSION, "seed": args.seed, "parameters": config,
            "dev_sha256": digest(dev_file), "test_plan_sha256": digest(test_file), "redetect": not args.no_redetect,
            "dev_report": output.name, "phase3_gate": {
                "execute": False,
                "reason": "E0 controls target category between positive and negative; it does not isolate DINO category entanglement as the dominant remaining error. No separate train split cached."
            },
            "review_ids": review_queries(test_plan["queries"], args.seed), "review_seed": args.seed + REVIEW_SEED_OFFSET,
            "gallery_keys": {dev["split"]: dev["gallery_key"], test_plan["split"]: test_plan["gallery_key"]},
        }
        atomic_json(out / "cuelens-opt-frozen.json", frozen)
