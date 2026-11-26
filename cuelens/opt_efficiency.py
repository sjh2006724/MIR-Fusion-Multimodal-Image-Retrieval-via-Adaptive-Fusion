"""Matched search latency for the previous Joint and the frozen ACBR."""

from statistics import mean
from time import perf_counter

import numpy as np

from config import ROOT
from cuelens.evaluate import queries
from cuelens.opt_experiments import report_path
from cuelens.opt_final import load_frozen
from cuelens.opt_rank import FINAL, FINAL_VERSION, Redetector
from cuelens.optimization import _exists_report, digest, engines, info
from cuelens.search import JOINT, VISUAL_DEFAULTS, Calibration, Query
from evaluation.runs import Run, duration_stats
from utils.cache import read_json
from utils.data_loader import decode_image

STAGES = ("wall_ms", "encode_ms", "recall_ms", "rank_ms", "cached_evidence_ms", "redetect_ms", "fusion_ms")


def _selected(entries, seed, smoke):
    rng = np.random.default_rng(seed)
    result = []
    for facet, count in (("color", 7), ("pattern", 7), ("appearance", 6)):
        group = [entry for entry in entries if entry["facet"] == facet]
        result.extend(group[int(i)] for i in rng.permutation(len(group))[:1 if smoke else count])
    return result


def efficiency(args, settings):
    out = settings.results
    frozen = load_frozen(out, args)
    output = report_path(out, "cuelens-opt-e3-test", args)
    if output.exists():
        return
    cfg = frozen["parameters"]
    search = engines(args, settings, ("test",), "HNSW")["test"]
    search.optimized = cfg
    file = ROOT / "data_paco/test-draft.json"
    entries = _selected(queries(file, search.gallery, False), args.seed, args.smoke)
    prior_file = ROOT / "results/v2-cuelens-efficiency-paco-compact-r2.json"
    historical = [row for row in read_json(prior_file)["summaries"] if row.get("group") == "pipeline"
                  and row.get("depth") == 30 and row.get("algorithm") in ("HNSW", "Flat")]
    photos = {p.id: p for p in search.gallery.photos}
    torch = search.encoder.torch
    device = search.encoder.device
    grounder = search.redetector.grounder if search.redetector else None

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def make_query(entry):
        return (Query(tuple(entry["bbox"]), entry["facet"], entry["target_text"], entry.get("scene_text", ""),
                      entry["reference_id"], tuple(entry.get("exclude_ids", ()))),
                decode_image(search.gallery.raw(photos[entry["reference_id"]])))

    def run(query, image, method):
        calibration = Calibration(visual=VISUAL_DEFAULTS[query.facet])
        meter = search.redetector if method == FINAL else None
        hits, attempts = (meter.hits, meter.lookups) if meter else (0, 0)
        sync()
        start = perf_counter()
        rankings, timing = search.run(query, image, k=3, depth=30, calibration=calibration, methods=(method,))
        sync()
        timing["wall_ms"] = (perf_counter()-start)*1000
        timing["cache_hits"] = meter.hits-hits if meter else 0
        timing["cache_lookups"] = meter.lookups-attempts if meter else 0
        timing["evaluated_top3"] = sum(item.status == "evaluated" for item in rankings[method])
        timing["redetections_top3"] = sum(item.redetected for item in rankings[method])
        return timing

    config = info(
        search, "test pilot (efficiency only)", len(entries), file, args, method_version=FINAL_VERSION,
        timing="serial from decoded reference to ranked top-3; CUDA synchronized before and after; models preloaded",
        cache_protocol="isolated in-memory cold vs exact-query warm; disk disabled during timed runs",
        algorithm="HNSW", branch_depth=30, k=3, method_parameters=cfg, queries_ids=[q["id"] for q in entries],
        label_source="pilot query inputs only; historical 6-query human-positive recall reused separately",
        frozen_sha256=digest(out / "cuelens-opt-frozen.json"),
    )
    with Run(out, "cuelens-opt-e3", config, output, _exists_report(output, args.resume)) as report:
        started = perf_counter()
        grounder_load_error = None
        if grounder:
            try:
                grounder._load()
            except (OSError, ValueError, ImportError, RuntimeError) as exc:
                grounder_load_error = f"{type(exc).__name__}: {exc}"
        sync()
        load_ms = (perf_counter()-started)*1000 if grounder else None
        warmup = next(e for e in entries if e["facet"] == "color")
        query, image = make_query(warmup)
        if grounder:
            search.redetector = Redetector(settings, grounder, persist=False)
        run(query, image, JOINT)
        run(query, image, FINAL)
        if grounder:
            search.redetector = Redetector(settings, grounder, persist=False)
        errors = set()
        for entry in entries:
            if entry["id"] in report.rows:
                continue
            # For each query start with an empty feature cache, then warm with the exact same query.
            if grounder:
                search.redetector = Redetector(settings, grounder, persist=False)
            query, image = make_query(entry)
            legacy = run(query, image, JOINT)
            cold = run(query, image, FINAL)
            warm = run(query, image, FINAL)
            for trial in (cold, warm):
                if any(legacy[key] != trial[key] for key in ("text_rows", "visual_rows")):
                    raise ValueError("ACBR 改变了共享召回候选")
            if search.redetector:
                errors.update(search.redetector.errors)
            report.add(entry["id"], facet=entry["facet"], legacy=legacy, final_cold=cold, final_warm=warm)
        rows = list(report.rows.values())
        summaries = {}
        for mode in ("legacy", "final_cold", "final_warm"):
            values = [r[mode] for r in rows]
            lookups = sum(v["cache_lookups"] for v in values)
            summaries[mode] = {
                "queries": len(values), "mean_union": mean(v["union"] for v in values),
                "stages": {stage: duration_stats([v[stage] for v in values if stage in v])
                           for stage in STAGES if any(stage in v for v in values)},
                "cache_lookups": lookups, "cache_hits": sum(v["cache_hits"] for v in values),
                "cache_hit_rate": sum(v["cache_hits"] for v in values) / lookups if lookups else None,
            }
        cache_files = list((settings.indexes / "cuelens-redetect").glob("*.json"))
        report.finish(status="completed", sample_count=len(rows), summaries=summaries, same_candidates=True,
                      historical_candidate_recall=historical, historical_file=prior_file.name,
                      p95_note="small sample; descriptive only",
                      persistent_redetection_cache={"files": len(cache_files),
                                                    "bytes": sum(p.stat().st_size for p in cache_files)},
                      new_ann_index_bytes=0, extra_precompute="no full-gallery feature extraction", grounder_load_ms=load_ms,
                      errors=sorted(errors), grounder_load_error=grounder_load_error)
