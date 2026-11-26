"""Run the native Qwen baseline on the previously sealed Phase 5 protocol."""

import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

from config import ROOT, Settings
from cuelens.features import crop
from cuelens.gallery import Gallery
from cuelens.opt_experiments import jsonl
from cuelens.phase5.attribute_ranking import ALM, CAPTION, FIXED, IMAGE, OLD, TEXT
from cuelens.phase5.evaluate import averages, branch, cluster_interval, digest, measures
from cuelens.phase5.final import paired, validated
from cuelens.phase5.human import export_review
from cuelens.phase5.multimodal import MODEL, MODES, REVISION, Reranker, WEIGHT_BYTES, pair_messages
from evaluation.runs import Run, atomic_json, duration_stats, now
from utils.cache import read_json
from utils.data_loader import decode_image

VERSION = "qwen-native-phase5-v1"
WEIGHT_SHA256 = "466ec01961061e9d7f804b4fb1625fb6f406106cd1567e026096d4736fa9d5b9"
MODE_NAMES = {mode: f"Qwen-{mode}" for mode in MODES}
BASELINES = (TEXT, IMAGE, CAPTION, FIXED, OLD, ALM)
BATCH = 4
RESOLUTION = 448
THREADS = 4
DEV_QUERY_LIMIT = 8
GATE = {"max_peak_bytes": 10 * 2**30, "max_dev_p95_ms_per_query_mode": 8000, "max_estimated_test_seconds": 600}
ASSETS = ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
          "chat_template.jinja", "special_tokens_map.json", "added_tokens.json", "merges.txt", "vocab.json")


def verify_snapshot(folder):
    model = folder / "model.safetensors"
    if model.stat().st_size != WEIGHT_BYTES:
        raise ValueError("Wrong checkpoint length")
    with model.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != WEIGHT_SHA256:
        raise ValueError("Wrong checkpoint SHA-256")
    files = {"model.safetensors": actual}
    for name in ASSETS:
        saved = folder / ".cache/huggingface/download" / f"{name}.metadata"
        if saved.read_text(encoding="utf8").splitlines()[0] != REVISION:
            raise ValueError(f"Local Hugging Face revision metadata differs for {name}")
        files[name] = digest(folder / name)
    return files


def case_order(queries, ids):
    by_id = {q["id"]: q for q in queries}
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate query ID in the frozen order")
    return [by_id[qid] for qid in ids]


class ImageInput:
    def __init__(self, gallery):
        self.gallery = gallery
        self.photos = {p.id: p for p in gallery.photos}
        self.images = {}

    def image(self, image_id):
        if image_id not in self.images:
            self.images[image_id] = decode_image(self.gallery.raw(self.photos[image_id]))
        return self.images[image_id]

    def inputs(self, query, candidates):
        ref = crop(self.image(query["reference_id"]), tuple(query["bbox"]))
        return ref, [self.image(i) for i in candidates]


def data_for(settings, source):
    return Gallery.load(settings.indexes / "cuelens" / source["gallery"], None)


def model_profile(model):
    torch = model.torch
    import transformers

    return {"id": MODEL, "revision": REVISION, "device": model.device,
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": str(model.model.dtype), "attention": "sdpa", "max_input_image_side": model.size,
            "threads": THREADS, "batch": BATCH, "load_ms": model.loading_ms}


def smoke(settings, primary, target, path):
    output = target / "smoke.json"
    if output.is_file():
        return read_json(output)
    files = verify_snapshot(path)
    gallery = data_for(settings, primary["splits"]["dev"])
    data = ImageInput(gallery)
    case = primary["splits"]["dev"]["queries"][0]
    ref, candidates = data.inputs(case, case["candidate_ids"][:BATCH])
    model = Reranker(path, "cuda", RESOLUTION)
    profile = model_profile(model)
    profile["load_peak_bytes"] = model.torch.cuda.max_memory_allocated()
    single, single_perf = model.scores("TV", case["target_text"], case["facet"], ref, candidates[:1], 1)
    rows = {}
    for mode in ("TV", "T", "V"):
        values, performance = model.scores(mode, case["target_text"], case["facet"], ref, candidates, BATCH)
        if len(set(values)) < 2 or not all(map(math.isfinite, values)):
            raise ValueError(f"Invalid smoke scores for {mode}")
        rows[mode] = {"scores": values, "profile": performance}
    drift = abs(single[0] - rows["TV"]["scores"][0])
    if not math.isfinite(single[0]) or drift > .10:
        raise ValueError(f"Single/padded batch score drift is {drift}")
    result = {"status": "completed", "model": profile, "model_dir": path.relative_to(ROOT).as_posix(),
              "assets_sha256": files, "query_id": case["id"], "candidate_ids": case["candidate_ids"][:BATCH],
              "single_tv": {"scores": single, "profile": single_perf}, "batch_modes": rows, "score_drift": drift}
    atomic_json(output, result)
    print("Qwen smoke completed:", profile["load_ms"], rows["TV"]["profile"], flush=True)
    return result


def load_model(target, path):
    proof = read_json(target / "smoke.json")
    if verify_snapshot(path) != proof["assets_sha256"]:
        raise ValueError("Qwen files changed since smoke")
    return Reranker(path, "cuda", RESOLUTION)


def score_case(model, case, ids, ref, images, modes):
    output = {}
    for mode in modes:
        scores, profile = model.scores(mode, case["target_text"], case["facet"], ref, images, BATCH)
        if len(scores) != len(ids) or not all(map(math.isfinite, scores)):
            raise ValueError(f"Invalid Qwen scores for {case['id']} in mode {mode}")
        ranked = sorted(zip(ids, scores, strict=True), key=lambda item: (-item[1], item[0]))
        output[MODE_NAMES[mode]] = {"rankings": [
            {"image_id": iid, "score": score} for iid, score in ranked], "profile": profile}
    return output


def measurements(rows, labels):
    evaluated = []
    for row in rows:
        judgments = labels[row["id"]]["judgments"]
        metric = {}
        for method, item in row["modes"].items():
            hits = item["rankings"]
            if {h["image_id"] for h in hits} != set(judgments) or len(hits) != len(judgments):
                raise ValueError(f"Incomplete or different candidate set: {row['id']} {method}")
            metric[method] = measures(hits, judgments)
        evaluated.append({"id": row["id"], "metrics": metric})
    return evaluated


def profiles(rows):
    result = {}
    for name in MODE_NAMES.values():
        samples = [r["modes"][name]["profile"] for r in rows if name in r["modes"]]
        if samples:
            result[name] = {"queries": len(samples), "pairs": sum(s["pairs"] for s in samples),
                            "query_latency": duration_stats([s["ms"] for s in samples]),
                            "peak_bytes": max(s["peak_bytes"] for s in samples), "failed_pairs": 0}
    return result


def score_fixed(data, model, cases, use_modes, run):
    if not cases:
        raise ValueError("Empty comparison")
    # CUDA initialization and first processor invocation stay outside fixed-pool timings.
    case = cases[0]
    ref, images = data.inputs(case, case["candidate_ids"][:1])
    model.scores("TV", case["target_text"], case["facet"], ref, images, 1)
    for case in cases:
        if case["id"] in run.rows:
            continue
        ids = case["candidate_ids"]
        reference, gallery = data.inputs(case, ids)
        results = score_case(model, case, ids, reference, gallery, use_modes(case))
        run.add(case["id"], query=case, modes=results)
        print(case["id"], ", ".join(f"{k}:{v['profile']['ms']:.0f}ms" for k, v in results.items()), flush=True)
    return list(run.rows.values())


def report_meta(out, target):
    return {"supplement": VERSION, "parent_frozen_sha256": digest(out / "frozen.json"),
            "model_smoke_sha256": digest(target / "smoke.json"), "mode_names": MODE_NAMES, "batch": BATCH,
            "max_input_side": RESOLUTION, "cpu_threads": THREADS}


def with_resume(output):
    return output.with_suffix(".checkpoint").is_file()


def dev(settings, primary, out, target, model_path, source):
    output = target / "dev.json"
    if output.is_file():
        return
    model = load_model(target, model_path)
    data = ImageInput(data_for(settings, primary["splits"]["dev"]))
    cases = primary["splits"]["dev"]["queries"][:DEV_QUERY_LIMIT]
    metadata = report_meta(out, target) | {"split": "dev", "query_ids": [q["id"] for q in cases], "resource_gate": GATE}
    with Run(target, "cuelens-phase5-qwen-dev", metadata, output, with_resume(output)) as run:
        rows = score_fixed(data, model, cases, lambda q: MODES, run)
        labels = read_json(source / "dev-qrels.json")["queries"]
        scored = measurements(rows, labels)
        timing = profiles(rows)
        peak = max(t["peak_bytes"] for t in timing.values())
        p95 = max(t["query_latency"]["p95_ms"] for t in timing.values())
        estimated_pairs = sum(len(q["candidate_ids"]) for q in primary["splits"]["test"]["queries"]) + 12 * 10 * 2
        estimated_seconds = estimated_pairs * p95 / min(len(q["candidate_ids"]) for q in cases) / 1000
        gate_pass = peak <= GATE["max_peak_bytes"] and p95 <= GATE["max_dev_p95_ms_per_query_mode"] and (
                estimated_seconds <= GATE["max_estimated_test_seconds"])
        run.finish(status="completed", sample_count=len(rows), summaries=averages(scored), per_query=scored,
                   timings=timing, resource_gate={"passed": gate_pass, "projected_seconds": estimated_seconds},
                   model=model_profile(model))
    print("Qwen dev gate:", gate_pass, "projected seconds", round(estimated_seconds, 1), flush=True)


def freeze(out, target, parent):
    output = target / "protocol.json"
    record = report_meta(out, target) | {
        "dev_sha256": digest(target / "dev.json"), "source_sha256": digest(Path(__file__)),
        "qwen_tv_ids": parent["scopes"]["primary"]["query_ids"],
        "modality_ids": parent["scopes"]["primary"]["qwen_modal_ids"],
        "efficiency_ids": parent["scopes"]["primary"]["efficiency_ids"],
        "review_ids": parent["scopes"]["primary"]["review_ids"],
        "shortlist": parent["shortlist"], "depth": parent["depth"],
        "qwen_prompt_templates": {mode: pair_messages(mode, "[target]", "pattern", "[reference]", "[candidate]")[0]
                                  for mode in MODES},
        "scope": "Supplemental baseline on the already reported Phase 5 test; no test data used to select Qwen settings",
        "original_e1_sha256": digest(out / "e1-test-primary.json"),
        "original_e1_rows_sha256": digest(out / "e1-test-primary.jsonl"),
        "original_e3_sha256": digest(out / "e3-test.json"),
        "original_e3_rows_sha256": digest(out / "e3-test.jsonl"),
    }
    if output.is_file():
        saved = read_json(output)
        if record != {k: v for k, v in saved.items() if k != "created_at"}:
            raise ValueError("Supplemental protocol no longer matches the sealed inputs")
        return saved
    if not read_json(target / "dev.json")["resource_gate"]["passed"]:
        raise ValueError("Qwen dev resource gate failed")
    record["created_at"] = now()
    atomic_json(output, record)
    return record


def comparison(qwen_rows, original_rows, data, config):
    query_data = {q["id"]: q for q in data}
    existing = {r["id"]: r for r in original_rows}
    by_query = []
    for result in qwen_rows:
        qid = result["id"]
        base = existing[qid]
        kept = {name: base["metrics"][name] for name in BASELINES if name in base["metrics"]}
        by_query.append({"id": qid, "metrics": kept | result["metrics"]})
    subset = [q for q in by_query if q["id"] in config["modality_ids"]]
    difference = {}
    for m in (TEXT, CAPTION, FIXED, ALM, MODE_NAMES["T"], MODE_NAMES["V"]):
        selected = [r for r in by_query if m in r["metrics"] and
                    r["metrics"][m]["ndcg3"] is not None and r["metrics"][MODE_NAMES["TV"]]["ndcg3"] is not None]
        delta = [r["metrics"][MODE_NAMES["TV"]]["ndcg3"] - r["metrics"][m]["ndcg3"] for r in selected]
        if delta:
            difference[m] = {"count": len(delta), "mean_delta_qwen_tv": mean(delta),
                             "wins": sum(d > 1e-9 for d in delta), "ties": sum(abs(d) <= 1e-9 for d in delta),
                             "losses": sum(d < -1e-9 for d in delta),
                             "bootstrap95_group": cluster_interval(delta, [query_data[r["id"]]["reference_id"] for r in selected])}
    whole = averages(by_query)
    return ({m: v for m, v in whole.items() if m not in (MODE_NAMES["T"], MODE_NAMES["V"])},
            averages(subset), difference)


def test(settings, out, target, primary, source, config, model_path):
    output = target / "e1-test-primary.json"
    if output.is_file():
        return
    model = load_model(target, model_path)
    data = ImageInput(data_for(settings, primary["splits"]["test"]))
    cases = case_order(primary["splits"]["test"]["queries"], config["qwen_tv_ids"])
    subset_ids = set(config["modality_ids"])
    source_rows = jsonl(out / "e1-test-primary.jsonl")
    original = {row["id"]: row for row in source_rows}
    metadata = report_meta(out, target) | {"split": "fixed Phase 5 test pool supplemental baseline",
                "protocol_sha256": digest(target / "protocol.json"), "queries": len(cases),
                "candidates": sum(len(q["candidate_ids"]) for q in cases), "modal_subset_ids": config["modality_ids"]}
    for case in cases:
        if set(case["candidate_ids"]) != {h["image_id"] for h in original[case["id"]]["rankings"][ALM]}:
            raise ValueError("Candidate set differs from the original ALM comparison")
    raw_output = target / "qwen-scores-test.json"
    if not raw_output.is_file():
        with Run(target, "cuelens-phase5-qwen-scores", metadata, raw_output, with_resume(raw_output)) as run:
            rows = score_fixed(data, model, cases, lambda q: MODES if q["id"] in subset_ids else ("TV",), run)
            run.finish(status="completed", sample_count=len(rows), timings=profiles(rows))
    rows = jsonl(raw_output.with_suffix(".jsonl"))
    labels = read_json(source / "test-qrels.json")["queries"]
    scored = measurements(rows, labels)
    full, subset, differences = comparison(scored, source_rows, cases, config)
    with Run(target, "cuelens-phase5-qwen-e1", metadata, output, with_resume(output)) as run:
        for row, qresult in zip(rows, scored, strict=True):
            qid = row["id"]
            if qid in run.rows:
                continue
            base = original[qid]
            inherited_top3 = {m: [{k: h[k] for k in ("image_id", "score")} for h in hits[:3]]
                              for m, hits in base["rankings"].items() if m in BASELINES}
            run.add(qid, query=row["query"], metrics=base["metrics"] | qresult["metrics"],
                    rankings=inherited_top3 | {m: x["rankings"] for m, x in row["modes"].items()},
                    inference={m: x["profile"] for m, x in row["modes"].items()})
        run.finish(status="completed", sample_count=len(rows), summaries=full, modality_subset=subset,
                   differences=differences, timings=profiles(rows), model=model_profile(model),
                   note="Base scores reproduced from the frozen E1 rows on these identical candidates; stored inherited rankings show top three.")
    print("Qwen final test", full.get(MODE_NAMES["TV"]), flush=True)


def efficiency(settings, out, target, primary, source, cfg, parent, model_path):
    output = target / "e3.json"
    if output.is_file():
        return
    model = load_model(target, model_path)
    desc = primary["splits"]["test"]
    engine = branch(settings, desc, out, parent["parameters"]["primary"]["config"]["resolution"],
                    algorithm="HNSW", persist=False)
    original = {r["id"]: r for r in jsonl(out / "e3-test.jsonl")}
    allowed = set(desc["ids"])
    labels = read_json(source / "test-qrels.json")["queries"]
    cases = case_order(desc["queries"], cfg["efficiency_ids"])
    model.torch.cuda.synchronize()
    first = cases[0]
    warm_ref, warm_imgs = ImageInput(engine.g).inputs(first, original[first["id"]]["warm"]["shortlist_ids"][:1])
    model.scores("TV", first["target_text"], first["facet"], warm_ref, warm_imgs, 1)
    metadata = report_meta(out, target) | {"query_ids": cfg["efficiency_ids"], "index": "HNSW",
                "shortlist": cfg["shortlist"], "depth": cfg["depth"], "model_loaded": True,
                "scope": "Qwen endpoint with current shared HNSW retrieval; model load separate; no output cache"}
    with Run(target, "cuelens-phase5-qwen-e3", metadata, output, with_resume(output)) as run:
        for case in cases:
            qid = case["id"]
            if qid in run.rows:
                continue
            engine._photos.clear()
            torch = model.torch
            torch.cuda.synchronize()
            start = perf_counter()
            query, image, _ = engine.query_input(case, allowed)
            vectors = engine.search.features(query, image)
            encoded = perf_counter()
            routes = engine.recall(query, vectors, allowed, cfg["depth"])
            shortlisted, union = engine.shortlist(routes, cfg["shortlist"])
            recall_end = perf_counter()
            get_id = lambda indices: [engine.g.photos[i].id for i in indices]
            ids = get_id(shortlisted)
            if ids != original[qid]["warm"]["shortlist_ids"]:
                raise ValueError("Live shortlist is different from the archived ALM and ACBR shortlist")
            ref = crop(image, query.box)
            images = [engine.read(i)[1] for i in shortlisted]
            prep_end = perf_counter()
            scores = score_case(model, case, ids, ref, images, ("TV",))[MODE_NAMES["TV"]]
            torch.cuda.synchronize()
            ended = perf_counter()
            positives = set(labels[qid]["known_positive_ids"])
            union_recall = len(positives & set(get_id(union))) / len(positives)
            shortlist_recall = len(positives & set(ids)) / len(positives)
            if abs(shortlist_recall - original[qid]["warm"]["shortlist_recall"]) > 1e-9:
                raise ValueError("Shortlist relevance denominator differed from the historical method")
            run.add(qid, shortlist_ids=ids, union_count=len(union), union_recall=union_recall,
                    shortlist_recall=shortlist_recall, feature_read_ms=(encoded - start) * 1000,
                    recall_ms=(recall_end - encoded) * 1000, image_prep_ms=(prep_end - recall_end) * 1000,
                    native_ms=scores["profile"]["ms"], total_ms=(ended - start) * 1000, **scores)
        rows = list(run.rows.values())
        timings = {column: duration_stats([r[column] for r in rows])
                   for column in ("feature_read_ms", "recall_ms", "image_prep_ms", "native_ms", "total_ms")}
        after = read_json(out / "e3-test.json")
        run.finish(status="completed", sample_count=len(rows), timings=timings,
                   model=model_profile(model), matched_shortlists=True,
                   peak_bytes=max(r["profile"]["peak_bytes"] for r in rows),
                   pairs=sum(r["profile"]["pairs"] for r in rows), failed_pairs=0,
                   union_recall=mean(r["union_recall"] for r in rows),
                   shortlist_recall=mean(r["shortlist_recall"] for r in rows),
                   prior_same_shortlist={k: v["times"]["total_ms"] for k, v in after["summaries"].items()})
    print("Qwen end-to-end:", timings["total_ms"], flush=True)


def fullscan_dev(settings, target, primary, source, model_path):
    output = target / "fullscan-dev.json"
    if output.is_file():
        return
    data = ImageInput(data_for(settings, primary["splits"]["dev"]))
    model = load_model(target, model_path)
    cases = primary["splits"]["dev"]["queries"][:3]
    rows = []
    for case in cases:
        ids = list(case["candidate_ids"])
        ids.extend(i for i in sorted(data.photos) if i not in {case["reference_id"], *case["candidate_ids"]})
        ids = ids[:30]
        ref, images = data.inputs(case, ids)
        scores = score_case(model, case, ids, ref, images, ("TV",))[MODE_NAMES["TV"]]
        rows.append({"id": case["id"], "pool_limit": len(ids), **scores})
    atomic_json(output, {"status": "completed", "scope": "three dev queries; same 30 document cap, no quality comparison",
                        "model": model_profile(model), "rows": rows,
                        "latency": duration_stats([r["profile"]["ms"] for r in rows])})


def main():
    import faiss
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "dev", "test", "efficiency", "all"))
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".model-cache/qwen3-vl-reranker-2b")
    opts = parser.parse_args()
    settings = Settings.from_env()
    out, sources, parent = validated(settings)
    source, primary = sources["primary"]
    target = out / "qwen-native"
    target.mkdir(exist_ok=True)
    torch.set_num_threads(THREADS)
    faiss.omp_set_num_threads(THREADS)
    model = opts.model_dir.resolve()
    if opts.stage in ("smoke", "all"):
        smoke(settings, primary, target, model)
    if opts.stage in ("dev", "all"):
        dev(settings, primary, out, target, model, source)
    if opts.stage in ("test", "efficiency", "all"):
        cfg = freeze(out, target, parent)
        if opts.stage == "all":
            fullscan_dev(settings, target, primary, source, model)
        if opts.stage in ("test", "all"):
            test(settings, out, target, primary, source, cfg, model)
            export_review(settings, target, sources, parent | {"qwen_status": "completed"})
        if opts.stage in ("efficiency", "all"):
            efficiency(settings, out, target, primary, source, cfg, parent, model)


if __name__ == "__main__":
    main()
