"""Flickr30K paired retrieval with explicit, isolated caption protocols."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import groupby
from time import perf_counter

import numpy as np

from config import CAPTIONS_PER_IMAGE, Settings
from evaluation.protocols import AUTO, IMAGE, KS, PROTOCOLS, check_splits, corpus, paired_bootstrap, rank_metrics, rank_of
from evaluation.runs import Run, common_options, duration_stats, gallery_info, get_bundle, sample_rows
from models.blip_reranker import BlipReranker, blip_options
from models.captioner import Captioner, caption_source
from models.clip_encoder import ClipEncoder
from retrieval.index_builder import BuildOptions, QueryOptions
from retrieval.index_manager import load_or_build
from retrieval.probe import normalized_scores, prefix_rerank, run_probe
from retrieval.text_search import TextRetriever
from utils.data_loader import decode_image, fetch_images

DEPTHS = {"smoke": (20,), "subset": (20, 50, 100), "full": (20, 50, 100)}
LIMITS = {"smoke": 12, "subset": 50, "full": None}
WEIGHTS = (.25, .50, .75)


def generate_captions(settings, args):
    bundle = get_bundle(settings, args.split)
    limit = args.limit if args.limit is not None else {"smoke": 16, "subset": 200, "full": None}[args.profile]
    rows = sample_rows(len(bundle.records), limit, args.seed)
    config = {"gallery": gallery_info(bundle), "profile": args.profile, "seed": args.seed,
              "limit": limit, "source": caption_source(), "device": settings.device,
              "batch": args.batch, "max_new_tokens": 24, "num_beams": 1, "do_sample": False}
    with Run(settings.results, "captions", config, args.output, args.resume) as run:
        start = perf_counter()
        model = Captioner(settings)
        load_ms = (perf_counter() - start) * 1000
        selected = [bundle.records[row] for row in rows if bundle.records[row].id not in run.rows]
        for _, group in groupby(selected, key=lambda record: record.shard):
            records = list(group)
            raw = fetch_images(settings.data, records)
            for offset in range(0, len(records), args.batch):
                batch = records[offset:offset + args.batch]
                start = perf_counter()
                captions = model.generate([decode_image(raw.pop(record.id)) for record in batch])
                elapsed = (perf_counter() - start) * 1000
                for record, caption in zip(batch, captions, strict=True):
                    run.add(record.id, image_digest=record.digest, caption=caption, batch_share_ms=elapsed / len(batch))
                if offset // args.batch % 8 == 0:
                    print(f"Caption {args.split}: {len(run.rows)}/{len(rows)}", flush=True)
        run.finish(sample_count=len(rows), failure_count=0, device=model.device, model_loading_ms=load_ms,
                   timing_boundary="decode, preprocess, generate and transfer, divided by batch size")


def read_captions(path, bundle):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["kind"] != "captions" or report["config"]["gallery"] != gallery_info(bundle):
        raise ValueError(f"Caption report has a different gallery: {path}")
    with path.with_name(report["per_query_file"]).open(encoding="utf-8") as stream:
        rows = {row["id"]: row for line in stream if (row := json.loads(line))}
    if any(record.id not in rows or rows[record.id]["image_digest"] != record.digest for record in bundle.records):
        raise ValueError(f"Caption report lacks full verified coverage: {path}")
    return {key: row["caption"] for key, row in rows.items()}, report["run_id"]


def _evaluate_query(bundle, retriever, slot, row, args, depths, model, raw, weights, pair_scores=None):
    text = bundle.records[row].captions[slot]
    vector = bundle.texts[row * CAPTIONS_PER_IMAGE + slot][None, :] if args.cached_vectors else None
    began = perf_counter()
    probe = run_probe(retriever, text, vector=vector, dense_limit=len(bundle.records))
    shared_ms = (perf_counter() - began) * 1000
    dense = [i for i, _ in probe.dense]
    sparse = [i for i, _ in probe.sparse]
    hybrid = [hit.row for hit in probe.hits]
    seen = set(hybrid)
    rankings = {"CLIP": dense}
    if retriever.bm25 is not None:
        rankings |= {"BM25": sparse, "Hybrid": hybrid + [i for i in dense if i not in seen]}
    dense_ms = sum(probe.timing.get(stage, 0) for stage in ("clip_encode_ms", "faiss_ms"))
    costs = {"CLIP": dense_ms}
    if retriever.bm25 is not None:
        costs |= {"BM25": probe.timing["bm25_ms"], "Hybrid": shared_ms}
    details, ceilings = {}, {}
    for branch in ("CLIP", "Hybrid"):
        if branch not in rankings:
            continue
        base = rankings[branch]
        for depth in depths:
            prefix = base[:depth]
            ceilings[f"{branch}@{depth}"] = row in prefix
            if model is None and pair_scores is None:
                continue
            name = f"{branch}+BLIP@{depth}"
            if pair_scores is None:
                began = perf_counter()
                load_started = perf_counter()
                images = [raw[bundle.records[candidate].id] for candidate in prefix]
                load_ms = (perf_counter() - load_started) * 1000
                scores, process, inference = model.score(text, images, args.batch)
                details[name] = {"image_lookup_ms": load_ms, "blip_preprocess_ms": process, "blip_inference_ms": inference}
                costs[name] = costs[branch] + (perf_counter() - began) * 1000
            else:
                scores = pair_scores[prefix]
                if not np.isfinite(scores).all():
                    raise ValueError(f"Incomplete offline pair scores for {bundle.records[row].id}#{slot}: {name}")
            rankings[name] = prefix_rerank(base, scores)
            if branch == "Hybrid":
                for weight in weights.get(depth, ()):
                    began = perf_counter()
                    base_scores = normalized_scores([hit.score for hit in probe.hits[:depth]])
                    fused = f"Hybrid+Fusion@{depth}/w={weight:.2f}"
                    rankings[fused] = prefix_rerank(base, weight * np.asarray(scores) + (1-weight) * base_scores)
                    if pair_scores is None:
                        costs[fused] = costs[name] + (perf_counter() - began) * 1000
    return {"image_id": bundle.records[row].id, "slot": slot, "query": text,
            "ranks": {name: rank_of(ranking, row) for name, ranking in rankings.items()},
            "top10": {name: [bundle.records[i].id for i in ranking[:10]] for name, ranking in rankings.items()},
            "candidate_coverage": ceilings, "end_to_end_ms": costs if pair_scores is None else {},
            "probe_ms": probe.timing if pair_scores is None else {}, "rerank_ms": details}


def summarize(rows, seed):
    rows = [row for row in rows if "ranks" in row]
    if not rows:
        return {"sample_count": 0, "methods": {}}
    names = rows[0]["ranks"]
    methods = {}
    for name in names:
        baseline = "Hybrid" if name.startswith("Hybrid+") else "CLIP"
        ranks = [row["ranks"][name] for row in rows]
        base = [row["ranks"][baseline] for row in rows]
        changes = {f"r{k}": {"wins": sum(0 < b <= k and not 0 < a <= k for a, b in zip(base, ranks)),
                              "losses": sum(0 < a <= k and not 0 < b <= k for a, b in zip(base, ranks))} for k in KS}
        timings = [row["end_to_end_ms"][name] for row in rows if name in row["end_to_end_ms"]]
        methods[name] = rank_metrics(ranks) | {"timing": duration_stats(timings),
            "baseline": baseline, "changes": changes,
            "paired_ci": paired_bootstrap(rows, name, baseline, seed) if name != baseline else {}}
    return {"sample_count": len(rows), "image_count": len({row["image_id"] for row in rows}), "methods": methods,
            "candidate_coverage": {name: sum(row["candidate_coverage"][name] for row in rows) / len(rows)
                                   for name in rows[0]["candidate_coverage"]}}


def select_fusion_weights(methods, depths):
    selected = {}
    for depth in depths:
        options = [weight for weight in WEIGHTS if f"Hybrid+Fusion@{depth}/w={weight:.2f}" in methods]
        if options:
            selected[depth] = max(options, key=lambda weight: (methods[f"Hybrid+Fusion@{depth}/w={weight:.2f}"]["mrr"], -weight))
    return selected


def evaluate(settings, args):
    import faiss
    import torch

    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    validation, test = [get_bundle(settings, name) for name in ("validation", "test")]
    check_splits(validation.records + test.records)
    if args.test_only and args.protocol != IMAGE:
        raise ValueError("Test-only evaluation is reserved for the fixed image-only protocol")
    bundles = (test,) if args.test_only else (validation, test)
    limit = args.limit if args.limit is not None else LIMITS[args.profile]
    slots = [args.slot] if args.slot is not None else ([0] if args.profile == "smoke" else list(range(5)))
    depths = args.depths or DEPTHS[args.profile]
    config = {"protocol": args.protocol, "profile": args.profile, "seed": args.seed, "limit_per_fold": limit,
              "galleries": [gallery_info(b) for b in bundles], "slots": slots, "depths": list(depths),
              "probe_depth": 100, "rrf_k0": 10, "threads": args.threads, "batch": args.batch,
              "blip": None if args.skip_blip else list(blip_options(settings)), "device": settings.device,
              "cached_vectors": args.cached_vectors}
    generated = {}
    if args.protocol == AUTO:
        if args.validation_captions is None or args.test_captions is None:
            raise ValueError("Auto protocol requires validation and test caption reports")
        config["caption_runs"] = {}
        for bundle, path in zip((validation, test), (args.validation_captions, args.test_captions), strict=True):
            split = bundle.manifest["split"]
            generated[split], config["caption_runs"][split] = read_captions(path, bundle)
    if not all(10 <= d <= 100 for d in depths):
        raise ValueError("Rerank depths must be in [10, 100]")
    with Run(settings.results, "base", config, args.output, args.resume) as run:
        load = {}
        began = perf_counter()
        encoder = None if args.cached_vectors else ClipEncoder(settings)
        if encoder:
            encoder.texts(["a photo"])
            load["clip_ms"] = (perf_counter() - began) * 1000
        model_error = None
        model = None
        if not args.skip_blip:
            began = perf_counter()
            try:
                model = BlipReranker(settings)
                load["blip_ms"] = (perf_counter() - began) * 1000
            except (RuntimeError, OSError, ImportError, ValueError) as exc:
                model_error = str(exc).splitlines()[0]
        if run.rows and any("ranks" in row for row in run.rows.values()):
            previous_blip = any("+BLIP" in method for row in run.rows.values() for method in row.get("ranks", {}))
            if previous_blip != bool(model):
                raise ValueError("BLIP availability changed since the checkpoint")
        summaries, exclusions, selected_weights = {}, {}, {}
        for bundle in bundles:
            split = bundle.manifest["split"]
            build = BuildOptions("Flat")
            index = load_or_build(settings.indexes, bundle, build)
            rows = sample_rows(len(bundle.records), limit, args.seed)
            began = perf_counter()
            raw = fetch_images(settings.data, bundle.records) if model else {}
            load[f"{split}_image_preload_ms"] = (perf_counter() - began) * 1000
            if model:
                model.score("a photo", [next(iter(raw.values()))], args.batch)
            exclusions[split] = []
            for slot in slots:
                bm25, stats = corpus(bundle.records, args.protocol, slot, generated.get(split))
                exclusions[split].append({"slot": slot} | stats)
                retriever = TextRetriever(bundle.records, encoder, index, build, QueryOptions(), bm25)
                for offset, row in enumerate(rows):
                    key = f"{bundle.records[row].id}#{slot}"
                    if key in run.rows:
                        continue
                    if offset % 100 == 0:
                        print(f"{split} fold {slot}: {offset}/{len(rows)}", flush=True)
                    try:
                        weights = ({depth: WEIGHTS for depth in depths} if split == "validation" else
                                   {depth: (weight,) for depth, weight in selected_weights.items()})
                        values = _evaluate_query(bundle, retriever, slot, row, args, depths, model, raw, weights)
                        run.add(key, split=split, **values)
                    except (OSError, RuntimeError, ValueError) as exc:
                        run.add(key, split=split, image_id=bundle.records[row].id, slot=slot,
                                error=str(exc).splitlines()[0])
            subset = [row for row in run.rows.values() if row["split"] == split]
            summaries[split] = summarize(subset, args.seed) | {"failure_count": sum("error" in row for row in subset)}
            if split == "validation" and model and args.protocol != IMAGE:
                selected_weights = select_fusion_weights(summaries[split]["methods"], depths)
        any_blip = any("+BLIP" in name for summary in summaries.values() for name in summary["methods"])
        run.finish(protocol=args.protocol, summaries=summaries, corpus=exclusions,
                   selected_fusion_weights={str(k): v for k, v in selected_weights.items()},
                   blip_status="measured" if any_blip else ("skipped" if args.skip_blip else "blocked"),
                   model_error=model_error, warmup_and_load=load, index=asdict(build),
                   device={"clip": encoder.device if encoder else "cached", "blip": model.device if model else None,
                           "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None},
                   timing_boundary="warm serial shared stages, preloaded Parquet bytes, image decode included in BLIP; full dense tail scored for paired ranks; render and cold load excluded")


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    captions = commands.add_parser("caption")
    captions.add_argument("--split", choices=("validation", "test", "all"), required=True)
    base = commands.add_parser("eval-base")
    base.add_argument("--protocol", choices=PROTOCOLS, required=True)
    base.add_argument("--threads", type=int, default=1)
    base.add_argument("--slot", type=int, choices=range(5))
    base.add_argument("--test-only", action="store_true", help="fixed image-only evaluation without validation reranking")
    base.add_argument("--depths", type=int, nargs="+")
    base.add_argument("--cached-vectors", action="store_true")
    base.add_argument("--skip-blip", action="store_true")
    base.add_argument("--validation-captions", type=Path)
    base.add_argument("--test-captions", type=Path)
    for command in (captions, base):
        common_options(command)
        command.add_argument("--limit", type=int)
        command.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.seed < 0 or args.batch < 1 or (args.limit is not None and args.limit < 1) or getattr(args, "threads", 1) < 1:
        parser.error("Seed, limits, batch and threads are out of range")
    settings = Settings.from_env()
    if args.device:
        settings = replace(settings, device=args.device)
    (generate_captions if args.command == "caption" else evaluate)(settings, args)


if __name__ == "__main__":
    main()
