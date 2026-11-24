"""Score all five folds with shared BLIP evidence and separate per-protocol reports."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from config import CAPTIONS_PER_IMAGE, Settings
from constraints.grounder import model_identity
from evaluation.base_v2 import WEIGHTS, _evaluate_query, read_captions, select_fusion_weights, summarize
from evaluation.protocols import AUTO, HUMAN, IMAGE, PROTOCOLS, check_splits, corpus
from evaluation.runs import Run, gallery_info, get_bundle, sample_rows
from models.blip_offline import GroupedBlipScorer
from models.blip_reranker import BlipReranker, blip_options
from retrieval.index_builder import BuildOptions, QueryOptions
from retrieval.index_manager import load_or_build
from retrieval.probe import run_probe
from retrieval.text_search import TextRetriever
from utils.data_loader import fetch_images


def build_plan(settings, bundle, rows, depth, captions):
    index = load_or_build(settings.indexes, bundle, BuildOptions("Flat"))
    texts, queries, retrievers, exclusions = [], [], {}, {}
    planned = np.zeros((len(rows) * CAPTIONS_PER_IMAGE, len(bundle.records)), dtype=bool)
    for slot in range(CAPTIONS_PER_IMAGE):
        for protocol in PROTOCOLS:
            bm25, stats = corpus(bundle.records, protocol, slot, captions)
            retrievers[protocol, slot] = TextRetriever(bundle.records, None, index, BuildOptions("Flat"), QueryOptions(), bm25)
            exclusions[protocol, slot] = {"slot": slot} | stats
        for row in rows:
            text = bundle.records[row].captions[slot]
            position = len(texts)
            queries.append((slot, row))
            texts.append(text)
            vector = bundle.texts[row * CAPTIONS_PER_IMAGE + slot][None, :]
            for protocol in (HUMAN, AUTO):
                probe = run_probe(retrievers[protocol, slot], text, vector=vector, dense_limit=len(bundle.records))
                planned[position, [image for image, _ in probe.dense[:depth]]] = True
                planned[position, [hit.row for hit in probe.hits[:depth]]] = True
    return queries, texts, planned, retrievers, exclusions


def _completed(path, config):
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["config"] != config:
        raise ValueError(f"Existing report configuration differs: {path}")
    return report


def collect_scores(settings, path, bundle, planned, texts, queries, config, args, get_model):
    scores = np.full(planned.shape, np.nan, dtype=np.float32)
    by_id = {record.id: row for row, record in enumerate(bundle.records)}
    image_queries = {row: np.flatnonzero(planned[:, row]).tolist() for row in np.flatnonzero(planned.any(axis=0))}

    def restore(row):
        index = by_id[row["id"]]
        selected = image_queries[index]
        if row["queries"] != selected:
            raise ValueError(f"Offline candidate plan differs at {row['id']}")
        scores[selected, index] = row["scores"]

    if args.resume and (report := _completed(path, config)):
        with path.with_name(report["per_query_file"]).open(encoding="utf-8") as stream:
            for line in stream:
                restore(json.loads(line))
    else:
        with Run(settings.results, "blip-offline-scores", config, path, args.resume and path.with_suffix(".checkpoint").exists()) as run:
            for row in run.rows.values():
                restore(row)
            reranker = get_model()
            images = fetch_images(settings.data, [bundle.records[index] for index in image_queries])
            scorer = GroupedBlipScorer(reranker, texts)
            target_rows = sorted({row for _, row in queries if row in image_queries})
            parity_rows = [target_rows[i] for i in sample_rows(len(target_rows), 6, args.seed)]
            parity_ids = [bundle.records[row].id for row in parity_rows]
            paired = [next(i for i, (_, target) in enumerate(queries) if target == row) for row in parity_rows]
            indices = list(dict.fromkeys(paired + sample_rows(len(texts), 6, args.seed)))
            parity = scorer.parity(parity_ids, texts, indices, images, args.batch)
            print(f"{bundle.manifest['split']} BLIP parity: {parity}", flush=True)
            if parity["max_absolute_error"] > (.005 if reranker.device == "cuda" else .0001):
                raise RuntimeError("Cached scoring differs from the online BLIP forward")
            began = perf_counter()
            processed = 0
            for image, selected in image_queries.items():
                record = bundle.records[image]
                if record.id in run.rows:
                    continue
                values = scorer.score_image(images[record.id], selected, args.batch)
                scores[selected, image] = values
                run.add(record.id, queries=selected, scores=values)
                processed += len(values)
                if len(run.rows) % 20 == 0 or len(run.rows) == len(image_queries):
                    seconds = perf_counter() - began
                    print(f"{bundle.manifest['split']} {len(run.rows)}/{len(image_queries)} images · "
                          f"{processed / seconds:.1f} new pairs/s · {seconds:.0f}s", flush=True)
            if not np.isfinite(scores[planned]).all():
                raise ValueError("Incomplete offline candidate scores")
            run.finish(expected_pairs=int(planned.sum()), image_count=len(image_queries),
                       parity=parity, seconds=perf_counter() - began, newly_scored_pairs=processed,
                       device=reranker.device,
                       timing_boundary="Offline grouping shares vision and projected cross-attention tensors; not online latency")
    if not np.isfinite(scores[planned]).all():
        raise ValueError("Missing pairs after reloading score bank")
    return scores


def evaluate(args):
    import faiss
    import torch

    settings = Settings.from_env()
    if args.device:
        settings = replace(settings, device=args.device)
    faiss.omp_set_num_threads(1)
    torch.set_num_threads(1)
    validation, test = [get_bundle(settings, split) for split in ("validation", "test")]
    check_splits(validation.records + test.records)
    source, device = blip_options(settings)
    identity = model_identity(source, settings.model_cache, ("model.safetensors", "pytorch_model.bin"))
    bundles = []
    model = None

    def get_model():
        nonlocal model
        if model is None:
            model = BlipReranker(settings)
        return model

    for bundle, caption_path in zip((validation, test), (args.validation_captions, args.test_captions), strict=True):
        split = bundle.manifest["split"]
        generated, caption_run = read_captions(caption_path, bundle)
        gallery = gallery_info(bundle)
        rows = sample_rows(len(bundle.records), args.limit_per_fold, args.seed)
        queries, texts, planned, retrievers, exclusions = build_plan(settings, bundle, rows, max(args.depths), generated)
        config = {"gallery": gallery, "protocols": list(PROTOCOLS), "depth": max(args.depths), "vectors": "cached CLIP",
                  "caption_run": caption_run, "slots": list(range(CAPTIONS_PER_IMAGE)), "limit_per_fold": args.limit_per_fold,
                  "batch": args.batch, "seed": args.seed, "blip": [source, device], "model_identity": identity}
        print(f"{split} plan: {len(queries)} queries, {int(planned.sum())} distinct candidate pairs", flush=True)
        path = settings.results / f"{args.prefix}-{split}-pairs.json"
        scores = collect_scores(settings, path, bundle, planned, texts, queries, config, args, get_model)
        bundles.append((bundle, queries, retrievers, exclusions, scores, config))
    cached = SimpleNamespace(cached_vectors=True)
    for protocol in PROTOCOLS:
        path = settings.results / f"{args.prefix}-{protocol}.json"
        config = {"protocol": protocol, "seed": args.seed, "depths": list(args.depths), "probe_depth": 100, "rrf_k0": 10,
                  "galleries": [entry[-1]["gallery"] for entry in bundles], "blip": [source, device],
                  "source_pair_reports": [f"{args.prefix}-{split}-pairs.json" for split in ("validation", "test")],
                  "limit_per_fold": args.limit_per_fold, "model_identity": identity}
        if args.resume and _completed(path, config):
            continue
        with Run(settings.results, "base", config, path, args.resume and path.with_suffix(".checkpoint").exists()) as run:
            summaries, stats, selected = {}, {}, {}
            for bundle, queries, retrievers, exclusions, scores, _ in bundles:
                split = bundle.manifest["split"]
                stats[split] = [exclusions[protocol, slot] for slot in range(CAPTIONS_PER_IMAGE)]
                weights = ({depth: WEIGHTS for depth in args.depths} if split == "validation" else
                           {depth: (weight,) for depth, weight in selected.items()})
                for position, (slot, row) in enumerate(queries):
                    key = f"{bundle.records[row].id}#{slot}"
                    if key not in run.rows:
                        values = _evaluate_query(bundle, retrievers[protocol, slot], slot, row, cached, args.depths,
                                                 None, {}, weights, pair_scores=scores[position])
                        run.add(key, split=split, **values)
                summaries[split] = summarize([row for row in run.rows.values() if row["split"] == split], args.seed)
                summaries[split]["failure_count"] = 0
                if split == "validation" and protocol != IMAGE:
                    selected = select_fusion_weights(summaries[split]["methods"], args.depths)
            run.finish(protocol=protocol, summaries=summaries, corpus=stats, blip_status="measured",
                       selected_fusion_weights={str(k): v for k, v in selected.items()},
                       timing_boundary="Offline quality only with real grouped ITM scores. Use live v2-base reports for timing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--validation-captions", type=Path, required=True)
    parser.add_argument("--test-captions", type=Path, required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=(20, 50, 100))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-fold", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (Path(args.prefix).name != args.prefix or not args.prefix.startswith("v2-") or args.seed < 0
            or not all(10 <= depth <= 100 for depth in args.depths) or len(set(args.depths)) != len(args.depths)
            or args.batch < 1 or (args.limit_per_fold is not None and args.limit_per_fold < 1)):
        parser.error("Expected a v2- report prefix and valid depths, seed and limits")
    evaluate(args)


if __name__ == "__main__":
    main()
