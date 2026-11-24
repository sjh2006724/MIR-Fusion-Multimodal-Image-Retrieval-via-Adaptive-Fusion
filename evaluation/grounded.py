"""Collect real constraint traces, freeze annotation pools and score human judgments."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import combinations, permutations
from math import log2
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import faiss

from atlas.structure import load_atlas
from config import Settings
from constraints.compiler import ALIASES, COLORS, compile_query
from constraints.grounder import GroundingDino
from constraints.verifier import EXCLUDE_MIN, OBJECT_MIN, score_terms
from evaluation.annotations import constraint_descriptions, read_judgments
from evaluation.diagnostics import evidence_groups
from evaluation.runs import Run, common_options, duration_stats, gallery_info, get_bundle
from models.blip_reranker import BlipReranker
from models.clip_encoder import ClipEncoder
from retrieval.adaptive import DEFAULT_COST, FAST, GROUND10, GROUND20, GROUNDED, SEMANTIC20, AdaptiveSearch, SearchRequest
from retrieval.bm25 import load_or_build_bm25
from retrieval.index_builder import BuildOptions, QueryOptions
from retrieval.index_manager import load_or_build
from retrieval.probe import run_probe
from retrieval.text_search import TextRetriever
from utils.cache import fingerprint
from utils.data_loader import fetch_images

SMOKE_CASES = {
    "validation": (
        ("object", "a dog and a person"), ("object", "a horse and a person"), ("object", "a person and a car"),
        ("attribute", "a red car"), ("attribute", "a white dog"), ("attribute", "a blue bicycle"),
        ("relation", "a dog right of a person"), ("relation", "a person above a bicycle"),
        ("relation", "a dog left of another dog"), ("negation", "a black dog without a person"),
        ("negation", "a bicycle without a car"), ("negation", "a horse without a person"),
    ),
    "test": (
        ("object", "a dog and a bicycle"), ("object", "a person and a bicycle"), ("object", "a dog and a ball"),
        ("attribute", "a black dog"), ("attribute", "a red bicycle"), ("attribute", "a white horse"),
        ("relation", "a dog left of a person"), ("relation", "a person right of a bicycle"),
        ("relation", "a white dog left of a black dog"), ("negation", "a dog without a person"),
        ("negation", "a person without a bicycle"), ("negation", "a black dog left of a bicycle without a person"),
    ),
}


def cases(bundle, profile, seed):
    import numpy as np

    split = bundle.manifest["split"]
    target = {"smoke": 12, "subset": 24, "full": 40 if split == "validation" else 80}[profile]
    queues = {kind: [] for kind in ("object", "attribute", "relation", "negation")}
    quota = target // len(queues) - 3
    seen = {query for definitions in SMOKE_CASES.values() for _, query in definitions}
    holdout = {"person", "dog", "bicycle", "horse"}
    for index in np.random.default_rng(seed).permutation(len(bundle.records)):
        if all(len(options) >= quota for options in queues.values()):
            break
        for caption in bundle.records[index].captions:
            mentions = list(dict.fromkeys(obj.type for obj in compile_query(caption).objects))
            if not mentions:
                continue
            subject = mentions[0]
            other = mentions[1] if len(mentions) > 1 else next(iter(sorted(holdout - {subject})))
            colors = tuple(c for c in COLORS if c in caption.casefold().split())
            guesses = {
                "object": f"a {subject} and a {other}",
                "attribute": f"a {colors[0]} {subject}" if colors else None,
                "relation": f"a {subject} {'left of' if int(index) % 2 else 'right of'} a {other}",
                "negation": f"a {subject} without a {other}",
            }
            for kind, text in guesses.items():
                if text and text not in seen and len(queues[kind]) < quota:
                    seen.add(text)
                    if int(fingerprint({"text": text}), 16) % 3 == (0 if split == "validation" else 1):
                        queues[kind].append(text)
    # The additional prompts are frozen design cases. Presence and relevance are left for human review.
    match = 0 if split == "validation" else 1
    for kind, generated in {
        "object": (f"a {a} and a {b}" for a, b in combinations(ALIASES, 2)),
        "attribute": (f"a {color} {obj}" for color in COLORS for obj in ALIASES),
        "relation": (f"a {a} above a {b}" for a, b in permutations(ALIASES, 2)),
        "negation": (f"a {a} without a {b}" for a, b in permutations(ALIASES, 2)),
    }.items():
        if len(queues[kind]) >= quota:
            continue
        for text in generated:
            if text not in seen and int(fingerprint({"text": text}), 16) % 3 == match:
                queues[kind].append(text)
                if len(queues[kind]) == quota:
                    break
    definitions = list(SMOKE_CASES[split])
    while len(definitions) < target and any(queues.values()):
        for kind, queue in queues.items():
            if queue and len(definitions) < target:
                definitions.append((kind, queue.pop(0)))
    return [{"id": f"{split}-{i:03}", "type": kind, "query": text} for i, (kind, text) in enumerate(definitions, 1)]


def save_queue(path, rows):
    columns = ["query_id", "query", "type", "image_id", "constraint_ids", "grade", "constraint_states", "notes"]
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8-sig", newline="", delete=False) as stream:
        stage = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)


def collect(settings, args):
    import torch

    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    bundle = get_bundle(settings, args.split)
    atlas = load_atlas(settings.indexes, bundle)
    if atlas is None:
        raise FileNotFoundError("Grounded diagnostics need an atlas for the selected gallery")
    frozen = cases(bundle, args.profile, args.seed)
    costs = DEFAULT_COST | {GROUND10: args.ground_cost[0], GROUND20: args.ground_cost[1]}
    config = {"protocol": "demo-human-full", "gallery": gallery_info(bundle), "profile": args.profile,
              "seed": args.seed, "cases": frozen, "device": settings.device, "cache": args.cache,
              "judgment_pool_depth": 10, "blip": not args.no_blip, "budget_ms": args.budget,
              "estimated_cost_ms": costs, "queue_only": args.queue_only}
    grounder = GroundingDino(settings)
    threshold = EXCLUDE_MIN
    if args.calibration:
        artifact = json.loads(args.calibration.read_text(encoding="utf-8"))
        threshold = artifact.get("selected_threshold")
        if (artifact.get("kind") != "ground-calibration" or artifact["config"]["split"] != "validation"
                or artifact["config"]["model"] != grounder.identity or artifact["config"]["detector_device"] != grounder.device
                or threshold is None or not OBJECT_MIN <= threshold <= 1):
            raise ValueError("Calibration is unselected or incompatible with this detector")
        config |= {"calibration_run": artifact["run_id"], "exclusion_threshold": threshold}
    with Run(settings.results, "grounded", config, args.output, args.resume) as run:
        blip = None if args.no_blip else lru_cache(maxsize=1)(lambda: BlipReranker(settings))
        pending = [case for case in frozen if case["id"] not in run.rows]
        if pending:
            build = BuildOptions("Flat")
            clip = ClipEncoder(settings)
            clip.texts(["a photo"])
            retriever = TextRetriever(bundle.records, clip, load_or_build(settings.indexes, bundle, build), build,
                                      QueryOptions(), load_or_build_bm25(settings.indexes, bundle))
            search = AdaptiveSearch(bundle, retriever, lambda records: fetch_images(settings.data, records), atlas,
                                    blip, lambda: grounder, costs=costs, use_ground_cache=args.cache, exclusion_threshold=threshold)
        for case in pending:
            mode = "Fast" if args.queue_only else "Grounded" if case["type"] == "object" else "Adaptive"
            request = SearchRequest(case["query"], bundle.manifest["key"], mode=mode, budget=args.budget)
            prepared = search.prepare(request)
            result = search.dispatch(prepared)
            baseline = [item["image_id"] for item in result.trace["baseline"]]
            dense = [bundle.records[row].id for row, _ in prepared.probe.dense[:10]]
            semantic = search.execute(prepared, SEMANTIC20) if blip else None
            methods = {"F": baseline, "CLIP": dense}
            if not args.queue_only:
                methods["Rerank+rewrite"] = [item["image_id"] for item in result.items]
            if semantic and semantic.trace["applied_action"] != FAST:
                methods["S20"] = [item["image_id"] for item in semantic.items]
            if result.trace["positive_only_candidates"]:
                methods["Rewrite-only"] = result.trace["positive_only_candidates"][:10]
            elif args.queue_only and prepared.spec.positive_query:
                expansion = run_probe(retriever, prepared.spec.positive_query)
                methods["Rewrite-only"] = [bundle.records[hit.row].id for hit in expansion.hits[:10]]
            controlled = None
            if result.trace["applied_action"] in GROUNDED:
                controlled = (search.execute(prepared, result.trace["applied_action"], allow_rewrite=False)
                              if result.trace["positive_only_candidates"] else result)
                if controlled.trace["applied_action"] in GROUNDED:
                    methods["Grounded/same-pool"] = [item["image_id"] for item in controlled.items]
            print(f"{case['id']}: {result.trace['chosen_action']} -> {result.trace['applied_action']} · {result.timing['total_ms']:.1f} ms", flush=True)
            run.add(case["id"], query=case["query"], query_type=case["type"], result=asdict(result),
                    methods=methods, semantic_status=semantic.status if semantic else "skipped",
                    semantic_fallback=semantic.trace["fallback"] if semantic else None,
                    semantic_timing=semantic.timing if semantic else None,
                    controlled_evaluated=controlled.trace["evaluation_candidates"] if controlled else [],
                    pool=sorted({image for ranking in methods.values() for image in ranking}
                                | set(result.trace["evaluation_candidates"])
                                | set(controlled.trace["evaluation_candidates"] if controlled else [])))
        queue = []
        for row in run.rows.values():
            identities = list(constraint_descriptions(row["query"]))
            queue.extend({"query_id": row["id"], "query": row["query"], "type": row["query_type"],
                          "image_id": image, "constraint_ids": json.dumps(identities), "grade": "", "constraint_states": "", "notes": ""}
                         for image in row["pool"])
        path = run.output.with_name(run.output.stem + ".annotation_queue.csv")
        save_queue(path, queue)
        rows = list(run.rows.values())
        timed = [r["result"]["timing"]["total_ms"] - r["result"]["timing"].get("ground_model_loading_ms", 0.)
                 for r in rows if r["result"]["trace"]["stages"]["grounding"] == "completed"
                 and not r["result"]["trace"]["ground_cache_hits"]]
        per_action = {action: duration_stats([r["result"]["timing"]["total_ms"] - r["result"]["timing"].get("ground_model_loading_ms", 0.)
                                             for r in rows if r["result"]["trace"]["applied_action"] == action
                                             and not r["result"]["trace"]["ground_cache_hits"]])
                      for action in {r["result"]["trace"]["applied_action"] for r in rows}}
        run.finish(sample_count=len(rows), failure_count=sum(r["result"]["status"] == "fallback" for r in rows),
                   query_types=dict(Counter(r["query_type"] for r in rows)), detector=grounder.identity, device=grounder.device,
                   judgments_status="pending_human", annotation_queue=path.name, annotation_pairs=len(queue),
                   observed_actions=dict(Counter(r["result"]["trace"]["applied_action"] for r in rows)),
                   community_diagnostics=evidence_groups(rows), uncached_warm_timing=duration_stats(timed), per_action_timing=per_action,
                   timing_boundary="live CLIP, Parquet byte reads, image decode, DINO inference, verification and rerank; cold DINO recorded separately; no rendering")


def read_rows(report_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    with report_path.with_name(report["per_query_file"]).open(encoding="utf-8") as stream:
        return report, [json.loads(line) for line in stream]


def ablation_rankings(result):
    trace = result["trace"]
    candidates = {item["image_id"]: item for item in trace["evidence_candidates"]}
    ordered = [candidates[identity] for identity in trace["evaluation_candidates"] if identity in candidates]
    if not ordered:
        return {}
    rankings = {
        "Grounded/no violation penalty": [item["image_id"] for item in sorted(
            ordered, key=lambda item: -item["score_terms"]["global"] - item["score_terms"]["satisfied"])][:10],
    }
    for omitted in ("attribute", "relation", "exclusion"):
        if not any(evidence["kind"] == omitted for item in ordered for evidence in item["evidence"]):
            continue

        def without_score(item):
            evidence = [hit for hit in item["evidence"] if hit["kind"] != omitted]
            return sum(score_terms(evidence, item["score_terms"]["global"] / .55).values())

        rankings[f"Grounded/no {omitted}"] = [item["image_id"] for item in sorted(
            ordered, key=lambda item: -without_score(item))][:10]
    return rankings


def evidence_agreement(traces, judgments):
    counts = {}
    for row in traces:
        for item in row["result"]["trace"]["evidence_candidates"]:
            labels = judgments.get((row["id"], item["image_id"]), {}).get("states", {})
            for evidence in item["evidence"]:
                human = labels.get(evidence["id"])
                if human in ("SATISFIED", "VIOLATED"):
                    counts.setdefault(evidence["kind"], Counter())[(human, evidence["state"])] += 1
    summary = {}
    for kind, entries in sorted(counts.items()):
        support = sum(entries.values())
        satisfied = sum(n for (human, _), n in entries.items() if human == "SATISFIED")
        violated = support - satisfied
        abstentions = sum(n for (_, predicted), n in entries.items() if predicted == "UNKNOWN")
        summary[kind] = {"support": support, "coverage": (support - abstentions) / support,
                         "false_violation_rate": entries["SATISFIED", "VIOLATED"] / satisfied if satisfied else None,
                         "violation_recall": entries["VIOLATED", "VIOLATED"] / violated if violated else None,
                         "confusion": {f"{human}/{predicted}": n for (human, predicted), n in sorted(entries.items())}}
    return summary


def evaluate_judgments(settings, args):
    source, traces = read_rows(args.trace_report)
    if source["kind"] != "grounded":
        raise ValueError("Expected a grounded trace report")
    pools = {row["id"]: set(row["pool"]) for row in traces}
    query_texts = {row["id"]: row["query"] for row in traces}
    allowed = {(identity, image) for identity, images in pools.items() for image in images}
    judgments = {}
    unmatched = 0
    for path in args.judgments:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            judgments, ignored = read_judgments(stream, query_texts, allowed, allow_unmatched=args.allow_unmatched, existing=judgments)
        unmatched += ignored
    if not judgments:
        raise ValueError("No human grades or constraint judgments found in the annotation files")
    config = {"source_run": source["run_id"], "seed": args.seed, "pool_scope": "frozen candidate pool",
              "judgments_hash": fingerprint({"rows": sorted((list(k), v) for k, v in judgments.items())})}
    with Run(settings.results, "constraints", config, args.output, args.resume) as run:
        for row in traces:
            identity = row["id"]
            if identity in run.rows:
                continue
            labeled = {image: judgments[(identity, image)] for image in row["pool"] if (identity, image) in judgments}
            grades = {image: label["grade"] for image, label in labeled.items() if label["grade"] is not None}
            ideal = sorted(grades.values(), reverse=True)

            def dcg(values):
                return sum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(values[:10]))

            methods = {}
            rankings = row["methods"] | ablation_rankings(row["result"])
            for name, ranking in rankings.items():
                top = ranking[:10]
                covered = sum(image in grades for image in top)
                metrics = {"judged_at_10": covered, "returned_at_10": len(top), "precision_5": None,
                           "precision_10": None, "ndcg_10": None, "violation_rate": None, "uncertain_rate": None,
                           "pool_hard_negative_pairwise_at_10": None, "pool_positive_coverage_at_10": None}
                for k in (5, 10):
                    if len(top) >= k and all(image in grades for image in top[:k]):
                        metrics[f"precision_{k}"] = sum(grades[image] > 0 for image in top[:k]) / k
                if len(grades) == len(row["pool"]) and dcg(ideal) > 0:
                    metrics["ndcg_10"] = dcg([grades[image] for image in top]) / dcg(ideal)
                    positives = [image for image, grade in grades.items() if grade > 0]
                    metrics["pool_positive_coverage_at_10"] = sum(image in top for image in positives) / len(positives)
                    ranks = {image: rank for rank, image in enumerate(top)}
                    pairs = [(ranks.get(positive, 10), ranks.get(negative, 10))
                             for positive, grade in grades.items() if grade == 2
                             for negative, judgment in grades.items() if judgment == 0]
                    if pairs:
                        metrics["pool_hard_negative_pairwise_at_10"] = mean(
                            1. if pos < neg else .5 if pos == neg else 0. for pos, neg in pairs)
                states = [state for image in top if image in labeled for state in labeled[image]["states"].values()]
                if states:
                    metrics["violation_rate"] = states.count("VIOLATED") / len(states)
                    metrics["uncertain_rate"] = states.count("UNKNOWN") / len(states)
                metrics["constraint_label_count"] = len(states)
                metrics["expected_constraint_labels"] = len(constraint_descriptions(row["query"])) * len(top)
                methods[name] = metrics
            run.add(identity, query_type=row["query_type"], pool_size=len(row["pool"]), judged_pool=len(grades), methods=methods)
        groups = {"overall": list(run.rows.values())}
        for kind in sorted({row["query_type"] for row in traces}):
            groups[kind] = [row for row in run.rows.values() if row["query_type"] == kind]
        summaries = {}
        for kind, rows in groups.items():
            summaries[kind] = {}
            for method in sorted({name for row in rows for name in row["methods"]}):
                method_rows = [row["methods"][method] for row in rows if method in row["methods"]]
                summary = {"queries": len(method_rows), "judged_at_10": sum(row["judged_at_10"] for row in method_rows),
                           "returned_at_10": sum(row["returned_at_10"] for row in method_rows)}
                total_states = sum(row["expected_constraint_labels"] for row in method_rows)
                summary["constraint_coverage"] = (sum(row["constraint_label_count"] for row in method_rows) / total_states
                                                  if total_states else None)
                for metric in ("precision_5", "precision_10", "ndcg_10", "violation_rate", "uncertain_rate",
                               "pool_hard_negative_pairwise_at_10", "pool_positive_coverage_at_10"):
                    observed = [row[metric] for row in method_rows if row[metric] is not None]
                    summary[metric] = mean(observed) if observed else None
                    summary[f"{metric}_support"] = len(observed)
                summaries[kind][method] = summary
        graded = sum(label["grade"] is not None for label in judgments.values())
        run.finish(sample_count=len(traces), failure_count=0, judged_pairs=len(judgments), summaries=summaries,
                   graded_pairs=graded, unmatched_judgment_rows=unmatched, coverage=graded / len(allowed),
                   evidence_agreement=evidence_agreement(traces, judgments),
                   timing_boundary="offline human judgments; no online latency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ground = commands.add_parser("eval-grounding")
    ground.add_argument("--split", choices=tuple(SMOKE_CASES), default="test")
    ground.add_argument("--budget", type=float, default=11500.)
    ground.add_argument("--ground-cost", type=float, nargs=2, default=[DEFAULT_COST[GROUND10], DEFAULT_COST[GROUND20]])
    ground.add_argument("--cache", action="store_true")
    ground.add_argument("--calibration", type=Path, help="validation-only exclusion threshold artifact")
    ground.add_argument("--no-blip", action="store_true")
    ground.add_argument("--queue-only", action="store_true", help="freeze F/CLIP/BLIP/rewrite candidates for blind judgments")
    score = commands.add_parser("eval-constraints")
    score.add_argument("--trace-report", type=Path, required=True)
    score.add_argument("--judgments", type=Path, nargs="+", required=True)
    score.add_argument("--allow-unmatched", action="store_true", help="count and skip labeled pairs outside the selected pool")
    for command in (ground, score):
        common_options(command)
    args = parser.parse_args()
    settings = Settings.from_env()
    settings = replace(settings, device=args.device) if args.device else settings
    try:
        (collect if args.command == "eval-grounding" else evaluate_judgments)(settings, args)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Grounding evaluation failed. {exc}\n")


if __name__ == "__main__":
    main()
