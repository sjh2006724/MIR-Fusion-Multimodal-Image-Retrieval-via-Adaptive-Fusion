"""Collect action outcomes, fit image-disjoint policies and evaluate held-out routing."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from atlas.structure import STRUCTURE_FEATURES, load_atlas
from config import Settings
from constraints.compiler import compile_query
from evaluation.diagnostics import paired_groups
from evaluation.grounded import read_rows
from evaluation.protocols import IMAGE, check_splits, paired_bootstrap, rank_metrics, rank_of
from evaluation.runs import Run, common_options, duration_stats, gallery_info, get_bundle, sample_rows
from models.blip_reranker import BlipReranker, blip_options
from models.clip_encoder import ClipEncoder
from retrieval.adaptive import BASE_FEATURES, FAST, SEMANTIC, AdaptiveSearch, SearchRequest, decide, predicted_utilities
from retrieval.index_builder import BuildOptions, QueryOptions
from retrieval.index_manager import load_or_build
from retrieval.text_search import TextRetriever
from utils.data_loader import fetch_images

ACTIONS = (FAST, *SEMANTIC)
LIMITS = {"smoke": (12, 12, 12), "subset": (100, 40, 40), "full": (300, 100, 100)}
SPLITS = ("train", "validation", "test")
BUDGETS = (100, 800, 1600, 3000)


def collect(settings, args):
    import torch

    faiss.omp_set_num_threads(1)
    torch.set_num_threads(1)
    gpu_available = torch.cuda.is_available()
    if gpu_available:
        torch.cuda.reset_peak_memory_stats()
    bundle = get_bundle(settings, "all")
    check_splits(bundle.records)
    atlas = load_atlas(settings.indexes, bundle)
    if atlas is None:
        raise FileNotFoundError("Build the full-gallery Atlas before collecting routing outcomes")
    limits = LIMITS[args.profile]
    config = {"profile": args.profile, "gallery": gallery_info(bundle), "protocol": IMAGE, "seed": args.seed,
              "counts": dict(zip(SPLITS, limits, strict=True)), "atlas": {"k": atlas.k, "seed": atlas.seed,
              "method": atlas.community_method, "setting": "shared gallery, unsupervised transductive"},
              "device": settings.device, "models": list(blip_options(settings)), "actions": list(ACTIONS), "threads": 1,
              "query_slot": 0, "candidate_depth": 100, "blip_batch_size": 8}
    reused = {}
    if args.reuse_outcomes:
        prior, prior_rows = read_rows(args.reuse_outcomes)
        comparable = {key: value for key, value in config.items() if key not in ("counts", "profile")}
        if (prior["kind"] != "routing-outcomes" or any(prior["config"].get(key) != value for key, value in comparable.items())
                or prior["environment"]["packages"]["torch"] != torch.__version__
                or prior["device"]["GPU"] != (torch.cuda.get_device_name() if gpu_available else None)):
            raise ValueError("The prior run differs in gallery, policy inputs or measurement environment")
        reused = {row["id"]: row for row in prior_rows if valid(row)}
        config["reused_run"] = prior["run_id"]
    groups = {}
    for split, limit in zip(SPLITS, limits, strict=True):
        rows = [i for i, record in enumerate(bundle.records) if record.split == split]
        included = [row for row in rows if f"{bundle.records[row].id}#0" in reused]
        if len(included) > limit:
            raise ValueError("The prior run exceeds the requested split size")
        others = [row for row in rows if f"{bundle.records[row].id}#0" not in reused]
        groups[split] = sorted(included + [others[i] for i in sample_rows(len(others), limit - len(included), args.seed)])
    with Run(settings.results, "routing-outcomes", config, args.output, args.resume) as run:
        for key, row in reused.items():
            if key not in run.rows:
                run.add(key, measurement_run=config["reused_run"], **{k: v for k, v in row.items() if k not in ("id", "measurement_run")})
        build = BuildOptions("Flat")
        start = perf_counter()
        clip = ClipEncoder(settings)
        clip.texts(["a photo"])
        clip_load_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        blip = BlipReranker(settings)
        first = bundle.records[groups["train"][0]]
        blip.score("a photo", [fetch_images(settings.data, [first])[first.id]], 8)
        blip_load_ms = (perf_counter() - start) * 1000
        retriever = TextRetriever(bundle.records, clip, load_or_build(settings.indexes, bundle, build), build, QueryOptions())
        engine = AdaptiveSearch(bundle, retriever, lambda records: fetch_images(settings.data, records), atlas, lambda: blip)
        for split in SPLITS:
            for i, row in enumerate(groups[split]):
                target = bundle.records[row]
                key = target.id + "#0"
                if key in run.rows:
                    continue
                request = SearchRequest(target.captions[0], bundle.manifest["key"], top_k=100, protocol=IMAGE)
                prepared = engine.prepare(request)
                results = {action: engine.execute(prepared, action) for action in ACTIONS}
                outcomes = {}
                for action, result in results.items():
                    rank = rank_of([item["image_id"] for item in result.items], target.id)
                    outcomes[action] = {"rank": rank, "utility": 1 / rank if rank else 0.,
                                        "cost_ms": result.timing["total_ms"], "timing": result.timing,
                                        "applied_action": result.trace["applied_action"], "fallback": result.trace["fallback"],
                                        "processed_count": result.trace["candidate_counts"]["reranked"],
                                        "top10": [item["image_id"] for item in result.items[:10]]}
                run.add(key, split=split, image_id=target.id, query=target.captions[0], features=prepared.features,
                        target_community=int(atlas.community[row]), actions=outcomes)
                if i % 10 == 0:
                    print(f"Routing {split}: {i+1}/{len(groups[split])}", flush=True)
        rows = list(run.rows.values())
        run.finish(sample_count=len(rows), failure_count=sum(not valid(row) for row in rows),
                   reused_count=len(reused),
                   model_loading_and_warmup_ms={"CLIP": clip_load_ms, "BLIP": blip_load_ms},
                   device={"CLIP": clip.device, "BLIP": blip.device, "GPU": torch.cuda.get_device_name() if gpu_available else None},
                   torch_peak_allocated_bytes=torch.cuda.max_memory_allocated() if "cuda" in (clip.device, blip.device) else None,
                   action_timing={a: duration_stats([r["actions"][a]["cost_ms"] for r in rows]) for a in ACTIONS},
                   timing_boundary="live shared probe + Parquet candidate reads + GPU BLIP if selected; cold load and rendering excluded; ranks truncated at 100")


def valid(row):
    return all(outcome["applied_action"] == action for action, outcome in row["actions"].items())


def fit_linear(rows, features):
    x = np.asarray([[row["features"][key] for key in features] for row in rows])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    x = np.column_stack([np.ones(len(rows)), (x - mean) / scale])
    regularizer = np.diag([0.] + [8.] * len(features))
    y = np.asarray([[row["actions"][action]["utility"] for action in ACTIONS] for row in rows])
    weights = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    return {"features": list(features), "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": {action: weights[:, i].tolist() for i, action in enumerate(ACTIONS)}, "ridge_alpha": 8.}


def request_for(row, budget):
    return SearchRequest(row["query"], "offline-policy", budget=budget, protocol=IMAGE)


def action_for(row, budget, costs, policy=None, threshold=.48):
    request = request_for(row, budget)
    return decide(request, compile_query(request.query), row["features"], ACTIONS, costs, policy, threshold)[0]


def quality_cost(rows, allocation):
    entries = [row["actions"][action] for row, action in zip(rows, allocation, strict=True)]
    return float(np.mean([a["utility"] for a in entries])), float(np.mean([a["cost_ms"] for a in entries]))


def train(settings, args):
    source, rows = read_rows(args.outcomes)
    if source["kind"] != "routing-outcomes":
        raise ValueError("Expected action-outcome report")
    training = [row for row in rows if row["split"] == "train" and valid(row)]
    validation = [row for row in rows if row["split"] == "validation" and valid(row)]
    if len(training) < 8 or len(validation) < 8:
        raise ValueError("Too few valid image-level train or validation outcomes")
    if set(row["image_id"] for row in training) & set(row["image_id"] for row in validation):
        raise ValueError("Training and validation image IDs overlap")
    costs = {action: float(np.percentile([row["actions"][action]["cost_ms"] for row in training], 50)) for action in ACTIONS}
    models = {"Learned Base": fit_linear(training, BASE_FEATURES),
              "Learned Base+D": fit_linear(training, (*BASE_FEATURES, *STRUCTURE_FEATURES))}
    thresholds, policies = {}, {}
    config = {"outcomes": source["run_id"], "seed": args.seed, "protocol": source["config"]["protocol"],
              "gallery": source["config"]["gallery"]["key"], "atlas": source["config"]["atlas"], "budgets_ms": list(BUDGETS)}
    with Run(settings.results, "router-policy", config, args.output, args.resume) as run:
        for budget in BUDGETS:
            if str(budget) not in run.rows:
                trials = []
                for threshold in (.25, .40, .48, .60, .75, .90, 1.01):
                    allocation = [action_for(row, budget, costs, threshold=threshold) for row in validation]
                    quality, mean = quality_cost(validation, allocation)
                    trials.append((mean <= budget, quality, -mean, threshold))
                threshold = max(trials)[-1]
                fitted = {}
                for name, model in models.items():
                    trials = []
                    for penalty in (0., .01, .03, .06, .10, .20, .40, .80):
                        trial = model | {"lambda": penalty}
                        allocation = [action_for(row, budget, costs, policy=trial) for row in validation]
                        quality, mean = quality_cost(validation, allocation)
                        trials.append((mean <= budget, quality, -mean, penalty))
                    fitted[name] = model | {"lambda": max(trials)[-1]}
                run.add(str(budget), threshold=threshold, policies=fitted)
            thresholds[str(budget)] = run.rows[str(budget)]["threshold"]
            policies[str(budget)] = run.rows[str(budget)]["policies"]
        prediction = {name: {action: float(np.mean([(predicted_utilities(row["features"], model)[action]
                      - row["actions"][action]["utility"])**2 for row in validation])**.5) for action in ACTIONS}
                      for name, model in models.items()}
        run.finish(training_count=len(training), validation_count=len(validation), failure_count=len([r for r in rows if r["split"] != "test" and not valid(r)]),
                   estimated_cost_ms=costs, rules=thresholds, policies=policies, validation_utility_rmse=prediction,
                   timing_boundary="model tuning uses validation only; operational costs are training medians")


def evaluate(settings, args):
    source, rows = read_rows(args.outcomes)
    fit = json.loads(args.policy.read_text(encoding="utf-8"))
    if fit["kind"] != "router-policy" or fit["config"]["outcomes"] != source["run_id"]:
        raise ValueError("Policy and action outcomes do not match")
    test = [row for row in rows if row["split"] == "test" and valid(row)]
    if not test:
        raise ValueError("No valid test outcomes")
    if {row["image_id"] for row in test} & {row["image_id"] for row in rows if row["split"] != "test"}:
        raise ValueError("Test image IDs overlap training or validation")
    config = {"outcomes": source["run_id"], "policy": fit["run_id"], "seed": args.seed, "gallery": source["config"]["gallery"],
              "protocol": source["config"]["protocol"]}
    with Run(settings.results, "router-eval", config, args.output, args.resume) as run:
        for row in test:
            if row["id"] in run.rows:
                continue
            outcomes = row["actions"]

            def oracle(choices):
                return max(choices, key=lambda a: (outcomes[a]["utility"], -outcomes[a]["cost_ms"]))

            picked = {f"Fixed {action}": action for action in ACTIONS} | {"Oracle unbounded": oracle(ACTIONS)}
            for budget in BUDGETS:
                key = str(budget)
                costs = fit["estimated_cost_ms"]
                picked[f"Oracle/{key}"] = oracle([a for a in ACTIONS if outcomes[a]["cost_ms"] <= budget] or [FAST])
                picked[f"Rule/{key}"] = action_for(row, budget, costs, threshold=fit["rules"][key])
                for name, policy in fit["policies"][key].items():
                    picked[f"{name}/{key}"] = action_for(row, budget, costs, policy=policy)
            run.add(row["id"], image_id=row["image_id"], target_community=row["target_community"], features=row["features"],
                    actions=picked, ranks={name: outcomes[action]["rank"] for name, action in picked.items()},
                    cost_ms={name: outcomes[action]["cost_ms"] for name, action in picked.items()},
                    actual_candidate_counts={name: outcomes[action]["processed_count"] for name, action in picked.items()})
        values = list(run.rows.values())
        summaries = {}
        for name in values[0]["ranks"]:
            allocation = Counter(row["actions"][name] for row in values)
            summaries[name] = rank_metrics([row["ranks"][name] for row in values]) | {
                "timing": duration_stats([row["cost_ms"][name] for row in values]), "calls": dict(allocation),
                "candidates_processed": sum(row["actual_candidate_counts"][name] for row in values),
                "paired_vs_fast": paired_bootstrap(values, name, "Fixed F", args.seed) if name != "Fixed F" else {},
            }
        ablation = {str(budget): paired_bootstrap(values, f"Learned Base+D/{budget}", f"Learned Base/{budget}", args.seed)
                    for budget in BUDGETS}
        run.finish(sample_count=len(test), failure_count=sum(r["split"] == "test" and not valid(r) for r in rows),
                   methods=summaries, ablation=ablation, community_diagnostics=paired_groups(test, ACTIONS),
                   timing_boundary="offline policy replay of measured warm execution. No Grounded utility without human judgments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser("collect-routing")
    collect_parser.add_argument("--reuse-outcomes", type=Path, help="reuse compatible measured actions when increasing sample size")
    train_parser = commands.add_parser("train-router")
    eval_parser = commands.add_parser("eval-router")
    for command in (collect_parser, train_parser, eval_parser):
        common_options(command)
    for command in (train_parser, eval_parser):
        command.add_argument("--outcomes", type=Path, required=True)
    eval_parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    settings = Settings.from_env()
    settings = replace(settings, device=args.device) if args.device else settings
    {"collect-routing": collect, "train-router": train, "eval-router": evaluate}[args.command](settings, args)


if __name__ == "__main__":
    main()
