"""Select an exclusion threshold on human-judged validation images only."""

import argparse
from collections import Counter
from pathlib import Path

from config import Settings
from constraints.compiler import QuerySpec
from constraints.grounder import detection_cache_path, detection_cache_spec, load_cached_boxes
from constraints.verifier import EXCLUDE_MIN, OBJECT_MIN, SATISFIED, VIOLATED
from evaluation.annotations import read_judgments
from evaluation.grounded import read_rows
from evaluation.runs import Run, get_bundle
from utils.cache import fingerprint

THRESHOLDS = (.35, .45, .50, .58, .65, .70, .75, .80, .85, .90)


def exclusion_threshold_metrics(samples, threshold):
    flagged = [row for row in samples if row["score"] >= threshold]
    tp = sum(row["human"] == VIOLATED for row in flagged)
    fp = len(flagged) - tp
    positive = sum(row["human"] == VIOLATED for row in samples)
    negative = len(samples) - positive
    return {"threshold": threshold, "flagged": len(flagged), "true_violations": tp, "false_violations": fp,
            "precision": tp / len(flagged) if flagged else None, "violation_recall": tp / positive if positive else None,
            "false_violation_rate": fp / negative if negative else None,
            "abstention": 1 - len(flagged) / len(samples) if samples else None,
            "human_violation_support": positive, "human_satisfied_support": negative}


def collect_exclusion_samples(root, records, report, traces, judgments):
    samples, unavailable = [], 0
    for row in traces:
        spec = QuerySpec.from_dict(row["result"]["trace"]["query_spec"])
        if not spec.excludes:
            continue
        for image in row["result"]["trace"]["evaluation_candidates"]:
            human = judgments.get((row["id"], image), {}).get("states", {})
            reviewed = [entry for entry in spec.excludes if human.get(entry.id) in (SATISFIED, VIOLATED)]
            if not reviewed:
                continue
            config = detection_cache_spec(records[image], spec.labels, report["detector"], report["device"])
            path = detection_cache_path(root, config)
            if not path.is_file():
                unavailable += len(reviewed)
                continue
            boxes = load_cached_boxes(path)
            for entry in reviewed:
                score = max((box.score for box in boxes if box.label == entry.type and box.score >= OBJECT_MIN), default=0.)
                samples.append({"query_id": row["id"], "image_id": image, "constraint_id": entry.id,
                                "score": score, "human": human[entry.id]})
    return samples, unavailable


def evaluate(settings, args):
    report, traces = read_rows(args.validation_report)
    if (report["kind"] != "grounded" or report["config"]["gallery"]["split"] != "validation"
            or not report["config"].get("cache") or report["config"].get("queue_only")):
        raise ValueError("Calibration requires the cached validation Grounded run")
    bundle = get_bundle(settings, "validation")
    if bundle.manifest["key"] != report["config"]["gallery"]["key"]:
        raise ValueError("The validation gallery differs from the trace report")
    queries = {row["id"]: row["query"] for row in traces}
    allowed = {(row["id"], image) for row in traces for image in row["pool"]}
    judgments = {}
    for path in args.judgments:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            judgments, _ = read_judgments(stream, queries, allowed, allow_unmatched=args.allow_unmatched, existing=judgments)
    records = {record.id: record for record in bundle.records}
    samples, missing = collect_exclusion_samples(settings.indexes / "grounding", records, report, traces, judgments)
    if not samples:
        raise ValueError("No human exclusion judgments have matching validation detections")
    support = Counter(row["human"] for row in samples)
    grid = [exclusion_threshold_metrics(samples, threshold) for threshold in THRESHOLDS]
    eligible = [point for point in grid if point["precision"] is not None and point["precision"] >= args.min_precision]
    chosen = (max(eligible, key=lambda point: (point["violation_recall"], point["precision"], point["threshold"]))
              if all(support[state] for state in (SATISFIED, VIOLATED)) and eligible else None)
    config = {"split": "validation", "source_run": report["run_id"], "model": report["detector"],
              "detector_device": report["device"], "min_precision": args.min_precision, "thresholds": list(THRESHOLDS),
              "judgment_digest": fingerprint({"samples": samples})}
    with Run(settings.results, "ground-calibration", config, args.output) as run:
        for row in samples:
            run.add(f"{row['query_id']}/{row['image_id']}/{row['constraint_id']}", **row)
        run.finish(sample_count=len(samples), missing_cached_judgments=missing, support=dict(support), grid=grid,
                   default_threshold=EXCLUDE_MIN, selected_threshold=chosen["threshold"] if chosen else None,
                   selected_metrics=chosen, status="selected" if chosen else "insufficient_evidence",
                   timing_boundary="Offline cache analysis with human validation judgments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, nargs="+", required=True)
    parser.add_argument("--allow-unmatched", action="store_true")
    parser.add_argument("--min-precision", type=float, default=.90)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.min_precision <= 1:
        parser.error("Precision must be between 0 and 1")
    try:
        evaluate(Settings.from_env(), args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Calibration failed. {exc}\n")


if __name__ == "__main__":
    main()
