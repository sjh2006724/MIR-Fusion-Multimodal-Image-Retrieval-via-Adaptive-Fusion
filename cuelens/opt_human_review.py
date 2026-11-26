"""Import CueLens primary review labels and verify eligibility for pooled evaluation."""

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from filelock import FileLock

from config import Settings
from cuelens.metrics import quality
from cuelens.opt_experiments import jsonl
from cuelens.opt_final import REVIEW_METHODS
from evaluation.runs import atomic_json, now
from utils.cache import read_json

MATCH_FIELDS = ("target_match", "attribute_match", "binding_match")
LABEL_FIELDS = (*MATCH_FIELDS, "relevance", "reviewer", "reason")
QUERY_FIELDS = ("facet", "target_text", "reference_crop", "reference_full")
CANDIDATE_FIELDS = ("candidate_image", "target_bbox")
METADATA = (*QUERY_FIELDS, *CANDIDATE_FIELDS)
GRADES = {"0": 0, "1": 1, "2": 2, "unknown": None}
K = 3


def csv_index(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"query_id", "image_id", *METADATA, *LABEL_FIELDS}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} 缺少复核列")
        rows = {}
        for record in reader:
            if None in record or any(v is None for v in record.values()):
                raise ValueError(f"{path.name} 第 {reader.line_num} 行列数错误")
            key = record["query_id"], record["image_id"]
            if not all(key) or key in rows:
                raise ValueError(f"{path.name} 第 {reader.line_num} 行 ID 缺失或重复")
            rows[key] = record
    return rows


def labels_from(submitted, queue):
    if submitted.keys() != queue.keys():
        missing = sorted(queue.keys() - submitted.keys())
        extra = sorted(submitted.keys() - queue.keys())
        raise ValueError(f"提交与完整初审队列不匹配。缺 {missing}，多 {extra}")
    output = defaultdict(dict)
    for (query, image), original in queue.items():
        revised = submitted[query, image]
        fields = (*METADATA, "reference_focus") if "reference_focus" in original else METADATA
        if any(original[f] != revised.get(f) for f in fields):
            raise ValueError(f"{query}/{image} 的复核题面与队列不同")
        record = {f: revised[f].strip() for f in LABEL_FIELDS}
        flags = tuple(record[f].casefold() for f in MATCH_FIELDS)
        grade = record["relevance"].casefold()
        if grade not in GRADES or not record["reviewer"] or any(f not in ("yes", "no", "unknown") for f in flags):
            raise ValueError(f"{query}/{image} 有缺失或非法的人工评分")
        if grade == "unknown" and not record["reason"]:
            raise ValueError(f"{query}/{image} 的 Unknown 缺少人工原因")
        if (grade in ("1", "2") and (flags[0] != "yes" or flags[2] != "yes")
                or grade == "2" and flags[1] != "yes"
                or grade == "0" and flags == ("yes", "yes", "yes")):
            raise ValueError(f"{query}/{image} 的联合相关度和人工条件不一致")
        output[query][image] = record | dict(zip(MATCH_FIELDS, flags, strict=True)) | {
            "grade": GRADES[grade],
            "hard_negative": "binding" if flags == ("yes", "yes", "no") and grade == "0" else None,
        }
    return output


def average(values):
    known = [v for v in values if v is not None]
    return mean(known) if known else None


def counts(labels):
    histogram = Counter(item["grade"] for item in labels)
    return {str(g): histogram[g] for g in (0, 1, 2)} | {"unknown": histogram[None]}


def collect_report(out, submission, queue_path):
    folder = out / "cuelens-opt-human-review"
    old_path = folder / "human_review_queue.csv"
    frozen_path = out / "cuelens-opt-frozen.json"
    proxy_path = out / "cuelens-opt-e1-test.json"
    proxy = read_json(proxy_path)
    ranking_path = out / proxy["per_query_file"]
    frozen = read_json(frozen_path)
    if proxy["config"]["parameters"] != frozen["parameters"]:
        raise ValueError("记录的三法排名与冻结参数不一致")
    rows = {row["id"]: row for row in jsonl(ranking_path)}
    old, queue = csv_index(old_path), csv_index(queue_path)
    manual = labels_from(csv_index(submission), queue)
    status = read_json(folder / "status.json")
    if len(queue) > 72 or len(manual) > 8 or len(queue) + status["max_secondary"] > 80:
        raise ValueError("人工初审规模超出已确定预算")
    by_query = {}
    for qid, reviewed in manual.items():
        any_image = next(iter(reviewed))
        metadata = queue[qid, any_image]
        row = rows.get(qid) if qid in frozen["review_ids"] else None
        entry = {
            "facet": metadata["facet"], "target_text": metadata["target_text"],
            "reference_focus": metadata.get("reference_focus", ""),
            "pairs": len(reviewed), "grade_counts": counts(reviewed.values()),
            "binding_negatives": sum(v["hard_negative"] == "binding" for v in reviewed.values()),
            "annotations": reviewed, "comparison": None,
        }
        by_query[qid] = entry
        if row is None:
            entry["comparison_exclusion"] = "no pre-review ranked pool for the revised query ID"
            continue
        method_hits = {m: row["rankings"][m][:K] for m in REVIEW_METHODS}
        unchanged = all((qid, im) in old and all(old[qid, im][f] == queue[qid, im][f] for f in METADATA)
                        for im in reviewed)
        expected = {h["image_id"] for hits in method_hits.values() for h in hits}
        if not unchanged or expected != set(reviewed):
            entry["comparison_exclusion"] = "reviewed material does not exactly match the frozen Top-3 union"
            continue
        entry["comparison"] = {}
        pool = {i: item | {"joint": {"yes": True, "no": False, "unknown": None}[item["binding_match"]]}
                for i, item in reviewed.items()}
        for method, hits in method_hits.items():
            scores = quality(hits, pool, K)
            ordered = [pool[h["image_id"]]["grade"] for h in hits]
            entry["comparison"][method] = {
                "pooled_ndcg_at_3": scores["ndcg3"],
                "positive_at_3": scores["precision3_judged"],
                "strict_at_3": average([g == 2 if g is not None else None for g in ordered]),
                "binding_intrusion_at_3": scores["binding_intrusion"],
                "judged_coverage_at_3": 1 - scores["unknown_rate"],
                "top_3": [{"image_id": h["image_id"], "grade": g} for h, g in zip(hits, ordered, strict=True)],
            }
    matched = [q for q in by_query.values() if q["comparison"] is not None]
    comparable_ids = [qid for qid, value in by_query.items() if value["comparison"] is not None]
    key_names = ("pooled_ndcg_at_3", "positive_at_3", "strict_at_3", "binding_intrusion_at_3", "judged_coverage_at_3")
    methods = {method: {key: average([q["comparison"][method][key] for q in matched])
                        for key in key_names} for method in REVIEW_METHODS}
    sources = {p.name: sha256(p.read_bytes()).hexdigest()
               for p in (submission, queue_path, old_path, frozen_path, proxy_path, ranking_path)}
    report = {
        "kind": "cuelens-human-primary", "version": 2, "status": "primary-complete", "finished_at": now(),
        "sources_sha256": sources, "submission": submission.name, "queue": queue_path.name,
        "review_query_ids": list(manual), "query_count": len(manual), "primary_pairs": len(queue),
        "reviewers": sorted({item["reviewer"] for group in manual.values() for item in group.values()}),
        "grade_counts": counts(item for group in manual.values() for item in group.values()),
        "counts_by_facet": {facet: counts(item for query in by_query.values() if query["facet"] == facet
                                         for item in query["annotations"].values())
                            for facet in sorted({q["facet"] for q in by_query.values()})},
        "comparison_query_ids": comparable_ids, "comparison_pairs": sum(q["pairs"] for q in matched),
        "excluded_query_ids": [qid for qid in manual if qid not in comparable_ids],
        "ndcg_query_count": sum(q["grade_counts"]["1"] + q["grade_counts"]["2"] > 0 for q in matched),
        "binding_query_count": sum(q["binding_negatives"] > 0 for q in matched),
        "binding_pair_count": sum(q["binding_negatives"] for q in matched),
        "secondary_pairs": 0, "methods": methods, "per_query": by_query,
        "protocol": {
            "eligibility": "unchanged query metadata and complete recorded Text-only, Fixed Fusion and ACBR Top-3 union",
            "ndcg": "pooled nDCG@3 with gain 2^grade-1; only queries with a graded positive; omit Unknown",
            "positive_at_3": "grade 1 or 2 among known Top-3; average across queries",
            "strict_at_3": "grade 2 among known Top-3; average across queries",
            "binding_intrusion_at_3": "Top-3 wrong-object matches / all reviewed wrong-object matches in that query",
        },
    }
    return report, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--queue", type=Path, help="Blinded queue associated with the submission")
    args = parser.parse_args()
    out = Settings.from_env().results
    folder = out / "cuelens-opt-human-review"
    queue = args.queue or folder / "human_review_queue_v2.csv"
    dest = out / "cuelens-opt-human-review-v2.json"
    with FileLock(str(dest) + ".lock"):
        report, status = collect_report(out, args.submission, queue)
        if dest.is_file():
            saved = read_json(dest)
            if report["sources_sha256"] != saved["sources_sha256"]:
                parser.error("已存在不同来源的 v2 报告，请保留该报告")
            report = saved
        else:
            atomic_json(dest, report)
        updated = status | {
            "status": report["status"], "labels_supplied": report["primary_pairs"],
            "active_queue": report["queue"], "active_review_query_ids": report["review_query_ids"],
            "comparison_query_count": len(report["comparison_query_ids"]), "secondary_pairs": 0,
            "report": dest.name,
        }
        if updated != status:
            atomic_json(folder / "status.json", updated)
    print(f"{dest} · {report['primary_pairs']} items · {len(report['comparison_query_ids'])} comparable queries")


if __name__ == "__main__":
    main()
