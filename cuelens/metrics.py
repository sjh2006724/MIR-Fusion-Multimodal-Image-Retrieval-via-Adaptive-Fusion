from collections import Counter
from math import log2
from statistics import mean

from constraints.grounder import iou

HARD = ("visual", "text", "binding")


def positive_counts(queries):
    return {query["id"]: sum(item.get("grade") in (1, 2) for item in query["judgments"].values())
            for query in queries}


def positive_coverage(queries):
    counts = positive_counts(queries).values()
    return {"zero": sum(count == 0 for count in counts),
            "one": sum(count == 1 for count in counts),
            "multiple": sum(count >= 2 for count in counts)}


def _agreement(judgments):
    pairs = [entry["grades"] for query in judgments for entry in query["judgments"].values()
             if len(entry.get("grades", [])) == 2]
    if not pairs:
        return {"double_labeled": 0, "agreement": None, "kappa": None}
    observed = mean(a == b for a, b in pairs)
    first, second = map(Counter, zip(*pairs))
    expected = sum(first[grade] * second[grade] for grade in first) / len(pairs)**2
    return {"double_labeled": len(pairs), "agreement": observed,
            "kappa": (observed - expected) / (1 - expected) if expected < 1 else None}


def quality(hits, pool, k=10):
    found = hits[:k]
    # Condensed ranking gives unjudged/Unknown items no assumed relevance.
    verified = [(hit, pool[hit["image_id"]]) for hit in found
                if hit["image_id"] in pool and pool[hit["image_id"]].get("grade") is not None]
    ordered_grades = [item["grade"] for _, item in verified]
    ideal = sorted((item["grade"] for item in pool.values() if item.get("grade") is not None), reverse=True)[:k]
    positives = sum(grade > 0 for grade in ideal)
    total_positives = sum(item.get("grade") in (1, 2) for item in pool.values())
    dcg = lambda grades: sum((2**grade - 1) / log2(rank + 2) for rank, grade in enumerate(grades))
    overlaps = [
        max(iou(hit["object_box"], box) for box in item["boxes"])
        for hit, item in verified if item.get("boxes") and hit.get("object_box")
    ]
    types = Counter(item.get("hard_negative") for _, item in verified)
    definite = [item["joint"] for _, item in verified if item.get("joint") is not None]
    misrank = {}
    for kind in HARD:
        available = sum(item.get("hard_negative") == kind for item in pool.values())
        misrank[f"{kind}_intrusion"] = types[kind] / available if available else None
    return {
        "ndcg" + str(k): dcg(ordered_grades) / dcg(ideal) if positives else None,
        f"precision{k}_judged": sum(grade > 0 for grade in ordered_grades) / len(verified) if verified else None,
        "joint_rate": mean(definite) if definite else None,
        f"pool_recall{k}": sum(grade > 0 for grade in ordered_grades) / total_positives if total_positives else None,
        "unknown_rate": 1 - len(verified) / len(found) if found else None,
        "iou": mean(overlaps) if overlaps else None,
        "attribute_grade": mean([item["attribute_grade"] for _, item in verified if item.get("attribute_grade") is not None])
        if any(item.get("attribute_grade") is not None for _, item in verified) else None,
    } | misrank
