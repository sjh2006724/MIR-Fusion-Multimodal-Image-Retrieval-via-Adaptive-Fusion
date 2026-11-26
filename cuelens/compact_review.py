"""Build the confirmed 3/6 query compact PACO review from the original pools."""

import argparse
import random

from config import ROOT
from cuelens.gallery import Gallery
from cuelens.review import assignments, packet
from cuelens.search import matches_role
from evaluation.runs import atomic_json
from utils.cache import fingerprint, read_json

PROTOCOL = "compact-fixed-pool"
FACETS = ("color", "pattern", "appearance")
METHODS = ("Text-only", "Image-only", "Joint", "Unbound")
CANDIDATES = 8
CUTOFF = 3


def choose_candidates(query, rng):
    available = set(query["judgments"])
    selected = []

    def take(items, count=1):
        options = sorted((set(items) & available) - set(selected))
        selected.extend(rng.sample(options, min(count, len(options), CANDIDATES - len(selected))))

    take(query["coarse_candidates"], 2)
    for kind in ("visual", "text", "binding"):
        take(query.get("hard_candidates", {}).get(kind, []))
    take(query["independent_candidates"])

    evidence = query["pool_evidence"]
    methods = list(METHODS)
    rng.shuffle(methods)
    for method in methods:
        take(key for key, modes in evidence.items() if f"{method}/True" in modes)
    take(available, CANDIDATES)
    if len(selected) != CANDIDATES:
        raise ValueError(f"{query['id']} 缺少 8 个可复核候选")
    return sorted(selected)


def compact_pool(pool, replacements=()):
    if pool["split"] not in ("val", "test") or pool["stage"] != "needs-review":
        raise ValueError("需要使用 PACO val/test 原始待复核候选池")
    rng = random.Random(pool["seed"])
    selected, references = [], set()
    cohorts = (True,) if pool["split"] == "val" else (True, False)
    for cross in cohorts:
        for facet in FACETS:
            subset = [query for query in pool["queries"] if query["facet"] == facet
                      and (not matches_role(query["reference_category"], query["target_text"])) == cross]
            unique = [query for query in subset if query["reference_id"] not in references]
            query = rng.choice(unique or subset)
            references.add(query["reference_id"])
            ids = choose_candidates(query, rng)
            selected.append(query | {
                "judgments": {key: query["judgments"][key] for key in ids},
                "pool_evidence": {key: query["pool_evidence"][key] for key in ids if key in query["pool_evidence"]},
            })
    original = pool | {"queries": selected, "requested_queries": len(selected),
                       "review_protocol": PROTOCOL, "rank_cutoff": CUTOFF,
                       "source_pool": fingerprint(pool)}
    if not replacements:
        return original
    by_id = {item["id"]: item for item in replacements}
    def stratum(item):
        return item["facet"], matches_role(item["reference_category"], item["target_text"])

    strata = {item["id"]: stratum(item) for item in selected}
    if len(by_id) != len(replacements) or any(strata.get(key) != stratum(item) for key, item in by_id.items()):
        raise ValueError("修订题的 ID、匹配维度或类别关系与原题不一致")
    revised = []
    for query in selected:
        if item := by_id.get(query["id"]):
            ids = choose_candidates(item, random.Random(f"{pool['seed']}:{item['id']}"))
            query = item | {"judgments": {key: item["judgments"][key] for key in ids},
                            "pool_evidence": {key: item["pool_evidence"][key] for key in ids
                                              if key in item["pool_evidence"]}}
        revised.append(query)
    return original | {
        "queries": revised,
        "review_migration": {"from_pool": fingerprint(original),
                             "keep_queries": [item["id"] for item in selected if item["id"] not in by_id]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"))
    options = parser.parse_args()
    for split in ((options.split,) if options.split else ("val", "test")):
        root = ROOT / "data_paco"
        replacement_path = root / f"{split}-compact-replacements.json"
        if replacement_path.is_file():
            revision = read_json(replacement_path)
            original = read_json(root / f"{split}-pool.json")
            if (revision["split"], revision["gallery_key"]) != (split, original["gallery_key"]):
                raise ValueError("修订题与目标划分或图库不匹配")
            replacements = revision["queries"]
        else:
            original = read_json(root / f"{split}-pool.json")
            replacements = ()
        pool = compact_pool(original, replacements)
        gallery_path = next(path for path in (ROOT / "indexes" / "cuelens").glob(f"paco-{split}-*")
                            if path.name.endswith(pool["gallery_key"]))
        gallery = Gallery.load(gallery_path, None)
        atomic_json(root / f"{split}-compact-pool.json", pool)
        primary, secondary = assignments(pool)
        for role, selection in (("primary", primary), ("secondary", secondary)):
            packet(gallery, pool, root / f"review-{split}-compact", role, selection)
        print(f"{split}: {len(primary)} queries, {sum(map(len, primary.values()))} + "
              f"{sum(map(len, secondary.values()))} judgments")


if __name__ == "__main__":
    main()
