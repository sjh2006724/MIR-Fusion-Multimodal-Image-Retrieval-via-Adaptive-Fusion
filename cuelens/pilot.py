"""Propose annotation-backed PACO queries and a pool for human review."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from cuelens.gallery import Gallery
from cuelens.paco import ATTRIBUTE_FACETS, Paco
from evaluation.near_duplicates import perceptual_hash
from evaluation.runs import atomic_json
from utils.data_loader import decode_image

FACET_TERMS = {
    "color": {"red", "blue", "green", "white", "black", "gray", "grey", "brown", "yellow",
              "orange", "purple", "pink", "beige", "multicolor"},
    "pattern": {"striped", "stripe", "dotted", "floral", "checkered", "plaid", "patterned", "plain", "textured"},
    "appearance": {"wood", "wooden", "metal", "plastic", "ceramic", "glass", "leather", "fabric"},
}


def eligible(paco, available):
    grouped = defaultdict(list)
    for row in paco.data.get("annotations", []):
        category = paco.parent_category(row)
        photo = str(row["image_id"])
        if not category or row.get("iscrowd") or photo not in available:
            continue
        x, y, width, height = row["bbox"]
        photo_width, photo_height = available[photo]
        box = (max(0, round(x)), max(0, round(y)), min(photo_width, round(x + width)),
               min(photo_height, round(y + height)))
        if min(box[2] - box[0], box[3] - box[1]) < 16:
            continue
        for attribute, kind in paco.attributes_for(row):
            term = attribute.casefold().split(":")[-1].replace("_", " ").strip()
            facet = ATTRIBUTE_FACETS.get(kind)
            if not facet and not kind:
                facet = next((key for key, words in FACET_TERMS.items() if term in words), None)
            if facet:
                grouped[(facet, term)].append((photo, category, box))
    return grouped


def draft(gallery, paco, query_count, seed):
    if gallery.info["source"]["annotations"] != paco.signature() or gallery.info["split"] != paco.split:
        raise ValueError("PACO 标注与图库来源不一致")
    photos = {item.id: item for item in gallery.photos}
    grouped = eligible(paco, {key: (item.width, item.height) for key, item in photos.items()})
    rng = np.random.default_rng(seed)
    combinations = []
    attributes_by_category = defaultdict(set)
    for (facet, term), entries in sorted(grouped.items()):
        by_category = defaultdict(dict)
        for photo, category, box in entries:
            by_category[category].setdefault(photo, box)
            attributes_by_category[(facet, category)].add(photo)
        for ref_category in sorted(by_category):
            for target in sorted(by_category):
                if len(by_category[target]) >= 3:
                    combinations.append((facet, term, ref_category, target, by_category))
    pools = defaultdict(list)
    for item in combinations:
        facet, term, ref_category, target, by_category = item
        for ref, box in by_category[ref_category].items():
            pools[(facet, ref_category == target)].append((item, ref, box))
    for rows in pools.values():
        rng.shuffle(rows)
    photo_ids = sorted(photos)
    hashes = np.stack([perceptual_hash(decode_image(gallery.raw(photos[key]))) for key in photo_ids])
    hash_rows = {key: row for row, key in enumerate(photo_ids)}
    used = set()

    queries = []
    while pools and len(queries) < query_count:
        for group in sorted(pools):
            rows = pools[group]
            while rows:
                (facet, term, ref_category, target, by_category), ref, box = rows.pop()
                if (ref, facet, target) in used:
                    continue
                distances = np.count_nonzero(hashes != hashes[hash_rows[ref]], axis=1)
                exclusions = {photo_ids[index] for index in np.flatnonzero(distances <= 6)}
                targets = set(by_category[target]) - exclusions
                if len(targets) < 2:
                    continue
                used.add((ref, facet, target))
                ordered = rng.permutation(sorted(targets)).tolist()
                independent = rng.permutation(sorted(set(photos) - exclusions)).tolist()[:5]
                same_attribute = set().union(*(set(items) for category, items in by_category.items() if category != target))
                target_other_attribute = attributes_by_category[(facet, target)] - set(by_category[target])
                proposals = {
                    "visual": same_attribute - attributes_by_category[(facet, target)],
                    "text": target_other_attribute - same_attribute,
                    "binding": same_attribute & target_other_attribute,
                }
                hard_candidates = {key: rng.permutation(sorted(items - exclusions)).tolist()[:5]
                                   for key, items in proposals.items()}
                queries.append({
                    "id": f"{paco.split}-{len(queries) + 1:03d}", "reference_id": ref, "bbox": box,
                    "reference_category": ref_category, "target_text": target, "facet": facet,
                    "scene_text": "", "attribute": term, "exclude_ids": sorted(exclusions),
                    "coarse_candidates": ordered[:10], "independent_candidates": independent,
                    "hard_candidates": hard_candidates,
                    "judgments": {},
                })
                break
            if not rows:
                del pools[group]
            if len(queries) >= query_count:
                break
    return {"dataset": "PACO-LVIS", "split": paco.split, "gallery_key": gallery.info["key"],
            "seed": seed, "requested_queries": query_count, "stage": "draft", "queries": queries}


def main():
    parser = argparse.ArgumentParser(description="生成等待人工复核的 PACO 跨类别和同类别查询")
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--queries", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.queries is not None and args.queries < 1:
        parser.error("查询数须为正数")
    gallery = Gallery.load(args.gallery.resolve(), None)
    if gallery.info["dataset"] != "PACO-LVIS" or gallery.info["split"] not in ("val", "test"):
        parser.error("查询草案需要 PACO-LVIS 的 val 或 test 图库")
    paco = Paco(args.annotations, gallery.info["split"])
    report = draft(gallery, paco, args.queries or (20 if paco.split == "val" else 30), args.seed)
    atomic_json(args.output, report)
    print(f"{len(report['queries'])} 条待复核查询 · {args.output}")


if __name__ == "__main__":
    main()
