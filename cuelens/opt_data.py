"""Deterministic, annotation-backed CueLens workloads. Only queries go to the ranker."""

from collections import Counter, defaultdict

import numpy as np

from cuelens.gallery import Gallery
from cuelens.paco import Paco
from evaluation.near_duplicates import perceptual_hash
from evaluation.runs import atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image

SEED = 42
FACET_KINDS = {"color": "color", "pattern": "pattern_marking"}
EXCLUDED = {"plain", "logo", "text"}
LABEL_SOURCE = "PACO-LVIS object/attribute annotations and verified image-level negatives"


def gallery_paths(root):
    return {split: next(iter(sorted(root.glob(f"paco-{split}-*"))))
            for split in ("val", "test")}


def active_ids(entry):
    return {q["reference_id"] for q in entry["queries"]} | {
        key for q in entry["queries"] for key in q["judgments"]}


def isolation(galleries, data):
    by_id = {}
    for gallery in galleries.values():
        for photo in gallery.photos:
            by_id.setdefault(photo.id, (gallery, photo))
    ids = sorted(by_id)
    hashes = np.array([perceptual_hash(decode_image(g.raw(p))) for g, p in (by_id[i] for i in ids)])
    parent = list(range(len(ids)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, h in enumerate(hashes):
        for j in np.flatnonzero(np.count_nonzero(hashes[:i] != h, axis=1) <= 6):
            parent[root(i)] = root(j)
    group_of = dict(zip(ids, (ids[root(i)] for i in range(len(ids))), strict=True))
    image_sets = {key: {p.id for p in g.photos} for key, g in galleries.items()}
    prior = set().union(*(active_ids(read_json(data / f"{s}-compact-reviewed.json")) for s in galleries))
    groups = {label: {group_of[i] for i in ids} for label, ids in image_sets.items()}
    shared = groups["val"] & groups["test"]
    banned = shared | {group_of[i] for i in prior if i in group_of}
    selected = {}
    for label, images in image_sets.items():
        representatives = {}
        for image in sorted(images):
            group = group_of[image]
            if group not in banned:
                representatives.setdefault(group, image)
        selected[label] = set(representatives.values())
    assert not (selected["val"] & selected["test"] or (selected["val"] | selected["test"]) & prior)
    return selected, {
        "rule": "official val/test; 63-bit pHash distance <= 6 transitive groups; exclude groups shared across splits or compact-r2",
        "shared_gallery_ids": sorted(image_sets["val"] & image_sets["test"]),
        "shared_gallery_groups": sorted(shared), "compact_r2_ids": sorted(prior),
        "near_duplicate_groups": sorted((sorted(v) for v in _groups(group_of).values() if len(v) > 1)),
        "included_ids": {s: sorted(v) for s, v in selected.items()},
    }


def _groups(group_of):
    result = defaultdict(list)
    for image, group in group_of.items():
        result[group].append(image)
    return result


def _objects(paco, gallery, allowed):
    photos = {p.id: p for p in gallery.photos}
    out = defaultdict(list)
    for row in paco.data["annotations"]:
        image = str(row["image_id"])
        if image not in allowed or ":" in paco.categories[row["category_id"]]:
            continue
        if row.get("iscrowd"):
            continue
        photo = photos[image]
        x, y, w, h = row["bbox"]
        box = (max(0, round(x)), max(0, round(y)), min(photo.width, round(x+w)), min(photo.height, round(y+h)))
        out[image].append({
            "image_id": image, "ann_id": row["id"], "category_id": row["category_id"], "box": box,
            "valid_crop": min(box[2]-box[0], box[3]-box[1]) >= 24,
            "attributes": {facet: [i for i in row["attribute_ids"] if i in paco.attributes
                                   and paco.attribute_types.get(i) == kind and not paco.attributes[i].startswith("other(")]
                           if not row.get(f"unknown_{kind}", True) else None for facet, kind in FACET_KINDS.items()},
        })
    return out


def workload(paco, gallery, allowed, max_queries, max_triplets, seed):
    if gallery.info["source"]["annotations"] != paco.signature():
        raise ValueError("图库与 PACO 标注的哈希不一致")
    rng = np.random.default_rng(seed)
    by_image = _objects(paco, gallery, allowed)
    meta = {str(row["id"]): (set(row["neg_category_ids"]), set(row["not_exhaustive_category_ids"]),
                            set(row["neg_category_ids_attrs"]), set(row["not_exhaustive_category_ids_attrs"]))
            for row in paco.data["images"] if str(row["id"]) in allowed}
    pairs = {(r["obj"], r["attr"]): r["obj-attr"] for r in paco.data["joint_obj_attribute_categories"]}
    positives, by_attribute = defaultdict(dict), defaultdict(dict)
    for image, objects in sorted(by_image.items()):
        for obj in sorted(objects, key=lambda r: r["ann_id"]):
            if not obj["valid_crop"]:
                continue
            for facet, attrs in obj["attributes"].items():
                for attr in attrs or ():
                    if paco.attributes[attr] in EXCLUDED:
                        continue
                    positives[(facet, attr, obj["category_id"])].setdefault(image, obj)
                    by_attribute[(facet, attr)].setdefault(image, obj)
    candidate_sets = {}
    options = defaultdict(list)
    coverage = []
    for (facet, attr, category), pos in sorted(positives.items()):
        other = by_attribute[facet, attr]
        # Keep an independent reference subset where possible. Candidate images never include the query reference.
        refs = [ref for ref in other.values() if ref["category_id"] != category]
        pair = pairs.get((category, attr))
        known = {"positive": pos, "text": {}, "visual": {}, "binding": {}, "unknown": {}}
        for image, objects in sorted(by_image.items()):
            if image in pos:
                continue
            targets = [obj for obj in objects if obj["category_id"] == category]
            # Any annotated instance with this attribute, even a tiny crop, makes a proxy positive possible.
            if any(attr in (obj["attributes"][facet] or ()) for obj in targets):
                continue
            observed = next((obj for obj in targets if obj["attributes"][facet] and obj["valid_crop"]), None)
            neg_categories, incomplete_categories, neg_pairs, incomplete_pairs = meta[image]
            strongest = other.get(image)
            cross = strongest is not None and strongest["category_id"] != category
            if targets and observed is not None and pair in neg_pairs and pair not in incomplete_pairs:
                # Explicit negative for the category-attribute pair covers other potential instances as well.
                known["binding" if cross else "text"][image] = observed
            elif cross and not targets and category in neg_categories and category not in incomplete_categories:
                known["visual"][image] = strongest
            elif observed is not None or cross:
                known["unknown"][image] = observed or strongest
        coverage.append({"facet": facet, "attribute": paco.attributes[attr], "category": paco.categories[category],
                         "counts": {kind: len(rows) for kind, rows in known.items()},
                         "cross_category_references": len(refs)})
        if refs and pos and (known["text"] or known["binding"]):
            key = facet, attr, category
            candidate_sets[key] = known
            options[facet].extend((key, ref) for ref in refs)

    def shuffled(items):
        return [items[i] for i in rng.permutation(len(items))]

    def limited(ids, use, excluded, n):
        return sorted(shuffled([i for i in sorted(ids) if i not in excluded]), key=use.__getitem__)[:n]

    queries, triplets = [], []
    for facet in FACET_KINDS:
        choices = shuffled(options[facet])
        use, anchors, category_use, query_anchors, trip_use = Counter(), set(), Counter(), set(), Counter()
        used_attr = Counter()
        for key, ref in choices:
            _, attr, category = key
            reference = ref["image_id"]
            known = candidate_sets[key]
            if reference in anchors or category_use[category] >= 6 or used_attr[attr] >= 8:
                continue
            chosen = {"positive": limited(known["positive"], use, {reference}, 3)}
            if len(chosen["positive"]) < 2:
                continue
            hard = known["text"] | known["binding"]
            if len(hard) < 2:
                continue
            for kind, count in (("binding", 2), ("text", 3), ("visual", 3)):
                chosen[kind] = limited(known[kind], use, {reference}, count)
            order = [("positive", item) for item in chosen["positive"]]
            # A rare binding/visual example should survive the 10-candidate budget.
            for group in list(zip(*(chosen[kind] + [None] * (3-len(chosen[kind]))
                                    for kind in ("binding", "text", "visual")))):
                order.extend((kind, image) for kind, image in zip(("binding", "text", "visual"), group) if image)
            if len(order) < 5:
                continue
            order = order[:10]
            if len(order) < 10:
                order.extend(("unknown", image) for image in limited(
                    known["unknown"], use, {reference, *(image for _, image in order)}, min(2, 10-len(order))))
            if len(order) < 8:
                continue
            judgments = {}
            for kind, image in shuffled(order):
                obj = known[kind][image]
                judgments[image] = {
                    "grade": None if kind == "unknown" else 2 if kind == "positive" else 0,
                    "joint": None if kind == "unknown" else kind == "positive",
                    "hard_negative": kind if kind in ("text", "binding", "visual") else None,
                    "source": {"positive": "same PACO object: category + attribute",
                               "text": "explicit negative object-attribute pair",
                               "binding": "explicit negative object-attribute pair; another category with attribute",
                               "visual": "explicit negative category; another category with attribute",
                               "unknown": "no dependable positive/negative annotation"}[kind],
                    "region_annotation_id": obj["ann_id"], "boxes": [obj["box"]] if kind == "positive" else [],
                }
                use[image] += 1
            query = {"id": f"proxy-{paco.split}-{len(queries)+1:03d}", "reference_id": reference,
                     "bbox": ref["box"], "reference_region_id": ref["ann_id"], "facet": facet,
                     "attribute": paco.attributes[attr], "attribute_id": attr,
                     "reference_category": paco.categories[ref["category_id"]].replace("_", " "),
                     "target_text": paco.categories[category].replace("_", " "), "target_category_id": category,
                     "candidate_ids": list(judgments), "judgments": judgments}
            queries.append(query)
            anchors.add(reference)
            category_use[category] += 1
            used_attr[attr] += 1
            if len(anchors) >= max_queries // len(FACET_KINDS):
                break

        for key, ref in choices:
            _, attr, _ = key
            ref_id = ref["image_id"]
            if ref_id in query_anchors or trip_use[ref_id] >= 4:
                continue
            known = candidate_sets[key]
            hard = known["text"] | known["binding"]
            pos_ids = limited(known["positive"], trip_use, {ref_id}, 1)
            neg_ids = limited(hard, trip_use, {ref_id, *pos_ids}, 1)
            if not pos_ids or not neg_ids or max(trip_use[pos_ids[0]], trip_use[neg_ids[0]]) >= 4:
                continue
            pos, neg = pos_ids[0], neg_ids[0]
            triplets.append({"id": f"e0-{paco.split}-{len(triplets)+1:03d}", "facet": facet,
                             "attribute": paco.attributes[attr], "anchor": ref, "positive": known["positive"][pos],
                             "negative": hard[neg], "negative_type": "binding" if neg in known["binding"] else "text"})
            query_anchors.add(ref_id)
            trip_use.update((ref_id, pos, neg))
            if len(query_anchors) >= max_triplets:
                break

    if not queries or not triplets:
        raise ValueError(f"{paco.split} 没有足够的明确标签形成工作负载")
    return {"dataset": "PACO-LVIS", "split": paco.split, "gallery_key": gallery.info["key"], "seed": seed,
            "label_source": LABEL_SOURCE, "queries": queries, "triplets": triplets, "coverage": coverage,
            "protocol": "fixed category-only input; object-level proxy; explicit negatives; unknown retained"}


def prepare(root, data, out, seed=SEED):
    galleries = {split: Gallery.load(path, None) for split, path in gallery_paths(root).items()}
    selected, audit = isolation(galleries, data)
    atomic_json(out / "cuelens-opt-split.json", audit | {"seed": seed})
    for split, count in (("val", 32), ("test", 48)):
        paco = Paco(data / "annotations" / f"paco_lvis_v1_{split}.json", split)
        plan = workload(paco, galleries[split], selected[split], count, 128, seed)
        atomic_json(out / f"cuelens-opt-data-{split}.json", plan)
        print(split, "queries", dict(Counter(q["facet"] for q in plan["queries"])),
              "triplets", dict(Counter(t["facet"] for t in plan["triplets"])), flush=True)
