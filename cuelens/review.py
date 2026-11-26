"""Export blind PACO review packets and merge independent human submissions."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from config import ROOT
from cuelens.features import crop
from cuelens.gallery import Gallery
from cuelens.metrics import positive_counts
from evaluation.runs import atomic_json
from utils.cache import fingerprint, read_json
from utils.data_loader import decode_image


def assignments(pool):
    rng = np.random.default_rng(pool["seed"])
    primary, secondary = {}, {}
    for query in pool["queries"]:
        ids = sorted(query["judgments"])
        order = rng.permutation(ids).tolist()
        sample = set(rng.choice(ids, ceil(len(ids) * .20), replace=False))
        primary[query["id"]] = order
        secondary[query["id"]] = [item for item in order[::-1] if item in sample]
    return primary, secondary


def packet(gallery, pool, output, role, selection):
    stamp = fingerprint(pool)
    photos = {photo.id: photo for photo in gallery.photos}
    output.mkdir(parents=True, exist_ok=True)
    images = output / "images"
    images.mkdir(exist_ok=True)

    def save(image, key):
        path = images / f"{fingerprint(key)}.jpg"
        if not path.is_file():
            image.thumbnail((840, 760))
            image.save(path, quality=88)
        return path.relative_to(output).as_posix()

    payload = {"pool": stamp, "role": role, "split": pool["split"], "queries": []}
    if migration := pool.get("review_migration"):
        payload["migration"] = migration
    for query in pool["queries"]:
        query_id = query["id"]
        document = {"id": query_id, "facet": query["facet"], "target": query["target_text"],
                    "scene": query.get("scene_text") or "", "candidates": []}
        for key in selection.get(query_id, []):
            photo = photos[key]
            path = images / f"{fingerprint(key)}.jpg"
            if not path.is_file():
                save(decode_image(gallery.raw(photo)), key)
            document["candidates"].append({"id": key, "src": path.relative_to(output).as_posix(),
                                           "width": photo.width, "height": photo.height})
        if not document["candidates"]:
            continue
        source = decode_image(gallery.raw(photos[query["reference_id"]]))
        reference_key = [query_id, query["reference_id"], query["bbox"]]
        document["reference"] = save(crop(source, query["bbox"]), reference_key + ["crop"])
        if focus := query.get("review_focus"):
            document["focus"] = focus
        if query.get("reference_context"):
            ImageDraw.Draw(source).rectangle(query["bbox"], outline="#ff4d26", width=max(3, source.width // 120))
            document["context"] = save(source, reference_key + ["context"])
        payload["queries"].append(document)
    template = (ROOT / "assets" / "cuelens_review.html").read_text(encoding="utf-8")
    html = template.replace("__CUELENS_REVIEW_DATA__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"))
    (output / f"{role}.html").write_text(html, encoding="utf-8")


def submission(path, pool, role, selection, photos):
    data = read_json(path)
    if data.get("pool") != fingerprint(pool) or data.get("role") != role or not data.get("reviewer", "").strip():
        raise ValueError(f"{path.name} 的候选池、复核角色或签名不匹配")
    entries = data["judgments"]
    if set(entries) != {key for key, items in selection.items() if items}:
        raise ValueError(f"{path.name} 缺少查询或含额外查询")
    for query_id, images in entries.items():
        if set(images) != set(selection[query_id]):
            raise ValueError(f"{path.name} 的 {query_id} 仍有候选未复核或存在额外项")
        for image_id, value in images.items():
            grade = value["grade"]
            attribute = value["attribute_grade"]
            label = value["hard_negative"]
            if grade not in (None, 0, 1, 2) or attribute not in (None, 0, 1, 2):
                raise ValueError(f"{query_id}/{image_id} 含非法等级")
            if (value["joint"] is not (None if grade is None else grade > 0)
                    or label not in (None, "visual", "text", "binding") or (grade != 0 and label is not None)):
                raise ValueError(f"{query_id}/{image_id} 的联合条件或困难负例与等级冲突")
            photo = photos[image_id]
            boxes = value["boxes"]
            if grade in (1, 2) and not boxes:
                raise ValueError(f"{query_id}/{image_id} 的正例缺少目标对象框")
            if any(not (0 <= x1 < x2 <= photo.width and 0 <= y1 < y2 <= photo.height)
                   for x1, y1, x2, y2 in boxes):
                raise ValueError(f"{query_id}/{image_id} 的复核框超出图片范围")
    return data


def merge(gallery, pool, primary_path, secondary_path, output, adjudication=None):
    primary_ids, secondary_ids = assignments(pool)
    photos = {photo.id: photo for photo in gallery.photos}
    primary = submission(primary_path, pool, "primary", primary_ids, photos)
    secondary = submission(secondary_path, pool, "secondary", secondary_ids, photos)
    if primary["reviewer"].strip().casefold() == secondary["reviewer"].strip().casefold():
        raise ValueError("两份独立复核需来自不同人员")
    first, second = primary["judgments"], secondary["judgments"]
    conflicts = {
        key: [image for image in images if any(first[key][image][field] != second[key][image][field]
              for field in ("grade", "joint", "attribute_grade", "hard_negative"))]
        for key, images in secondary_ids.items()
    }
    if any(conflicts.values()) and adjudication is None:
        packet(gallery, pool, output.parent / f"{pool['split']}-adjudication", "adjudication", conflicts)
        raise ValueError("存在复核分歧，已导出仲裁页面。完成后使用 --adjudication 提交")
    decisions = (submission(adjudication, pool, "adjudication", conflicts, photos)["judgments"]
                 if adjudication else {})
    queries = []
    for query in pool["queries"]:
        key = query["id"]
        labels = {}
        for image_id, entry in first[key].items():
            other = second.get(key, {}).get(image_id)
            resolved = decisions.get(key, {}).get(image_id, entry)
            grades = [entry["grade"], other["grade"]] if other is not None else []
            labels[image_id] = resolved | {"grades": grades}
        queries.append(query | {"judgments": labels})
    atomic_json(output, pool | {"queries": queries, "stage": "reviewed", "blind_pool": fingerprint(pool),
                               "reviewers": [primary["reviewer"], secondary["reviewer"]],
                               "positive_counts": positive_counts(queries)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "merge"))
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--secondary", type=Path)
    parser.add_argument("--adjudication", type=Path)
    args = parser.parse_args()
    gallery = Gallery.load(args.gallery.resolve(), None)
    pool = read_json(args.pool)
    if pool.get("stage") != "needs-review" or gallery.info["key"] != pool["gallery_key"]:
        parser.error("请使用与图库匹配的待复核共同候选池")
    if args.action == "export":
        primary, secondary = assignments(pool)
        packet(gallery, pool, args.output, "primary", primary)
        packet(gallery, pool, args.output, "secondary", secondary)
    elif args.primary is None or args.secondary is None:
        parser.error("合并时需提供两份独立复核文件")
    else:
        merge(gallery, pool, args.primary, args.secondary, args.output, args.adjudication)


if __name__ == "__main__":
    main()
