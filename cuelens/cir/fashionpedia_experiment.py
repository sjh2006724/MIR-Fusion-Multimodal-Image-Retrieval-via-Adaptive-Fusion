"""Fashionpedia category-composition retrieval using bounding-box annotations."""

from math import isfinite
from time import perf_counter

import numpy as np

from config import Settings
from cuelens.cir.dataset import file_hash, object_hash
from cuelens.cir.fashionpedia import ALL, Data, Source
from cuelens.cir.fashionpedia_setup import gallery_paths, prepare
from cuelens.cir.gallery import Gallery
from cuelens.cir.metrics import SUP, TEXT, exact, jsonl
from cuelens.cir.retrieval import EQUAL, MATURE, Ranker, combined
from evaluation.runs import Run, duration_stats
from models.clip_encoder import ClipEncoder
from utils.cache import read_json


PROTOCOL = "fashionpedia-accessory-edit-v1"
APPAREL = {0: "shirt or blouse", 1: "T-shirt or top", 4: "jacket", 6: "pants", 10: "dress"}
ACCESSORIES = {13: "glasses", 14: "hat", 19: "belt", 24: "bag", 25: "scarf"}
OPERATIONS = ("add", "remove")
IMAGE = "OpenCLIP image-only"
FUSION = "OpenCLIP image + text"
METHODS = (TEXT, IMAGE, FUSION, SUP, MATURE, EQUAL)
KS = (1, 5, 10, 50)


def validation_source(settings):
    return Source(settings, split="val")


def report_path(source):
    return source.output / "experiments" / f"{PROTOCOL}.json"


def read_report(path):
    report = read_json(path)
    if (report["status"], report["dataset"], report["split"], report["config"]["protocol"]) != (
        "completed", "Fashionpedia", "val", PROTOCOL
    ):
        raise ValueError("Fashionpedia experiment report is invalid or incomplete")
    return report


def annotated_categories(source):
    annotations = {}
    for row in source.rows(("image_id", "width", "height", "objects")):
        objects = row["objects"]
        width, height = row["width"], row["height"]
        categories = set()
        for category, box in zip(objects["category"], objects["bbox"], strict=True):
            if all(isfinite(value) for value in box):
                left, top, right, bottom = box
                if min(width, right) > max(0, left) and min(height, bottom) > max(0, top):
                    categories.add(category)
        image_id = str(row["image_id"])
        if image_id in annotations:
            raise ValueError(f"Duplicate annotated image: {image_id}")
        annotations[image_id] = categories
    return annotations


def query_cohort(annotations):
    queries = []
    for anchor, garment in APPAREL.items():
        candidates = sorted(iid for iid, categories in annotations.items() if anchor in categories)
        for accessory, item in ACCESSORIES.items():
            with_item = [iid for iid in candidates if accessory in annotations[iid]]
            without_item = [iid for iid in candidates if accessory not in annotations[iid]]
            if min(len(with_item), len(without_item)) < 10:
                continue
            for operation, references, positives in (("add", without_item, with_item),
                                                     ("remove", with_item, without_item)):
                key = f"{anchor}-{accessory}-{operation}"
                references = sorted(references, key=lambda iid: object_hash([PROTOCOL, key, iid]))[:2]
                addition = item if accessory == 13 else f"a {item}"
                change = f"Add {addition}." if operation == "add" else f"Remove the {item}."
                edit = f"Keep the {garment}. {change}"
                for reference in references:
                    queries.append({"id": f"{key}-{reference}", "anchor": anchor, "accessory": accessory,
                                    "operation": operation, "edit": edit, "reference": reference,
                                    "candidates": candidates, "positives": positives})
    if not queries:
        raise ValueError("Fashionpedia validation split has no eligible accessory-edit queries")

    for operation in OPERATIONS:
        subset = sorted((q for q in queries if q["operation"] == operation), key=lambda q: object_hash(q["id"]))
        for query in subset[:12]:
            anchor, accessory = query["anchor"], query["accessory"]
            alternatives = [iid for iid, tags in annotations.items() if anchor not in tags
                            and not (tags.isdisjoint(APPAREL)) and ((accessory in tags) == (operation == "remove"))]
            if alternatives:
                query["alternate"] = min(alternatives, key=lambda iid: object_hash([query["id"], iid]))
    return queries


def quality(ids, order, positives):
    relevant = np.isin(ids[order], positives)
    hits = np.flatnonzero(relevant) + 1
    if len(hits) != len(positives):
        raise ValueError("Ranking must contain every annotation-derived positive exactly once")
    gains = 1 / np.log2(np.arange(2, min(10, len(order)) + 2))
    result = {f"hit{k}": float(relevant[:k].any()) for k in KS}
    result.update({f"recall{k}": float(relevant[:k].sum() / len(positives)) for k in (10, 50)})
    return result | {"M": (result["hit10"] + result["hit50"]) / 2,
                     "map": float(np.mean(np.arange(1, len(hits) + 1) / hits)),
                     "ndcg10": float(gains @ relevant[:10] / gains[:len(positives)].sum()),
                     "top5": [str(iid) for iid in ids[order[:5]]]}


class Evaluator:
    def __init__(self, settings, data):
        self.engine = Ranker(settings, data, (SUP, MATURE), gallery_categories=(ALL,))
        self.openclip = ClipEncoder(settings)
        self.gallery = Gallery(data, ALL)
        model = self.gallery.manifest["config"]["model"]
        if any(model.get(key) != value for key, value in settings.model_key().items()):
            raise ValueError("Fashionpedia OpenCLIP gallery uses different weights")
        self.data = data
        self.ids = self.gallery.ids
        self.index = {str(iid): i for i, iid in enumerate(self.ids)}
        if self.ids.tolist() != self.engine.clip_gallery[ALL].ids.tolist():
            raise ValueError("Fashionpedia gallery IDs differ across models")
        self.engine.multi(ALL)

    def rank(self, query, reference, *, composed_only=False):
        candidates = np.array([self.index[iid] for iid in query["candidates"]], dtype=np.intp)
        excluded = (query["reference"], query.get("alternate"))
        image = self.data.image(reference)
        text = query["edit"]
        start = perf_counter()
        _, branches = self.engine.rank(image, (text,), ALL, excluded, (SUP, MATURE), candidates=candidates)
        rrf = combined({method: branches[method][0] for method in (SUP, MATURE)},
                       {SUP: .5, MATURE: .5}, len(self.ids))[0]
        if composed_only:
            return quality(self.ids, rrf, query["positives"])
        timing = dict(self.engine.phase) | {EQUAL: (perf_counter() - start) * 1000}
        scored = {method: branches[method][0] for method in (SUP, MATURE)} | {EQUAL: rrf}

        start = perf_counter()
        text_vector = self.openclip.texts([text])[0]
        text_encode_ms = (perf_counter() - start) * 1000
        scored[TEXT] = exact(self.gallery, text_vector, excluded, candidates)[0]
        timing[TEXT] = (perf_counter() - start) * 1000
        start = perf_counter()
        image_vector = self.openclip.images([image])[0]
        image_encode_ms = (perf_counter() - start) * 1000
        scored[IMAGE] = exact(self.gallery, image_vector, excluded, candidates)[0]
        timing[IMAGE] = (perf_counter() - start) * 1000
        start = perf_counter()
        scored[FUSION] = exact(self.gallery, image_vector + text_vector, excluded, candidates)[0]
        timing[FUSION] = text_encode_ms + image_encode_ms + (perf_counter() - start) * 1000
        return {method: quality(self.ids, scored[method], query["positives"]) for method in METHODS}, timing


def mean_metrics(rows):
    def by_method(method):
        values = [row["methods"][method] for row in rows]
        return {key: float(np.mean([value[key] for value in values])) for key in values[0] if key != "top5"}

    return {method: by_method(method) for method in METHODS}


def paired_delta(left, right):
    deltas = np.array(left) - np.array(right)
    samples = np.random.default_rng(104729).choice(deltas, size=(2000, len(deltas)), replace=True).mean(axis=1)
    return {"n": len(deltas), "mean": float(deltas.mean()),
            "ci95": np.quantile(samples, [.025, .975]).tolist()}


def summarize(rows):
    groups = {}
    for operation in OPERATIONS:
        selected = [row for row in rows if row["operation"] == operation]
        groups[operation] = {"n": len(selected), "methods": mean_metrics(selected),
                             "positive_fraction": float(np.mean([r["positive_fraction"] for r in selected]))}
    pairs = [row for row in rows if row["alternate"]]
    visual = {"n": len(pairs)}
    if pairs:
        for metric in ("ndcg10", "map"):
            original = [row["methods"][EQUAL][metric] for row in pairs]
            alternate = [row["alternate_metrics"][metric] for row in pairs]
            visual[metric] = {"original": float(np.mean(original)), "alternate": float(np.mean(alternate)),
                              "delta": paired_delta(original, alternate)}
    by_anchor = {str(anchor): {"n": len(selected), "methods": mean_metrics(selected)} for anchor in APPAREL
                 if (selected := [row for row in rows if row["anchor"] == anchor])}
    pair = paired_delta([row["methods"][EQUAL]["ndcg10"] for row in rows],
                        [row["methods"][MATURE]["ndcg10"] for row in rows])
    return {"methods": mean_metrics(rows), "operations": groups, "visual": visual, "by_anchor": by_anchor,
            "rrf_vs_csm_ndcg10": pair,
            "latency": {method: duration_stats([row["timing"][method] for row in rows]) for method in METHODS}}


def reproduce(settings, offline=False):
    source = validation_source(settings)
    path = report_path(source)
    if path.is_file():
        report = verify(settings)
        print(f"Fashionpedia 已完成，现有报告：{path}", flush=True)
        return report
    prepare(settings, offline=offline, split="val")
    # Preparation may have populated the default model checkpoint.
    settings = Settings.from_env()
    data = Data(source)
    annotations = annotated_categories(source)
    if annotations.keys() != data.files.keys():
        raise ValueError("Fashionpedia annotations and gallery IDs differ")
    queries = query_cohort(annotations)
    config = {"protocol": PROTOCOL, "split": "val", "query_sha256": object_hash(queries),
              "shards": [shard.name for shard in source.shards], "device_setting": settings.device,
              "gallery_manifest_sha256": {key: file_hash(folder / "manifest.json")
                                          for key, folder in gallery_paths(data).items()}}
    with Run(path.parent, PROTOCOL, config, path, resume=path.with_suffix(".checkpoint").is_file()) as run:
        evaluator = Evaluator(settings, data)
        evaluator.rank(queries[0], queries[0]["reference"])
        for number, query in enumerate(queries, 1):
            if query["id"] in run.rows:
                continue
            methods, timing = evaluator.rank(query, query["reference"])
            alternate = query.get("alternate")
            other = evaluator.rank(query, alternate, composed_only=True) if alternate else None
            positives = query["positives"]
            count = len(query["candidates"]) - 1
            run.add(query["id"], anchor=query["anchor"], accessory=query["accessory"], operation=query["operation"],
                    edit=query["edit"], reference=query["reference"], alternate=alternate, positives=positives,
                    candidate_count=count, positive_fraction=len(positives) / count,
                    methods=methods, alternate_metrics=other, timing=timing)
            if number % 10 == 0 or number == len(queries):
                print(f"Fashionpedia queries {number}/{len(queries)}", flush=True)
        rows = [run.rows[query["id"]] for query in queries]
        return run.finish(status="completed", dataset="Fashionpedia", split="val", n=len(rows),
                          gallery_size=len(data.files), device=evaluator.openclip.device,
                          per_query_sha256=file_hash(run.rows_path), **summarize(rows))


def verify(settings):
    source = validation_source(settings)
    path = report_path(source)
    report = read_report(path)
    if file_hash(path.with_suffix(".jsonl")) != report["per_query_sha256"]:
        raise ValueError("Fashionpedia per-query checksum differs from the report")
    queries = query_cohort(annotated_categories(source))
    if object_hash(queries) != report["config"]["query_sha256"]:
        raise ValueError("Fashionpedia query cohort differs from the report")
    rows = jsonl(path.with_suffix(".jsonl"))
    if len(rows) != report["n"] or [row["id"] for row in rows] != [query["id"] for query in queries]:
        raise ValueError("Fashionpedia per-query cohort is incomplete")
    if any(report[key] != value for key, value in summarize(rows).items()):
        raise ValueError("Fashionpedia summary differs from the per-query results")
    return report
