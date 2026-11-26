"""Frozen final evaluation and generation of a blinded review packet."""

import csv
from collections import Counter

import numpy as np

from cuelens.features import crop
from cuelens.opt_experiments import METHODS, e0, paired, pool_scores, report_path, summarize, with_labels
from cuelens.opt_rank import FINAL, FINAL_VERSION, FIXED, NO_BINDING, NO_FEATURES, V1
from cuelens.optimization import _exists_report, digest, engines, info
from cuelens.search import IMAGE, JOINT, TEXT
from evaluation.runs import Run, atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image

E1_METHODS = tuple(m for m in METHODS if m not in (V1, NO_FEATURES, NO_BINDING))
E2_METHODS = (JOINT, V1, FINAL, NO_FEATURES, NO_BINDING)
REVIEW_METHODS = (TEXT, FIXED, FINAL)


def load_frozen(out, args):
    path = out / "cuelens-opt-frozen.json"
    frozen = read_json(path)
    if frozen["method_version"] != FINAL_VERSION or frozen["phase3_gate"]["execute"]:
        raise ValueError("需要已完成 Phase 2 冻结及 Phase 3 门控")
    if frozen["redetect"] == args.no_redetect or frozen["seed"] != args.seed:
        raise ValueError("复现应使用冻结的随机种子和重定位配置")
    return frozen


def strata(rows):
    categories = Counter(row["query"]["target_text"] for row in rows)
    labels = Counter("positive" if item["joint"] else item["hard_negative"] or "unknown"
                     for row in rows for item in row["query"]["judgments"].values())
    attributes = Counter(row["query"]["attribute"] for row in rows)
    return {"queries": len(rows), "labels": dict(labels), "target_categories": dict(categories),
            "attributes": dict(attributes)}


def examples(rows):
    positive, negative = [], []
    for row in rows:
        delta = row["metrics"][FINAL]["ndcg3"] - row["metrics"][TEXT]["ndcg3"]
        if delta > 1e-12:
            positive.append((delta, row["id"]))
        if delta < -1e-12:
            negative.append((delta, row["id"]))
    return {"improvement": max(positive, default=(0., None))[1],
            "regression": min(negative, default=(0., None))[1]}


def final_test(args, settings):
    out = settings.results
    frozen = load_frozen(out, args)
    config = frozen["parameters"]
    split = "val" if args.smoke else "test"
    file = out / f"cuelens-opt-data-{split}.json"
    expected_hash = frozen["dev_sha256"] if args.smoke else frozen["test_plan_sha256"]
    if digest(file) != expected_hash:
        raise ValueError("数据划分与冻结哈希不一致")
    if (not args.smoke and all((out / f"cuelens-opt-{tag}-test.json").is_file() for tag in ("e0", "e1", "e2"))
            and (out / "cuelens-opt-human-review/status.json").is_file()):
        print("Frozen test already completed. Use --results-dir for another reproduction.")
        return
    data = read_json(file)
    search = engines(args, settings, (split,))[split]
    if search.gallery.info["key"] != frozen["gallery_keys"][split]:
        raise ValueError("图库与冻结清单不一致")
    if not args.smoke:
        e0(search, data, file, out, args, config["feature_choice"])
    phase1 = read_json(out / "cuelens-opt-phase1-val.json")["calibration"]
    raw = pool_scores(search, data, file, report_path(out, f"cuelens-opt-raw-{split}", args), args, phase1)
    rows = list(with_labels(search, raw, data["queries"], config, full=True))
    meta = info(search, split, len(rows), file, args, parameters=config, method_version=FINAL_VERSION,
                protocol=data["protocol"], label_source=data["label_source"],
                candidates=sum(len(row["query"]["judgments"]) for row in rows),
                ndcg_policy="unknown top-3 entries are removed before DCG; ideal uses known pool labels",
                precision_policy="judged top-3 items only; report unknown rate",
                binding_policy="known binding negatives in top-3 / all known binding negatives in that query; mean over applicable queries")
    for tag, methods in (("e1", E1_METHODS), ("e2", E2_METHODS)):
        path = report_path(out, f"cuelens-opt-{tag}-test", args)
        if path.is_file():
            continue
        with Run(out, f"cuelens-opt-{tag}", meta | {"methods": methods}, path,
                 _exists_report(path, args.resume)) as run:
            for row in rows:
                qid = row["id"]
                if qid not in run.rows:
                    run.add(qid, query=row["query"], facet=row["facet"],
                            metrics={m: row["metrics"][m] for m in methods},
                            rankings={m: row["rankings"][m] for m in methods})
            groups = {facet: [r for r in rows if r["facet"] == facet] for facet in ("color", "pattern")}
            run.finish(status="completed", sample_count=len(rows), summaries=summarize(rows, methods),
                       by_facet={facet: summarize(group, methods) for facet, group in groups.items()},
                       coverage={"all": strata(rows), **{facet: strata(group) for facet, group in groups.items()}},
                       human_validation="pending",
                       paired_comparisons={m: paired(rows, m) for m in methods if m != FINAL},
                       cases=examples(rows), raw_file=f"cuelens-opt-raw-{split}{'-smoke' if args.smoke else ''}.jsonl")
    if not args.smoke:
        create_review(search.gallery, rows, frozen, out)


def create_review(gallery, rows, frozen, out):
    target = out / "cuelens-opt-human-review"
    status = target / "status.json"
    if status.is_file():
        return
    images = target / "images"
    images.mkdir(parents=True, exist_ok=True)
    by_id = {q["id"]: q for q in rows}
    lookup = {p.id: p for p in gallery.photos}
    rng = np.random.default_rng(frozen["review_seed"])
    queue = []
    for qid in frozen["review_ids"]:
        row = by_id[qid]
        query = row["query"]
        reference = decode_image(gallery.raw(lookup[query["reference_id"]]))
        ref_path = f"images/{qid}-crop.jpg"
        crop(reference, query["bbox"]).save(target / ref_path, quality=92)
        full_reference = f"images/{qid}-reference.jpg"
        reference.save(target / full_reference, quality=92)
        by_image = {}
        for method in REVIEW_METHODS:
            for hit in row["rankings"][method][:3]:
                item = by_image.setdefault(hit["image_id"], hit.get("object_box"))
                if item is None:
                    by_image[hit["image_id"]] = hit.get("object_box")
        assert len(by_image) <= 9
        for image in rng.permutation(sorted(by_image)):
            picture = f"images/{image}.jpg"
            if not (target / picture).is_file():
                (target / picture).write_bytes(gallery.raw(lookup[image]))
            box = by_image[image]
            queue.append({
                "query_id": qid, "image_id": str(image), "facet": query["facet"], "target_text": query["target_text"],
                "reference_crop": ref_path, "reference_full": full_reference, "candidate_image": picture,
                "target_bbox": " ".join(map(str, box)) if box else "",
                "target_match": "", "attribute_match": "", "binding_match": "",
                "relevance": "", "reviewer": "", "reason": "",
            })
    assert len({q["query_id"] for q in queue}) == len(frozen["review_ids"]) <= 8 and len(queue) <= 72
    with (target / "human_review_queue.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(queue[0]))
        writer.writeheader()
        writer.writerows(queue)
    review_instructions = f"""# CueLens 独立人工复核

待复核 {len(frozen['review_ids'])} 条查询，共 {len(queue)} 个初审项。最多加做 8 次独立复核，优先抽取 Unknown 或有对象绑定争议的项。请使用不同评审代号，第二人不给看第一人的答案。

打开 human_review_queue.csv。同一查询的候选已经混排。按 reference_crop 查看裁剪内容，必要时打开 reference_full 理解位置，再通过 candidate_image 查看候选。配色题比较框选参考颜色，纹理题比较纹样、方向、密度和局部质感。只看 target_text 指定的目标类别。target_bbox 如有采用原图像素 x1 y1 x2 y2，可作为自动定位线索，请以看到的对象为准。

target_match、attribute_match、binding_match 可填 yes、no、unknown。relevance 填 2 表示指定类别和近似视觉属性同时出现在同一对象，填 1 表示同一目标对象上的属性只部分匹配，填 0 表示明显不匹配或属性在别的对象，对象或区域看不清时填 Unknown 并在 reason 说明。细粒度近似与宽泛颜色/纹理一致可在 reason 中区分。填 reviewer 评审代号。不填拿不准的框或分类真值。

请保存一份新 CSV，保留 query_id 和 image_id；原队列供复核重现。第二复核最多 8 项，可在独立副本中只填写被抽项。
"""
    (target / "human_review_instructions.md").write_text(review_instructions, encoding="utf-8")
    atomic_json(status, {"status": "pending", "review_query_ids": frozen["review_ids"], "query_count": len(frozen["review_ids"]),
                         "primary_pairs": len(queue), "max_secondary": 8, "max_decisions": len(queue)+8,
                         "selection": "stratified seed fixed before test; hidden method/rank; pooled top-3",
                         "labels_supplied": 0, "queue": "human_review_queue.csv"})
