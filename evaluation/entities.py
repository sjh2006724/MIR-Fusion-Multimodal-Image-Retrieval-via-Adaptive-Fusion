"""Evaluate public Flickr30K Entities boxed phrase localization on the local Flickr split."""

import argparse
import re
import xml.etree.ElementTree as xml
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from config import Settings
from constraints.grounder import Detection, GroundingDino, iou, normalize_box, suppress
from evaluation.runs import Run, common_options, duration_stats, gallery_info, get_bundle, sample_rows
from utils.data_loader import decode_image, fetch_images

PHRASE = re.compile(r"\[/EN#(\d+)((?:/[^\s\]]+)*)\s+([^\]]+)\]")


def annotation(xml_text, sentences):
    root = xml.fromstring(xml_text)
    width, height = [int(root.findtext(f"size/{name}")) for name in ("width", "height")]
    boxed = defaultdict(list)
    for entry in root.findall("object"):
        box = entry.find("bndbox")
        if box is None:
            continue
        x1, y1, x2, y2 = [int(box.findtext(name)) for name in ("xmin", "ymin", "xmax", "ymax")]
        normalized = normalize_box((x1 - 1, y1 - 1, x2, y2), width, height)
        if normalized:
            for name in entry.findall("name"):
                boxed[name.text].append(normalized)
    phrases, excluded = [], 0
    for slot, line in enumerate(sentences.splitlines()):
        for position, (chain, types, phrase) in enumerate(PHRASE.findall(line)):
            if not boxed.get(chain) or "/scene" in types or "/notvisual" in types:
                excluded += 1
                continue
            phrases.append((slot, position, chain, types[1:].split("/"), phrase.strip(), boxed[chain]))
    return (width, height), phrases, excluded


def evaluate(settings, args):
    import torch

    torch.set_num_threads(1)
    bundle = get_bundle(settings, args.split)
    whole = get_bundle(settings, "all")
    with args.entities.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with ZipFile(args.entities) as archive:
        names = set(archive.namelist())
        official_ids = {Path(name).stem for name in names if name.startswith("Annotations/") and name.endswith(".xml")}
        official_ids &= {Path(name).stem for name in names if name.startswith("Sentences/") and name.endswith(".txt")}
        all_matched = sum(Path(record.filename).stem in official_ids for record in whole.records)
        entries = []
        excluded = 0
        no_boxed = 0
        matched = 0
        for record in bundle.records:
            base = Path(record.filename).stem
            if base not in official_ids:
                continue
            matched += 1
            dimensions, phrases, omitted = annotation(archive.read(f"Annotations/{base}.xml"),
                                                       archive.read(f"Sentences/{base}.txt").decode("utf-8"))
            excluded += omitted
            if phrases:
                entries.append((record, dimensions, phrases))
            else:
                no_boxed += 1
    limit = {"smoke": 16, "subset": 100, "full": None}[args.profile]
    selected = [entries[i] for i in sample_rows(len(entries), limit, args.seed)]
    model = GroundingDino(settings)
    config = {"profile": args.profile, "seed": args.seed, "gallery": gallery_info(bundle), "dataset_sha256": digest,
              "model": model.identity, "device": model.device, "iou_min": .5,
              "phrase_sampling": "one seeded boxed phrase per selected distinct image"}
    with Run(settings.results, "entities", config, args.output, args.resume) as run:
        cold_ms = None
        pending = [entry for entry in selected if entry[0].id not in run.rows]
        if pending:
            started = perf_counter()
            model._load()
            cold_ms = (perf_counter() - started) * 1000
        raw = fetch_images(settings.data, [record for record, _, _ in pending])
        for j, (record, dims, phrases) in enumerate(pending):
            rng = np.random.default_rng([args.seed, int(Path(record.filename).stem)])
            slot, position, chain, types, phrase, truth = phrases[int(rng.integers(len(phrases)))]
            image = decode_image(raw.pop(record.id))
            if not np.isclose(dims[0] / dims[1], image.width / image.height, rtol=.02):
                run.add(record.id, phrase=phrase, error="Image aspect ratio differs from the public annotation")
                continue
            start = perf_counter()
            prompt = phrase.casefold().strip(" .") + "."
            detected = model.infer_phrase(image, prompt)
            scores_by_box = suppress([Detection(phrase, box.score, box.xyxy) for box in detected])[:5]
            timing = (perf_counter() - start) * 1000
            union = (min(box[0] for box in truth), min(box[1] for box in truth),
                     max(box[2] for box in truth), max(box[3] for box in truth))
            with_union = [iou(box.xyxy, union) for box in scores_by_box]
            with_any = [max(iou(box.xyxy, gt) for gt in truth) for box in scores_by_box]
            run.add(record.id, phrase=phrase, slot=slot, position=position, chain=chain, types=types,
                    ground_truth=truth, boxes=[asdict(box) for box in scores_by_box], best_iou_top1=with_union[0] if with_union else 0.,
                    best_iou_top5=max(with_union, default=0.), best_any_iou_top5=max(with_any, default=0.),
                    detect_ms=timing)
            if j % 20 == 0:
                print(f"Entities: {len(run.rows)}/{len(selected)}", flush=True)
        rows = [row for row in run.rows.values() if "error" not in row]
        result = {field: sum(row[field] >= .5 for row in rows) / len(rows) if rows else None
                  for field in ("best_iou_top1", "best_iou_top5", "best_any_iou_top5")}
        run.finish(sample_count=len(rows), failure_count=len(run.rows) - len(rows), recall_iou_at_least_50=result,
                   model_load_ms=cold_ms, timing=duration_stats([row["detect_ms"] for row in rows]),
                   intersection={"official_images": len(official_ids), "full_local_matched": all_matched,
                                 "full_local_unmatched": len(whole.records) - all_matched,
                                 "official_not_in_local": len(official_ids) - all_matched,
                                 "split_matched": matched, "split_unmatched": len(bundle.records) - matched,
                                 "matched_images_without_boxed_phrase": no_boxed, "excluded_phrase_occurrences": excluded},
                   timing_boundary="live DINO phrase preprocess, forward, postprocess and NMS, warmed after first query; Parquet/decode excluded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--entities", type=Path, required=True)
    args = parser.parse_args()
    settings = Settings.from_env()
    evaluate(replace(settings, device=args.device) if args.device else settings, args)


if __name__ == "__main__":
    main()
