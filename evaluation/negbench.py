"""Run the NegBench COCO retrieval protocol on a fixed matched-image subgallery."""

import argparse
import ast
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from config import Settings
from evaluation.protocols import paired_bootstrap, rank_metrics
from evaluation.runs import Run, sample_rows
from evaluation.sugarcrepe import COCO, download
from models.clip_encoder import ClipEncoder
from utils.data_loader import decode_image

CONFIGS = {
    "affirmative": "COCO_val_retrieval.csv",
    "negated": "COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv",
}


def dataset(root, limit, seed):
    sources = {}
    variants = {}
    for mode, filename in CONFIGS.items():
        path = root / filename
        raw = path.read_bytes()
        sources[mode] = sha256(raw).hexdigest()
        records = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                identity = int(row["image_id"])
                image = Path(row["filepath"]).name
                captions = ast.literal_eval(row["captions"])
                if (identity in records or image != f"{identity:012d}.jpg" or not isinstance(captions, list)
                        or not captions or not all(isinstance(text, str) for text in captions)):
                    raise ValueError(f"Unexpected COCO annotation for {identity}")
                records[identity] = (image, captions)
        variants[mode] = records
    ids = sorted(variants["affirmative"])
    if set(ids) != variants["negated"].keys():
        raise ValueError("The official retrieval splits have different target image IDs")
    if any(len(variants["affirmative"][identity][1]) != len(variants["negated"][identity][1]) for identity in ids):
        raise ValueError("A matched image has different caption counts in the two official files")
    return [ids[row] for row in sample_rows(len(ids), limit, seed)], variants, sources


def prepare(args):
    ids, _, _ = dataset(args.root, args.images, args.seed)

    def fetch(identity):
        name = f"{identity:012d}.jpg"
        try:
            download(COCO + name, args.root / "images" / name)
        except OSError as exc:
            return f"{name} ({exc})"
        return None

    with ThreadPoolExecutor(max_workers=6) as workers:
        failures = [failure for failure in workers.map(fetch, ids) if failure]
    if failures:
        raise OSError(f"Missing {len(failures)} fixed-gallery COCO files: {', '.join(failures[:5])}")
    print(f"Staged {len(ids)} official COCO target images", flush=True)


def evaluate(args):
    import torch

    torch.set_num_threads(2)
    settings = replace(Settings.from_env(), device=args.device)
    ids, variants, sources = dataset(args.root, args.images, args.seed)
    def valid_slots(identity):
        first, second = (records[identity][1] for records in variants.values())
        return [slot for slot, (affirmative, negated) in enumerate(zip(first, second, strict=True))
                if affirmative.strip() and negated.strip()]

    invalid_slots = sum(len(variants["affirmative"][identity][1]) - len(valid_slots(identity)) for identity in ids)
    config = {"protocol": "NegBench COCO retrieval on a fixed closed subgallery", "seed": args.seed,
              "gallery_size": len(ids), "image_ids": ids, "annotation_sha256": sources, "image_source": COCO,
              "model": settings.model_key(), "device": settings.device}
    with Run(settings.results, "negbench", config, args.output) as run:
        encoder = ClipEncoder(settings)
        image_vectors, image_hashes = [], {}
        for offset in range(0, len(ids), 16):
            chunk = ids[offset:offset + 16]
            raw = [(args.root / "images" / f"{identity:012d}.jpg").read_bytes() for identity in chunk]
            image_vectors.append(encoder.images([decode_image(data) for data in raw]))
            image_hashes.update({identity: sha256(data).hexdigest() for identity, data in zip(chunk, raw, strict=True)})
        gallery = np.concatenate(image_vectors)
        for offset in range(0, len(ids), 12):
            chunk = ids[offset:offset + 12]
            cases = [(identity, slot, position) for position, identity in enumerate(chunk, offset)
                     for slot in valid_slots(identity)]
            if not cases:
                continue
            targets = np.asarray([position for _, _, position in cases])
            rankings = {}
            for mode, records in variants.items():
                texts = [records[identity][1][slot] for identity, slot, _ in cases]
                scores = encoder.texts(texts) @ gallery.T
                labels = np.argsort(-scores, axis=1, kind="stable")
                rankings[mode] = np.argmax(labels == targets[:, None], axis=1) + 1
            for position, (identity, slot, _) in enumerate(cases):
                run.add(f"{identity}#{slot}", image_id=str(identity), sha256=image_hashes[identity],
                        ranks={mode: int(ranks[position]) for mode, ranks in rankings.items()})
        values = list(run.rows.values())
        run.finish(sample_count=len(values), empty_caption_pairs_excluded=invalid_slots,
                   metrics={mode: rank_metrics([row["ranks"][mode] for row in values]) for mode in CONFIGS},
                   paired_ci=paired_bootstrap(values, "negated", "affirmative", args.seed),
                   timing_boundary="Offline paired quality on a sampled subgallery with all released caption slots per image")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--images", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.images < 10 or args.seed < 0:
        parser.error("At least ten images and a nonnegative seed are required")
    try:
        (prepare if args.mode == "prepare" else evaluate)(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"NegBench failed. {exc}\n")


if __name__ == "__main__":
    main()
