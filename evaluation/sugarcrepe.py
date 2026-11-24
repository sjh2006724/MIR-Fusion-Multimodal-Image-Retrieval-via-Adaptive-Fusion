"""Run the official SugarCrepe image/caption-pair protocol on a reproducible subset."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

from config import Settings
from evaluation.runs import Run, sample_rows
from models.clip_encoder import ClipEncoder
from utils.data_loader import decode_image

TASKS = ("add_att", "add_obj", "replace_att", "replace_obj", "replace_rel", "swap_att", "swap_obj")
ANNOTATIONS = "https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/main/data/"
COCO = "http://images.cocodataset.org/val2017/"


def download(url, target):
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = None
    for attempt in range(3):
        try:
            with urlopen(url, timeout=20) as response:
                raw = response.read()
            break
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429:
                raise
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
    temporary.replace(target)


def design(root, limit, seed):
    files = {task: (root / f"{task}.json").read_bytes() for task in TASKS}
    examples = []
    for offset, (task, raw) in enumerate(files.items()):
        records = list(json.loads(raw).items())
        for index in sample_rows(len(records), limit, seed + offset):
            identity, row = records[index]
            if not re.fullmatch(r"\d{12}\.jpg", row["filename"]):
                raise ValueError(f"Invalid official COCO filename: {row['filename']}")
            examples.append((f"{task}/{identity}", task, row))
    return examples, {task: sha256(raw).hexdigest() for task, raw in files.items()}


def prepare(args):
    for task in TASKS:
        filename = f"{task}.json"
        download(ANNOTATIONS + filename, args.root / filename)
    cases, _ = design(args.root, args.per_task, args.seed)
    image_names = sorted({row["filename"] for _, _, row in cases})
    def stage_image(filename):
        try:
            download(COCO + filename, args.root / "images" / filename)
        except (URLError, TimeoutError) as exc:
            return f"{filename} ({exc})"
        return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        failures = [error for error in pool.map(stage_image, image_names) if error]
    if failures:
        raise OSError(f"Missing {len(failures)} COCO images after retry: {', '.join(failures[:5])}")
    print(f"Staged {len(cases)} caption pairs using {len(image_names)} COCO images", flush=True)


def evaluate(args):
    import torch

    torch.set_num_threads(2)
    settings = replace(Settings.from_env(), device=args.device)
    cases, hashes = design(args.root, args.per_task, args.seed)
    config = {"protocol": "official SugarCrepe caption-pair scoring on sampled cases", "seed": args.seed,
              "per_task": args.per_task, "annotation_sha256": hashes, "image_source": COCO,
              "model": settings.model_key(), "device": settings.device}
    with Run(settings.results, "sugarcrepe", config, args.output, args.resume) as run:
        pending = [entry for entry in cases if entry[0] not in run.rows]
        if pending:
            encoder = ClipEncoder(settings)
        for offset in range(0, len(pending), 16):
            chunk = pending[offset:offset + 16]
            raw = [(args.root / "images" / row["filename"]).read_bytes() for _, _, row in chunk]
            pixels = [decode_image(image) for image in raw]
            captions = [text for _, _, row in chunk for text in (row["caption"], row["negative_caption"])]
            images = encoder.images(pixels)
            texts = encoder.texts(captions).reshape(len(chunk), 2, -1)
            scores = np.einsum("bd,bnd->bn", images, texts)
            for (identity, task, row), (positive, negative), image in zip(chunk, scores, raw, strict=True):
                run.add(identity, task=task, image=row["filename"], sha256=sha256(image).hexdigest(), positive_score=float(positive),
                        negative_score=float(negative), correct=bool(positive > negative))
        categories = {}
        for task in TASKS:
            selected = [row for row in run.rows.values() if row["task"] == task]
            categories[task] = {"count": len(selected), "accuracy": sum(row["correct"] for row in selected) / len(selected)}
        run.finish(sample_count=len(run.rows), subtask_metrics=categories,
                   accuracy=sum(row["correct"] for row in run.rows.values()) / len(run.rows),
                   timing_boundary="Batch quality evaluation. Each image scores one positive and one hard-negative caption.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.per_task < 1 or args.seed < 0:
        parser.error("Use a positive limit and nonnegative seed")
    try:
        (prepare if args.mode == "prepare" else evaluate)(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"SugarCrepe failed. {exc}\n")


if __name__ == "__main__":
    main()
