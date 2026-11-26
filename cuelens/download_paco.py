"""Fetch a reproducible image subset from the official PACO-LVIS split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

from cuelens.paco import Paco, coco_path
from evaluation.runs import atomic_json


COCO_BUCKET = "https://s3.amazonaws.com/images.cocodataset.org/"


def download(root, relative):
    target = root / relative
    if target.is_file() and target.stat().st_size > 32:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = COCO_BUCKET + relative
    for attempt in range(3):
        try:
            try:
                with urlopen(url, timeout=25) as response:
                    data = response.read()
            except HTTPError as exc:
                split, filename = relative.split("/")
                if exc.code not in (403, 404) or split not in ("train2017", "val2017"):
                    raise
                alternate = "val2017" if split == "train2017" else "train2017"
                with urlopen(f"{COCO_BUCKET}{alternate}/{filename}", timeout=25) as response:
                    data = response.read()
            if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
                raise ValueError(f"无效 JPEG {url}")
            pending = target.with_suffix(".part")
            pending.write_bytes(data)
            pending.replace(target)
            return
        except (OSError, ValueError, HTTPException):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if min(args.limit, args.workers) < 1:
        parser.error("图片数和并发数须为正整数")
    paco = Paco(args.annotations, args.split)
    rows = paco.image_rows()
    indexes = np.random.default_rng(args.seed).choice(len(rows), min(len(rows), args.limit), replace=False)
    images = [rows[index] for index in sorted(indexes)]
    paths = {coco_path(item): item["id"] for item in images}
    if None in paths:
        raise ValueError(f"无法识别 COCO 图片路径 {paths[None]}")
    work = sorted(paths)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for number, _ in enumerate(executor.map(lambda path: download(args.images, path), work), 1):
            if number % 50 == 0:
                print(f"{args.split} · {number}/{len(work)} 张图片", flush=True)
    atomic_json(args.output, {
        "split": args.split, "image_ids": [str(item["id"]) for item in images],
        "annotations_sha256": paco.signature(), "limit": args.limit, "seed": args.seed,
        "source": COCO_BUCKET,
    })


if __name__ == "__main__":
    main()
