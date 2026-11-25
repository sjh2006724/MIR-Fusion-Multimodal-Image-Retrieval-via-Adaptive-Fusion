import argparse
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from filelock import FileLock

from config import Settings
from constraints.grounder import GroundingDino, model_identity
from cuelens.features import DinoFeatures, crop, describe
from cuelens.gallery import Photo, save_gallery
from cuelens.paco import Paco
from cuelens.regions import propose
from evaluation.runs import atomic_json, now, provenance
from models.clip_encoder import ClipEncoder
from retrieval.index_builder import ALGORITHMS
from utils.cache import fingerprint
from utils.data_loader import Flickr30k, decode_image

DINO_SOURCE = "facebook/dinov2-small"


def _paco_samples(dataset, root, limit):
    for item in dataset.images(root, limit):
        image = decode_image(item.file.read_bytes())
        yield Photo(item.id, *image.size, file=item.file.relative_to(root).as_posix()), image


def _flickr_samples(dataset, limit):
    for batch in dataset.batches(8, limit):
        for record, image in batch:
            yield Photo(record.id, *image.size, parquet=asdict(record) | {"captions": []}), image


def _detect(detector, image, vocabulary):
    # Short prompts keep the complete fixed vocabulary inside the tokenizer's context.
    for offset in range(0, len(vocabulary), 15):
        yield from detector.infer_phrase(image, ". ".join(vocabulary[offset:offset + 15]) + ".")


def build(settings, args):
    import faiss
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
        faiss.omp_set_num_threads(args.threads)
    root = (args.images or settings.data).resolve()
    detector = None
    paco = None
    if args.dataset == "paco":
        if not args.annotations or not args.images or args.split not in ("train", "val", "test"):
            raise ValueError("PACO-LVIS 需要 --annotations、--images 和官方 train/val/test 划分")
        paco = Paco(args.annotations, args.split)
        selected = list(paco.images(root, args.limit))
        if not selected:
            raise ValueError("PACO 图库为空")
        samples = _paco_samples(paco, root, args.limit)
        vocabulary = paco.object_names()
        if not vocabulary and not args.grid:
            raise ValueError("PACO 标注缺少对象类别词表")
        if not args.grid:
            detector = GroundingDino(settings)
        name = "PACO-LVIS"
        signature = {
            "annotations": paco.signature(),
            "images": fingerprint({"files": [[item.id, item.file.stat().st_size, item.file.stat().st_mtime_ns]
                                             for item in selected]}),
        }
    else:
        dataset = Flickr30k(root, "validation" if args.split == "val" else args.split)
        samples = _flickr_samples(dataset, args.limit)
        signature = dataset.signature()
        vocabulary = []
        name = "Flickr30K"

    appearance_source = args.appearance
    appearance_identity = None if appearance_source == "clip" else model_identity(
        appearance_source, settings.model_cache, ("model.safetensors", "pytorch_model.bin")
    )
    info = {
        "dataset": name, "split": args.split, "limit": args.limit, "image_root": str(root), "source": signature,
        "clip": settings.model_key(), "appearance": appearance_source, "appearance_model": appearance_identity,
        "proposals": "Grounding DINO + 多尺度子窗口" if detector else "网格候选 + 多尺度子窗口",
        "detector": detector.identity if detector else None, "vocabulary": vocabulary,
        "protocol": "detected-objects" if detector else "grid-proposals",
        "region_cap": args.region_cap, "feature_version": 1,
    }
    key = fingerprint(info | {"version": 1, "algorithms": args.algorithms})
    target = settings.indexes / "cuelens" / f"{args.dataset}-{args.split}-{key}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock"):
        if (target / "manifest.json").is_file():
            print(f"复用图库 {target}", flush=True)
            return target
        started = perf_counter()
        encoder = ClipEncoder(settings)
        appearance = None if appearance_source == "clip" else DinoFeatures(settings, appearance_source, encoder.device)
        photos, regions = [], []
        global_vectors, semantic, color, pattern, external = [], [], [], [], []
        whole_batch, crops = [], []
        for photo, image in samples:
            current = propose(
                image, len(photos), len(regions),
                _detect(detector, image, vocabulary) if detector else (), args.region_cap,
            )
            photos.append(photo)
            regions.extend(current)
            whole_batch.append(image)
            for region in current:
                local = crop(image, region.box)
                color.append(describe(local, "color"))
                pattern.append(describe(local, "pattern"))
                crops.append(local)
                if len(crops) == args.batch_size:
                    semantic.extend(encoder.images(crops))
                    if appearance:
                        external.extend(appearance.encode(crops))
                    crops.clear()
            if len(whole_batch) == args.batch_size:
                global_vectors.extend(encoder.images(whole_batch))
                whole_batch.clear()
            if len(photos) % 10 == 0:
                print(f"{len(photos)} 张图 · {len(regions)} 个候选区域", flush=True)
        if not photos:
            raise ValueError("图库为空")
        if whole_batch:
            global_vectors.extend(encoder.images(whole_batch))
        if crops:
            semantic.extend(encoder.images(crops))
            if appearance:
                external.extend(appearance.encode(crops))
        vectors = {
            "global": np.asarray(global_vectors), "semantic": np.asarray(semantic),
            "color": np.asarray(color), "pattern": np.asarray(pattern),
            "appearance": np.asarray(external) if appearance else np.asarray(semantic),
        }
        if detector:
            info["detector"] = detector.identity
        if appearance:
            info["appearance_model"] = model_identity(
                appearance_source, settings.model_cache, ("model.safetensors", "pytorch_model.bin")
            )
        info.update(key=key, created_at=now(), feature_seconds=perf_counter() - started,
                    device=encoder.device, environment=provenance())
        if paco:
            info["coverage"] = paco.coverage(photo.id for photo in photos)
        with TemporaryDirectory(dir=target.parent, prefix=".build-") as work:
            stage = Path(work) / "gallery"
            stage.mkdir()
            save_gallery(stage, info, photos, regions, vectors, args.algorithms)
            os.replace(stage, target)
        print(f"CueLens 图库 · {target}", flush=True)
        return target


def main():
    parser = argparse.ArgumentParser(description="构建 CueLens 全局、区域及属性索引，人工标注仅用于统计")
    parser.add_argument("--dataset", choices=("paco", "flickr"), default="paco")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--limit", type=int, help="按 ID 取固定图库子集")
    parser.add_argument("--appearance", help="DINOv2 模型 ID 或本地路径，clip 使用区域 CLIP 代理")
    parser.add_argument("--grid", action="store_true", help="用网格区域进行诊断")
    parser.add_argument("--region-cap", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--coverage-only", type=Path, help="只统计标注覆盖并写入指定 JSON")
    args = parser.parse_args()
    args.appearance = args.appearance or (DINO_SOURCE if args.dataset == "paco" else "clip")
    if min(args.batch_size, args.region_cap, args.threads) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("批量、区域上限、线程和图库图片数必须为正数")
    try:
        if args.coverage_only:
            if not args.annotations:
                raise ValueError("--coverage-only 需要 --annotations")
            atomic_json(args.coverage_only, Paco(args.annotations, args.split).coverage())
        else:
            build(Settings.from_env(), args)
    except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"CueLens 准备失败：{exc}\n")


if __name__ == "__main__":
    main()
