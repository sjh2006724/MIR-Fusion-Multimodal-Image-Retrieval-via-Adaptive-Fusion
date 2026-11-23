import json
import os
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock

from config import CAPTIONS_PER_IMAGE, Settings
from models.clip_encoder import ClipEncoder
from utils.data_loader import Flickr30k, Record

CACHE_VERSION = 1


def fingerprint(payload: dict) -> str:
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return sha256(data).hexdigest()[:20]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Embeddings:
    path: Path
    manifest: dict
    records: list[Record]
    images: np.ndarray
    texts: np.ndarray

    @classmethod
    def load(cls, path: Path):
        manifest = read_json(path / "manifest.json")
        if manifest["version"] != CACHE_VERSION or manifest["key"] != path.name:
            raise ValueError(f"向量缓存版本或标识不匹配：{path}")
        records = [Record(**(item | {"captions": tuple(item["captions"])}))
                   for item in read_json(path / "records.json")]
        images = np.load(path / "images.npy", mmap_mode="r", allow_pickle=False)
        texts = np.load(path / "texts.npy", mmap_mode="r", allow_pickle=False)
        n = len(records)
        dim = manifest["dimension"]
        if (
            n != manifest["count"] or n < 1
            or images.shape != (n, dim) or texts.shape != (n * CAPTIONS_PER_IMAGE, dim)
            or images.dtype != np.float32 or texts.dtype != np.float32
        ):
            raise ValueError(f"向量缓存的条目数、维度或类型不匹配：{path}")
        return cls(path, manifest, records, images, texts)


def cache_spec(settings: Settings, dataset: Flickr30k, split: str, limit: int | None):
    return {
        "version": CACHE_VERSION,
        "data": dataset.signature(),
        "split": split,
        "limit": limit,
        "model": settings.model_key(),
    }


def available_caches(settings: Settings):
    caches = []
    model = settings.model_key()
    signatures = {}
    for path in sorted(settings.embeddings.glob("*/manifest.json")):
        try:
            info = read_json(path)
            spec = {field: info[field] for field in ("version", "data", "split", "limit", "model")}
            split = spec["split"]
            if spec["version"] != CACHE_VERSION or spec["model"] != model:
                continue
            if fingerprint(spec) != info["key"] or info["key"] != path.parent.name:
                continue
            if split not in signatures:
                signatures[split] = Flickr30k(settings.data, split).signature()
            if signatures[split] == spec["data"] and all(
                (path.parent / name).is_file() for name in ("records.json", "images.npy", "texts.npy")
            ):
                caches.append(info)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(caches, key=lambda info: (info["split"] != "test", -info["count"], info["key"]))


def prepare_embeddings(settings, split, limit, batch_size, text_batch_size, progress=print):
    if min(batch_size, text_batch_size) < 1 or (limit is not None and limit < 1):
        raise ValueError("批量大小和图片数量上限必须大于 0")
    dataset = Flickr30k(settings.data, split)
    spec = cache_spec(settings, dataset, split, limit)
    key = fingerprint(spec)
    settings.embeddings.mkdir(parents=True, exist_ok=True)
    target = settings.embeddings / key
    with FileLock(str(target) + ".lock"):
        if target.is_dir():
            progress(f"复用向量缓存 {key}")
            return Embeddings.load(target)
        count = dataset.count()
        if limit is not None:
            count = min(count, limit)
        if count == 0:
            raise ValueError("所选划分没有图片")
        encoder = ClipEncoder(settings)
        progress(f"提取 {count:,} 张图和 {count * CAPTIONS_PER_IMAGE:,} 条描述 · {encoder.device}")
        with TemporaryDirectory(dir=settings.embeddings, prefix=".build-") as directory:
            temp = Path(directory)
            stage = temp / "bundle"
            stage.mkdir()
            records, dimension = _write_arrays(
                stage, dataset, encoder, count, batch_size, text_batch_size, progress
            )
            if dataset.signature() != spec["data"] or settings.model_key() != spec["model"]:
                raise RuntimeError("提取过程中数据集或模型文件发生变化，请重新运行")
            manifest = spec | {
                "key": key, "count": count, "dimension": dimension, "device": encoder.device,
            }
            (stage / "records.json").write_text(
                json.dumps([asdict(record) for record in records], ensure_ascii=False),
                encoding="utf-8",
            )
            (stage / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(stage, target)
    return Embeddings.load(target)


def _write_arrays(stage, dataset, encoder, count, batch_size, text_batch_size, progress):
    records = []
    ids = set()
    dimension = None
    with (stage / "images.npy").open("wb") as images, (stage / "texts.npy").open("wb") as texts:
        for batch in dataset.batches(batch_size, count):
            photo_vectors = encoder.images([image for _, image in batch])
            if dimension is None:
                dimension = photo_vectors.shape[1]
                for file, rows in ((images, count), (texts, count * CAPTIONS_PER_IMAGE)):
                    np.lib.format.write_array_header_2_0(
                        file, {"descr": "<f4", "fortran_order": False, "shape": (rows, dimension)}
                    )
            captions = []
            for record, _ in batch:
                if record.id in ids:
                    raise ValueError(f"重复图片 ID：{record.id}")
                ids.add(record.id)
                records.append(record)
                captions.extend(record.captions)
            images.write(np.asarray(photo_vectors, dtype="<f4").tobytes())
            for offset in range(0, len(captions), text_batch_size):
                vectors = encoder.texts(captions[offset:offset + text_batch_size])
                texts.write(np.asarray(vectors, dtype="<f4").tobytes())
            progress(f"  {len(records):,} / {count:,} 张")
    if len(records) != count or dimension is None:
        raise ValueError(f"Parquet 元数据预计 {count} 张，实际读到 {len(records)} 张")
    return records, dimension
