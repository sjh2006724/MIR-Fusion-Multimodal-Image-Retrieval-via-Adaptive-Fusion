"""FashionIQ validation data and immutable identifiers."""
import hashlib
import os
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from PIL import Image
from config import ROOT
from evaluation.runs import json_text
from utils.cache import read_json
from utils.data_loader import decode_image

def results_dir(settings):
    return settings.results / "fashioniq"

def data_dir():
    return Path(os.getenv("VECTO_FASHIONIQ", ROOT / "data_fashioniq")).resolve()


CATEGORIES = ("dress", "shirt", "toptee")


OFFICIAL = "f71b16c3b09ef03b02c0fed160fa072fb3b8aa16"


MIRROR = "4eb0446c2ab6917f65ff11ee8f063fba5f98a6ff"


@dataclass(frozen=True)
class Query:
    id: str
    category: str
    reference_id: str
    captions: tuple[str, str]

    @property
    def edit(self):
        parts = [s.strip().rstrip(".").strip() for s in self.captions]
        return ". ".join(part for part in parts if part) + "."


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def object_hash(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def image_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise ValueError(f"Invalid image ID: {value!r}")
    return value


def official_protocol(folder):
    files, galleries, population = {}, {}, {}
    for category in CATEGORIES:
        img_file = folder / "image_splits" / f"split.{category}.val.json"
        cap_file = folder / "captions" / f"cap.{category}.val.json"
        for p in (img_file, cap_file):
            files[p.relative_to(folder).as_posix()] = file_hash(p)
        pool = [image_id(item) for item in read_json(img_file)]
        if len(pool) != len(set(pool)):
            raise ValueError(f"{category} has duplicate gallery IDs")
        candidates = set(pool)
        galleries[category] = sorted(pool)
        population[category] = []
        for index, row in enumerate(read_json(cap_file), 1):
            reference, target = image_id(row["candidate"]), image_id(row["target"])
            if reference == target or {reference, target} - candidates:
                raise ValueError(f"{category} query {index} violates the official gallery contract")
            captions = row["captions"]
            if (len(captions) != 2 or any(not isinstance(x, str) for x in captions)
                    or not any(x.strip(" .") for x in captions)):
                raise ValueError(f"{category} query {index} needs two relative captions")
            query = Query(f"{category}-val-{index:04d}", category, reference, tuple(captions))
            population[category].append((query, target))
    return files, galleries, population


def mirror_images(data, parquet, needed):
    import pyarrow.parquet as pq

    images, failures, duplicates = {}, {}, 0
    suffixes = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
    folder = data / "images"
    folder.mkdir(exist_ok=True)
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=128, columns=["id", "img"]):
        for row in batch.to_pylist():
            iid = image_id(str(row["id"]))
            if iid not in needed:
                continue
            blob = row["img"] and row["img"]["bytes"]
            if not blob:
                failures[iid] = "empty embedded image"
                continue
            digest = hashlib.sha256(blob).hexdigest()
            if iid in images:
                if images[iid]["sha256"] != digest:
                    raise ValueError(f"Image mirror includes conflicting bytes for {iid}")
                duplicates += 1
                continue
            try:
                with Image.open(BytesIO(blob)) as im:
                    extension = suffixes[im.format]
                    im.load()
                    size = list(im.size)
            except (OSError, ValueError, KeyError) as exc:
                failures[iid] = str(exc)
                continue
            path = folder / (iid + extension)
            if not path.is_file() or file_hash(path) != digest:
                staged = path.with_suffix(".part")
                staged.write_bytes(blob)
                staged.replace(path)
            images[iid] = {"path": path.relative_to(data).as_posix(), "sha256": digest, "size": size}
    return images, failures, duplicates


def local_images(data, needed):
    files = {}
    for path in sorted((data / "images").iterdir()):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path.stem in needed:
            if path.stem in files:
                raise ValueError(f"Multiple local paths for {path.stem}")
            files[path.stem] = path
    images, failures = {}, {}
    for iid, path in files.items():
        try:
            image = decode_image(path.read_bytes())
        except (OSError, ValueError) as exc:
            failures[iid] = str(exc)
            continue
        images[iid] = {"path": path.relative_to(data).as_posix(), "sha256": file_hash(path), "size": list(image.size)}
    return images, failures, 0


class Data:
    def __init__(self, settings):
        self.root = data_dir()
        self.output = results_dir(settings)
        self.split = read_json(self.output / "split.json")
        self.manifest = read_json(self.output / "manifest.json")
        if object_hash(self.manifest) != self.split["manifest_sha256"]:
            raise ValueError("FashionIQ manifest differs from the preselected protocol")
        self.files = self.manifest["image_files"]

    def queries(self, role):
        return [Query(q["id"], q["category"], q["reference_id"], tuple(q["captions"]))
                for q in self.split["queries"][role]]

    def ids(self, category, scope):
        return self.split["smoke_gallery" if scope == "smoke" else "gallery"][category]

    def path(self, iid):
        return self.root / self.files[iid]["path"]

    def raw(self, iid):
        return self.path(iid).read_bytes()

    def image(self, iid):
        return decode_image(self.raw(iid))
