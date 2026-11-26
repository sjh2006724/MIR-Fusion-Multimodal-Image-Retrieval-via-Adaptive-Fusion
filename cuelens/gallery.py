import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
from filelock import FileLock

from config import ROOT
from cuelens.regions import Region
from evaluation.runs import atomic_json
from retrieval.index_builder import ALGORITHMS, BuildOptions, build_index, default_nlist, empty_index
from utils.cache import read_json
from utils.data_loader import Record, fetch_images

SPACES = ("global", "semantic", "color", "pattern", "appearance")
VERSION = 1
CUE_ALGORITHMS = (*ALGORITHMS, "IVF-PQ")


@dataclass(frozen=True)
class Photo:
    id: str
    width: int
    height: int
    file: str | None = None
    parquet: dict | None = None


def build_options(name, size):
    return BuildOptions(name, nlist=default_nlist(size)) if name in ("IVF-Flat", "IVF-PQ") else (
        BuildOptions(name, m=16, ef_construction=80) if name == "HNSW" else BuildOptions(name)
    )


def build_space_index(matrix, options):
    if options.algorithm != "IVF-PQ":
        return build_index(matrix, options)
    dimension = matrix.shape[1]
    subquantizers = next(m for m in range(min(16, dimension), 0, -1) if dimension % m == 0)
    bits = min(4, (len(matrix) // 39).bit_length() - 1)
    index = empty_index(dimension, options, matrix, pq_m=subquantizers, nbits=bits)
    index.add(np.ascontiguousarray(matrix, dtype=np.float32))
    return index


def add_algorithm(path, algorithm):
    with FileLock(str(path) + ".lock"):
        gallery = Gallery.load(path, None)
        if algorithm in gallery.info["algorithms"]:
            return
        index_sizes, index_build_ms = _write_indexes(path, gallery.vectors, (algorithm,))
        for space in gallery.vectors:
            gallery.info["index_bytes"][space].update(index_sizes[space])
            gallery.info["index_build_ms"][space].update(index_build_ms[space])
        gallery.info["algorithms"].append(algorithm)
        atomic_json(path / "manifest.json", gallery.info)


@dataclass
class Gallery:
    path: Path
    info: dict
    photos: list[Photo]
    regions: list[Region]
    vectors: dict
    indexes: dict
    roots: list
    children: dict

    @classmethod
    def load(cls, path, algorithm="Flat"):
        info = read_json(path / "manifest.json")
        if info["version"] != VERSION:
            raise ValueError("CueLens 图库缓存版本不兼容，请重新构建")
        metadata = read_json(path / "gallery.json")
        photos = [Photo(**row) for row in metadata["photos"]]
        regions = [Region(**(row | {"box": tuple(row["box"])})) for row in metadata["regions"]]
        vectors, indexes = {}, {}
        for space in SPACES:
            vectors[space] = np.load(path / f"{space}.npy", allow_pickle=False, mmap_mode="r")
            count = len(photos) if space == "global" else len(regions)
            if vectors[space].shape != (count, info["dimensions"][space]):
                raise ValueError(f"{space} 向量与图库元数据不一致")
            if algorithm is not None:
                indexes[space] = faiss.read_index(str(path / f"{space}-{algorithm}.faiss"))
                if (indexes[space].ntotal, indexes[space].d) != vectors[space].shape:
                    raise ValueError(f"{space} 的 FAISS 索引与特征不一致")
        roots, children = [[] for _ in photos], {}
        for row, region in enumerate(regions):
            if not 0 <= region.image < len(photos):
                raise ValueError(f"区域 {region.id} 缺少有效图片")
            if region.parent == row:
                roots[region.image].append(row)
                children[row] = []
            if region.parent not in children or regions[region.parent].image != region.image:
                raise ValueError(f"区域 {region.id} 的父对象不属于同一张图")
            x1, y1, x2, y2 = region.box
            a, b, c, d = regions[region.parent].box
            photo = photos[region.image]
            if not (0 <= a <= x1 < x2 <= c <= photo.width and 0 <= b <= y1 < y2 <= d <= photo.height):
                raise ValueError(f"区域 {region.id} 不在父对象或原图边界内")
            children[region.parent].append(row)
        return cls(path, info, photos, regions, vectors, indexes, roots, children)

    def raw(self, photo):
        return read_photo((ROOT / self.info["image_root"]).resolve(), photo)


def read_photo(root, photo):
    if photo.file:
        path = (root / photo.file).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"图片 {photo.id} 的路径超出图库目录")
        return path.read_bytes()
    record = Record(**photo.parquet)
    return fetch_images(root, [record])[record.id]


def _write_indexes(path, vectors, algorithms):
    index_sizes = {}
    index_build_ms = {}
    for space, matrix in vectors.items():
        index_sizes[space] = {}
        index_build_ms[space] = {}
        for name in algorithms:
            start = perf_counter()
            index = build_space_index(matrix, build_options(name, len(matrix)))
            index_build_ms[space][name] = (perf_counter() - start) * 1000
            file = path / f"{space}-{name}.faiss"
            faiss.write_index(index, str(file))
            index_sizes[space][name] = file.stat().st_size
    return index_sizes, index_build_ms


def save_gallery(path, info, photos, regions, vectors, algorithms):
    dimensions = {}
    for space, matrix in vectors.items():
        dimensions[space] = matrix.shape[1]
        np.save(path / f"{space}.npy", matrix, allow_pickle=False)
    index_sizes, index_build_ms = _write_indexes(path, vectors, algorithms)
    metadata = {"photos": [asdict(item) for item in photos], "regions": [asdict(item) for item in regions]}
    (path / "gallery.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    unknown = sum(region.parent == i and region.confidence is None for i, region in enumerate(regions))
    parents = sum(region.parent == i for i, region in enumerate(regions))
    manifest = info | {
        "version": VERSION, "images": len(photos), "regions": len(regions), "objects": parents - unknown,
        "unknown_roots": unknown, "child_regions": len(regions) - parents,
        "algorithms": list(algorithms), "dimensions": dimensions, "index_bytes": index_sizes,
        "index_build_ms": index_build_ms,
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def available_galleries(root):
    galleries = []
    for file in sorted(root.glob("*/manifest.json")):
        try:
            info = read_json(file)
            if info["version"] == VERSION:
                galleries.append((file.parent, info))
        except (OSError, ValueError, KeyError):
            continue
    return sorted(galleries, key=lambda item: (item[1]["dataset"] != "PACO-LVIS", -item[1]["images"], item[0].name))
