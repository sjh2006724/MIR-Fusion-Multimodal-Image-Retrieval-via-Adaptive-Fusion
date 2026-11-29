"""Model-fingerprinted, resumable gallery and query caches."""

from time import perf_counter

import numpy as np
from filelock import FileLock

from cuelens.cir.dataset import file_hash, object_hash
from evaluation.runs import atomic_json
from utils.cache import read_json
from .protocol import output


def _save(path, **arrays):
    staged = path.with_suffix(".partial")
    with staged.open("wb") as stream:
        np.savez(stream, **arrays)
    staged.replace(path)


def _check(vectors, rows, dimension):
    if (vectors.shape != (rows, dimension) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)):
        raise ValueError("Cache contains invalid normalized embeddings")


def gallery_cache(settings, data, model, scope, ids, *, batch, block=100):
    ids = sorted(set(ids))
    image_hash = object_hash([[i, data.files[i]["sha256"]] for i in ids])
    metadata = {"model": model.identity, "ids_sha256": object_hash(ids), "image_hash": image_hash, "rows": len(ids),
                "storage_dtype": "float32", "dimension": model.dimension, "batch": batch, "block": block}
    root = output(settings) / "gallery" / model.name / scope
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / "gallery.json"
    matrixfile = root / "vectors.npy"
    with FileLock(str(root / "build.lock"), timeout=0):
        if receipt.is_file():
            existing = read_json(receipt)
            if existing["config"] != metadata or file_hash(matrixfile) != existing["vectors_sha256"]:
                raise ValueError(f"Invalid gallery fingerprint: {root}")
            return np.load(matrixfile, mmap_mode="r"), existing
        seal = root / "config.json"
        if seal.is_file() and read_json(seal) != metadata:
            raise ValueError(f"Cannot resume a different gallery configuration: {root}")
        atomic_json(seal, metadata)
        atomic_json(root / "ids.json", ids)
        elapsed, fresh = 0.0, 0.0
        staged = matrixfile.with_suffix(".partial")
        matrix = np.lib.format.open_memmap(staged, mode="w+", dtype=np.float32, shape=(len(ids), model.dimension))
        for first in range(0, len(ids), block):
            group = ids[first:first + block]
            cache = root / f"{first:06d}.npz"
            if not cache.is_file():
                start = perf_counter()
                batches = (group[j:j + batch] for j in range(0, len(group), batch))
                values = np.concatenate([model.images([data.image(i) for i in current]) for current in batches])
                _check(values, len(group), model.dimension)
                milliseconds = (perf_counter() - start) * 1000
                _save(cache, values=values, ids=np.asarray(group), milliseconds=milliseconds)
                fresh += milliseconds
            with np.load(cache, allow_pickle=False) as saved:
                values = saved["values"]
                if saved["ids"].tolist() != group:
                    raise ValueError(f"Gallery block has different image IDs: {cache}")
                _check(values, len(group), model.dimension)
                elapsed += float(saved["milliseconds"].item())
                matrix[first:first + len(group)] = values
            if first % (5 * block) == 0 or first + len(group) == len(ids):
                print(f"{model.name} {scope}: {first + len(group)}/{len(ids)}", flush=True)
        matrix.flush()
        del matrix
        staged.replace(matrixfile)
        result = {"config": metadata, "vectors_sha256": file_hash(matrixfile), "vectors_bytes": matrixfile.stat().st_size,
                  "encode_ms": elapsed, "new_encode_ms": fresh, "load_ms": model.load_ms}
        atomic_json(receipt, result)
    return np.load(matrixfile, mmap_mode="r"), result


def gallery(settings, name, scope="full"):
    root = output(settings) / "gallery" / name / scope
    record = read_json(root / "gallery.json")
    ids = read_json(root / "ids.json")
    vector_path = root / "vectors.npy"
    if file_hash(vector_path) != record["vectors_sha256"]:
        raise ValueError(f"Gallery vector checksum changed: {root}")
    matrix = np.load(vector_path, mmap_mode="r")
    if object_hash(ids) != record["config"]["ids_sha256"] or matrix.shape != (
        len(ids), record["config"]["dimension"]
    ):
        raise ValueError(f"Gallery row alignment changed: {root}")
    return {i: j for j, i in enumerate(ids)}, matrix, record


def encode_views(model, image, spec):
    tasks = [({"image": image} if use_image else {}) |
             ({"text": text} if text else {}) | ({"instruction": instruction} if instruction else {})
             for _, use_image, text, instruction in spec]
    rows = model.encode(tasks)
    _check(rows, len(spec), model.dimension)
    return dict(zip((x[0] for x in spec), rows, strict=True))


def query_cache(settings, model, data, reference, spec, *, role, version, read_only=False):
    root = output(settings) / "queries" / model.name / role
    root.mkdir(parents=True, exist_ok=True)
    meta = {"model": model.identity, "reference": reference, "image_sha256": data.files[reference]["sha256"],
            "views": spec, "version": version}
    key = object_hash(meta)
    path = root / f"{key}.npz"
    with FileLock(str(path.with_suffix(".lock")), timeout=0):
        if not path.is_file():
            if read_only:
                raise FileNotFoundError(f"Missing encoded query cache: {path}")
            start = perf_counter()
            rows = np.stack(list(encode_views(model, data.image(reference), spec).values()))
            elapsed = (perf_counter() - start) * 1000
            _save(path, vectors=rows, metadata=key, milliseconds=elapsed)
            atomic_json(path.with_suffix(".json"), meta)
        with np.load(path, allow_pickle=False) as receipt:
            if str(receipt["metadata"]) != key:
                raise ValueError(f"Query fingerprint mismatch: {path}")
            values = receipt["vectors"]
            _check(values, len(spec), model.dimension)
            return dict(zip((x[0] for x in spec), values, strict=True)), float(receipt["milliseconds"].item())
