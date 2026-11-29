"""E6: time fresh requests and record offline gallery costs separately."""

import argparse
from time import perf_counter

import numpy as np

from config import Settings
from cuelens.cir.dataset import CATEGORIES
from cuelens.cir.retrieval import folder
from evaluation.runs import atomic_json, now
from utils.cache import read_json
from .live import BASE, FASHION, QWEN, Live
from .protocol import load, output


def percentiles(rows):
    return {key: {"p50": float(np.quantile([r[key] for r in rows], .5)),
                  "p95": float(np.quantile([r[key] for r in rows], .95))}
            for key in rows[0] if key != "id"}


def original_gallery(settings):
    milliseconds, size, indexes = 0., 0, 0
    for category in CATEGORIES:
        path = folder(settings, "full", category)
        receipt = read_json(path / "manifest.json")
        milliseconds += receipt["encode_ms"]
        size += (path / "vectors.npy").stat().st_size
        indexes += sum(p.stat().st_size for p in path.iterdir() if p.suffix in (".faiss", ".index"))
    return {"offline_encode_ms": milliseconds, "vectors_bytes": size, "index_bytes": indexes}


def time_method(settings, method, base_device=None):
    import torch
    root = output(settings)
    queries, _, _, data = load(settings)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    engine = Live(settings, data, method, base_device=base_device)
    load_ms = (perf_counter() - start) * 1000
    rows, warmup = [], []
    ready_cats = set()
    for q in queries["efficiency"]:
        first = q.category not in ready_cats
        if first:
            begin = perf_counter()
            engine.rank(data.image(q.reference_id), q.captions, q.category, (q.reference_id,))
            elapsed = (perf_counter() - begin) * 1000
            warmup.append({"category": q.category, "cold_request_ms": elapsed})
            ready_cats.add(q.category)
        # Every measured row encodes the input anew with that category's gallery loaded.
        begin = perf_counter()
        result = engine.rank(data.image(q.reference_id), q.captions, q.category, (q.reference_id,))
        rows.append({"id": q.id, "request_ms": (perf_counter() - begin) * 1000, **result["timing"]})
    report = {"method": method, "recorded_at": now(), "n": len(rows), "requests": percentiles(rows), "rows": rows,
              "base_device": str(engine.base.model.device), "auxiliary_device": engine.encoder.device if engine.encoder else None,
              "cold_start_ms": load_ms + warmup[0]["cold_request_ms"],
              "cold_first_category": warmup, "total_run_ms": (perf_counter() - start) * 1000,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
              "base_gallery": original_gallery(settings),
              "auxiliary_gallery": {"offline_encode_ms": engine.receipt["encode_ms"], "index_bytes": 0,
                                    "vectors_bytes": engine.receipt["vectors_bytes"]} if engine.encoder else None,
              "hardware": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"}
    key = {BASE: "base", FASHION: "fashion", QWEN: "qwen"}[method]
    atomic_json(root / f"e6-{key}.json", report)
    print(f"E6 {method}: {report['requests']['request_ms']}; cold {report['cold_start_ms']:.0f} ms", flush=True)


def combine(settings):
    root = output(settings)
    reports = {name: read_json(root / f"e6-{name}.json") for name in ("base", "fashion", "qwen")}
    atomic_json(root / "e6.json", {"profiles": reports,
                                "scope": "Thirty pre-registered development queries. Warm and cold requests were freshly encoded. Configured devices are shown per profile."})


if __name__ == "__main__":
    options = {"base": BASE, "fashion": FASHION, "qwen": QWEN}
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=(*options, "combine"))
    parser.add_argument("--base-device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.method == "combine":
        combine(settings)
    else:
        time_method(settings, options[args.method], args.base_device)
