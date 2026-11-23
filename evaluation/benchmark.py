import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from config import CAPTIONS_PER_IMAGE, SPLITS, Settings
from evaluation.metrics import recall_at_k
from retrieval.index_builder import BuildOptions, QueryOptions, build_index, default_nlist, query_parameters
from utils.cache import Embeddings, available_caches

KS = (1, 5, 10)
REPORT_VERSION = 1


def select_queries(bundle, split, limit, seed):
    relevant = np.array([
        row for row, record in enumerate(bundle.records) if split == "all" or record.split == split
    ], dtype=np.int64)
    ids = (relevant[:, None] * CAPTIONS_PER_IMAGE + np.arange(CAPTIONS_PER_IMAGE)).ravel()
    if not len(ids):
        raise ValueError(f"当前图库缓存中没有 {split} 查询。请选择对应划分或使用 --query-split all")
    if limit is not None and len(ids) > limit:
        ids = np.sort(np.random.default_rng(seed).choice(ids, limit, replace=False))
    return np.ascontiguousarray(bundle.texts[ids]), ids // CAPTIONS_PER_IMAGE, ids


def measure(index, build, query, vectors, repeats):
    k = max(KS)
    params = query_parameters(build, query, k)
    for vector in vectors[:32]:
        index.search(vector[None, :], k, params=params)
    labels = np.empty((len(vectors), k), dtype=np.int64)
    timings = np.empty((repeats, len(vectors)), dtype=np.float64)
    for repeat in range(repeats):
        for row, vector in enumerate(vectors):
            batch = vector[None, :]
            start = perf_counter()
            _, found = index.search(batch, k, params=params)
            timings[repeat, row] = (perf_counter() - start) * 1000
            if repeat == 0:
                labels[row] = found[0]
    return labels, float(timings.mean()), float(np.percentile(timings, 95))


def measure_index_size(index):
    import faiss

    with TemporaryDirectory(prefix="vectosearch-index-") as directory:
        path = Path(directory) / "index.faiss"
        faiss.write_index(index, str(path))
        memory = subprocess.check_output(
            [sys.executable, "-m", "evaluation.index_memory", str(path)], text=True
        )
        return path.stat().st_size, int(memory.strip())


def run(bundle, args):
    import faiss

    count = len(bundle.records)
    if count < max(KS):
        raise ValueError("Recall@10 需要图库至少包含 10 张图片")
    faiss.omp_set_num_threads(args.threads)
    vectors, relevant, ids = select_queries(bundle, args.query_split, args.query_limit, args.seed)
    nlist = args.nlist if args.nlist is not None else default_nlist(count)
    if not 1 <= nlist <= count:
        raise ValueError("nlist 必须在 1 和图库图片数之间")
    main_nprobe = max(1, nlist // 4)
    ivf_options = [main_nprobe]
    hnsw_options = [64]
    if not args.no_sweep:
        ivf_options += sorted({1, min(4, nlist), nlist} - {main_nprobe})
        hnsw_options += [16, 128]
    profiles = (
        (BuildOptions("Flat"), [QueryOptions()]),
        (
            BuildOptions("IVF-Flat", nlist=nlist),
            [QueryOptions(nprobe=value) for value in ivf_options],
        ),
        (
            BuildOptions("HNSW", m=args.m, ef_construction=args.ef_construction),
            [QueryOptions(ef_search=value) for value in hnsw_options],
        ),
    )

    rows = []
    exact = None
    for build, query_options in profiles:
        start = perf_counter()
        index = build_index(bundle.images, build)
        build_seconds = perf_counter() - start
        storage_bytes, rss_bytes = measure_index_size(index)
        for number, query in enumerate(query_options):
            params = {}
            if build.algorithm == "IVF-Flat":
                params = {"nprobe": query.nprobe}
            elif build.algorithm == "HNSW":
                params = {"efSearch": query.ef_search}
            print(f"{build.algorithm} · {params or '精确搜索'} · {len(vectors):,} 条查询", flush=True)
            labels, mean_ms, p95_ms = measure(index, build, query, vectors, args.repeats)
            if exact is None:
                exact = labels
            row = {
                "algorithm": build.algorithm,
                "primary": number == 0,
                "build": asdict(build),
                "query": params,
                "build_s": build_seconds,
                "storage_bytes": storage_bytes,
                "rss_bytes": rss_bytes,
                "mean_ms": mean_ms,
                "p95_ms": p95_ms,
            }
            for k in KS:
                row[f"task_r{k}"], row[f"ann_r{k}"] = recall_at_k(labels, relevant, exact, k)
            rows.append(row)
        del index

    return {
        "version": REPORT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gallery": {key: bundle.manifest[key] for key in ("key", "count", "split", "limit", "model", "dimension", "device")},
        "query_split": args.query_split,
        "query_count": len(vectors),
        "query_caption_ids": ids.tolist(),
        "threads": args.threads,
        "repeats": args.repeats,
        "seed": args.seed,
        "faiss": faiss.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or os.getenv("PROCESSOR_IDENTIFIER", ""),
        "rows": rows,
    }


def save_report(root: Path, report):
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = root / f"benchmark-{stamp}-{report['gallery']['key']}.json"
    with TemporaryDirectory(dir=root, prefix=".report-") as directory:
        temp = Path(directory) / target.name
        with temp.open("w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temp, target)
    return target


def main():
    parser = argparse.ArgumentParser(description="在同一图库和 Flickr30K 文本查询集上评测三种 FAISS 索引")
    parser.add_argument("--split", choices=("all", *SPLITS), default="test", help="图库缓存划分")
    parser.add_argument("--cache-key", help="精确指定图库缓存目录名")
    parser.add_argument("--query-split", choices=("all", *SPLITS), default="test")
    parser.add_argument("--query-limit", type=int, help="固定种子采样的查询数量，默认使用整个查询划分")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--nlist", type=int)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=80)
    parser.add_argument("--no-sweep", action="store_true")
    args = parser.parse_args()
    if min(args.repeats, args.threads) < 1 or (args.query_limit is not None and args.query_limit < 1):
        parser.error("threads、repeats、query-limit 必须大于 0")
    settings = Settings.from_env()
    try:
        choices = [
            info for info in available_caches(settings)
            if (info["key"] == args.cache_key if args.cache_key else info["split"] == args.split)
        ]
        if not choices:
            raise FileNotFoundError("找不到匹配的图库缓存，请先运行 python prepare.py")
        bundle = Embeddings.load(settings.embeddings / choices[0]["key"])
        path = save_report(settings.results, run(bundle, args))
        print(f"实验报告 · {path}")
    except (OSError, ImportError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"评测失败：{exc}\n")


if __name__ == "__main__":
    main()
