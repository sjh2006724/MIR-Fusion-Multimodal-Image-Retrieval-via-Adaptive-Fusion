import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from config import Settings
from cuelens.compact_review import PROTOCOL as COMPACT_PROTOCOL
from cuelens.evaluate import models, prepared, queries
from cuelens.features import FACETS
from cuelens.gallery import Gallery, SPACES, build_options, build_space_index
from cuelens.search import JOINT, Query, Search
from evaluation.runs import Run, duration_stats
from retrieval.index_builder import ALGORITHMS, QueryOptions, build_index, query_parameters
from utils.cache import read_json
from utils.data_loader import decode_image


def elapsed(start):
    return (perf_counter() - start) * 1000


def _profile(index, options, vectors, exact):
    k = exact.shape[1]
    params = query_parameters(options, QueryOptions(nprobe=max(1, options.nlist // 4)), k)
    index.search(vectors[0:1], k, params=params)
    latencies, overlaps = [], []
    for row, vector in enumerate(vectors):
        started = perf_counter()
        _, labels = index.search(vector[None], k, params=params)
        latencies.append(elapsed(started))
        overlaps.append(len(set(labels[0]) & set(exact[row])) / k)
    return float(np.mean(overlaps)), duration_stats(latencies)


def benchmark(gallery, args, settings):
    import torch

    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    encoder, appearance, _ = models(settings, gallery)
    engine = Search(gallery, encoder, appearance)
    sample = rng.choice(len(gallery.photos), min(args.query_count, len(gallery.photos)), replace=False)
    workloads = []
    query_meta = read_json(args.queries) if args.queries else {}
    reviewed = query_meta.get("stage") == "reviewed"
    compact = query_meta.get("review_protocol") == COMPACT_PROTOCOL
    if args.queries:
        workload = queries(args.queries, gallery, reviewed)
        for record, query, image, features in prepared(engine, workload, None):
            workloads.append((record["id"], query, image, features, record["judgments"]))
    else:
        for number, row in enumerate(sample):
            photo = gallery.photos[row]
            image = decode_image(gallery.raw(photo))
            facet = tuple(FACETS)[number % len(FACETS)]
            query = Query(gallery.regions[gallery.roots[row][0]].box, facet,
                          args.target, reference_id=photo.id)
            workloads.append((photo.id, query, image, engine.features(query, image), {}))
    config = {
        "dataset": gallery.info["dataset"], "split": gallery.info["split"], "gallery": gallery.info,
        "protocol": "compact-human-pool-efficiency" if reviewed and compact else
                    "human-pool-efficiency" if reviewed else
                    "pilot-unlabeled-efficiency" if args.queries else "unlabeled-efficiency",
        "seed": args.seed, "queries": len(workloads), "threads": args.threads, "device": encoder.device,
        "gpu": torch.cuda.get_device_name() if encoder.device == "cuda" else None, "depths": args.depth,
        "target": None if args.queries else args.target,
    }
    with Run(settings.results, "cuelens-efficiency", config, args.output) as run:
        for space in SPACES:
            features = (
                [item[3]["text"] for item in workloads] if space in ("global", "semantic") else
                [item[3]["attribute"] for item in workloads if item[1].facet == space]
            )
            if not features:
                continue
            features = np.ascontiguousarray(features, dtype=np.float32)
            matrix = gallery.vectors[space]
            # Prefixes preserve matching image sets between global and regional runs.
            for image_count in sorted({max(1, len(gallery.photos) // 2), len(gallery.photos)}):
                count = image_count if space == "global" else sum(region.image < image_count for region in gallery.regions)
                build = build_options("Flat", count)
                flat = build_index(matrix[:count], build)
                _, exact = flat.search(features, min(10, count))
                for algorithm in gallery.info["algorithms"]:
                    if algorithm == "IVF-PQ" and count < 78:
                        continue
                    options = build_options(algorithm, count)
                    started = perf_counter()
                    index = build_space_index(matrix[:count], options)
                    build_ms = elapsed(started)
                    recall, timings = _profile(index, options, features, exact)
                    run.add(f"{space}/{image_count}/{algorithm}", group="ann", space=space, algorithm=algorithm,
                            images=image_count, vectors=count, query_count=len(features), ann_recall10=recall,
                            p50_ms=timings["p50_ms"], p95_ms=timings["p95_ms"],
                            build_ms=build_ms, bytes=faiss.serialize_index(index).nbytes)
        for algorithm in gallery.info["algorithms"]:
            indexes = {space: faiss.read_index(str(gallery.path / f"{space}-{algorithm}.faiss")) for space in SPACES}
            search = Search(replace(gallery, indexes=indexes), encoder, appearance, algorithm)
            for depth in args.depth:
                search.run(workloads[0][1], workloads[0][2], min(10, depth), depth, methods=(JOINT,))
                rows = []
                for key, query, image, _, pool in workloads:
                    _, timing = search.run(query, image, min(10, depth), depth, methods=(JOINT,))
                    positives = {name for name, label in pool.items() if label.get("grade") in (1, 2)}
                    candidates = {gallery.photos[i].id for i in timing["text_rows"] + timing["visual_rows"]}
                    rows.append(timing | {"query_id": key, "candidate_recall": len(positives & candidates) /
                                         len(positives) if positives else None})
                timing = duration_stats([row["total_ms"] for row in rows])
                index_timing = duration_stats([row["recall_ms"] for row in rows])
                values = [row["candidate_recall"] for row in rows if row["candidate_recall"] is not None]
                run.add(f"{algorithm}/{depth}", group="pipeline", algorithm=algorithm, depth=depth,
                        p50_ms=timing["p50_ms"], p95_ms=timing["p95_ms"], recall_p95_ms=index_timing["p95_ms"],
                        qps=len(rows) * 1000 / sum(row["total_ms"] for row in rows),
                        candidate_recall=float(np.mean(values)) if values else None,
                        queries=rows)
        for space in SPACES:
            for algorithm in gallery.info["algorithms"]:
                path = gallery.path / f"{space}-{algorithm}.faiss"
                probe = subprocess.run([sys.executable, "-B", "-m", "evaluation.index_memory", str(path)],
                                       capture_output=True, text=True)
                run.add(f"rss/{space}/{algorithm}", group="memory", space=space, algorithm=algorithm,
                        rss_bytes=int(probe.stdout.strip()) if probe.returncode == 0 else None,
                        bytes=path.stat().st_size)
        report = list(run.rows.values())
        run.finish(status="completed" if reviewed else "partial", sample_count=len(workloads),
                   summaries=[{k: v for k, v in row.items() if k != "queries"} for row in report])


def main():
    parser = argparse.ArgumentParser(description="E3 多粒度 FAISS 效率、ANN Recall 与流水线延迟")
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--queries", type=Path, help="真实 pilot 查询，人工复核后可测标注池候选召回")
    parser.add_argument("--query-count", type=int, default=12)
    parser.add_argument("--depth", type=int, nargs="+", default=[10, 30, 50])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", default="a person")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.query_count, *args.depth) < 1:
        parser.error("线程、查询数量和候选深度须为正数")
    try:
        gallery = Gallery.load(args.gallery.resolve(), None)
        if not set(ALGORITHMS) <= set(gallery.info["algorithms"]):
            raise ValueError("E3 图库需构建 Flat、HNSW 和 IVF-Flat 索引")
        benchmark(gallery, args, Settings.from_env())
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        parser.exit(1, f"CueLens E3 失败：{exc}\n")


if __name__ == "__main__":
    main()
