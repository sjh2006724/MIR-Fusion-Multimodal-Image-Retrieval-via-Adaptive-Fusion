"""Nested Flickr30K galleries with index-only single-query FAISS timings."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from time import perf_counter

import faiss
import numpy as np

from config import CAPTIONS_PER_IMAGE, Settings
from evaluation.metrics import recall_at_k
from evaluation.protocols import KS, check_splits
from evaluation.runs import Run, common_options, duration_stats, gallery_info, get_bundle, sample_rows
from retrieval.index_builder import BuildOptions, QueryOptions, empty_index, query_parameters

SIZES = {"smoke": (1000,), "subset": (1000, 5000, 10000, 31014), "full": (1000, 5000, 10000, 31014)}
LIMITS = {"smoke": 32, "subset": 300, "full": None}


def gallery_rows(records, seed):
    test = [i for i, record in enumerate(records) if record.split == "test"]
    distractors = [i for i, record in enumerate(records) if record.split != "test"]
    return np.asarray(test + np.random.default_rng(seed).permutation(distractors).tolist(), dtype=np.int64), len(test)


def measure(index, build, options, vectors, repeats):
    top_k = max(KS)
    params = query_parameters(build, options, top_k)
    for vector in vectors[:32]:
        index.search(vector[None, :], top_k, params=params)
    timing = []
    found = np.empty((len(vectors), top_k), dtype=np.int64)
    for repeat in range(repeats):
        for row, vector in enumerate(vectors):
            start = perf_counter()
            _, labels = index.search(vector[None, :], top_k, params=params)
            timing.append((perf_counter() - start) * 1000)
            if repeat == 0:
                found[row] = labels[0]
    return found, duration_stats(timing)


def measure_online(index, build, options, encoder, texts):
    params = query_parameters(build, options, max(KS))
    encode, search, total = [], [], []
    for text in texts:
        began = perf_counter()
        vector = encoder.texts([text])
        encoded = perf_counter()
        index.search(vector, max(KS), params=params)
        finished = perf_counter()
        encode.append((encoded - began) * 1000)
        search.append((finished - encoded) * 1000)
        total.append((finished - began) * 1000)
    return {"encode": duration_stats(encode), "search": duration_stats(search), "total": duration_stats(total)}


def benchmark(settings, args):
    faiss.omp_set_num_threads(1)
    bundle = get_bundle(settings, "all")
    check_splits(bundle.records)
    ordering, targets = gallery_rows(bundle.records, args.seed)
    sampled = np.asarray(sample_rows(targets * CAPTIONS_PER_IMAGE, LIMITS[args.profile], args.seed), dtype=np.int64)
    relevant = sampled // CAPTIONS_PER_IMAGE
    slots = sampled % CAPTIONS_PER_IMAGE
    vectors = np.ascontiguousarray(bundle.texts[ordering[relevant] * CAPTIONS_PER_IMAGE + slots])
    train_rows = [i for i, record in enumerate(bundle.records) if record.split == "train"]
    train_limit = 2500 if args.profile == "smoke" else len(train_rows)
    training = bundle.images[np.asarray(train_rows)[sample_rows(len(train_rows), train_limit, args.seed)]]
    sizes = [min(size, len(ordering)) for size in SIZES[args.profile] if size >= targets]
    config = {"profile": args.profile, "seed": args.seed, "gallery": gallery_info(bundle), "query_split": "test",
              "sizes": sizes, "training_split": "train", "training_count": len(training), "threads": 1,
              "repeats": args.repeats, "pq_m": args.pq_m, "pq_nbits": args.pq_bits, "ivf_iterations": 8, "dimension": vectors.shape[1]}
    online = sample_rows(len(sampled), args.online_limit, args.seed + 1) if args.online_limit else []
    texts = [bundle.records[ordering[relevant[i]]].captions[slots[i]] for i in online]
    if online:
        config |= {"online_sample_count": len(online), "online_device_requested": settings.device}
    with Run(settings.results, "ann", config, args.output, args.resume) as run:
        encoder = None
        cold_ms = None
        if online:
            import torch
            from models.clip_encoder import ClipEncoder

            torch.set_num_threads(1)
            began = perf_counter()
            encoder = ClipEncoder(settings)
            encoder.texts([texts[0]])
            cold_ms = (perf_counter() - began) * 1000
        for size in dict.fromkeys(sizes):
            base = bundle.images[ordering[:size]]
            nlist = 25 if size <= 1000 else 64 if size <= 10000 else 128
            ivf = [QueryOptions(nprobe=n) for n in (1, 4, 8, 16, 32) if n <= nlist]
            hnsw = [QueryOptions(ef_search=n) for n in (16, 32, 64, 128)]
            profiles = [(BuildOptions("Flat"), [QueryOptions()]), (BuildOptions("IVF-Flat", nlist=nlist), ivf),
                        (BuildOptions("HNSW", m=16, ef_construction=80), hnsw),
                        (BuildOptions("IVF-PQ", nlist=nlist), ivf)]
            exact = None
            for build, options in profiles:
                keys = [f"{size}/{build.algorithm}/{option.nprobe}/{option.ef_search}" for option in options]
                if build.algorithm != "Flat" and all(key in run.rows for key in keys):
                    continue
                start = perf_counter()
                if build.algorithm == "IVF-PQ" and len(training) < 39 * 2**args.pq_bits:
                    for key in keys:
                        if key not in run.rows:
                            run.add(key, size=size, algorithm=build.algorithm, skipped="insufficient PQ training vectors")
                    continue
                index = empty_index(base.shape[1], build, training, pq_m=args.pq_m, nbits=args.pq_bits,
                                    seed=args.seed, iterations=8)
                allocated_ms = (perf_counter() - start) * 1000
                start = perf_counter()
                index.add(base)
                add_ms = (perf_counter() - start) * 1000
                storage = int(faiss.serialize_index(index).nbytes)
                for option, key in zip(options, keys, strict=True):
                    if key in run.rows and build.algorithm != "Flat":
                        continue
                    labels, timing = measure(index, build, option, vectors, args.repeats)
                    if exact is None:
                        exact = labels
                    if key in run.rows:
                        continue
                    metrics = {}
                    for k in KS:
                        metrics[f"task_r{k}"], metrics[f"ann_r{k}"] = recall_at_k(labels, relevant, exact, k)
                    fields = {"online_timing": measure_online(index, build, option, encoder, texts)} if online else {}
                    run.add(key, size=size, algorithm=build.algorithm, build=asdict(build), options=asdict(option),
                            timing=timing, storage_bytes=storage, initialize_train_ms=allocated_ms, add_ms=add_ms,
                            build_ms=allocated_ms + add_ms, **metrics, **fields)
                print(f"ANN {size} · {build.algorithm}", flush=True)
        run.finish(sample_count=len(vectors), failure_count=0, rows=list(run.rows.values()),
                   query_ids=[f"{bundle.records[ordering[row]].id}#{slot}" for row, slot in zip(relevant, slots)],
                   composition={str(size): dict(Counter(bundle.records[i].split for i in ordering[:size])) for size in sizes},
                   online_query_ids=[f"{bundle.records[ordering[relevant[i]]].id}#{slots[i]}" for i in online],
                   online_clip_cold_and_warmup_ms=cold_ms, online_device=encoder.device if encoder else None,
                   timing_boundary="CPU FAISS index-only, one cached query after warmup; optional live text-to-neighbors includes encoding but excludes render and cold load")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--online-limit", type=int, default=0)
    parser.add_argument("--pq-m", type=int, choices=(32, 64), default=32)
    parser.add_argument("--pq-bits", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0 or args.online_limit < 0:
        parser.error("Repeats must be positive and seed nonnegative")
    settings = Settings.from_env()
    benchmark(replace(settings, device=args.device) if args.device else settings, args)


if __name__ == "__main__":
    main()
