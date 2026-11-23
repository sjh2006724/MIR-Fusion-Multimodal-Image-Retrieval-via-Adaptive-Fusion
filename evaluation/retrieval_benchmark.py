"""Evaluate held-out Flickr30K descriptions against their corresponding gallery images."""

import argparse
import json
import os
import platform
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from config import CAPTIONS_PER_IMAGE, Settings
from evaluation.benchmark import KS
from models.blip_reranker import BlipReranker, blip_options
from models.clip_encoder import ClipEncoder
from retrieval.bm25 import BM25Index, tokenize
from retrieval.index_builder import BuildOptions, QueryOptions
from retrieval.index_manager import load_or_build
from retrieval.search_engine import search_vectors
from retrieval.text_search import (
    BLIP, BM25, CLIP, HYBRID, DEFAULT_RRF_K, TextRetriever, reciprocal_rank_fusion,
)
from utils.cache import Embeddings, available_caches
from utils.data_loader import fetch_images

REPORT_VERSION = 1
CANDIDATE_GRID = (20, 50, 100)
RRF_GRID = (10, 30, 60)
TOP_K = max(KS)


def held_out_queries(records, seed, limit):
    """Hold out one caption per image and remove all token-identical copies."""
    rng = np.random.default_rng(seed)
    positions = rng.integers(CAPTIONS_PER_IMAGE, size=len(records))
    texts = [record.captions[position] for record, position in zip(records, positions, strict=True)]
    excluded = frozenset(map(tokenize, texts))
    rows = np.arange(len(records))
    if limit is not None and limit < len(rows):
        rows = np.sort(np.random.default_rng(seed + 1).choice(rows, limit, replace=False))
    queries = [(int(row), int(positions[row]), texts[row]) for row in rows]
    return queries, excluded


def _recalls(ranks):
    ranks = np.asarray(ranks)
    return {f"r{k}": float(np.mean((ranks > 0) & (ranks <= k))) for k in KS}


def _rank(found, target):
    return next((rank for rank, row in enumerate(found, 1) if row == target), 0)


def _make_retriever(settings, bundle, encoder, excluded):
    options = BuildOptions("Flat")
    index = load_or_build(settings.indexes, bundle, options)
    bm25 = BM25Index.build(bundle.records, excluded)
    return TextRetriever(bundle.records, encoder, index, options, QueryOptions(), bm25)


def _tune_hybrid(bundle, retriever, queries, depths):
    started = perf_counter()
    outcomes = {(depth, k0): [] for depth in depths for k0 in RRF_GRID}
    for row, position, text in queries:
        vector = np.asarray(bundle.texts[row * CAPTIONS_PER_IMAGE + position:row * CAPTIONS_PER_IMAGE + position + 1])
        semantic = search_vectors(vector, retriever.semantic_index, retriever.build, retriever.query, max(depths))
        lexical = retriever.bm25.search(text, max(depths))
        for (depth, k0), ranks in outcomes.items():
            hits = reciprocal_rank_fusion(semantic[:depth], lexical[:depth], k0)
            ranks.append(_rank((hit.row for hit in hits[:TOP_K]), row))
    sweep = [{"depth": depth, "k0": k0, **_recalls(ranks)} for (depth, k0), ranks in outcomes.items()]
    chosen = max(sweep, key=lambda item: (item["r10"], item["r5"], item["r1"], -item["depth"], -item["k0"]))
    return chosen, sweep, (perf_counter() - started) * 1000


def _time_search(retriever, queries, method, depth, k0=DEFAULT_RRF_K, **kwargs):
    ranks, candidate_ranks, timings = [], [], defaultdict(list)
    retriever.search(queries[0][2], method, TOP_K, depth=depth, k0=k0, **kwargs)
    for target, _, text in queries:
        result = retriever.search(text, method, TOP_K, depth=depth, k0=k0, **kwargs)
        ranks.append(_rank((hit.row for hit in result.hits), target))
        if method == BLIP:
            candidate_ranks.append(_rank(result.candidates, target))
        for key, value in result.timings.items():
            timings[key].append(value)
    stats = {key: float(np.mean(values)) for key, values in timings.items()}
    row = {"method": method, **_recalls(ranks), "timing_ms": stats,
           "p95_ms": float(np.percentile(timings["total_ms"], 95))}
    if method == HYBRID:
        row.update(depth=depth, k0=k0)
    if method == BLIP:
        row.update(depth=depth, candidate_recall=float(np.mean(np.asarray(candidate_ranks) > 0)),
                   before=_recalls(candidate_ranks))
    return row, np.asarray(ranks)


def _candidate_baselines(retriever, encoder, queries, depths):
    ranks = []
    for target, _, text in queries:
        vector = encoder.texts([text])
        found = search_vectors(vector, retriever.semantic_index, retriever.build, retriever.query, max(depths))
        ranks.append(_rank((row for row, _ in found), target))
    ranks = np.asarray(ranks)
    return [
        {"depth": depth, "recall": float(np.mean((ranks > 0) & (ranks <= depth))), "before": _recalls(ranks)}
        for depth in depths
    ]


def _evaluate_blip(retriever, reranker, data, queries, depths, batch_size):
    # Load gallery bytes once so the timings describe warmed retrieval and actual ITM inference.
    began = perf_counter()
    images = fetch_images(data, retriever.records)
    load_ms = (perf_counter() - began) * 1000
    rows = []
    for depth in depths:
        print(f"BLIP · {depth} 张候选 · {len(queries)} 条查询", flush=True)
        row, _ = _time_search(
            retriever, queries, BLIP, depth, reranker=reranker,
            load_images=lambda records: {record.id: images[record.id] for record in records},
            batch_size=batch_size,
        )
        rows.append(row)
    return rows, load_ms


def _complementarity(clip, bm25, hybrid):
    output = []
    for k in KS:
        a, b, c = ((rank > 0) & (rank <= k) for rank in (clip, bm25, hybrid))
        output.append({
            "k": k, "clip_only_hits": int(np.sum(a & ~b)), "bm25_only_hits": int(np.sum(b & ~a)),
            "both_hit": int(np.sum(a & b)), "neither_hit": int(np.sum(~a & ~b)),
            "hybrid_wins_vs_clip": int(np.sum(c & ~a)), "hybrid_losses_vs_clip": int(np.sum(a & ~c)),
        })
    return output


def run(settings, validation, test, args):
    import faiss
    import torch

    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    gallery_sizes = (len(validation.records), len(test.records))
    if min(gallery_sizes) < TOP_K:
        raise ValueError("validation 和 test 图库均须有至少 10 张图片")
    depths = sorted({min(size, min(gallery_sizes)) for size in CANDIDATE_GRID})
    validation_queries, validation_excluded = held_out_queries(validation.records, args.seed, args.query_limit)
    began = perf_counter()
    encoder = ClipEncoder(settings)
    clip_loading_ms = (perf_counter() - began) * 1000
    validation_search = _make_retriever(settings, validation, encoder, validation_excluded)
    chosen, sweep, tuning_ms = _tune_hybrid(validation, validation_search, validation_queries, depths)
    print(f"Validation · Hybrid depth={chosen['depth']} k0={chosen['k0']}", flush=True)

    blip_source, _ = blip_options(settings)
    blip = {"model": blip_source, "status": "not_run", "reason": "本次命令跳过模型加载"}
    reranker = None
    validation_blip = []
    chosen_depth = None
    if not args.skip_blip:
        try:
            begin = perf_counter()
            reranker = BlipReranker(settings)
            blip.update(device=reranker.device, batch_size=args.blip_batch,
                        model_loading_ms=(perf_counter() - begin) * 1000)
            validation_blip, blip["validation_gallery_load_ms"] = _evaluate_blip(
                validation_search, reranker, settings.data, validation_queries, depths, args.blip_batch
            )
            chosen_depth = max(
                validation_blip, key=lambda row: (row["r10"], row["r5"], row["r1"], -row["depth"])
            )["depth"]
            print(f"Validation · BLIP depth={chosen_depth}", flush=True)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            reranker = None
            blip["reason"] = str(exc).splitlines()[0]
            print(f"BLIP 尚未测试 · {blip['reason']}", flush=True)

    test_queries, test_excluded = held_out_queries(test.records, args.seed, args.query_limit)
    test_search = _make_retriever(settings, test, encoder, test_excluded)
    rows, ranks = [], {}
    for method in (CLIP, BM25, HYBRID):
        print(f"Test · {method} · {len(test_queries)} 条查询", flush=True)
        row, ranks[method] = _time_search(test_search, test_queries, method, chosen["depth"], chosen["k0"])
        rows.append(row)
    blip_rows = []
    if reranker:
        try:
            blip_rows, blip["test_gallery_load_ms"] = _evaluate_blip(
                test_search, reranker, settings.data, test_queries, depths, args.blip_batch
            )
        except (OSError, RuntimeError, ValueError) as exc:
            blip["reason"] = f"test 推理失败。{str(exc).splitlines()[0]}"
            print(f"BLIP 尚未完成测试 · {blip['reason']}", flush=True)
    if blip_rows:
        for row in blip_rows:
            row["selected_on_validation"] = row["depth"] == chosen_depth
        rows.extend(blip_rows)
        candidate_baselines = [
            {"depth": row["depth"], "recall": row["candidate_recall"], "before": row["before"]} for row in blip_rows
        ]
        blip.update(status="measured", reason=None)
    else:
        candidate_baselines = _candidate_baselines(test_search, encoder, test_queries, depths)

    return {
        "version": REPORT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gallery": {key: test.manifest[key] for key in ("key", "count", "split", "limit", "model")},
        "validation": {
            "gallery_count": len(validation.records), "gallery_key": validation.manifest["key"],
            "query_count": len(validation_queries), "hybrid_grid": sweep, "hybrid_selected": chosen,
            "tuning_ms": tuning_ms, "blip_grid": validation_blip, "blip_selected_depth": chosen_depth,
            "bm25_caption_count": len(validation_search.bm25.owners),
        },
        "protocol": "one seed-selected caption per image, all token-identical copies excluded from BM25",
        "bm25_caption_count": len(test_search.bm25.owners),
        "query_count": len(test_queries), "query_limit": args.query_limit, "seed": args.seed,
        "query_ids": [[test.records[row].id, position] for row, position, _ in test_queries],
        "threads": args.threads, "faiss": faiss.__version__, "torch": torch.__version__,
        "platform": platform.platform(), "clip_device": encoder.device, "clip_model_loading_ms": clip_loading_ms,
        "blip": blip, "candidate_baselines": candidate_baselines, "rows": rows,
        "complementarity": _complementarity(ranks[CLIP], ranks[BM25], ranks[HYBRID]),
    }


def save_report(root: Path, report):
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = root / f"retrieval-{stamp}-{report['gallery']['key']}.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, prefix=".retrieval-", delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.close()
            os.replace(temp, target)
        finally:
            file.close()
            temp.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description="先在 validation 选参，再在 test 评测 CLIP、BM25、Hybrid 和 BLIP")
    parser.add_argument("--query-limit", type=int, help="每个划分采用相同采样上限，默认为每图一条")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--blip-batch", type=int, default=8)
    parser.add_argument("--skip-blip", action="store_true", help="只评测三种检索模式与 CLIP 候选召回")
    args = parser.parse_args()
    if min(args.threads, args.blip_batch) < 1 or args.seed < 0 or (args.query_limit is not None and args.query_limit < 1):
        parser.error("线程数、批量大小和查询数量必须为正数，seed 必须为非负数")
    settings = Settings.from_env()
    try:
        caches = available_caches(settings)
        bundles = []
        for split in ("validation", "test"):
            cache = next((info for info in caches if info["split"] == split and info["limit"] is None), None)
            if not cache:
                raise FileNotFoundError(f"缺少完整 {split} 向量缓存，请先运行 python prepare.py --split {split}")
            bundles.append(Embeddings.load(settings.embeddings / cache["key"]))
        validation, test = bundles
        if {record.filename for record in validation.records} & {record.filename for record in test.records}:
            raise ValueError("validation 与 test 出现重叠图片")
        path = save_report(settings.results, run(settings, validation, test, args))
        print(f"实验报告 · {path}")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"检索评测失败：{exc}\n")


if __name__ == "__main__":
    main()
