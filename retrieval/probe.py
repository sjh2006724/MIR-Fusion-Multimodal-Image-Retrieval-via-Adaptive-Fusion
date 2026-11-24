"""Shared retrieval stages for evaluation and adaptive search."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from retrieval.search_engine import search_vectors
from retrieval.text_search import TextHit, reciprocal_rank_fusion


@dataclass(frozen=True)
class Probe:
    vector: np.ndarray
    dense: list
    sparse: list
    hits: list[TextHit]
    timing: dict[str, float]


def run_probe(retriever, text, depth=100, k0=10, vector=None, dense_limit=None):
    timing = {}
    start = perf_counter()
    if vector is None:
        vector = retriever.encoder.texts([text])
        timing["clip_encode_ms"] = (perf_counter() - start) * 1000
    start = perf_counter()
    dense = search_vectors(vector, retriever.semantic_index, retriever.build,
                           retriever.query, dense_limit or depth)
    timing["faiss_ms"] = (perf_counter() - start) * 1000
    sparse = []
    if retriever.bm25 is not None:
        start = perf_counter()
        sparse = retriever.bm25.search(text, dense_limit or depth)
        timing["bm25_ms"] = (perf_counter() - start) * 1000
        start = perf_counter()
        hits = reciprocal_rank_fusion(dense[:depth], sparse[:depth], k0)
        timing["rrf_ms"] = (perf_counter() - start) * 1000
    else:
        hits = [TextHit(row, score, clip_rank=rank, clip_score=score)
                for rank, (row, score) in enumerate(dense[:depth], 1)]
    return Probe(vector, dense, sparse, hits[:depth], timing)


def prefix_rerank(ranking, scores):
    depth = len(scores)
    order = sorted(range(depth), key=lambda i: -scores[i])
    return [ranking[i] for i in order] + ranking[depth:]


def normalized_scores(scores):
    scores = np.asarray(scores, dtype=float)
    if not len(scores):
        return scores
    span = scores.max() - scores.min()
    return (scores - scores.min()) / span if span > 0 else np.full(len(scores), 0.5)
