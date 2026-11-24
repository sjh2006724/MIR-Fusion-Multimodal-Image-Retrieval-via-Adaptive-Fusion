from dataclasses import dataclass
from math import sqrt

import numpy as np

ALGORITHMS = ("Flat", "IVF-Flat", "HNSW")


def default_nlist(size: int) -> int:
    return min(256, max(1, min(int(sqrt(size)), size // 39)))


@dataclass(frozen=True)
class BuildOptions:
    algorithm: str
    nlist: int = 0
    m: int = 0
    ef_construction: int = 0


@dataclass(frozen=True)
class QueryOptions:
    nprobe: int = 1
    ef_search: int = 64


def build_index(vectors: np.ndarray, options: BuildOptions):
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or min(vectors.shape) < 1:
        raise ValueError("构建索引需要至少一条非空向量")
    index = empty_index(vectors.shape[1], options, vectors)
    index.add(vectors)
    return index


def empty_index(dim, options, training=None, *, pq_m=32, nbits=4, seed=42, iterations=None):
    import faiss

    if dim < 1:
        raise ValueError("索引维度必须为正数")
    if options.algorithm == "Flat":
        index = faiss.IndexFlatIP(dim)
    elif options.algorithm in ("IVF-Flat", "IVF-PQ"):
        if training is None or not 1 <= options.nlist <= len(training):
            raise ValueError("nlist 必须在 1 和训练向量数之间")
        quantizer = faiss.IndexFlatIP(dim)
        if options.algorithm == "IVF-PQ":
            if pq_m < 1 or dim % pq_m or not 1 <= nbits <= 8 or len(training) < 39 * 2**nbits:
                raise ValueError("PQ 维数或训练样本数量不满足要求")
            index = faiss.IndexIVFPQ(quantizer, dim, options.nlist, pq_m, nbits, faiss.METRIC_INNER_PRODUCT)
            index.pq.cp.seed = seed
            if iterations is not None:
                index.pq.cp.niter = iterations
        else:
            index = faiss.IndexIVFFlat(quantizer, dim, options.nlist, faiss.METRIC_INNER_PRODUCT)
        index.cp.seed = seed
        if iterations is not None:
            index.cp.niter = iterations
        index.train(np.ascontiguousarray(training, dtype=np.float32))
    elif options.algorithm == "HNSW":
        if options.m < 2 or options.ef_construction < options.m:
            raise ValueError("HNSW 要求 M ≥ 2，且 efConstruction ≥ M")
        index = faiss.IndexHNSWFlat(dim, options.m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = options.ef_construction
    else:
        raise ValueError(f"未知索引：{options.algorithm}")
    return index


def query_parameters(options: BuildOptions, query: QueryOptions, k: int):
    import faiss

    # Per-call parameters keep the cached FAISS indexes read-only across sessions.
    if options.algorithm in ("IVF-Flat", "IVF-PQ"):
        params = faiss.SearchParametersIVF()
        params.nprobe = max(1, min(query.nprobe, options.nlist))
        return params
    if options.algorithm == "HNSW":
        params = faiss.SearchParametersHNSW()
        params.efSearch = max(k, query.ef_search)
        return params
    return None
