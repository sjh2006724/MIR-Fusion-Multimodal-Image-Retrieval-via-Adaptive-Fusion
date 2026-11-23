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
    import faiss

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    count, dim = vectors.shape
    if count < 1 or dim < 1:
        raise ValueError("构建索引需要至少一条非空向量")
    if options.algorithm == "Flat":
        index = faiss.IndexFlatIP(dim)
    elif options.algorithm == "IVF-Flat":
        if not 1 <= options.nlist <= count:
            raise ValueError("nlist 必须在 1 和图库图片数之间")
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, options.nlist, faiss.METRIC_INNER_PRODUCT)
        index.cp.seed = 42
        index.train(vectors)
    elif options.algorithm == "HNSW":
        if options.m < 2 or options.ef_construction < options.m:
            raise ValueError("HNSW 要求 M ≥ 2，且 efConstruction ≥ M")
        index = faiss.IndexHNSWFlat(dim, options.m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = options.ef_construction
    else:
        raise ValueError(f"未知索引：{options.algorithm}")
    index.add(vectors)
    return index


def query_parameters(options: BuildOptions, query: QueryOptions, k: int):
    import faiss

    # Per-call parameters keep the cached FAISS indexes read-only across sessions.
    if options.algorithm == "IVF-Flat":
        params = faiss.SearchParametersIVF()
        params.nprobe = max(1, min(query.nprobe, options.nlist))
        return params
    if options.algorithm == "HNSW":
        params = faiss.SearchParametersHNSW()
        params.efSearch = max(k, query.ef_search)
        return params
    return None
