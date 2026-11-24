from dataclasses import dataclass
from math import inf
from time import perf_counter

from retrieval.search_engine import search_vectors

CLIP = "CLIP-only"
BM25 = "BM25-only"
HYBRID = "Hybrid"
BLIP = "CLIP + BLIP Reranking"
MODES = (CLIP, BM25, HYBRID, BLIP)
DEFAULT_DEPTH = 100
DEFAULT_RRF_K = 10
DEFAULT_BLIP_BATCH = 8


@dataclass(frozen=True)
class TextHit:
    row: int
    score: float
    clip_rank: int | None = None
    clip_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


@dataclass(frozen=True)
class TextResult:
    hits: list[TextHit]
    timings: dict[str, float]
    candidates: list[int]
    lexical_count: int


def reciprocal_rank_fusion(semantic, lexical, k0):
    if k0 < 1:
        raise ValueError("RRF k0 必须大于 0")
    def unique_ranks(branch):
        ranks = {}
        for row, score in branch:
            ranks.setdefault(row, (len(ranks) + 1, score))
        return ranks

    clip, bm25 = unique_ranks(semantic), unique_ranks(lexical)
    hits = []
    for row in clip.keys() | bm25.keys():
        clip_rank, clip_score = clip.get(row, (None, None))
        bm25_rank, bm25_score = bm25.get(row, (None, None))
        score = sum(1 / (k0 + rank) for rank in (clip_rank, bm25_rank) if rank is not None)
        hits.append(TextHit(row, score, clip_rank, clip_score, bm25_rank, bm25_score))
    return sorted(hits, key=lambda hit: (-hit.score, hit.clip_rank or inf, hit.row))


class TextRetriever:
    def __init__(self, records, encoder=None, semantic_index=None, build=None, query=None, bm25=None):
        self.records = records
        self.encoder = encoder
        self.semantic_index = semantic_index
        self.build = build
        self.query = query
        self.bm25 = bm25

    def search(self, text, mode, k, depth=DEFAULT_DEPTH, k0=DEFAULT_RRF_K,
               reranker=None, load_images=None, batch_size=DEFAULT_BLIP_BATCH):
        text = text.strip()
        if not text or k < 1 or mode not in MODES:
            raise ValueError("需要非空查询、有效的检索模式和正数 Top-K")
        if mode in (HYBRID, BLIP) and depth < k:
            raise ValueError("候选数量须至少等于 Top-K")
        started = perf_counter()
        timings = {}
        semantic, lexical = [], []
        if mode != BM25:
            begin = perf_counter()
            vector = self.encoder.texts([text])
            timings["clip_encode_ms"] = (perf_counter() - begin) * 1000
            count = depth if mode in (HYBRID, BLIP) else k
            begin = perf_counter()
            semantic = search_vectors(vector, self.semantic_index, self.build, self.query, count)
            timings["faiss_ms"] = (perf_counter() - begin) * 1000
        if mode in (BM25, HYBRID):
            begin = perf_counter()
            lexical = self.bm25.search(text, depth if mode == HYBRID else k)
            timings["bm25_ms"] = (perf_counter() - begin) * 1000

        if mode == HYBRID:
            begin = perf_counter()
            hits = reciprocal_rank_fusion(semantic, lexical, k0)
            timings["rrf_ms"] = (perf_counter() - begin) * 1000
        elif mode == BLIP:
            begin = perf_counter()
            records = [self.records[row] for row, _ in semantic]
            raw = load_images(records) if records else {}
            timings["image_fetch_ms"] = (perf_counter() - begin) * 1000
            begin = perf_counter()
            scores, preprocess, inference = reranker.score(
                text, [raw[record.id] for record in records], batch_size
            )
            hits = [
                TextHit(row, match, clip_rank=rank, clip_score=score)
                for rank, ((row, score), match) in enumerate(zip(semantic, scores, strict=True), 1)
            ]
            hits.sort(key=lambda hit: -hit.score)
            timings["blip_preprocess_ms"] = preprocess
            timings["blip_inference_ms"] = inference
            timings["rerank_ms"] = (perf_counter() - begin) * 1000
        elif mode == BM25:
            hits = [TextHit(row, score, bm25_rank=rank, bm25_score=score)
                    for rank, (row, score) in enumerate(lexical, 1)]
        else:
            hits = [TextHit(row, score, clip_rank=rank, clip_score=score)
                    for rank, (row, score) in enumerate(semantic, 1)]
        timings["total_ms"] = (perf_counter() - started) * 1000
        return TextResult(hits[:k], timings, [row for row, _ in semantic], len(lexical))
