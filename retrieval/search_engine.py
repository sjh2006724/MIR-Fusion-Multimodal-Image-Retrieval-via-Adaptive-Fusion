from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from models.clip_encoder import ClipEncoder
from retrieval.index_builder import BuildOptions, QueryOptions, query_parameters
from utils.data_loader import Record, decode_image, image_digest


@dataclass(frozen=True)
class Hit:
    record: Record
    score: float


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    encode_ms: float
    index_ms: float
    excluded: int


class SearchEngine:
    def __init__(self, records, encoder: ClipEncoder):
        self.records = records
        self.encoder = encoder
        self.by_digest = defaultdict(set)
        for row, record in enumerate(records):
            self.by_digest[record.digest].add(row)

    def text(self, text, index, build, query, k):
        text = text.strip()
        if not text:
            raise ValueError("请输入文字描述")
        start = perf_counter()
        vector = self.encoder.texts([text])
        return self._search(vector, index, build, query, k, set(), perf_counter() - start)

    def image(self, data, index, build, query, k):
        start = perf_counter()
        image = decode_image(data)
        exclude = self.by_digest.get(image_digest(image), set())
        vector = self.encoder.images([image])
        return self._search(vector, index, build, query, k, exclude, perf_counter() - start)

    def _search(self, vector, index, build: BuildOptions, query: QueryOptions, k, exclude, encode_s):
        if k < 1:
            raise ValueError("Top-K 必须大于 0")
        candidates = min(k + len(exclude), index.ntotal)
        params = query_parameters(build, query, candidates)
        vector = np.ascontiguousarray(vector, dtype=np.float32)
        start = perf_counter()
        scores, labels = index.search(vector, candidates, params=params)
        index_ms = (perf_counter() - start) * 1000
        hits = [
            Hit(self.records[int(row)], float(score))
            for row, score in zip(labels[0], scores[0])
            if row >= 0 and row not in exclude
        ][:k]
        return SearchResult(hits, encode_s * 1000, index_ms, len(exclude))
