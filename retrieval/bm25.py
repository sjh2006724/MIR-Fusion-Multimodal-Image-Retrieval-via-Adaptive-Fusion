import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from tempfile import NamedTemporaryFile

import numpy as np
from filelock import FileLock

VERSION = 1
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text):
    return tuple(TOKEN.findall(text.casefold()))


@dataclass
class BM25Index:
    count: int
    terms: dict[str, int]
    offsets: np.ndarray
    docs: np.ndarray
    weights: np.ndarray
    owners: np.ndarray

    @classmethod
    def build(cls, records, excluded=frozenset()):
        postings = defaultdict(list)
        lengths = []
        owners = []
        for row, record in enumerate(records):
            for caption in record.captions:
                tokens = tokenize(caption)
                if not tokens or tokens in excluded:
                    continue
                doc = len(lengths)
                lengths.append(len(tokens))
                owners.append(row)
                for term, frequency in Counter(tokens).items():
                    postings[term].append((doc, frequency))
        lengths = np.asarray(lengths, dtype=np.float32)
        docs, weights, offsets = [], [], [0]
        if len(lengths):
            normalization = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
            for entries in postings.values():
                doc_ids, frequencies = np.array(entries, dtype=np.int32).T
                idf = np.log1p((len(lengths) - len(entries) + 0.5) / (len(entries) + 0.5))
                scores = idf * (2.2 * frequencies) / (frequencies + normalization[doc_ids])
                docs.extend(doc_ids)
                weights.extend(scores)
                offsets.append(len(docs))
        return cls(
            len(records), {term: i for i, term in enumerate(postings)},
            np.asarray(offsets, dtype=np.int64), np.asarray(docs, dtype=np.int32),
            np.asarray(weights, dtype=np.float32), np.asarray(owners, dtype=np.int32),
        )

    def search(self, text, k):
        if k < 1:
            raise ValueError("Top-K 必须大于 0")
        caption_scores = np.zeros(len(self.owners), dtype=np.float32)
        for token in dict.fromkeys(tokenize(text)):
            term = self.terms.get(token)
            if term is not None:
                entries = slice(self.offsets[term], self.offsets[term + 1])
                caption_scores[self.docs[entries]] += self.weights[entries]
        image_scores = np.zeros(self.count, dtype=np.float32)
        np.maximum.at(image_scores, self.owners, caption_scores)
        matched = np.flatnonzero(image_scores)
        order = np.argsort(-image_scores[matched], kind="stable")[:k]
        return [(int(row), float(image_scores[row])) for row in matched[order]]

    @classmethod
    def load(cls, path, count):
        with np.load(path, allow_pickle=False) as data:
            if int(data["count"]) != count or int(data["version"]) != VERSION:
                raise ValueError("BM25 缓存与图库不匹配")
            terms = {term: i for i, term in enumerate(data["terms"].tolist())}
            return cls(count, terms, data["offsets"], data["docs"], data["weights"], data["owners"])


def load_or_build_bm25(root, bundle):
    """Persist the search-page corpus. Evaluation corpora contain held-out queries."""
    folder = root / bundle.manifest["key"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"BM25-v{VERSION}.npz"
    with FileLock(str(path) + ".lock"):
        if path.is_file():
            return BM25Index.load(path, len(bundle.records))
        index = BM25Index.build(bundle.records)
        with NamedTemporaryFile(dir=folder, prefix=".bm25-", suffix=".tmp", delete=False) as file:
            temporary = file.name
            try:
                np.savez_compressed(
                    file, count=index.count, version=VERSION, terms=np.asarray(list(index.terms), dtype=str),
                    offsets=index.offsets, docs=index.docs, weights=index.weights, owners=index.owners,
                )
                file.close()
                os.replace(temporary, path)
            finally:
                file.close()
                if os.path.exists(temporary):
                    os.unlink(temporary)
        return index
