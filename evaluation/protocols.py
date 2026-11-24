from collections import defaultdict
from dataclasses import replace
from math import isfinite

import numpy as np

from config import CAPTIONS_PER_IMAGE
from retrieval.bm25 import BM25Index, tokenize

IMAGE = "image-only"
HUMAN = "human-caption-assisted"
AUTO = "auto-caption-assisted"
PROTOCOLS = (IMAGE, HUMAN, AUTO)
KS = (1, 5, 10)


def check_splits(records):
    filenames, digests = {}, {}
    for record in records:
        for value, seen in ((record.filename, filenames), (record.digest, digests)):
            if seen.setdefault(value, record.split) != record.split:
                raise ValueError(f"Cross-split image overlap: {record.id}")


def corpus(records, protocol, slot=None, generated=None):
    if protocol == IMAGE:
        return None, {"indexed": 0, "held_out": 0, "duplicate_exclusions": 0}
    if protocol == HUMAN:
        if slot not in range(CAPTIONS_PER_IMAGE):
            raise ValueError("The human protocol needs a fixed caption slot")
        excluded = frozenset(tokenize(record.captions[slot]) for record in records)
        remaining = [replace(record, captions=record.captions[:slot] + record.captions[slot + 1:])
                     for record in records]
        duplicate_exclusions = sum(tokenize(text) in excluded for record in remaining for text in record.captions)
        empty_exclusions = sum(not tokenize(text) and tokenize(text) not in excluded
                               for record in remaining for text in record.captions)
        index = BM25Index.build(remaining, excluded)
        return index, {"indexed": len(index.owners), "held_out": len(records),
                       "duplicate_exclusions": duplicate_exclusions, "empty_exclusions": empty_exclusions}
    if protocol != AUTO or generated is None or set(generated) != {record.id for record in records}:
        raise ValueError("Automatic captions must cover exactly this gallery")
    index = BM25Index.build([replace(record, captions=(generated[record.id],)) for record in records])
    return index, {"indexed": len(index.owners), "held_out": 0, "duplicate_exclusions": 0,
                   "empty_exclusions": len(records) - len(index.owners)}


def rank_of(ranking, target):
    return next((i for i, row in enumerate(ranking, 1) if row == target), 0)


def rank_metrics(ranks):
    ranks = np.asarray(ranks)
    valid = ranks > 0
    middle = float(np.median(np.where(valid, ranks, np.inf)))
    return {f"r{k}": float(np.mean(valid & (ranks <= k))) for k in KS} | {
        "mrr": float(np.mean(np.divide(1., ranks, out=np.zeros(len(ranks)), where=valid))),
        "medr": middle if isfinite(middle) else None, "unretrieved": int((~valid).sum()),
    }


def paired_bootstrap(rows, method, baseline, seed, repeats=1000):
    groups = defaultdict(list)
    for row in rows:
        if method in row["ranks"] and baseline in row["ranks"]:
            groups[row["image_id"]].append([row["ranks"][method], row["ranks"][baseline]])
    if not groups:
        return {}
    values = []
    for ranks in groups.values():
        ranks = np.asarray(ranks)
        hits = [((ranks > 0) & (ranks <= k)).astype(float) for k in KS]
        rr = np.divide(1., ranks, out=np.zeros(ranks.shape), where=ranks > 0)
        values.append([sum(metric[:, 0] - metric[:, 1]) for metric in [*hits, rr]] + [len(ranks)])
    arr = np.asarray(values)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        totals = arr[rng.integers(len(arr), size=len(arr))].sum(axis=0)
        samples.append(totals[:-1] / totals[-1])
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    totals = arr.sum(axis=0)
    return {metric: {"delta": float(totals[i] / totals[-1]), "ci95": [float(lo[i]), float(hi[i])]}
            for i, metric in enumerate(("r1", "r5", "r10", "mrr"))}
