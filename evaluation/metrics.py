import numpy as np


def recall_at_k(labels, relevant, exact, k):
    retrieved = labels[:, :k]
    task = np.mean(np.any(retrieved == relevant[:, None], axis=1))
    # FAISS fills insufficient results with -1. These slots count as misses.
    overlap = np.any(retrieved[:, :, None] == exact[:, None, :k], axis=2)
    ann = np.mean(np.sum(overlap & (retrieved >= 0), axis=1) / k)
    return float(task), float(ann)
