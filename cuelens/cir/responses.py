"""Candidate-aligned response cache and gallery vectors."""
import numpy as np
from cuelens.cir.retrieval import folder
from utils.cache import read_json


def archive(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".partial")
    with staged.open("wb") as out:
        np.savez(out, **values)
    staged.replace(path)


def cache_path(root, q, alt=None):
    return root / "responses" / q.category / (q.id + ("--" + alt if alt else "") + ".npz")


def read_response(root, q, alt=None):
    with np.load(cache_path(root, q, alt), allow_pickle=False) as z:
        result = dict(z.items())
    if str(result["reference"]) != (alt or q.reference_id) or tuple(result["captions"]) != q.captions:
        raise ValueError(f"Cached query has changed: {q.id}")
    return result


def load_gallery(settings, category):
    p = folder(settings, "full", category)
    ids = np.asarray(read_json(p / "manifest.json")["config"]["ids"])
    tokens = np.load(p / "vectors.npy", mmap_mode="r", allow_pickle=False)
    return ids, tokens


def stable_order(scores, ids, excluded=()):
    allowed = np.flatnonzero(~np.isin(ids, excluded))
    if scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError("Ranking needs one finite score per image ID")
    return allowed[np.lexsort((ids[allowed], -scores[allowed]))]


def statistics(raw):
    ordered = np.sort(raw, axis=-1)[:, ::-1]
    return {
        "max": ordered[:, 0], "top2": ordered[:, :2].mean(axis=1),
        "top4": ordered[:, :4].mean(axis=1), "top8": ordered[:, :8].mean(axis=1),
        "mean": raw.mean(axis=1), "std": raw.std(axis=1),
        "gap": ordered[:, 0] - ordered[:, 1],
        "high_fraction": (raw >= ordered[:, :1] - .03).mean(axis=1),
    }
