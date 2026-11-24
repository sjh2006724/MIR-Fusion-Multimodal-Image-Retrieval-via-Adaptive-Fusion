"""Gallery-local high-dimensional structure shared by search and diagnostics."""

import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from warnings import warn

import numpy as np

from utils.cache import fingerprint

VERSION = 1
FEATURE_K = 10
STRUCTURE_FEATURES = ("community_entropy", "community_max_share", "candidate_density",
                      "candidate_boundary", "pairwise_dispersion", "query_similarity_mean", "query_similarity_std")


def exact_neighbors(vectors, k, batch=256):
    import faiss

    count, dim = vectors.shape
    if not 1 <= k < count:
        raise ValueError("Atlas requires 1 <= k < gallery size")
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    neighbors = np.empty((count, k), dtype=np.int32)
    weights = np.empty((count, k), dtype=np.float32)
    for start in range(0, count, batch):
        scores, rows = index.search(vectors[start:start + batch], k + 1)
        for i, (labels, cosine) in enumerate(zip(rows, scores, strict=True), start):
            keep = labels != i
            neighbors[i] = labels[keep][:k]
            weights[i] = np.clip(cosine[keep][:k], -1, 1)
    return neighbors, weights


def neighbor_graph(neighbors, weights):
    from scipy.sparse import csr_matrix

    count, k = neighbors.shape
    graph = csr_matrix((np.maximum(weights, 0).ravel(), neighbors.ravel(),
                        np.arange(0, (count + 1) * k, k)), shape=(count, count))
    graph = graph.maximum(graph.T).tocsr()
    graph.eliminate_zeros()
    return graph


@dataclass
class Atlas:
    gallery_id: str
    image_ids: np.ndarray
    neighbors: np.ndarray
    weights: np.ndarray
    graph_indptr: np.ndarray
    graph_indices: np.ndarray
    graph_weights: np.ndarray
    community: np.ndarray
    density: np.ndarray
    boundary: np.ndarray
    xy: np.ndarray
    representative: np.ndarray
    community_method: str
    layout_method: str
    seed: int

    @property
    def k(self):
        return self.neighbors.shape[1]

    def features(self, vectors, candidates, query):
        rows = np.asarray(candidates[:FEATURE_K], dtype=int)
        if not len(rows):
            return dict.fromkeys(STRUCTURE_FEATURES, 0.)
        counts = np.unique(self.community[rows], return_counts=True)[1]
        shares = counts / counts.sum()
        entropy = -(shares * np.log(shares)).sum() / np.log(FEATURE_K)
        weights = 1 / (1 + np.arange(len(rows)))
        selected = vectors[rows]
        pairwise = selected @ selected.T
        upper = pairwise[np.triu_indices(len(rows), 1)]
        sims = selected @ query.reshape(-1)
        return dict(zip(STRUCTURE_FEATURES, map(float, (
            entropy, shares.max(), np.average(self.density[rows], weights=weights),
            np.average(self.boundary[rows], weights=weights), np.clip(1 - upper, 0, 2).mean() if len(upper) else 0,
            sims.mean(), sims.std(),
        )), strict=True))

    def save(self, root):
        folder = root / self.gallery_id
        folder.mkdir(parents=True, exist_ok=True)
        options = {"version": VERSION, "k": self.k, "community": self.community_method,
                   "layout": self.layout_method, "seed": self.seed}
        target = folder / f"atlas-v{VERSION}-{fingerprint(options)}.npz"
        with NamedTemporaryFile(dir=folder, prefix=".atlas-", delete=False) as file:
            staged = Path(file.name)
            try:
                np.savez_compressed(file, version=VERSION, **vars(self))
                file.close()
                os.replace(staged, target)
            finally:
                file.close()
                staged.unlink(missing_ok=True)
        return target

    @classmethod
    def load(cls, path, bundle):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != VERSION or str(data["gallery_id"]) != bundle.manifest["key"]:
                raise ValueError("Atlas version or gallery mismatch")
            if not np.array_equal(data["image_ids"], [record.id for record in bundle.records]):
                raise ValueError("Atlas row order differs from the embedding cache")
            fields = {key: data[key] for key in cls.__dataclass_fields__}
        for key in ("gallery_id", "community_method", "layout_method", "seed"):
            fields[key] = fields[key].item()
        return cls(**fields)


def atlas_files(root, gallery_id):
    return tuple(sorted((root / gallery_id).glob(f"atlas-v{VERSION}-*.npz")))


def atlas_revision(root, gallery_id):
    return tuple((path.name, path.stat().st_mtime_ns) for path in atlas_files(root, gallery_id))


def load_atlas(root, bundle):
    atlases = []
    for path in atlas_files(root, bundle.manifest["key"]):
        try:
            atlases.append(Atlas.load(path, bundle))
        except (OSError, ValueError, KeyError) as exc:
            warn(f"Skipping incompatible Atlas cache {path.name}: {exc}", stacklevel=2)
    return max(atlases, key=lambda a: (a.k == 20, a.seed == 42, a.community_method == "Leiden",
                                      a.layout_method == "UMAP"), default=None)
