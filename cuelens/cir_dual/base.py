"""CSMCIR MaxSim over the existing ordered and fingerprinted 32-token gallery."""

from pathlib import Path
from time import perf_counter

import numpy as np

from cuelens.cir.csm import CSM, WEIGHT
from cuelens.cir.dataset import file_hash
from cuelens.cir.responses import read_response
from cuelens.cir.retrieval import folder
from utils.cache import read_json


class MaxSim:
    def __init__(self, settings, data):
        self.settings, self.data = settings, data
        self.model = None
        self._galleries = {}
        self.load_ms = None

    def gallery(self, category):
        if category not in self._galleries:
            root = folder(self.settings, "full", category)
            receipt = read_json(root / "manifest.json")
            ids = self.data.ids(category, "full")
            if receipt["config"]["ids"] != ids or receipt["config"]["identity"]["sha256"] != WEIGHT:
                raise ValueError("CSMCIR checkpoint or candidate order changed")
            content = root / "vectors.npy"
            if file_hash(content) != receipt["vectors_sha256"]:
                raise ValueError("CSMCIR vector cache checksum mismatch")
            values = np.load(content, mmap_mode="r")
            if values.shape != (len(ids), 32, 256):
                raise ValueError("CSMCIR cache shape changed")
            self._galleries[category] = (np.asarray(ids), values, None)
        return self._galleries[category]

    def rank_scores(self, query, alt=None, *, reuse=False, uploaded=None):
        ids, gallery, gpu_cache = self.gallery(query.category)
        if reuse and uploaded is None:
            for tag in ("cuelens-cir-v6", "cuelens-cir-v5", "phase11"):
                root = self.settings.results / tag
                try:
                    blob = read_response(root, query, alt)
                except FileNotFoundError:
                    continue
                if blob["responses"].shape != gallery.shape[:2]:
                    raise ValueError("Legacy score responses do not match the frozen gallery")
                return ids, blob["responses"].max(axis=1), {"source": tag, "encode_ms": None, "match_ms": None}
        if self.model is None:
            start = perf_counter()
            self.model = CSM(self.settings)
            self.load_ms = (perf_counter() - start) * 1000
        model, torch = self.model, self.model.torch
        if gpu_cache is None:
            gpu_cache = torch.from_numpy(np.array(gallery)).to(model.device)
            self._galleries[query.category] = (ids, gallery, gpu_cache)
        start = perf_counter()
        image = uploaded if uploaded is not None else self.data.image(alt or query.reference_id)
        vector = model.query(image, query.captions)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        encoded = perf_counter()
        with torch.inference_mode():
            scores = (gpu_cache @ vector).max(dim=-1).values.float().cpu().numpy()
        return ids, scores, {"source": "online", "encode_ms": (encoded - start) * 1000,
                             "match_ms": (perf_counter() - encoded) * 1000}
