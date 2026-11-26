"""Versioned, resumable CLIP image vectors and FAISS caches for FashionIQ."""

import os
from pathlib import Path
from time import perf_counter

import numpy as np
from filelock import FileLock

from cuelens.cir.dataset import file_hash, object_hash
from evaluation.runs import atomic_json
from retrieval.index_builder import BuildOptions, QueryOptions, build_index, query_parameters
from utils.cache import read_json

INDEX_OPTIONS = {"Flat": BuildOptions("Flat"), "HNSW": BuildOptions("HNSW", m=32, ef_construction=128)}
QUERY_OPTIONS = QueryOptions(ef_search=128)
BLOCK = 128


def model_config(settings):
    config = settings.model_key()
    if settings.checkpoint:
        config["checkpoint_sha256"] = file_hash(settings.checkpoint)
    return config


def folder_for(data, category, scope):
    return data.output / f"gallery-{scope}" / category


def build(data, category, scope, encoder, model, batch_size=32):
    import faiss

    ids = data.ids(category, scope)
    root = folder_for(data, category, scope)
    root.mkdir(parents=True, exist_ok=True)
    expected = {"category":category,"scope":scope,"ids":ids,"model":model,
                "image_hash":object_hash([[i,data.files[i]["sha256"]] for i in ids]), "batch_size":batch_size,
                "encode_device":encoder.device, "block_size":BLOCK}
    with FileLock(str(root / "build.lock"), timeout=0):
        if (root/"manifest.json").is_file():
            old = read_json(root/"manifest.json")
            if old["config"] != expected:
                raise ValueError(f"{category} gallery configuration changed")
            return old
        work = root / "blocks"
        work.mkdir(exist_ok=True)
        seal = work / "config.json"
        if seal.is_file() and read_json(seal) != expected:
            raise ValueError("Image embedding checkpoint uses another gallery/model")
        atomic_json(seal, expected)
        parts, new_encoding_ms = [], 0.0
        for start in range(0,len(ids),BLOCK):
            block_ids = ids[start:start+BLOCK]
            path = work / f"{start:06d}.npz"
            if not path.is_file():
                now = perf_counter()
                values = np.concatenate([encoder.images([data.image(i) for i in block_ids[j:j+batch_size]])
                                         for j in range(0,len(block_ids),batch_size)])
                if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values,axis=1),1,atol=2e-4):
                    raise ValueError(f"Invalid CLIP gallery batch at {category}/{start}")
                elapsed = (perf_counter()-now)*1000
                tmp = root / "block.tmp"
                with tmp.open("wb") as stream:
                    np.savez(stream, vectors=values, encode_ms=elapsed)
                tmp.replace(path)
                new_encoding_ms += float(elapsed)
            with np.load(path, allow_pickle=False) as saved:
                part = saved["vectors"]
                elapsed = float(saved["encode_ms"])
            if len(part) != len(block_ids):
                raise ValueError(f"Corrupt image embedding block {path}")
            parts.append((part,elapsed))
            if start % (BLOCK*8) == 0:
                print(f"encode {scope} {category}: {start+len(block_ids)}/{len(ids)}",flush=True)
        matrix = np.ascontiguousarray(np.concatenate([x for x,_ in parts]),dtype=np.float32)
        tmp = root / "vectors.tmp"
        with tmp.open("wb") as stream:
            np.save(stream,matrix,allow_pickle=False)
        tmp.replace(root/"vectors.npy")
        indexes = {}
        for name, options in INDEX_OPTIONS.items():
            start = perf_counter()
            current = build_index(matrix, options)
            path = root / f"{name}.faiss"
            faiss.write_index(current,str(path))
            indexes[name] = {"build_ms":(perf_counter()-start)*1000,"bytes":path.stat().st_size,"sha256":file_hash(path)}
        result = {"config":expected,"dimension":matrix.shape[1],"images":len(ids),
                  "encode_ms":sum(ms for _,ms in parts),"new_encoding_ms":new_encoding_ms,
                  "vectors_sha256":file_hash(root/"vectors.npy"),"vector_bytes":(root/"vectors.npy").stat().st_size,
                  "checkpoint_bytes":sum(p.stat().st_size for p in work.glob("*.npz")), "indexes":indexes}
        atomic_json(root/"manifest.json",result)
        print(f"gallery {scope} {category}: {len(ids)}×{matrix.shape[1]}",flush=True)
        return result


class Gallery:
    def __init__(self,data,category,scope="full"):
        import faiss

        self.category = category
        self.root = folder_for(data,category,scope)
        self.manifest = read_json(self.root/"manifest.json")
        self.ids = np.asarray(data.ids(category,scope))
        if self.ids.tolist() != self.manifest["config"]["ids"]:
            raise ValueError("Gallery no longer matches the frozen FashionIQ image IDs")
        self.rows = {i:j for j,i in enumerate(self.ids.tolist())}
        self.vectors = np.load(self.root/"vectors.npy",allow_pickle=False)
        if self.vectors.shape != (len(self.ids),self.manifest["dimension"]):
            raise ValueError("Unexpected gallery vector shape")
        self.indexes = {name:faiss.read_index(str(self.root/f"{name}.faiss")) for name in INDEX_OPTIONS}
        if any(index.ntotal != len(self.ids) or index.d != self.vectors.shape[1] for index in self.indexes.values()):
            raise ValueError("Unexpected FashionIQ FAISS index shape")
        self.all_rows = np.arange(len(self.ids))

    def sorted_rows(self,scores,rows,reference_id):
        valid = self.ids[rows] != reference_id if reference_id else np.ones(len(rows),dtype=bool)
        rows,scores = rows[valid],scores[valid]
        order = np.lexsort((self.ids[rows],-scores))
        return rows[order],scores[order]

    def neighbors(self,algorithm,vector,k,reference_id=None):
        # Take one extra hit for the excluded reference, then stabilize ties.
        count = min(k+bool(reference_id in self.rows),len(self.ids))
        idx = self.indexes[algorithm]
        params = query_parameters(INDEX_OPTIONS[algorithm],QUERY_OPTIONS,count)
        values,rows = idx.search(np.ascontiguousarray(vector[None,:],dtype=np.float32),count,params=params)
        valid = rows[0] >= 0
        ordered,_ = self.sorted_rows(values[0][valid],rows[0][valid],reference_id)
        return ordered[:k]
