import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from retrieval.index_builder import BuildOptions, build_index
from utils.cache import Embeddings, fingerprint


def load_or_build(root, bundle: Embeddings, options: BuildOptions):
    import faiss

    spec = {"build": asdict(options), "faiss": faiss.__version__, "version": 1}
    root = root / bundle.manifest["key"]
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{options.algorithm}-{fingerprint(spec)}.faiss"
    with FileLock(str(path) + ".lock"):
        if path.is_file():
            index = faiss.read_index(str(path))
            if index.ntotal != len(bundle.records) or index.d != bundle.images.shape[1]:
                raise ValueError(f"FAISS 索引与向量缓存不匹配：{path}")
            return index
        index = build_index(bundle.images, options)
        with TemporaryDirectory(dir=root, prefix=".build-") as directory:
            temp = Path(directory) / "index.faiss"
            faiss.write_index(index, str(temp))
            os.replace(temp, path)
        return index
