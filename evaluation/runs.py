"""Versioned experiment reports and append-only, resumable work units."""

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock

from config import ROOT
from utils.cache import Embeddings, available_caches, fingerprint


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".report-", delete=False) as temp:
        staged = Path(temp.name)
    try:
        staged.write_text(json_text(value) + "\n", encoding="utf-8")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def provenance():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    def package(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    top = git("rev-parse", "--show-toplevel")
    owns_repository = top is not None and Path(top).resolve() == ROOT
    status = git("status", "--porcelain") if owns_repository else None
    source = sha256()
    paths = [path for name in ("cuelens", "constraints", "evaluation", "models", "retrieval", "utils", "web")
             for path in (ROOT / name).glob("*.py")]
    for path in sorted([ROOT / "app.py", ROOT / "config.py", *paths]):
        if path.is_file():
            source.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
            source.update(path.read_bytes())
    return {
        "commit": git("rev-parse", "HEAD") if owns_repository else None,
        "dirty": None if status is None else bool(status), "source_sha256": source.hexdigest(),
        "platform": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(),
        "packages": {name: package(name) for name in (
            "numpy", "faiss-cpu", "torch", "transformers", "scipy", "scikit-image", "open-clip-torch",
            "scikit-learn", "igraph", "leidenalg", "umap-learn",
        )},
    }


def gallery_info(bundle):
    identity = sha256()
    for record in bundle.records:
        identity.update((json_text([record.id, record.digest, record.captions]) + "\n").encode("utf-8"))
    return bundle.manifest | {"record_sha256": identity.hexdigest()}


def get_bundle(settings, split):
    cache = next((info for info in available_caches(settings)
                  if info["split"] == split and info["limit"] is None), None)
    if cache is None:
        raise FileNotFoundError(f"缺少完整 {split} 缓存，请先运行 python prepare.py --split {split}")
    return Embeddings.load(settings.embeddings / cache["key"])


class Run:
    def __init__(self, root, kind, config, output=None, resume=False):
        self.kind = kind
        self.config = config
        self.key = fingerprint({"version": 2, "kind": kind, "config": config})
        if resume and output is None:
            raise ValueError("--resume 需要指定原命令的 --output")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.output = Path(output) if output else root / f"v2-{kind}-{stamp}.json"
        if self.output.suffix.lower() != ".json":
            raise ValueError("Experiment output must be a .json report path")
        self.rows_path = self.output.with_suffix(".jsonl")
        self.meta_path = self.output.with_suffix(".checkpoint")
        self.lock = FileLock(str(self.output) + ".lock", timeout=0)
        self.resume = resume
        self.rows = {}

    def __enter__(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.lock.acquire()
        try:
            if self.output.exists():
                raise FileExistsError(f"报告已完成，保留原文件 {self.output}")
            if self.resume:
                self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if self.meta["key"] != self.key:
                    raise ValueError("断点与当前配置不匹配")
                if self.rows_path.exists():
                    self._read_rows()
            else:
                if self.meta_path.exists() or self.rows_path.exists():
                    raise FileExistsError(f"发现已有断点，请使用 --resume {self.output}")
                self.meta = {"started_at": now(), "key": self.key, "environment": provenance()}
                atomic_json(self.meta_path, self.meta)
                self.rows_path.touch(exist_ok=False)
            self.stream = self.rows_path.open("a", encoding="utf-8", newline="\n")
            return self
        except BaseException:
            self.lock.release()
            raise

    def _read_rows(self):
        with self.rows_path.open("r+b") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                row = json.loads(line)
                if row["id"] in self.rows:
                    raise ValueError("断点含重复工作单元")
                self.rows[row["id"]] = row

    def add(self, identity, **values):
        if identity in self.rows:
            raise ValueError(f"重复工作单元 {identity}")
        row = {"id": identity} | values
        self.stream.write(json_text(row) + "\n")
        self.stream.flush()
        self.rows[identity] = row

    def finish(self, **data):
        report = {
            "schema_version": 2, "kind": self.kind, "run_id": self.output.stem, "config": self.config,
            "started_at": self.meta["started_at"], "finished_at": now(),
            "environment": self.meta["environment"], "per_query_file": self.rows_path.name,
        } | data
        atomic_json(self.output, report)
        print(f"Report {self.output}", flush=True)
        return report

    def __exit__(self, *exc):
        try:
            self.stream.close()
        finally:
            self.lock.release()


def common_options(parser):
    parser.add_argument("--profile", choices=("smoke", "subset", "full"), default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path)


def sample_rows(count, limit, seed):
    import numpy as np

    if limit is None or limit >= count:
        return list(range(count))
    return sorted(map(int, np.random.default_rng(seed).choice(count, limit, replace=False)))


def duration_stats(values):
    import numpy as np

    arr = np.asarray(values, dtype=float)
    if not len(arr):
        return {}
    mean = float(arr.mean())
    return {"mean_ms": mean, "p50_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)), "qps_serial": 1000 / mean if mean > 0 else None}
