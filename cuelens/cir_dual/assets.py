"""Stage exact upstream encoder assets and optionally resume weight transfer by HTTP range."""

import argparse
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from filelock import FileLock

from config import Settings
from cuelens.cir.dataset import file_hash


ASSETS = {
    "fashion-siglip": {
        "repo": "Marqo/marqo-fashionSigLIP",
        "revision": "c56244cc94f92419e8369fa71efdaf403b124ce8",
        "file": "open_clip_model.safetensors",
        "sha256": "88908200434959fa3154ef79d408aac33341e8797fe5ca8ca6f0463aab32e6b3",
        "bytes": 812658408,
        "metadata": ["open_clip_config.json", "spiece.model", "tokenizer*", "special_tokens_map.json", "config.json"],
    },
    "qwen-embedding": {
        "repo": "Qwen/Qwen3-VL-Embedding-2B",
        "revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
        "file": "model.safetensors",
        "sha256": "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1",
        "bytes": 4255140312,
        "metadata": ["*.json", "*.jinja", "*.txt", "scripts/qwen3_vl_embedding.py"],
    },
}


def model_dir(settings, name):
    return settings.model_cache / "cir-dual" / name


def weight_ok(path, expected):
    return path.is_file() and path.stat().st_size == expected["bytes"] and file_hash(path) == expected["sha256"]


def by_range(target, asset, workers, source=None):
    size = asset["bytes"]
    chunk = 8 * 1024 * 1024
    cache = target.parent / ".ranges"
    cache.mkdir(exist_ok=True)
    ranges = [(start, min(size, start + chunk) - 1) for start in range(0, size, chunk)]
    source = source or f"https://huggingface.co/{asset['repo']}/resolve/{asset['revision']}/{asset['file']}"

    def fetch(window):
        start, end = window
        expected = end - start + 1
        part = cache / f"{start:012d}.part"
        if part.is_file() and part.stat().st_size == expected:
            return part
        partial = part.with_suffix(".partial")
        transfer = part.with_suffix(".transfer")
        headers = part.with_suffix(".headers")
        for attempt in range(8):
            have = partial.stat().st_size if partial.is_file() else 0
            if have == expected:
                partial.replace(part)
                return part
            if have > expected:
                raise ValueError(f"Staged range is too large: {part}")
            begin = start + have
            transfer.unlink(missing_ok=True)
            headers.unlink(missing_ok=True)
            query = f"?download=true&offset={begin}" if "huggingface.co" in source else ""
            process = subprocess.run(
                ["curl", "--location", "--silent", "--show-error", "--fail", "--max-time", "80",
                 "--max-filesize", str(end - begin + 1), "--range", f"{begin}-{end}",
                 "--dump-header", str(headers), "--output", str(transfer), source + query],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            if headers.is_file() and transfer.is_file():
                text = headers.read_text(encoding="latin1").lower()
                marker = f"content-range: bytes {begin}-{end}/{size}"
                if marker in text.splitlines() and 0 < transfer.stat().st_size <= end - begin + 1:
                    with partial.open("ab") as receipt, transfer.open("rb") as content:
                        shutil.copyfileobj(content, receipt, length=1024 * 1024)
                    if partial.stat().st_size == expected:
                        partial.replace(part)
                        transfer.unlink(missing_ok=True)
                        headers.unlink(missing_ok=True)
                        return part
                    continue
            if attempt == 7:
                msg = process.stderr.decode(errors="replace").strip().splitlines()
                raise RuntimeError(f"Range {start}-{end} unavailable: {msg[-1:]}")
            time.sleep(min(6, 1 + attempt))
        raise RuntimeError(f"Range {start}-{end} transfer did not complete")

    start_time = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(fetch, window): n for n, window in enumerate(ranges)}
        parts = {}
        for number, task in enumerate(as_completed(pending), 1):
            parts[pending[task]] = task.result()
            if number == 1 or number % 10 == 0 or number == len(ranges):
                print(f"{target.parent.name}: {number}/{len(ranges)} verified-length ranges in "
                      f"{time.perf_counter() - start_time:.1f}s", flush=True)
    staged = target.with_suffix(".partial")
    with staged.open("wb") as stream:
        for index in range(len(ranges)):
            with parts[index].open("rb") as source_file:
                shutil.copyfileobj(source_file, stream, length=1024 * 1024)
    if not weight_ok(staged, asset):
        raise ValueError(f"Upstream SHA-256 mismatch for {target}; staged ranges retained")
    staged.replace(target)
    for part in parts.values():
        part.unlink()

def download(settings, name, workers=0, source=None):
    from huggingface_hub import snapshot_download

    asset = ASSETS[name]
    root = model_dir(settings, name)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".download.lock"), timeout=0):
        target = root / asset["file"]
        files = asset["metadata"] + ([] if workers or target.exists() else [asset["file"]])
        snapshot_download(asset["repo"], revision=asset["revision"], local_dir=root, allow_patterns=files, max_workers=4)
        if workers and not weight_ok(target, asset):
            by_range(target, asset, workers, source)
        if not weight_ok(target, asset):
            raise ValueError(f"Official SHA-256 mismatch or missing checkpoint: {target}")
        print(f"{name} ready: {target.stat().st_size:,} bytes, SHA-256 {asset['sha256']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=ASSETS)
    parser.add_argument("--range-workers", type=int, default=0)
    parser.add_argument("--qwen-modelscope", action="store_true",
                        help="Fetch the SHA-256-identical Qwen weight from its official ModelScope mirror")
    args = parser.parse_args()
    if args.range_workers < 0 or args.range_workers > 16:
        parser.error("--range-workers must be between 0 and 16")
    if args.qwen_modelscope and (args.model != "qwen-embedding" or not args.range_workers):
        parser.error("--qwen-modelscope requires qwen-embedding and nonzero --range-workers")
    source = ("https://modelscope.cn/models/Qwen/Qwen3-VL-Embedding-2B/resolve/master/model.safetensors"
              if args.qwen_modelscope else None)
    download(Settings.from_env(), args.model, args.range_workers, source)
