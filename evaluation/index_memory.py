"""Measure RSS in a fresh process so previous indexes cannot affect the baseline."""

import sys
from pathlib import Path

import faiss
import psutil


def index_rss(path: Path) -> int:
    process = psutil.Process()
    before = process.memory_info().rss
    index = faiss.read_index(str(path))
    after = process.memory_info().rss
    if not index.ntotal:
        raise ValueError("索引为空")
    return after - before


if __name__ == "__main__":
    print(index_rss(Path(sys.argv[1])))
