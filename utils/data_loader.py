from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from config import CAPTIONS_PER_IMAGE, SPLITS

COLUMNS = ("image", "original_alt_text", "filename", "split")


@dataclass(frozen=True)
class Record:
    id: str
    filename: str
    split: str
    captions: tuple[str, ...]
    digest: str
    shard: str
    row_group: int
    row: int


def decode_image(data: bytes):
    from PIL import Image, ImageOps

    with Image.open(BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_digest(image) -> str:
    digest = sha256(f"{image.width}x{image.height}:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def thumbnail(data: bytes, size: tuple[int, int] = (640, 430)) -> bytes:
    from PIL import ImageOps

    tile = ImageOps.fit(decode_image(data), size)
    output = BytesIO()
    tile.save(output, format="JPEG", quality=86)
    return output.getvalue()


class Flickr30k:
    def __init__(self, root: Path, split="all"):
        self.root = root
        if split not in (*SPLITS, "all"):
            raise ValueError(f"未知划分：{split}")
        self.shards = []
        requested_splits = SPLITS if split == "all" else (split,)
        for name in requested_splits:
            shards = sorted(root.glob(f"data/{name}-*.parquet"))
            if not shards:
                shards = sorted(root.glob(f"{name}-*.parquet"))
            if not shards:
                raise FileNotFoundError(f"{root} 下找不到 {name} 划分的 Parquet 文件")
            # Hugging Face filenames encode the shard count and ordinal.
            expected = len(shards)
            for ordinal, path in enumerate(shards):
                if path.name != f"{name}-{ordinal:05d}-of-{expected:05d}.parquet":
                    raise ValueError(f"{name} 划分的 Parquet 分片不完整或名称不匹配：{path.name}")
            self.shards.extend((name, path) for path in shards)

    def signature(self):
        signature = []
        for _, path in self.shards:
            stat = path.stat()
            signature.append([path.relative_to(self.root).as_posix(), stat.st_size, stat.st_mtime_ns])
        return signature

    @staticmethod
    def _open(path):
        import pyarrow.parquet as pq

        return pq.ParquetFile(path)

    def count(self):
        total = 0
        for _, path in self.shards:
            with self._open(path) as parquet:
                total += parquet.metadata.num_rows
        return total

    def batches(self, batch_size: int, limit: int | None = None):
        remaining = limit
        for split, path in self.shards:
            shard = path.relative_to(self.root).as_posix()
            with self._open(path) as parquet:
                missing = set(COLUMNS) - set(parquet.schema_arrow.names)
                if missing:
                    raise ValueError(f"{path.name} 缺少字段 {', '.join(sorted(missing))}")
                for group in range(parquet.num_row_groups):
                    offset = 0
                    for batch in parquet.iter_batches(
                        batch_size=batch_size, row_groups=[group], columns=list(COLUMNS)
                    ):
                        if remaining is not None:
                            batch = batch.slice(0, min(remaining, batch.num_rows))
                            remaining -= batch.num_rows
                        items = []
                        for row_index, row in enumerate(batch.to_pylist(), offset):
                            filename = row["filename"]
                            captions = row["original_alt_text"]
                            raw = (row["image"] or {}).get("bytes")
                            row_split = {"val": "validation", "valid": "validation"}.get(
                                row["split"], row["split"]
                            )
                            if (
                                not filename or row_split != split or not raw
                                or not captions or len(captions) != CAPTIONS_PER_IMAGE
                                or any(not isinstance(c, str) or not c.strip() for c in captions)
                            ):
                                raise ValueError(f"{path.name} 第 {group} 组第 {row_index} 行数据不完整")
                            image = decode_image(raw)
                            record = Record(
                                f"{split}:{filename}", filename, split, tuple(captions),
                                image_digest(image), shard, group, row_index
                            )
                            items.append((record, image))
                        offset += batch.num_rows
                        yield items
                        if remaining == 0:
                            return


def fetch_images(root: Path, records: list[Record]) -> dict[str, bytes]:
    """Read only the image column for the row groups that contain results."""
    groups = defaultdict(lambda: defaultdict(dict))
    for record in records:
        groups[record.shard][record.row_group][record.row] = record.id
    result = {}
    for shard, row_groups in groups.items():
        with Flickr30k._open(root / shard) as parquet:
            for group, positions in row_groups.items():
                offset = 0
                for batch in parquet.iter_batches(batch_size=32, row_groups=[group], columns=["image"]):
                    stop = offset + batch.num_rows
                    for row in list(positions):
                        if offset <= row < stop:
                            result[positions.pop(row)] = batch.column(0)[row - offset].as_py()["bytes"]
                    if not positions:
                        break
                    offset = stop
                if positions:
                    raise ValueError(f"{shard} 的图片定位超出 Parquet 行组范围")
    return result
