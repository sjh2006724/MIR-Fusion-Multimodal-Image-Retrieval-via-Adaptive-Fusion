"""Local Fashionpedia Parquet source and the live CIR image registry."""

from hashlib import sha256
import re
from typing import NamedTuple

from filelock import FileLock

from cuelens.cir.dataset import object_hash
from evaluation.runs import atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image


ALL = "all"
SPLITS = ("val", "train", ALL)
# Fashionpedia category IDs 0–26 denote apparel and accessories. IDs 27–45 denote parts.
CATEGORIES = dict(enumerate((
    "衬衫／女式衬衫", "上衣／T 恤／卫衣", "毛衣", "开衫", "夹克", "马甲", "长裤", "短裤", "半裙",
    "外套", "连衣裙", "连体衣", "斗篷", "眼镜", "帽子", "发饰／头饰", "领带", "手套", "手表", "腰带",
    "护腿套", "连裤袜／长袜", "短袜", "鞋", "包／钱包", "围巾", "伞",
)))


class Example(NamedTuple):
    category: int
    label: str
    edit: str
    reference: str
    alternate: str


def examples(data):
    cases = (
        (1, "换成条纹长袖上衣", "Make it long-sleeved with stripes."),
        (10, "寻找纯色连衣裙", "Change it to a solid-colored dress."),
        (4, "寻找更深色的夹克", "Make the jacket darker and keep a similar cut."),
    )
    return {f"fashionpedia-{category}": Example(category, label, edit, *data.categories[category][:2])
            for category, label, edit in cases if len(data.categories.get(category, ())) >= 2}


class Source:
    def __init__(self, settings, split=None):
        self.root = settings.fashionpedia
        self.split = settings.fashionpedia_split if split is None else split
        if self.split not in SPLITS:
            raise ValueError(f"VECTO_FASHIONPEDIA_SPLIT 须为 {', '.join(SPLITS)}")
        self.shards = []
        for split in (("train", "val") if self.split == ALL else (self.split,)):
            self.shards.extend(self._shards(split))
        signature = []
        for path in self.shards:
            stat = path.stat()
            signature.append([path.relative_to(self.root).as_posix(), stat.st_size, stat.st_mtime_ns])
        self.output = settings.results / "fashionpedia" / f"{self.split}-{object_hash(signature)[:16]}"

    def _shards(self, split):
        paths = sorted((self.root / "data").glob(f"{split}-*.parquet"))
        paths = paths or sorted(self.root.glob(f"{split}-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"{self.root} 中找不到 Fashionpedia 的 {split} Parquet 分片")
        for ordinal, path in enumerate(paths):
            pattern = rf"{split}-{ordinal:05d}-of-{len(paths):05d}(?:-[0-9a-f]+)?\.parquet"
            if not re.fullmatch(pattern, path.name):
                raise ValueError(f"Fashionpedia 的 {split} 分片缺失或命名异常：{path.name}")
        return paths

    def rows(self, columns=("image_id", "image", "objects")):
        import pyarrow.parquet as pq

        for path in self.shards:
            with pq.ParquetFile(path) as parquet:
                for batch in parquet.iter_batches(batch_size=32, columns=columns):
                    yield from batch.to_pylist()


class Data:
    def __init__(self, source):
        self.split = source.split
        self.output = source.output
        manifest = read_json(self.output / "manifest.json")
        self.files = manifest["image_files"]
        self.categories = {int(key): ids for key, ids in manifest["categories"].items()}
        self.ordered_ids = sorted(self.files)

    def ids(self, category, scope):
        return self.ordered_ids if category == ALL else self.categories[category]

    def raw(self, image_id):
        if image_id not in self.files:
            raise KeyError(image_id)
        return (self.output / "images" / (image_id + ".img")).read_bytes()

    def image(self, image_id):
        return decode_image(self.raw(image_id))


def prepare_data(settings, split=None):
    source = Source(settings, split)
    root = source.output
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "data.lock"), timeout=0):
        if not (root / "manifest.json").is_file():
            folder = root / "images"
            folder.mkdir(exist_ok=True)
            files = {}
            categories = {category: [] for category in CATEGORIES}
            for row in source.rows():
                image_id = str(row["image_id"])
                raw = (row["image"] or {}).get("bytes")
                if not image_id.isdecimal() or not raw or image_id in files:
                    raise ValueError(f"Fashionpedia 图片 ID、内容无效或重复：{image_id}")
                digest = sha256(raw).hexdigest()
                path = folder / (image_id + ".img")
                staged = path.with_suffix(".partial")
                staged.write_bytes(raw)
                staged.replace(path)
                files[image_id] = {"sha256": digest}
                for category in set(row["objects"]["category"]) & CATEGORIES.keys():
                    categories[category].append(image_id)
            if not files:
                raise ValueError("Fashionpedia 图库为空")
            atomic_json(root / "manifest.json", {
                "image_files": files,
                "categories": {category: sorted(ids) for category, ids in categories.items() if ids},
            })
    data = Data(source)
    print(f"Fashionpedia {data.split}: {len(data.files):,} images, {len(data.categories)} categories", flush=True)
    return data
