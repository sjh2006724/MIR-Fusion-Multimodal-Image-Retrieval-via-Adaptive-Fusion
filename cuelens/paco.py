"""Read PACO COCO-style JSON. Per-image annotations are reserved for analysis."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

from utils.cache import read_json

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class PacoImage:
    id: str
    file: Path


def file_for_image(root, image):
    filename = image.get("file_name") or Path(urlparse(image.get("coco_url", "")).path).name
    if not filename:
        raise ValueError(f"PACO 图片 {image['id']} 缺少文件名")
    parsed = urlparse(image.get("coco_url", "")).path.strip("/")
    for relative in (filename, parsed, *(f"{part}/{Path(filename).name}" for part in ("train2017", "val2017", "test2017"))):
        if not relative:
            continue
        path = (root / relative).resolve()
        if path.is_relative_to(root) and path.is_file():
            return path
    raise FileNotFoundError(f"找不到 COCO 图片 {filename}，请检查 --images 目录")


class Paco:
    def __init__(self, annotations, split):
        self.path = annotations
        self.split = split
        if split not in SPLITS:
            raise ValueError(f"未知 PACO 划分 {split}")
        self.data = read_json(annotations)
        self.categories = {row["id"]: row["name"] for row in self.data["categories"]}
        self.attributes = {row["id"]: row["name"] for row in self.data.get("attributes", [])}

    def object_names(self):
        return sorted({name.replace("_", " ") for name in self.categories.values() if ":" not in name})

    def signature(self):
        return sha256(self.path.read_bytes()).hexdigest()

    def images(self, root, limit=None):
        for image in sorted(self.data["images"], key=lambda item: item["id"])[:limit]:
            yield PacoImage(str(image["id"]), file_for_image(root, image))

    def coverage(self, selected=None):
        selected = set(selected) if selected is not None else None
        counts = Counter()
        categories = Counter()
        unknown = objects = parts = 0
        included = 0
        for row in self.data.get("annotations", []):
            if selected is not None and str(row["image_id"]) not in selected:
                continue
            name = self.categories.get(row["category_id"])
            if not name or row.get("iscrowd"):
                continue
            included += 1
            is_part = ":" in name
            parts += is_part
            objects += not is_part
            parent_category = name.split(":", 1)[0].replace("_", " ")
            if not is_part:
                categories[parent_category] += 1
            attributes = {self.attributes[i] for i in row.get("attribute_ids", []) if i in self.attributes}
            for attribute in attributes:
                counts[(parent_category, attribute)] += 1
            unknown += not attributes
        return {
            "split": self.split, "images": len(self.data["images"]) if selected is None else len(selected),
            "objects": objects, "parts": parts, "annotations": included, "without_known_attributes": unknown,
            "categories": dict(sorted(categories.items())),
            "coverage": [
                {"category": category, "attribute": attr, "count": n}
                for (category, attr), n in sorted(counts.items())
            ],
        }
