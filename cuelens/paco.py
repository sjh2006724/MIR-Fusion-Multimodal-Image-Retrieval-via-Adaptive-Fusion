"""Read PACO COCO-style JSON. Per-image annotations are reserved for analysis."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from re import search, fullmatch
from urllib.parse import urlparse

from utils.cache import read_json

SPLITS = ("train", "val", "test")
ATTRIBUTE_FACETS = {"color": "color", "pattern_marking": "pattern", "material": "appearance"}


@dataclass(frozen=True)
class PacoImage:
    id: str
    file: Path


def coco_path(image):
    paths = (urlparse(image.get("coco_url", "")).path, image.get("file_name", ""))
    for path in paths:
        if match := search(r"(train|val|test)201[47][/\\](\d{12}\.jpg)$", path):
            split, filename = match.groups()
            return f"{split}2017/{filename}"
        if match := fullmatch(r"COCO_(train|val|test)2014_(\d{12}\.jpg)", Path(path).name):
            split, filename = match.groups()
            return f"{split}2017/{filename}"
    return None


def file_for_image(root, image):
    filename = image.get("file_name") or Path(urlparse(image.get("coco_url", "")).path).name
    if not filename:
        raise ValueError(f"PACO 图片 {image['id']} 缺少文件名")
    parsed = urlparse(image.get("coco_url", "")).path.strip("/")
    for relative in (filename, parsed, coco_path(image),
                     *(f"{part}/{Path(filename).name}" for part in ("train2017", "val2017", "test2017"))):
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
        self.attribute_types = {
            attribute: kind for kind, attributes in self.data.get("attr_type_to_attr_idxs", {}).items()
            for attribute in attributes
        }
        self.parents = {row["id"]: row for row in self.data.get("annotations", []) if "id" in row}

    def attributes_for(self, row):
        for item in dict.fromkeys(row.get("attribute_ids", [])):
            attribute = self.attributes.get(item)
            kind = self.attribute_types.get(item, "")
            if attribute and not attribute.startswith("other(") and not row.get(f"unknown_{kind}"):
                yield attribute, kind

    def parent_category(self, row):
        name = self.categories.get(row["category_id"], "")
        parent = self.parents.get(row.get("obj_ann_id"))
        if parent is not None and parent["image_id"] == row["image_id"]:
            parent_name = self.categories.get(parent["category_id"], "")
            if parent_name and ":" not in parent_name:
                return parent_name.replace("_", " ")
        return name.split(":", 1)[0].replace("_", " ")

    def object_names(self):
        return sorted({name.replace("_", " ") for name in self.categories.values() if ":" not in name})

    def signature(self):
        return sha256(self.path.read_bytes()).hexdigest()

    def image_rows(self, limit=None, selected=None):
        rows = sorted(self.data["images"], key=lambda item: item["id"])
        if selected is not None:
            ids = set(map(str, selected))
            rows = [row for row in rows if str(row["id"]) in ids]
            if len(rows) != len(ids):
                raise ValueError("图库清单含非当前 PACO 划分的图片")
        return rows[:limit]

    def images(self, root, limit=None, selected=None):
        for image in self.image_rows(limit, selected):
            yield PacoImage(str(image["id"]), file_for_image(root, image))

    def coverage(self, selected=None):
        selected = set(selected) if selected is not None else None
        counts = Counter()
        categories = Counter()
        unknown_by_facet = Counter()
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
            parent_category = self.parent_category(row)
            if not is_part:
                categories[parent_category] += 1
            attributes = list(self.attributes_for(row))
            for attribute, _ in attributes:
                counts[(parent_category, attribute)] += 1
            for kind, facet in ATTRIBUTE_FACETS.items():
                if row.get(f"unknown_{kind}"):
                    unknown_by_facet[facet] += 1
            unknown += not attributes
        return {
            "split": self.split, "images": len(self.data["images"]) if selected is None else len(selected),
            "objects": objects, "parts": parts, "annotations": included, "without_known_attributes": unknown,
            "categories": dict(sorted(categories.items())), "unknown_by_facet": dict(unknown_by_facet),
            "coverage": [
                {"category": category, "attribute": attr, "count": n}
                for (category, attr), n in sorted(counts.items())
            ],
        }
