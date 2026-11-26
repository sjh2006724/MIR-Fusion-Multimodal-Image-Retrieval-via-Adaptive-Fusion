"""Grounding DINO region inference and a content-addressed detection cache."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

from constraints.compiler import CANONICAL
from evaluation.runs import atomic_json
from utils.cache import fingerprint


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    xyxy: tuple[float, float, float, float]


def detection_cache_spec(record, labels, model, device, box_threshold=.25, text_threshold=.25):
    return {"version": 1, "model": model, "box_threshold": box_threshold, "text_threshold": text_threshold,
            "nms_iou": .55, "dtype": "float32", "device": device, "image_id": record.id,
            "digest": record.digest, "prompt": ". ".join(sorted(set(labels))) + "."}


def detection_cache_path(root, config):
    key = fingerprint(config)
    return root / key[:2] / f"{key}.json"


def load_cached_boxes(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Detection(item["label"], item["score"], tuple(item["xyxy"])) for item in data["boxes"]]


def normalize_box(box, width, height):
    x1, y1, x2, y2 = (max(0., min(1., float(v) / d)) for v, d in zip(box, (width, height, width, height), strict=True))
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def iou(a, b):
    x = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return x * y / (area - x * y) if area > x * y else 0.


def suppress(boxes, threshold=.55):
    kept = []
    for box in sorted(boxes, key=lambda b: (-b.score, b.label, b.xyxy)):
        if not any(other.label == box.label and iou(other.xyxy, box.xyxy) >= threshold for other in kept):
            kept.append(box)
    return kept


def model_identity(source, cache_dir, weights):
    from huggingface_hub import try_to_load_from_cache

    folder = Path(source)
    revision = next((Path(path).parent.name for name in weights
                     if isinstance(path := try_to_load_from_cache(source, name, cache_dir=cache_dir), str)
                     and Path(path).parent.parent.name == "snapshots"), None) if not folder.is_dir() else None
    if folder.is_dir():
        return {"source": source, "files": {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                                            for p in sorted(folder.iterdir()) if p.is_file()}}
    return {"source": source, "revision": revision}


class GroundingDino:
    def __init__(self, settings):
        import torch

        self.cache = settings.model_cache
        self.source = os.getenv("VECTO_GROUNDING_MODEL", "IDEA-Research/grounding-dino-tiny")
        device = os.getenv("VECTO_GROUNDING_DEVICE", settings.device)
        if device not in ("auto", "cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
            raise RuntimeError("Invalid or unavailable grounding device")
        self.device = "cuda" if device != "cpu" and torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.model = None
        self.processor = None
        self._load_lock = Lock()
        self.cache_root = settings.indexes / "grounding"
        self.box_threshold = .25
        self.text_threshold = .25
        self.identity = model_identity(self.source, self.cache, ("model.safetensors", "pytorch_model.bin"))

    def _load(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        with self._load_lock:
            if self.model is not None:
                return
            options = {"cache_dir": self.cache}
            if self.identity.get("revision"):
                options["revision"] = self.identity["revision"]
            processor = AutoProcessor.from_pretrained(self.source, use_fast=False, **options)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(self.source, **options).eval().to(self.device)
            self.identity = model_identity(self.source, self.cache, ("model.safetensors", "pytorch_model.bin"))
            self.processor, self.model = processor, model

    def infer_phrase(self, image, prompt):
        return self.infer_batch([image], prompt)[0]

    def infer_batch(self, images, prompt):
        if self.model is None:
            self._load()
        batch = self.processor(images=images, text=[prompt] * len(images), return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            response = self.model(**batch)
            decoded = self.processor.post_process_grounded_object_detection(
                response, batch.input_ids, threshold=self.box_threshold,
                text_threshold=self.text_threshold, target_sizes=[(image.height, image.width) for image in images],
            )
        all_boxes = []
        for image, prediction in zip(images, decoded, strict=True):
            boxes = []
            for label, score, box in zip(prediction["text_labels"], prediction["scores"].tolist(),
                                         prediction["boxes"].tolist(), strict=True):
                normalized = normalize_box(box, image.width, image.height)
                if normalized:
                    boxes.append(Detection(label.strip(" .").casefold(), score, normalized))
            all_boxes.append(boxes)
        return all_boxes

    def detect(self, record, image, labels, *, use_cache=True):
        config = detection_cache_spec(record, labels, self.identity, self.device, self.box_threshold, self.text_threshold)
        path = detection_cache_path(self.cache_root, config)
        if use_cache and self.identity.get("revision", True) and path.is_file():
            return load_cached_boxes(path), {
                "cache_hit": True, "model_loading_ms": 0., "inference_ms": 0.,
            }
        load_ms = 0.
        if self.model is None:
            start = perf_counter()
            self._load()
            load_ms = (perf_counter() - start) * 1000
            config["model"] = self.identity
            path = detection_cache_path(self.cache_root, config)
        start = perf_counter()
        proposals = self.infer_phrase(image, config["prompt"])
        boxes = [Detection(canonical, box.score, box.xyxy) for box in proposals
                 if (canonical := CANONICAL.get(box.label)) in labels]
        elapsed = (perf_counter() - start) * 1000
        boxes = suppress(boxes)
        if use_cache:
            atomic_json(path, {"config": config, "boxes": [asdict(box) for box in boxes]})
        return boxes, {"cache_hit": False, "model_loading_ms": load_ms, "inference_ms": elapsed}
