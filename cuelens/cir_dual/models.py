"""Offline-only adapters to the pinned FashionSigLIP and Qwen embedding encoders."""

import importlib.util
import sys
from time import perf_counter

import numpy as np

from cuelens.cir.dataset import file_hash
from .assets import ASSETS, model_dir, weight_ok


DEFAULT = "Represent the user's input."
CIR_INSTRUCTION = "Retrieve a clothing image that matches the reference image after applying the requested modifications."
CONDITION_INSTRUCTION = "Retrieve a target garment according to the specified visual modification."
PRESERVE_INSTRUCTION = "Retrieve a garment preserving the explicitly specified feature of the reference image."
MAX_PIXELS = 384 * 384


def unit(array):
    value = np.asarray(array, dtype=np.float32)
    norms = np.linalg.norm(value, axis=-1, keepdims=True)
    if not np.isfinite(value).all() or np.any(norms < 1e-8):
        raise ValueError("Embedding contains nonfinite or zero rows")
    return np.ascontiguousarray(value / norms)


def add_runtime(settings):
    target = settings.model_cache / "cir-dual" / "runtime"
    if target.is_dir() and str(target) not in sys.path:
        sys.path.insert(0, str(target))


def assets_for(settings, name, metadata):
    root = model_dir(settings, name)
    source = ASSETS[name]
    if not weight_ok(root / source["file"], source):
        raise FileNotFoundError(f"Missing or unverified {name} weights: {root / source['file']}")
    identity = {"model": source["repo"], "revision": source["revision"], "checkpoint_sha256": source["sha256"],
                "metadata_sha256": {f: file_hash(root / f) for f in metadata}}
    return root, identity


class FashionSigLIP:
    name = "fashion-siglip"
    dimension = 768

    def __init__(self, settings, *, precision="fp32"):
        import open_clip
        import torch

        from utils.cache import read_json

        add_runtime(settings)
        start = perf_counter()
        self.torch = torch
        self.device = "cuda" if settings.device != "cpu" and torch.cuda.is_available() else "cpu"
        if settings.device == "cuda" and self.device != "cuda":
            raise RuntimeError("CUDA was requested for FashionSigLIP but is unavailable")
        if precision not in ("fp32", "amp") or precision == "amp" and self.device == "cpu":
            raise ValueError("FashionSigLIP amp mode requires CUDA")
        self.precision = precision
        root, self.identity = assets_for(settings, self.name, ("open_clip_config.json", "tokenizer.json", "tokenizer_config.json"))
        uri = f"local-dir:{root}"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(uri, device=self.device, precision="fp32")
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(uri, local_files_only=True)
        config = read_json(root / "open_clip_config.json")
        if config["model_cfg"]["embed_dim"] != self.dimension:
            raise ValueError("Unexpected FashionSigLIP embedding dimension")
        self.identity.update({"dimension": self.dimension, "precision": self.precision,
                              "preprocess": config["preprocess_cfg"], "input_size": 224,
                              "tokenizer_context": config["model_cfg"]["text_cfg"]["context_length"],
                              "open_clip": open_clip.__version__, "torch": torch.__version__})
        self.load_ms = (perf_counter() - start) * 1000

    def _encode(self, fn, tensor):
        torch = self.torch
        with torch.inference_mode(), torch.autocast(device_type=self.device, enabled=self.precision == "amp"):
            values = fn(tensor.to(self.device))
        result = unit(values.float().cpu().numpy())
        if result.ndim != 2 or result.shape[1] != self.dimension:
            raise ValueError("FashionSigLIP encoder returned the wrong shape")
        return result

    def images(self, images):
        return self._encode(self.model.encode_image, self.torch.stack([self.preprocess(im) for im in images]))

    def texts(self, texts):
        return self._encode(self.model.encode_text, self.tokenizer(texts))


class QwenEmbedding:
    name = "qwen-embedding"
    dimension = 2048

    def __init__(self, settings, *, max_pixels=MAX_PIXELS):
        import torch
        import transformers

        add_runtime(settings)
        start = perf_counter()
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if settings.device == "cpu" and self.device == "cuda":
            raise ValueError("For official Qwen CPU mode set CUDA_VISIBLE_DEVICES=-1 before starting Python")
        if settings.device == "cuda" and self.device != "cuda":
            raise RuntimeError("CUDA was requested for Qwen but is unavailable")
        root, self.identity = assets_for(settings, self.name, ("scripts/qwen3_vl_embedding.py", "config.json",
                                                               "preprocessor_config.json", "tokenizer.json",
                                                               "tokenizer_config.json", "chat_template.jinja"))
        script = root / "scripts" / "qwen3_vl_embedding.py"
        spec = importlib.util.spec_from_file_location("cuelens_pinned_qwen3_vl_embedding", script)
        vendor = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = vendor
        spec.loader.exec_module(vendor)
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if self.device == "cuda" else torch.float32)
        self.model = vendor.Qwen3VLEmbedder(str(root), max_pixels=max_pixels, dtype=dtype,
                                           attn_implementation="sdpa", local_files_only=True)
        self.identity.update({"dimension": self.dimension, "precision": str(dtype), "max_pixels": max_pixels,
                              "min_pixels": vendor.MIN_PIXELS, "document_instruction": DEFAULT,
                              "attention": "sdpa", "transformers": transformers.__version__, "torch": torch.__version__})
        self.load_ms = (perf_counter() - start) * 1000

    def encode(self, inputs):
        allowed = {"image", "text", "instruction"}
        if not inputs or any(set(entry) - allowed for entry in inputs):
            raise ValueError("Expected image, text and/or instruction entries")
        with self.torch.inference_mode():
            result = np.concatenate([
                self.model.process(inputs[i:i + 2], normalize=False).float().cpu().numpy()
                for i in range(0, len(inputs), 2)
            ])
        if result.shape != (len(inputs), self.dimension):
            raise ValueError(f"Unexpected Qwen embedding shape {result.shape}")
        return unit(result)

    def images(self, images):
        return self.encode([{"image": image} for image in images])
