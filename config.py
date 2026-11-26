import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
MODEL = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
CAPTIONS_PER_IMAGE = 5


@dataclass(frozen=True)
class Settings:
    data: Path
    embeddings: Path
    indexes: Path
    results: Path
    model_cache: Path
    checkpoint: Path | None
    device: str

    @classmethod
    def from_env(cls):
        artifacts = Path(os.getenv("VECTO_ARTIFACTS", ROOT)).resolve()
        cache = Path(os.getenv("VECTO_MODEL_CACHE", ROOT / ".model-cache")).resolve()
        pinned = cache / "openclip" / "open_clip_model.safetensors"
        checkpoint = os.getenv("VECTO_CHECKPOINT") or (str(pinned) if pinned.is_file() else None)
        return cls(
            data=Path(os.getenv("VECTO_DATA", ROOT / "data_flickr30k")).resolve(),
            embeddings=artifacts / "embeddings",
            indexes=artifacts / "indexes",
            results=artifacts / "results",
            model_cache=cache,
            checkpoint=Path(checkpoint).resolve() if checkpoint else None,
            device=os.getenv("VECTO_DEVICE", "auto"),
        )

    def model_key(self) -> dict:
        if self.checkpoint is None:
            return {"model": MODEL, "pretrained": PRETRAINED}
        stat = self.checkpoint.stat()
        return {
            "model": MODEL,
            "pretrained": PRETRAINED,
            "checkpoint": str(self.checkpoint),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
