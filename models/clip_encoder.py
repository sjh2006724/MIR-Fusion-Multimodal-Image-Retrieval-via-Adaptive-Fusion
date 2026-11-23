from contextlib import nullcontext

from config import MODEL, PRETRAINED, Settings


class ClipEncoder:
    def __init__(self, settings: Settings):
        import open_clip
        import torch

        if settings.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("VECTO_DEVICE 须为 auto、cpu 或 cuda")
        cuda_available = torch.cuda.is_available()
        if settings.device == "cuda" and not cuda_available:
            raise RuntimeError("CUDA 不可用，请安装支持当前显卡的 PyTorch，或使用 VECTO_DEVICE=cpu")
        use_cuda = cuda_available and settings.device != "cpu"
        self.device = "cuda" if use_cuda else "cpu"
        self.torch = torch
        settings.model_cache.mkdir(parents=True, exist_ok=True)
        kwargs = {"pretrained": PRETRAINED}
        if settings.checkpoint:
            # Apply the preset's image preprocessing to the supplied weight file.
            kwargs["pretrained"] = str(settings.checkpoint)
            preset = open_clip.get_pretrained_cfg(MODEL, PRETRAINED)
            for key in ("mean", "std", "interpolation", "resize_mode"):
                if key in preset:
                    kwargs[f"image_{key}"] = preset[key]
        else:
            kwargs["pretrained"] = PRETRAINED
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                MODEL, device=self.device, cache_dir=str(settings.model_cache), **kwargs
            )
            self.model.eval()
            self.tokenize = open_clip.get_tokenizer(MODEL)
        except Exception as exc:
            raise RuntimeError(
                f"加载 {MODEL}/{PRETRAINED} 失败。请联网下载权重，"
                f"或将 VECTO_CHECKPOINT 指向同一预训练版本的本地文件。详细错误：{exc}"
            ) from exc

    def _encode(self, batch, encode):
        precision = (
            self.torch.autocast(device_type="cuda", dtype=self.torch.float16)
            if self.device == "cuda" else nullcontext()
        )
        with self.torch.inference_mode(), precision:
            vectors = encode(batch.to(self.device))
            vectors = self.torch.nn.functional.normalize(vectors.float(), p=2, dim=-1)
        return vectors.cpu().numpy()

    def images(self, images):
        batch = self.torch.stack([self.preprocess(image) for image in images])
        return self._encode(batch, self.model.encode_image)

    def texts(self, texts):
        return self._encode(self.tokenize(texts), self.model.encode_text)
