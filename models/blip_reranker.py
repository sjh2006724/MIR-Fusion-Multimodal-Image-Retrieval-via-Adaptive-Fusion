import os
from time import perf_counter

from utils.data_loader import decode_image

BLIP_MODEL = "Salesforce/blip-itm-base-coco"


def blip_options(settings):
    return os.getenv("VECTO_BLIP_MODEL", BLIP_MODEL), os.getenv("VECTO_BLIP_DEVICE", settings.device)


class BlipReranker:
    def __init__(self, settings, source=None, device=None):
        import torch
        from transformers import BlipForImageTextRetrieval, BlipProcessor

        default_source, default_device = blip_options(settings)
        device = device or default_device
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("VECTO_BLIP_DEVICE 须为 auto、cpu 或 cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("BLIP 的 CUDA 设备不可用，请检查 PyTorch 或设置 VECTO_BLIP_DEVICE=cpu")
        self.device = "cuda" if device != "cpu" and torch.cuda.is_available() else "cpu"
        self.source = source or default_source
        self.torch = torch
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            self.processor = BlipProcessor.from_pretrained(
                self.source, cache_dir=settings.model_cache, use_fast=False,
            )
            self.model = BlipForImageTextRetrieval.from_pretrained(
                self.source, cache_dir=settings.model_cache, dtype=self.dtype,
            ).eval().to(self.device)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(
                f"无法加载 BLIP ITM 模型 {self.source}。请检查网络，或用 "
                f"VECTO_BLIP_MODEL 指定含处理器和权重的本地模型目录。{exc}"
            ) from exc

    def score(self, text, images, batch_size):
        if batch_size < 1:
            raise ValueError("BLIP 批量大小必须大于 0")
        torch = self.torch
        # The same text feeds every image pair. Tokenize once for all batches.
        began = perf_counter()
        tokens = self.processor.tokenizer(
            text, truncation=True, max_length=50, return_tensors="pt",
        ).to(self.device)
        scores = []
        preprocess_ms = (perf_counter() - began) * 1000
        inference_ms = 0.0
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                began = perf_counter()
                batch = [decode_image(raw) for raw in images[start:start + batch_size]]
                pixels = self.processor.image_processor(batch, return_tensors="pt").pixel_values
                pixels = pixels.to(self.device, dtype=self.dtype)
                count = len(batch)
                preprocess_ms += (perf_counter() - began) * 1000
                began = perf_counter()
                # Transformers BLIP creates its image attention mask on the default device.
                with torch.device(self.device):
                    output = self.model(
                        pixel_values=pixels, input_ids=tokens.input_ids.expand(count, -1),
                        attention_mask=tokens.attention_mask.expand(count, -1), use_itm_head=True,
                    )
                scores.extend(output.itm_score.float().softmax(dim=-1)[:, 1].cpu().tolist())
                inference_ms += (perf_counter() - began) * 1000
        return scores, preprocess_ms, inference_ms
