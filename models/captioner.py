import os


def caption_source():
    return os.getenv("VECTO_CAPTION_MODEL", "Salesforce/blip-image-captioning-base")


class Captioner:
    def __init__(self, settings):
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.torch = torch
        if settings.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Caption CUDA unavailable")
        self.device = "cuda" if settings.device != "cpu" and torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.source = caption_source()
        self.processor = BlipProcessor.from_pretrained(self.source, cache_dir=settings.model_cache, use_fast=False)
        self.model = BlipForConditionalGeneration.from_pretrained(
            self.source, cache_dir=settings.model_cache, dtype=self.dtype,
        ).eval().to(self.device)

    def generate(self, images, max_new_tokens=24):
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device, self.dtype)
        with self.torch.inference_mode():
            tokens = self.model.generate(pixel_values=pixels, max_new_tokens=max_new_tokens, num_beams=1,
                                         do_sample=False)
        captions = self.processor.batch_decode(tokens.cpu(), skip_special_tokens=True)
        if any(not caption.strip() for caption in captions):
            raise ValueError("Caption model returned an empty caption")
        return captions
