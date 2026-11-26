from dataclasses import replace
from models.captioner import Captioner
from models.clip_encoder import ClipEncoder
from cuelens.features import DinoFeatures


def models(settings, gallery, captions=False):
    if settings.model_key() != gallery.info["clip"]:
        raise ValueError("当前 CLIP 配置与图库索引不一致")
    encoder = ClipEncoder(settings)
    source = gallery.info["appearance"]
    dino = DinoFeatures(settings, source, encoder.device) if source != "clip" else None
    return encoder, dino, Captioner(settings) if captions else None
