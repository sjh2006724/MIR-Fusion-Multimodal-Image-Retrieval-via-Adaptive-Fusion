"""Build live CIR vectors for the selected local Fashionpedia split."""

from cuelens.cir import retrieval, supervised
from cuelens.cir.csm import CSM
from cuelens.cir.fashionpedia import ALL, prepare_data
from cuelens.cir.gallery import build, folder_for, model_config
from cuelens.cir.setup import prepare_models, prepare_openclip
from models.clip_encoder import ClipEncoder


def gallery_paths(data):
    return {
        "openclip": folder_for(data, ALL, "full"),
        "clip4cir": data.output / "clip4cir" / "gallery-full" / ALL,
        "csmcir": retrieval.multi_folder(data.output, "full", ALL),
    }


def gallery_ready(path, *, hnsw=True):
    files = ("manifest.json", "vectors.npy", "Flat.faiss")
    if hnsw:
        files += ("HNSW.faiss",)
    return all((path / name).is_file() for name in files)


def prepare(settings, offline=False, data_only=False, openclip_only=False, *, split=None):
    data = prepare_data(settings, split)
    if data_only:
        return
    paths = gallery_paths(data)
    settings = prepare_openclip(settings, offline)
    if not gallery_ready(paths["openclip"]):
        encoder = ClipEncoder(settings)
        build(data, ALL, "full", encoder, model_config(settings))
        del encoder
    if openclip_only:
        return

    if not (gallery_ready(paths["clip4cir"]) and gallery_ready(paths["csmcir"], hnsw=False)):
        settings = prepare_models(settings, offline)
    if not gallery_ready(paths["clip4cir"]):
        model = supervised.Clip4Cir(settings)
        gallery_data = retrieval.gallery_data(data, data.output / "clip4cir")
        build(gallery_data, ALL, "full", model, model.identity, batch_size=16)
        del model
    if not gallery_ready(paths["csmcir"], hnsw=False):
        model = CSM(settings)
        retrieval.build(settings, data, model, "full", ALL, batch=4 if model.device.type == "cpu" else 12)
    print("Fashionpedia CIR galleries ready.", flush=True)
