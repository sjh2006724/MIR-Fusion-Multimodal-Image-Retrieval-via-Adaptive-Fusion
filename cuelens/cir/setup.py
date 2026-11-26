"""Fetch pinned, upstream assets and build the complete FashionIQ galleries."""
import os
from pathlib import Path
import shutil
import subprocess
from urllib.request import Request, urlopen

from filelock import FileLock

from config import Settings
from cuelens.cir import retrieval, supervised
from cuelens.cir.csm import SOURCE, WEIGHT, CSM
from cuelens.cir.dataset import (CATEGORIES, MIRROR, OFFICIAL, Data, data_dir, file_hash,
                                 local_images, mirror_images, object_hash, official_protocol, results_dir)
from cuelens.cir.gallery import build, model_config
from cuelens.cir.protocol import REPORTS, check_release
from evaluation.runs import atomic_json
from models.clip_encoder import ClipEncoder
from utils.cache import read_json

CSM_REVISION = "cf0c19bb346266c295b4b5772ebf03bd1c4f0467"
CLIP_REVISION = "1a25a446712ba5ee05982a381eed697ef9b435cf"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
CLIP_REPO = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
RELEASE_URL = "https://github.com/ABaldrati/CLIP4Cir/releases/download/weights/"


def digest(path, sha):
    return path.is_file() and file_hash(path) == sha


def verified_copy(source, path, sha):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".partial")
    shutil.copyfile(source, staged)
    if not digest(staged, sha):
        raise ValueError(f"Asset checksum mismatch: {path.name}")
    staged.replace(path)


def hf_asset(repo, repo_type, revision, name, path, sha, offline):
    if digest(path, sha):
        return
    if offline:
        raise FileNotFoundError(f"Verified asset missing: {path}")
    from huggingface_hub import hf_hub_download

    file = hf_hub_download(repo_id=repo, repo_type=repo_type, revision=revision, filename=name)
    verified_copy(file, path, sha)


def release_file(path, sha, offline):
    if digest(path, sha):
        return
    if offline:
        raise FileNotFoundError(f"Verified release archive missing: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".partial")
    offset = staged.stat().st_size if staged.is_file() else 0
    request = Request(RELEASE_URL + path.name, headers={"Range": f"bytes={offset}-"} if offset else {})
    if offset and digest(staged, sha):
        staged.replace(path)
        return
    with urlopen(request, timeout=120) as src:
        append = src.status == 206 and src.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
        with staged.open("ab" if append else "wb") as out:
            shutil.copyfileobj(src, out, 8 * 1024 * 1024)
    if not digest(staged, sha):
        staged.unlink(missing_ok=True)
        raise ValueError(f"Release archive checksum mismatch: {path.name}")
    staged.replace(path)


def checkout(path, url, ref, offline):
    if (path / ".git").is_dir():
        got = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if got == ref:
            return
        raise ValueError(f"Expected source revision {ref} in {path}")
    if offline:
        raise FileNotFoundError(f"Pinned source checkout missing: {path}")
    if path.exists():
        raise ValueError(f"Use an empty destination for source checkout: {path}")
    temp = path.with_name(path.name + ".partial")
    temp.mkdir(parents=True, exist_ok=True)
    def git(*args):
        subprocess.run(["git", "-C", str(temp), *args], check=True)
    if not (temp / ".git").exists():
        git("init", "-q")
    git("fetch", "-q", "--depth=1", url, ref)
    git("checkout", "-q", "--detach", "FETCH_HEAD")
    temp.replace(path)


def prepare_data(settings, offline=False):
    published = check_release()
    root = results_dir(settings)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "data.lock"), timeout=0):
        if (root / "split.json").is_file() and (root / "manifest.json").is_file():
            data = Data(settings)
            if data.manifest["image_registry_sha256"] != published["image_registry_sha256"]:
                raise ValueError("Existing image registry differs from the frozen experiment")
            return data
        data = data_dir()
        data.mkdir(parents=True, exist_ok=True)
        official = data / "official"
        checkout(official, "https://github.com/XiaoxiaoGuo/fashion-iq.git", OFFICIAL, offline)
        digests, galleries, _ = official_protocol(official)
        receipt = read_json(REPORTS / "split.json")
        if digests != receipt["official_sha256"] or object_hash(galleries) != receipt["gallery_sha256"]:
            raise ValueError("FashionIQ official files differ from the released cohort")
        needed = set().union(*map(set, galleries.values()))
        parquet = data / "validation-4eb0446c.parquet"
        existing = data / "images"
        if existing.is_dir() and len(list(existing.iterdir())) >= len(needed) and not parquet.exists():
            images, _, _ = local_images(data, needed)
        else:
            hf_asset("royokong/fashioniq_val_imgs", "dataset", MIRROR, "data/val-00000-of-00001.parquet",
                     parquet, published["mirror_sha256"], offline)
            images, _, _ = mirror_images(data, parquet, needed)
        registry = object_hash(images)
        if set(images) != needed or registry != published["image_registry_sha256"]:
            raise ValueError("Use the exact official gallery images in the released registry")
        manifest = {"image_files": images, "image_registry_sha256": registry, "official_files_sha256": digests}
        atomic_json(root / "manifest.json", manifest)
        atomic_json(root / "split.json", {"gallery": galleries, "manifest_sha256": object_hash(manifest)})
        print(f"FashionIQ ready: {len(images)} unique gallery images", flush=True)
        return Data(settings)


def prepare_models(settings, offline=False):
    published = check_release()
    weights = published["model_sha256"]
    base = settings.model_cache
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base / "cir-bootstrap.lock"), timeout=0):
        checkout(base / "sources" / "CSMCIR", "https://github.com/qzp2018/CSMCIR.git", SOURCE, offline)
        checkout(supervised.source_root(), "https://github.com/ABaldrati/CLIP4Cir.git", supervised.REVISION, offline)
        clip_source = Path(os.getenv("VECTO_CLIP_SOURCE", base / "sources" / "CLIP"))
        checkout(clip_source, "https://github.com/openai/CLIP.git", supervised.OPENAI, offline)
        from cuelens.cir.csm import root as csm_path
        csm = csm_path()
        hf_asset("peng12138/CSMCIR", "model", CSM_REVISION, "fashioniq_tuned_clip_best.pt",
                 csm / "fashioniq_tuned_clip_best.pt", WEIGHT, offline)
        hf_asset("google-bert/bert-base-uncased", "model", BERT_REVISION, "vocab.txt",
                 csm / "bert-vocab.txt", weights["bert-vocab.txt"], offline)
        directory = supervised.weight_root()
        files = ("clip", "comb")
        if not all(digest(directory / (key + ".pt"), weights[key + ".pt"]) for key in files):
            for i, sha in enumerate(supervised.ARCHIVES[:3]):
                release_file(directory / f"pretrained_models.tar.gz.part-{i:03}", sha, offline)
            # The extractor resumes from verified archive parts and validates the output below.
            if (directory / "weights.json").is_file():
                (directory / "weights.json").unlink()
            supervised.extract_weights()
        for key in files:
            if not digest(directory / (key + ".pt"), weights[key + ".pt"]):
                raise ValueError(f"CLIP4Cir checkpoint mismatch: {key}")
        identity = published["clip4cir_identity"]
        if not (directory / "weights.json").is_file():
            atomic_json(directory / "weights.json", identity)
        checkpoint = base / "openclip" / "open_clip_model.safetensors"
        if os.getenv("VECTO_CHECKPOINT"):
            if not digest(settings.checkpoint, weights["open_clip_model.safetensors"]):
                raise ValueError("VECTO_CHECKPOINT must point to the verified release weight file")
        else:
            hf_asset(CLIP_REPO, "model", CLIP_REVISION, "open_clip_model.safetensors", checkpoint,
                     weights["open_clip_model.safetensors"], offline)
    return Settings.from_env()


def missing_galleries(settings):
    data = results_dir(settings)
    roots = [data / "gallery-full", retrieval.previous(settings) / "gallery-full", data / "csm-gallery-full"]
    return [parent / c for parent in roots for c in CATEGORIES
            if not all((parent / c / f).is_file() for f in ("manifest.json", "vectors.npy", "Flat.faiss"))]


def prepare(settings, offline=False, data_only=False):
    data = prepare_data(settings, offline)
    if data_only:
        return
    settings = prepare_models(settings, offline)
    if not missing_galleries(settings):
        print("FashionIQ galleries already prepared.", flush=True)
        return
    # Build one model at a time. The frozen gallery encoding batch sizes are preserved.
    for c in CATEGORIES:
        if retrieval.folder(settings, "full", c) in missing_galleries(settings):
            break
    else:
        c = None
    if c is not None:
        model = CSM(settings)
        for category in CATEGORIES:
            if retrieval.folder(settings, "full", category) in missing_galleries(settings):
                retrieval.build(settings, data, model, "full", category)
        model.torch.cuda.empty_cache()
        del model
    clip_root = retrieval.previous(settings)
    if any(clip_root / "gallery-full" / c in missing_galleries(settings) for c in CATEGORIES):
        model = supervised.Clip4Cir(settings)
        for c in CATEGORIES:
            if clip_root / "gallery-full" / c in missing_galleries(settings):
                build(retrieval.gallery_data(data, clip_root), c, "full", model, model.identity, batch_size=16)
        del model
    if any(data.output / "gallery-full" / c in missing_galleries(settings) for c in CATEGORIES):
        encoder = ClipEncoder(settings)
        identity = model_config(settings)
        for c in CATEGORIES:
            if data.output / "gallery-full" / c in missing_galleries(settings):
                build(data, c, "full", encoder, identity, batch_size=32)
    print("Complete FashionIQ galleries are ready.", flush=True)
