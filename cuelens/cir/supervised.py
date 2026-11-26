"""FashionIQ CLIP4Cir using the official OpenAI backbone and Combiner implementations."""
import importlib.util
import os
import re
import sys
import tarfile
from pathlib import Path
from time import perf_counter

import numpy as np

from config import Settings
from cuelens.cir.dataset import file_hash
from evaluation.runs import atomic_json
from utils.cache import read_json

RELEASE = "https://github.com/ABaldrati/CLIP4Cir/releases/tag/weights"
REVISION = "56bb547909d57bd8b5d2ef7ba55149962f77d482"
OPENAI = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
FOLDER = "FashionIQ/RN50x4_fullft/"
ARCHIVES = (
    "7a70c0e9f52edbfb2c479b747430391f25bba2f34a01d292fbd672a955964106",
    "8a976c834d36f206f8b3c5782b6abbb33331589313de5fe602d530def643fcb3",
    "849e141225607e096f74748527cc3acbb936f71109779eca0e09f7ab2b16378e",
    "45098bbf6d01c09856cdcce745a301458a1243f2b33904318f5c38cd5f5df89c",
    "8f999d94ed58edb7b3fe20bf01beb534a9c6f95d98a40b546793fd9655d10a1c",
)


def weight_root():
    return Path(os.getenv("VECTO_CLIP4CIR",Settings.from_env().model_cache/"clip4cir")).resolve()


def source_root():
    return Path(os.getenv("VECTO_CLIP4CIR_SOURCE",Settings.from_env().model_cache/"sources/CLIP4Cir")).resolve()


class SequentialParts:
    def __init__(self,paths):
        self.paths = iter(paths)
        self.current = None

    def read(self,size):
        data = bytearray()
        while len(data)<size:
            if self.current is None:
                path = next(self.paths,None)
                if path is None:
                    break
                self.current = path.open("rb")
            chunk = self.current.read(size-len(data))
            if chunk:
                data.extend(chunk)
                continue
            self.current.close()
            self.current = None
        return bytes(data)

    def close(self):
        if self.current:
            self.current.close()


def extract_weights():
    import shutil

    root = weight_root()
    receipt = root/"weights.json"
    if receipt.is_file():
        return read_json(receipt)
    paths,digests = [],[]
    for ix,digest in enumerate(ARCHIVES):
        path = root/f"pretrained_models.tar.gz.part-{ix:03}"
        if not path.is_file() or (ix<4 and path.stat().st_size<1_900_000_000):
            break
        if file_hash(path)!=digest:
            raise ValueError(f"Official archive digest mismatch for {path.name}")
        paths.append(path)
        digests.append(digest)
    if not paths:
        raise FileNotFoundError("First verified CLIP4Cir release part is missing")
    stream = SequentialParts(paths)
    found = {}
    try:
        with tarfile.open(fileobj=stream,mode="r|gz") as tar:
            for entry in tar:
                if not entry.name.startswith(FOLDER) or not entry.isfile():
                    continue
                name = entry.name.removeprefix(FOLDER)
                match = re.fullmatch(r"fiq_(clip|comb)_RN50x4_fullft[\w.\-]*\.pt",name)
                if not match:
                    continue
                role = match[1]
                out = root/f"{role}.pt"
                staged = out.with_suffix(".partial")
                with tar.extractfile(entry) as src,staged.open("wb") as dst:
                    shutil.copyfileobj(src,dst,1024*1024)
                if staged.stat().st_size!=entry.size:
                    raise IOError(f"Truncated checkpoint {name}")
                staged.replace(out)
                found[role]={"release_path":entry.name,"sha256":file_hash(out),"bytes":entry.size}
                if set(found)=={"clip","comb"}:
                    break
    finally:
        stream.close()
    if set(found)!={"clip","comb"}:
        raise ValueError("Verified archive prefix does not yet contain both FashionIQ checkpoints")
    dataset = {"release":RELEASE,"weights":found,"prefix_sha256":digests}
    atomic_json(receipt,dataset)
    return dataset


def import_source(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def caption_text(captions):
    clean = [x.strip(".?, ") for x in captions]
    if len(clean)==2:
        return f"{clean[0].capitalize()} and {clean[1]}"
    return clean[0].capitalize()


class Clip4Cir:
    def __init__(self,settings):
        import subprocess
        import torch

        self.torch = torch
        self.device = "cuda" if settings.device!="cpu" and torch.cuda.is_available() else "cpu"
        if settings.device=="cuda" and self.device!="cuda":
            raise RuntimeError("CUDA unavailable")
        start=perf_counter()
        root = weight_root()
        weights=read_json(root/"weights.json")
        for role,record in weights["weights"].items():
            if file_hash(root/f"{role}.pt")!=record["sha256"]:
                raise ValueError(f"CLIP4Cir {role} checkpoint digest changed")
        source = source_root()
        clip_root = Path(os.getenv("VECTO_CLIP_SOURCE",Settings.from_env().model_cache/"sources/CLIP")).resolve()
        for folder,revision in ((source,REVISION),(clip_root,OPENAI)):
            actual = subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()
            edits = subprocess.check_output(["git","-C",str(folder),"status","--porcelain","--untracked-files=no"],text=True)
            if actual!=revision or edits.strip():
                raise ValueError(f"Unexpected official source state: {folder}")
        sys.path.insert(0,str(clip_root))
        try:
            import clip
            from clip.model import build_model
        finally:
            sys.path.pop(0)
        if not Path(clip.__file__).resolve().is_relative_to(clip_root):
            raise ImportError("Imported an incompatible clip package")
        self.clip=clip
        checkpoint=torch.load(root/"clip.pt",map_location="cpu",weights_only=True)
        self.encoder=build_model(checkpoint["CLIP"]).float().eval()
        del checkpoint
        self.dim = self.encoder.visual.output_dim
        resolution = int(self.encoder.visual.input_resolution)
        checkpoint=torch.load(root/"comb.pt",map_location="cpu",weights_only=True)
        state=checkpoint["Combiner"]
        projection,embed=state["text_projection_layer.weight"].shape
        hidden,concat=state["combiner_layer.weight"].shape
        if (self.dim,resolution,embed,projection,hidden,concat)!=(640,288,640,2560,5120,5120):
            raise ValueError(f"Unexpected RN50x4 checkpoint dimensions: {self.dim,resolution,embed,projection,hidden,concat}")
        module=import_source("cuelens_official_combiner",source/"src/combiner.py")
        self.combiner=module.Combiner(self.dim,projection,hidden).eval()
        self.combiner.load_state_dict(state,strict=True)
        del checkpoint,state
        self.encoder=self.encoder.to(self.device)
        self.combiner=self.combiner.to(self.device)
        transform=import_source("cuelens_official_cir_transform",source/"src/data_utils.py")
        self.preprocess=transform.targetpad_transform(1.25,resolution)
        self.load_ms=(perf_counter()-start)*1000
        self.identity={"model":"CLIP4Cir FashionIQ RN50x4 full fine-tune","training":"supervised FashionIQ; validation checkpoint selection may overlap",
                       "release":RELEASE,"source_commit":REVISION,"clip_commit":OPENAI,"dimension":self.dim,
                       "target_pad":1.25,"resolution":resolution,"combiner_projection":projection,
                       "combiner_hidden":hidden,"weights":weights["weights"]}
        self.source=source

    def raw_images(self,images):
        pixels = self.torch.stack([self.preprocess(im) for im in images]).to(self.device)
        with self.torch.inference_mode():
            return self.encoder.encode_image(pixels).float()

    def images(self,images):
        return normalize(self.raw_images(images).cpu().numpy())

    def compose(self,image,captions):
        raw=self.raw_images([image])
        with self.torch.inference_mode():
            tokens=self.clip.tokenize([caption_text(captions)],context_length=77,truncate=True).to(self.device)
            text=self.encoder.encode_text(tokens).float()
            result=self.combiner.combine_features(raw,text)
        return normalize(result.cpu().numpy())[0]


def normalize(matrix):
    norms=np.linalg.norm(matrix,axis=-1,keepdims=True)
    if not np.isfinite(matrix).all() or np.any(norms<1e-12):
        raise ValueError("Model produced a non-finite or empty feature")
    return np.asarray(matrix/norms,dtype=np.float32)


if __name__=="__main__":
    print(extract_weights(),flush=True)
