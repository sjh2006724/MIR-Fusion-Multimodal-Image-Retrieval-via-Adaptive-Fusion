"""Build ABO image-only FAISS galleries via the existing gallery schema."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from filelock import FileLock

from config import ROOT
from constraints.grounder import model_identity
from cuelens.features import DinoFeatures, crop, describe
from cuelens.gallery import Photo, save_gallery
from cuelens.regions import Region, subwindows
from evaluation.runs import now
from models.clip_encoder import ClipEncoder
from utils.cache import fingerprint
from utils.data_loader import decode_image


def build_catalog(settings, dataset, split, rows):
    if not rows:
        raise ValueError("No catalog images")
    base=settings.indexes/"cuelens"
    source=".model-cache/dinov2-small"
    dataset_slug=dataset.casefold().replace("-","")
    # Only image bytes, bounding boxes and vision-derived quality enter the index manifest.
    contract=[[p["item_id"],p["sha256"],p["box"],p["foreground_reliable"]] for p in rows]
    signature=fingerprint({"rows":contract,"clip":settings.model_key(),"feat":3,"dataset":dataset})
    target=base/f"phase5-{dataset_slug}-{split}-{signature}"
    base.mkdir(parents=True,exist_ok=True)
    with FileLock(str(target)+".lock",timeout=0):
        if (target/"manifest.json").is_file():
            return target
        started=perf_counter()
        encoder=ClipEncoder(settings)
        dino=DinoFeatures(settings,source,encoder.device)
        vectors={k:[] for k in ("global","semantic","color","pattern","appearance")}
        photos,regions,globals_,parts=[],[],[],[]
        def flush():
            if globals_: vectors["global"].extend(encoder.images(globals_));globals_.clear()
            if parts:
                vectors["semantic"].extend(encoder.images(parts))
                vectors["appearance"].extend(dino.encode(parts))
                parts.clear()
        for row in rows:
            image=decode_image((ROOT/row["path"]).read_bytes())
            photo=len(photos)
            root=len(regions)
            photos.append(Photo(row["item_id"],image.width,image.height,row["path"]))
            globals_.append(image)
            box=tuple(row["box"])
            for i,b in enumerate((box,*subwindows(box)[:3])):
                exists=row["foreground_reliable"]
                # Region identity is derived only from the image, not product metadata.
                regions.append(Region(f"{photo}:{i}",photo,root,b,"catalog foreground" if exists else "Unknown",
                                      float(row["dominance"]) if exists else None))
                tile=crop(image,b)
                parts.append(tile)
                vectors["color"].append(describe(tile,"color"))
                vectors["pattern"].append(describe(tile,"pattern"))
            if len(parts)>=32: flush()
        flush()
        named=dataset+(" masked garments" if dataset=="Fashionpedia" else " catalog")
        info={"key":signature,"dataset":named,"split":split,"source":{"contract":signature},
              "image_root":".","clip":settings.model_key(),"appearance":source,
              "appearance_model":model_identity(source,settings.model_cache,("model.safetensors","pytorch_model.bin")),
              "protocol":"catalog-image-only","feature_version":3,"region_cap":1,"detector":None,"vocabulary":[],
              "proposals":("Fashionpedia public offline mask crop + contained windows" if dataset=="Fashionpedia"
                           else "conservative catalog foreground + contained windows"),"created_at":now(),
              "feature_seconds":perf_counter()-started,"device":encoder.device}
        with TemporaryDirectory(dir=base,prefix=".phase5-gallery-") as work:
            stage=Path(work)/"gallery"
            stage.mkdir()
            save_gallery(stage,info,photos,regions,{k:np.asarray(v,dtype=np.float32) for k,v in vectors.items()},
                         ("Flat","HNSW"))
            os.replace(stage,target)
    return target
