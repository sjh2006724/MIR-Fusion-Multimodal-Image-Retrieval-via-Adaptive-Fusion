"""Build a frozen Fashion200K mirror pilot from product descriptions and real images."""


import os
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import random
import re
from time import perf_counter, sleep
from urllib.parse import urlparse

import requests

from config import Settings
from cuelens.cir.dataset import file_hash, object_hash
from evaluation.runs import atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image

MIRROR = "Marqo/fashion200k"
REVISION = "b9d0e6c9c14337620e442c93f40f7906942fe893"

LOCAL_DATA_DIR = os.environ.get(
    "FASHION200K_LOCAL_DIR",
    r"C:\Users\SUN\Desktop\class\datam\OpenProject\results\fashion200k-pilot",
)
_DATASET = None

ROW_API = "https://datasets-server.huggingface.co/rows"
SEED = 47891
GALLERY_SIZE = 144
QUERIES = 24
CATEGORIES = {"dresses":"dress","tops":"toptee"}
WINDOWS = {"dress": (100, 300, 4000, 4200, 8000, 8200, 16000, 25000, 40000, 55000),
           "toptee": (150000, 150200, 160000, 160200, 170000, 170200, 175000, 175200, 195000, 195200)}
WORDS = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
IMAGE_ID = re.compile(r"\d+_\d+")


def folder(settings):
    return settings.results / "fashion200k-pilot"


def fetch(url, **kwargs):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=(8,22), **kwargs)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(.6*(attempt+1))


def rows(offset, length):
    global _DATASET
    if _DATASET is None:
        files = sorted(Path(LOCAL_DATA_DIR).glob("**/*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet files found under {LOCAL_DATA_DIR}")
        from datasets import Dataset

        _DATASET = Dataset.from_parquet([str(f) for f in files])
    records = []
    end = min(offset + length, len(_DATASET))
    for idx in range(offset, end):
        row = _DATASET[idx]
        item = row["item_ID"]
        if not IMAGE_ID.fullmatch(item):
            raise ValueError(f"Unexpected Fashion200K ID {item}")
        tokens = WORDS.findall(row["category3"].casefold())
        if tokens:
            records.append({
                "item": item,
                "product": item.split("_")[0],
                "row_idx": idx,
                "category": CATEGORIES.get(row["category1"]),
                "subcategory": row["category2"],
                "caption": " ".join(tokens),
                "asset": row["image"],   # 本地 parquet 中的图片（dict 或 PIL Image）
            })
    return records


def make_group(category, records):
    variants = defaultdict(lambda:defaultdict(list))
    per_product = defaultdict(list)
    for row in records:
        if row["category"]==category:
            per_product[row["product"]].append(row)
    products = {p:min(group,key=lambda r:(int(r["item"].split("_")[1]),r["row_idx"]))
                for p,group in per_product.items()}
    for product,row in sorted(products.items()):
        words = tuple(row["caption"].split())
        if len(words)<3:
            continue
        for i,token in enumerate(words):
            if token.isalpha() and len(token)>1:
                variants[(row["subcategory"],i,words[:i],words[i+1:])][token].append(product)
    rng = random.Random(SEED + list(CATEGORIES.values()).index(category))
    groups = sorted([v for v in variants.values() if len(v)>=2],key=lambda v:tuple(sorted(v.items())))
    rng.shuffle(groups)
    selected, queries, blocks = set(), [], set()
    for options in groups:
        pairs = [(word,prod) for word,ps in sorted(options.items()) for prod in ps if prod not in selected]
        rng.shuffle(pairs)
        pairs = [p for p in pairs if tuple(sorted(products[p[1]]["caption"].split())) not in blocks]
        if not pairs:
            continue
        change = next((x for x in pairs[1:] if x[0]!=pairs[0][0] and x[1]!=pairs[0][1]),None)
        if change is None:
            continue
        old, source = pairs[0]
        new, target = change
        selected.update((source,target))
        blocks.update(tuple(sorted(products[p]["caption"].split())) for p in (source,target))
        queries.append({"id":f"{category}-{len(queries)+1:03d}","category":category,"reference":source,
                        "target":target,"modification":f"replace {old} with {new}",
                        "source_caption":products[source]["caption"],"target_caption":products[target]["caption"]})
        if len(queries)==QUERIES:
            break
    if len(queries)<12 or len(products)<GALLERY_SIZE:
        raise ValueError(f"{category} too few products or pairs: {len(products)} / {len(queries)}")
    distractors = rng.sample(sorted(set(products)-selected),GALLERY_SIZE-len(selected))
    gallery = [products[p] for p in sorted((*selected,*distractors))]
    print(category,len(products),"unique eligible products;",len(queries),"queries",flush=True)
    return gallery,queries


def check_images(root, manifest):
    for row in manifest["gallery"]:
        if file_hash(root/row["path"])!=row["sha256"]:
            raise ValueError(f"Image cache differs for {row['product']}")


def prepare(settings):
    from filelock import FileLock

    root = folder(settings)
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(root/"download.lock",timeout=0):
        manifest_path = root/"manifest.json"
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
            check_images(root,manifest)
            print(f"Reusing {len(manifest['gallery'])} downloaded images.",flush=True)
            return
        started = perf_counter()
        offsets = sorted({i for group in WINDOWS.values() for i in group})


        available = {}
        for n in offsets:
            try:
                available[n] = rows(n, 100)
            except Exception as exc:
                print(f"Rows {n}: {type(exc).__name__}: {exc}", flush=True)
        print({k: dict(Counter(r["category"] for r in group)) for k, group in sorted(available.items())}, flush=True)

        source = [r for offset in sorted(available) for r in available[offset]]
        selected, queries = [], []
        for category in CATEGORIES.values():
            candidates, cases = make_group(category,source)
            selected.extend(candidates)
            queries.extend(cases)
        images = root/"images"
        images.mkdir(exist_ok=True)

        def get_image(row):
            p = images / f"{row['item']}.jpg"
            if not p.is_file():
                img = row["asset"]
                if isinstance(img, dict):
                    blob = img.get("bytes")
                    if blob is None:
                        path = img.get("path")
                        if not path:
                            raise ValueError(f"No image bytes for {row['item']}")
                        p2 = Path(path)
                        if not p2.is_absolute():
                            p2 = Path(LOCAL_DATA_DIR) / p2
                        blob = p2.read_bytes()
                elif hasattr(img, "save"):
                    import io
                    buf = io.BytesIO()
                    img.convert("RGB").save(buf, format="JPEG")
                    blob = buf.getvalue()
                elif isinstance(img, (bytes, bytearray)):
                    blob = bytes(img)
                else:
                    raise TypeError(f"Unsupported image type for {row['item']}: {type(img)}")
                decode_image(blob)
                temp = p.with_suffix(".partial")
                temp.write_bytes(blob)
                temp.replace(p)
            return {k: v for k, v in row.items() if k != "asset"} | {
                "path": p.relative_to(root).as_posix(),
                "sha256": file_hash(p),
                "bytes": p.stat().st_size,
            }

        with ThreadPoolExecutor(max_workers=14) as pool:
            gallery = list(pool.map(get_image,selected))
        protocol = {"version":"fashion200k-caption-swap-v1","dataset":MIRROR,"revision":REVISION,"seed":SEED,
                    "row_windows":sorted(available),"row_window_length":100,"queried_windows":offsets,
                    "strata":"Dress and Tops; per class a separate fixed 144-product gallery.",
                    "sampling":"Deterministic identical product-description context with a single word substitution; different products; one canonical available view each. Query endpoints enrolled before random distractors.",
                    "relevance":"First matching normalized product description, TIRG-style. Exact paired product is also scored separately. Reference product excluded.",
                    "split":"Mirror has a single data split. This product-disjoint query pilot does not use the original TIRG test split.",
                    "network_s":round(perf_counter()-started,3),"manual_labels":0}
        manifest = {"protocol":protocol,"queries":queries,"gallery":gallery}
        manifest["content_hash"] = object_hash({"queries":queries,"gallery":gallery})
        atomic_json(manifest_path,manifest)
        print(f"Downloaded {len(gallery)} images, {sum(v['bytes'] for v in gallery)} bytes; froze {len(queries)} queries.",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.parse_args()
    prepare(Settings.from_env())
