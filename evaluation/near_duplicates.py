"""Compare learned similarity and pHash for replayable image perturbations."""

import argparse
from dataclasses import replace
from io import BytesIO
from time import perf_counter

import faiss
import numpy as np
from PIL import Image, ImageEnhance

from config import Settings
from evaluation.protocols import rank_metrics, rank_of
from evaluation.runs import Run, common_options, duration_stats, gallery_info, get_bundle, sample_rows
from models.clip_encoder import ClipEncoder
from retrieval.index_builder import BuildOptions, QueryOptions
from retrieval.index_manager import load_or_build
from retrieval.search_engine import search_vectors
from utils.data_loader import decode_image, fetch_images

_DCT = np.cos(np.pi / 32 * np.arange(8)[:, None] * (np.arange(32) + .5))
_DCT[0] /= np.sqrt(2)
PERTURBATIONS = ("jpeg", "resize", "crop", "color")


def perceptual_hash(image):
    pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    coefficients = (_DCT @ pixels @ _DCT.T).ravel()[1:]
    return coefficients > np.median(coefficients)


def perturb(image, kind, rng):
    if kind == "jpeg":
        stream = BytesIO()
        image.save(stream, format="JPEG", quality=30)
        return decode_image(stream.getvalue())
    if kind == "resize":
        return image.resize(tuple(max(1, int(value * .55)) for value in image.size), Image.Resampling.LANCZOS)
    if kind == "crop":
        width, height = image.size
        w, h = max(1, int(width * .80)), max(1, int(height * .80))
        x, y = int(rng.integers(width - w + 1)), int(rng.integers(height - h + 1))
        return image.crop((x, y, x + w, y + h))
    if kind == "color":
        changed = ImageEnhance.Color(image).enhance(float(rng.uniform(.75, 1.25)))
        return ImageEnhance.Brightness(changed).enhance(float(rng.uniform(.85, 1.15)))
    raise ValueError(kind)


def benchmark(settings, args):
    faiss.omp_set_num_threads(1)
    import torch

    torch.set_num_threads(1)
    bundle = get_bundle(settings, "test")
    sampled = sample_rows(len(bundle.records), {"smoke": 16, "subset": 150, "full": None}[args.profile], args.seed)
    config = {"seed": args.seed, "profile": args.profile, "gallery": gallery_info(bundle), "device": settings.device,
              "perturbations": {"jpeg": "quality=30", "resize": "scale=0.55", "crop": "0.8 per axis, seeded offset",
                                "color": "seeded saturation 0.75-1.25 and brightness 0.85-1.15"}}
    with Run(settings.results, "near", config, args.output, args.resume) as run:
        start = perf_counter()
        model = ClipEncoder(settings)
        load_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        raw = fetch_images(settings.data, bundle.records)
        hashes = np.asarray([perceptual_hash(decode_image(raw[record.id])) for record in bundle.records])
        hash_build_ms = (perf_counter() - start) * 1000
        build = BuildOptions("Flat")
        index = load_or_build(settings.indexes, bundle, build)
        model.images([decode_image(next(iter(raw.values())))])
        for offset, row in enumerate(sampled):
            record = bundle.records[row]
            original = decode_image(raw[record.id])
            for j, kind in enumerate(PERTURBATIONS):
                key = f"{record.id}/{kind}"
                if key in run.rows:
                    continue
                image = perturb(original, kind, np.random.default_rng([args.seed, row, j]))
                start = perf_counter()
                vector = model.images([image])
                clip = [i for i, _ in search_vectors(vector, index, build, QueryOptions(), len(bundle.records))]
                clip_ms = (perf_counter() - start) * 1000
                start = perf_counter()
                distance = np.count_nonzero(hashes != perceptual_hash(image), axis=1)
                hashes_rank = np.argsort(distance, kind="stable")
                hash_ms = (perf_counter() - start) * 1000
                run.add(key, image_id=record.id, perturbation=kind,
                        ranks={"CLIP": rank_of(clip, row), "pHash": rank_of(hashes_rank, row)},
                        timing_ms={"CLIP": clip_ms, "pHash": hash_ms})
            if offset % 50 == 0:
                print(f"Near duplicate {offset + 1}/{len(sampled)}", flush=True)
        summaries = {}
        for kind in PERTURBATIONS:
            rows = [row for row in run.rows.values() if row["perturbation"] == kind]
            summaries[kind] = {name: rank_metrics([row["ranks"][name] for row in rows]) |
                               {"timing": duration_stats([row["timing_ms"][name] for row in rows])}
                               for name in ("CLIP", "pHash")}
        run.finish(summaries=summaries, sample_count=len(run.rows), image_count=len(sampled), failure_count=0,
                   device=model.device, clip_model_load_ms=load_ms, hash_build_with_decode_ms=hash_build_ms,
                   timing_boundary="already perturbed PIL image to complete ranked gallery, excludes transformation and offline gallery preparation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    settings = Settings.from_env()
    benchmark(replace(settings, device=args.device) if args.device else settings, args)


if __name__ == "__main__":
    main()
