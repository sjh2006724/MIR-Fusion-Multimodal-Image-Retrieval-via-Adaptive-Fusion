"""Audit supervision isolation and supplement only missing training query vectors."""

import argparse
from collections import Counter
from dataclasses import asdict
from gc import collect
from pathlib import PureWindowsPath
from time import perf_counter

import numpy as np
from filelock import FileLock

from config import ROOT, Settings
from cuelens.cir.dataset import Query, file_hash, object_hash, official_protocol
from cuelens.cir_dual.base import MaxSim
from cuelens.cir_dual.cache import _save, gallery, gallery_cache
from cuelens.cir_dual.materialize import base_cache, read_query
from cuelens.cir_dual.models import CIR_INSTRUCTION, QwenEmbedding
from cuelens.cir_dual.protocol import RELEASE as DUAL_RELEASE
from cuelens.cir_dual.protocol import EndpointIsolation, freeze, load, output as dual_output
from evaluation.runs import atomic_json
from utils.cache import read_json


RELEASE = ROOT / "reports" / "cir-bpl"
ROLES = ("train", "dev", "check", "test")


def check_release(path=RELEASE):
    files = read_json(path / "manifest.json")["files"]
    for name, digest in files.items():
        if file_hash(path / name) != digest:
            raise ValueError(f"BPL release checksum changed: {name}")
    if not {"supervision-manifest.json", "training-targets.json", "experiment-design.json",
            "frozen.json", "weights.json", "research.json"} <= files.keys():
        raise ValueError("Incomplete BPL release manifest")
    frozen = read_json(path / "frozen.json")
    if (frozen["weights_sha256"] != files["weights.json"]
            or frozen["design_sha256"] != files["experiment-design.json"]):
        raise ValueError("BPL released weights and design differ from the frozen configuration")
    return files


def output(settings):
    return settings.results / "cuelens-cir-bpl"


def grouped(queries, labels, signatures):
    parents = list(range(len(queries)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    endpoints = [(q.reference_id, labels[q.id]) for q in queries]
    for i, pair in enumerate(endpoints):
        isolated = EndpointIsolation(signatures, pair)
        for j in range(i):
            reason = isolated.reject_reason(endpoints[j])
            if reason in ("id", "file_or_pixels", "near_duplicate"):
                parents[root(i)] = root(j)
    return {q.id: queries[root(i)].id for i, q in enumerate(queries)}


def supervision(settings):
    root = output(settings)
    root.mkdir(parents=True, exist_ok=True)
    if not (dual_output(settings) / "split.json").is_file():
        freeze(settings)
    queries, labels, split, data = load(settings)
    prior = settings.results / "cuelens-cir-v5"
    if (RELEASE / "manifest.json").is_file():
        artifact, targets = restore_supervision(settings, queries, labels, split, data)
        atomic_json(root / "supervision-manifest.json", artifact)
        atomic_json(root / "training-targets.json", targets)
        return artifact
    vault, vault_labels = (read_json(prior / k) for k in ("split.json", "targets.json"))
    if object_hash(vault_labels) != vault["targets_sha256"] or vault["gallery_sha256"] != split["gallery_sha256"]:
        raise ValueError("The training reserve does not belong to the frozen gallery")
    signature_path = settings.results / "cuelens-cir-v3" / "image-audit.json"
    if file_hash(signature_path) != split["image_audit_sha256"]:
        raise ValueError("Image signature registry changed")
    signatures = read_json(signature_path)
    endpoint_roles = {"dev","check","test"}
    ids = {q.id for r in endpoint_roles for q in queries[r]}
    ends = {image for r in endpoint_roles for q in queries[r] for image in (q.reference_id,labels[r][q.id])}
    ends.update(split["wrong_reference"].values())
    against = EndpointIsolation(signatures, ends)
    kept, targets, rejected = [], {}, Counter()
    for row in vault["queries"]["ranker-train"]:
        q = Query(row["id"],row["category"],row["reference_id"],tuple(row["captions"]))
        target = vault_labels["ranker-train"][q.id]
        category = data.split["gallery"][q.category]
        if q.id in ids:
            rejected["query_id"] += 1
            continue
        if q.reference_id not in category or target not in category or q.reference_id == target:
            rejected["missing_endpoint_in_gallery"] += 1
            continue
        reason = against.reject_reason((q.reference_id,target))
        if reason:
            rejected[reason] += 1
            continue
        kept.append(q)
        targets[q.id] = target
    groups = grouped(kept,targets,signatures)
    old = read_json(prior / "rankers.json")
    parent = dual_output(settings)
    artifact = {"queries":[asdict(q) for q in kept],"groups":groups, "targets_sha256":object_hash(targets),
                "by_category":dict(Counter(q.category for q in kept)), "rejections":dict(rejected),
                "train_original":len(vault["queries"]["ranker-train"]),"distinct_groups":len(set(groups.values())),
                "phase10_previously_fit":old["n"],"phase10_training_protocol":old["protocol"],
                "scope":"Phase 10 official FashionIQ validation reserve, used for earlier supervised rankers and BPL training only.",
                "roles":{"train":len(kept),"dev":len(queries["dev"]),"check":len(queries["check"]),
                         "historical":len(queries["test"])},
                "fingerprints":{str(p.relative_to(settings.results)):file_hash(p) for p in
                 (prior/"split.json",prior/"targets.json",prior/"rankers.json",parent/"split.json",parent/"frozen.json",signature_path)},
                "manual_labels":0}
    atomic_json(root/"supervision-manifest.json",artifact)
    atomic_json(root/"training-targets.json",targets)
    return artifact


def restore_supervision(settings, queries, labels, split, data):
    check_release()
    manifest = read_json(RELEASE / "supervision-manifest.json")
    targets = read_json(RELEASE / "training-targets.json")
    parent = dual_output(settings)
    if object_hash(targets) != manifest["targets_sha256"]:
        raise ValueError("The released supervision targets do not match the checked manifest")
    fingerprints = {PureWindowsPath(name).as_posix(): digest for name, digest in manifest["fingerprints"].items()}
    if file_hash(parent / "split.json") != fingerprints["cuelens-cir-dual/split.json"]:
        raise ValueError("The released supervision reserve uses a different parent split")
    official_hashes, galleries, population = official_protocol(data.root / "official")
    if official_hashes != split["official_sha256"] or object_hash(galleries) != split["gallery_sha256"]:
        raise ValueError("The official gallery differs from the released BPL protocol")
    official = {q.id:(q.category, q.captions, q.reference_id, target)
                for rows in population.values() for q, target in rows}
    evaluation_ids = {q.id for role in ("dev", "check", "test") for q in queries[role]}
    evaluation_endpoints = {item for role in ("dev", "check", "test") for q in queries[role]
                            for item in (q.reference_id, labels[role][q.id])}
    evaluation_endpoints.update(split["wrong_reference"].values())
    kept = manifest["queries"]
    reserve = {row["id"] for row in kept}
    if (len(reserve) != len(kept) or evaluation_ids & reserve
            or set(targets) != reserve or set(manifest["groups"]) != reserve):
        raise ValueError("The released reserve is not disjoint from evaluation queries")
    for row in kept:
        qid, category, reference = row["id"], row["category"], row["reference_id"]
        target = targets[qid]
        if (reference == target or reference in evaluation_endpoints or target in evaluation_endpoints
                or official[qid] != (category, tuple(row["captions"]), reference, target)
                or reference not in galleries[category] or target not in galleries[category]):
            raise ValueError(f"Invalid released supervision record: {qid}")
    # The bundled manifest preserves the original file/pixel/pHash isolation audit.
    return manifest, targets


def gallery_contract(expected, actual):
    runtime = {"torch", "transformers"}
    if ({k:v for k,v in expected.items() if k not in runtime}
            != {k:v for k,v in actual.items() if k not in runtime}):
        raise ValueError("Qwen checkpoint, precision or preprocessing differs from the frozen release")


def parent_frozen(settings, split):
    parent = dual_output(settings)
    location = parent if (parent / "frozen.json").is_file() and (parent / "e1.json").is_file() else DUAL_RELEASE
    receipt = read_json(location / "frozen.json")
    if (receipt["split_sha256"] != object_hash(split)
            or read_json(location / "e1.json")["frozen_sha256"] != file_hash(location / "frozen.json")):
        raise ValueError("Frozen Qwen parent receipt does not match the protocol")
    return receipt, location == parent


def prepare_gallery(settings):
    _, _, split, data = load(settings)
    frozen, _ = parent_frozen(settings, split)
    path = dual_output(settings) / "gallery" / "qwen-embedding" / "full" / "gallery.json"
    if path.is_file():
        _, _, receipt = gallery(settings, "qwen-embedding")
        gallery_contract(frozen["model"]["qwen-embedding"], receipt["config"]["model"])
        print(f"Qwen gallery verified: {receipt['config']['rows']} images", flush=True)
        return
    encoder = QwenEmbedding(settings)
    gallery_contract(frozen["model"]["qwen-embedding"], encoder.identity)
    _, receipt = gallery_cache(settings, data, encoder, "full", data.files, batch=4)
    print(f"Prepared Qwen gallery: {receipt['config']['rows']} images", flush=True)


class Scores:
    def __init__(self, settings):
        self.settings = settings
        self.queries, self.labels, split, self.data = load(settings)
        self.index, self.matrix, self.receipt = gallery(settings, "qwen-embedding")
        self.root = output(settings)
        self.frozen, local_parent = parent_frozen(settings, split)
        self.frozen_qwen = self.receipt["config"]["model"]
        gallery_contract(self.frozen["model"]["qwen-embedding"], self.frozen_qwen)
        registry = object_hash([[i, self.data.files[i]["sha256"]] for i in sorted(self.data.files)])
        if self.index.keys() != self.data.files.keys() or self.receipt["config"]["image_hash"] != registry:
            raise ValueError("Qwen gallery images do not match the frozen FashionIQ registry")
        if local_parent and self.frozen["gallery_sha256"]["qwen-embedding"] != self.receipt["vectors_sha256"]:
            raise ValueError("Local frozen experiment and Qwen vectors differ")
        reserved = read_json(self.root/"supervision-manifest.json")
        self.groups = reserved["groups"]
        self.queries["train"] = [Query(q["id"],q["category"],q["reference_id"],tuple(q["captions"])) for q in reserved["queries"]]
        self.labels["train"] = read_json(self.root/"training-targets.json")
        if object_hash(self.labels["train"]) != reserved["targets_sha256"]:
            raise ValueError("Training targets fingerprint changed")
        self.csm = MaxSim(settings,self.data)
        self.categories = {}

    def bpl_vector_path(self, q):
        metadata = {"model":self.frozen_qwen,"reference":q.reference_id,
                    "ref_hash":self.data.files[q.reference_id]["sha256"],"text":q.edit,"instruction":CIR_INSTRUCTION}
        key = object_hash(metadata)
        return self.root/"query-cache"/f"{key}.npz",key

    def vectors(self, q, role):
        if role != "train":
            try:
                return read_query(self.settings,self.receipt,self.data,q,role)[0]["full"]
            except FileNotFoundError:
                pass
        path,key = self.bpl_vector_path(q)
        with np.load(path,allow_pickle=False) as entry:
            vec = entry["vector"]
            if str(entry["key"]) != key or vec.shape != (2048,) or not np.isfinite(vec).all() or abs(np.linalg.norm(vec)-1) > .0001:
                raise ValueError(f"Invalid supplementary Qwen query: {q.id}")
            return vec

    def csm_scores(self, q, *, fill=False):
        return base_cache(self.settings, self.data, self.csm if fill else None, q, reuse=True)

    def __call__(self, q, role):
        try:
            ids, raw = self.csm_scores(q)
        except FileNotFoundError:
            if role != "train":
                raise
            # Compatibility with training responses predating the BPL cache.
            ids, raw, _ = self.csm.rank_scores(q, reuse=True)
        if q.category not in self.categories:
            self.categories[q.category] = self.matrix[[self.index[i] for i in ids]]
        return ids, raw, self.categories[q.category] @ self.vectors(q,role)


def encode(settings):
    import torch

    ready = Scores(settings)
    start = perf_counter()
    queries = [(role, q) for role in ROLES for q in ready.queries[role]]
    with FileLock(str(ready.root/"encode.lock"),timeout=0):
        missing, counts = {}, Counter()
        for role, q in queries:
            try:
                ready.vectors(q,role)
            except FileNotFoundError:
                key = ready.bpl_vector_path(q)[1]
                missing.setdefault(key,q)
                counts[role] += 1
        print(f"Queries {len(queries)}. Missing unique Qwen full vectors: {len(missing)}.",flush=True)
        if missing:
            if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 5 * 1024**3:
                raise RuntimeError("Frozen bfloat16 CUDA encoder requires about 5 GiB available.")
            encoder = QwenEmbedding(settings)
            if encoder.identity != ready.frozen_qwen:
                raise ValueError("Supplementary query preprocessing differs from the cached Qwen gallery")
            items = list(missing.values())
            for offset in range(0,len(items),2):
                batch = items[offset:offset+2]
                vectors = encoder.encode([{"image":ready.data.image(q.reference_id),"text":q.edit,
                                           "instruction":CIR_INSTRUCTION} for q in batch])
                for q,vec in zip(batch,vectors,strict=True):
                    path,key = ready.bpl_vector_path(q)
                    path.parent.mkdir(exist_ok=True)
                    _save(path, vector=vec,key=key)
                if offset % 40 == 0 or offset + len(batch) == len(items):
                    print(f"Qwen full query cache {offset + len(batch)}/{len(items)}",flush=True)
            del encoder
            collect()
            torch.cuda.empty_cache()
        csm_filled = Counter()
        for role, q in queries:
            try:
                ready.csm_scores(q)
            except FileNotFoundError:
                ready.csm_scores(q, fill=True)
                csm_filled[role] += 1
        atomic_json(ready.root/"encoding.json",{
            "training_queries":len(ready.queries["train"]), "queries_checked":len(queries),
            "new_qwen_full_vectors":len(missing),"queries_missing_qwen_by_role":dict(counts),
            "new_maxsim_cache_entries_by_role":dict(csm_filled),
            "qwen_gallery_sha256":ready.receipt["vectors_sha256"],"gallery_encodings":0,
            "elapsed_s":perf_counter()-start})
        print(f"MaxSim cache additions: {dict(csm_filled)}",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode",choices=("verify","supervision","gallery","encode"))
    mode = cli.parse_args().mode
    settings = Settings.from_env()
    if mode == "verify":
        print(f"BPL release checksums verified: {len(check_release())} assets", flush=True)
        raise SystemExit(0)
    result = {"supervision":supervision, "gallery":prepare_gallery, "encode":encode}[mode](settings)
    if mode == "supervision":
        print({k:result[k] for k in ("by_category","rejections","distinct_groups","phase10_previously_fit")},flush=True)
