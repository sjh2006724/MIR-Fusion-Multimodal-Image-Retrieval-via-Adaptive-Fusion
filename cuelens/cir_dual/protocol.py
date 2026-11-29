"""Freeze FashionIQ endpoints and labels before any dual-model evaluation."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from filelock import FileLock

from config import ROOT, Settings
from cuelens.cir.dataset import CATEGORIES, Data, Query, file_hash, object_hash, official_protocol
from cuelens.cir.protocol import REPORTS, check_release
from evaluation.runs import atomic_json, now
from utils.cache import read_json


RELEASE = ROOT / "reports" / "cir-dual"
SEED = 120629
NEAR = 6
DESIGN = {
    "budget": [100, 300],
    "dev": "Reused Phase 11 development 90 and historical development check 75; no historical test as a gate.",
    "test": "Up to 110 per category; equal category counts; complete official same-category validation galleries.",
    "isolation": "Endpoint ID, file SHA256, decoded RGB hash and pHash distance <=6 from all audited legacy splits and between new pairs.",
    "primary": "Macro M = (macro R@10 + macro R@50) / 2; ACM and ICR against the same MaxSim baseline.",
    "uncertainty": "Paired stratified bootstrap (10,000 draws); 97.5% intervals for the two primary comparisons (Bonferroni), 95% intervals descriptive.",
    "gate": "Positive dev and check M vs MaxSim and matched simple fusion; R@5 and R@10 not reduced; R@1 loss <=1.2 pp; online incremental P95 target <=60 ms (report raw cost).",
    "manual_labels_added": 0,
}


def output(settings):
    return settings.results / "cuelens-cir-dual"


def _history(home, population):
    official = {q.id: (q.reference_id, t) for rows in population.values() for q, t in rows}
    folders = [home / f"cuelens-cir{suffix}" for suffix in ("", "-v2", "-v3", "-v4", "-v5", "-v6")]
    endpoints, hashes = set(), {}
    for folder in (*folders, REPORTS):
        split_path, targets_path = folder / "split.json", folder / "targets.json"
        for path in (split_path, targets_path):
            hashes[f"{folder.name}/{path.name}"] = file_hash(path)
        split = read_json(split_path)
        endpoints.update(split.get("wrong_reference", {}).values())
        for rows in split["queries"].values():
            for row in rows:
                pair = official[row["id"]]
                if row["reference_id"] != pair[0]:
                    raise ValueError(f"Historical reference conflicts with official protocol: {row['id']}")
                endpoints.update(pair)
        for labels in read_json(targets_path).values():
            endpoints.update(labels.values())
    return endpoints, hashes


class EndpointIsolation:
    def __init__(self, signatures, known=()):
        self.signatures = signatures
        self.ids = set()
        self.content = set()
        self.pixels = set()
        self.near = set()
        for iid in known:
            self.record(iid)

    def record(self, image_id):
        digest = self.signatures[image_id]
        self.ids.add(image_id)
        self.content.add(digest["sha256"])
        self.pixels.add(digest["rgb"])
        self.near.add(digest["phash"])

    def reject_reason(self, ids):
        if len(ids) != len(set(ids)) or self.ids.intersection(ids):
            return "id"
        hashes = set()
        for iid in ids:
            data = self.signatures.get(iid, {"error": True})
            if "error" in data or data["sha256"] in self.content or data["rgb"] in self.pixels:
                return "file_or_pixels"
            candidate = data["phash"]
            if any((candidate ^ h).bit_count() <= NEAR for h in self.near):
                return "near_duplicate"
            if any((candidate ^ h).bit_count() <= NEAR for h in hashes):
                return "near_duplicate_pair"
            hashes.add(candidate)
        return None


def freeze(settings):
    root = output(settings)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "protocol.lock"), timeout=0):
        if (root / "split.json").is_file():
            return load(settings)[2]
        released = check_release()
        data = Data(settings)
        official_hashes, galleries, population = official_protocol(data.root / "official")
        legacy_split = read_json(REPORTS / "split.json")
        if galleries != data.split["gallery"] or official_hashes != legacy_split["official_sha256"]:
            raise ValueError("Running gallery differs from the pinned official FashionIQ gallery")
        if data.manifest["image_registry_sha256"] != released["image_registry_sha256"]:
            raise ValueError("Image registry differs from the pinned FashionIQ registry")
        packaged = RELEASE / "protocol.json"
        if packaged.is_file():
            manifest = read_json(packaged)
            for filename in ("split.json", "targets.json"):
                if file_hash(RELEASE / filename) != manifest[filename]:
                    raise ValueError(f"Packaged protocol checksum mismatch: {filename}")
            split, labels = read_json(RELEASE / "split.json"), read_json(RELEASE / "targets.json")
            if (split["official_sha256"] != official_hashes
                    or split["gallery_sha256"] != object_hash(galleries)
                    or split["targets_sha256"] != object_hash(labels)):
                raise ValueError("Packaged protocol does not match official data")
            atomic_json(root / "targets.json", labels)
            atomic_json(root / "split.json", split)
            print("Restored frozen dual CIR evaluation protocol", flush=True)
            return split
        endpoints, history = _history(settings.results, population)
        audit = settings.results / "cuelens-cir-v3" / "image-audit.json"
        signatures = read_json(audit)
        if set(signatures) != set(data.files) or any(signatures[i].get("sha256") != x["sha256"] for i, x in data.files.items()):
            raise ValueError("Legacy image signatures do not match current gallery")
        isolation = EndpointIsolation(signatures, endpoints)
        rng = np.random.default_rng(SEED)
        rejected = Counter()
        candidate = {}
        for category in CATEGORIES:
            chosen = []
            for index in rng.permutation(len(population[category])):
                query, target = population[category][index]
                ids = (query.reference_id, target)
                reason = isolation.reject_reason(ids)
                if reason:
                    rejected[f"{category}:{reason}"] += 1
                    continue
                chosen.append((query, target))
                for iid in ids:
                    isolation.record(iid)
                if len(chosen) == 110:
                    break
            candidate[category] = chosen
        balanced = min(map(len, candidate.values()))
        if not balanced:
            raise ValueError(f"No strictly isolated balanced cohort: {dict((c, len(v)) for c,v in candidate.items())}")
        tests = [row for category in CATEGORIES for row in candidate[category][:balanced]]
        views, swaps = [], {}
        for category in CATEGORIES:
            choices = [q for q, _ in tests if q.category == category]
            pool = iter(rng.permutation(galleries[category]))
            for index in rng.permutation(len(choices))[:20]:
                q = choices[index]
                alt = next((str(i) for i in pool if not isolation.reject_reason((str(i),))), None)
                if alt is None:
                    break
                swaps[q.id] = alt
                views.append(asdict(q))
                isolation.record(alt)

        previous_targets = read_json(REPORTS / "targets.json")
        queries = {role: legacy_split["queries"][role] for role in ("dev", "check", "efficiency")}
        queries["smoke"] = [row for c in CATEGORIES for row in
                            [q for q in queries["dev"] if q["category"] == c][:6]]
        queries["test"] = [asdict(q) for q, _ in tests]
        queries["visual"] = views
        targets = {r: previous_targets[r] for r in ("dev", "check")}
        targets["test"] = {q.id: t for q, t in tests}
        targets["smoke"] = {q["id"]: targets["dev"][q["id"]] for q in queries["smoke"]}
        targets["visual"] = {q["id"]: targets["test"][q["id"]] for q in views}
        targets["efficiency"] = {q["id"]: targets["dev"][q["id"]] for q in queries["efficiency"]}

        smoke_gallery = {}
        for category in CATEGORIES:
            same = [q for q in queries["smoke"] if q["category"] == category]
            required = {q["reference_id"] for q in same} | {targets["smoke"][q["id"]] for q in same}
            rest = sorted(set(galleries[category]) - required)
            smoke_gallery[category] = sorted(required | set(map(str, rng.choice(rest, 150 - len(required), replace=False))))

        split = {
            "created_at": now(), "seed": SEED, "design": DESIGN, "phash": NEAR,
            "prior_endpoint_count": len(endpoints), "history_sha256": history, "image_audit_sha256": file_hash(audit),
            "official_sha256": official_hashes, "gallery_sha256": object_hash(galleries),
            "gallery_counts": {c: len(galleries[c]) for c in CATEGORIES}, "targets_sha256": object_hash(targets),
            "counts": {k: dict(Counter(q["category"] for q in v)) for k, v in queries.items()},
            "rejected": dict(rejected), "queries": queries, "wrong_reference": swaps, "smoke_gallery": smoke_gallery,
            "eligible_greedy_counts": {c: len(v) for c, v in candidate.items()},
        }
        atomic_json(root / "targets.json", targets)
        atomic_json(root / "split.json", split)
        print("Frozen dual CIR protocol:", split["counts"], flush=True)
        return split


def load(settings):
    root = output(settings)
    split, labels, data = read_json(root / "split.json"), read_json(root / "targets.json"), Data(settings)
    if object_hash(labels) != split["targets_sha256"] or object_hash(data.split["gallery"]) != split["gallery_sha256"]:
        raise ValueError("Dual CIR frozen data contract has changed")
    q = {role: [Query(row["id"], row["category"], row["reference_id"], tuple(row["captions"]))
                for row in rows] for role, rows in split["queries"].items()}
    return q, labels, split, data


if __name__ == "__main__":
    freeze(Settings.from_env())
