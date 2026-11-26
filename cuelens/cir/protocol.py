"""Read the released Phase 11 cohort; put rerun artifacts in a separate directory."""
import shutil

from config import ROOT
from cuelens.cir.dataset import Data, Query, file_hash, object_hash
from utils.cache import read_json

REPORTS = ROOT / "reports" / "phase11"
GROUPS = ("color", "structure", "pattern", "relative", "multiple", "short")


def output(settings):
    return settings.results / "phase11"


def check_release():
    manifest = read_json(REPORTS / "manifest.json")
    for name, sha in manifest["files"].items():
        if file_hash(REPORTS / name) != sha:
            raise ValueError(f"Published artifact checksum changed: {name}")
    return manifest


def freeze(settings):
    check_release()
    root = output(settings)
    root.mkdir(parents=True, exist_ok=True)
    seal = root / "frozen.json"
    original = REPORTS / "frozen.json"
    if seal.is_file():
        if file_hash(seal) != file_hash(original):
            raise ValueError("Use a new VECTO_ARTIFACTS directory for a different experiment")
    else:
        staged = seal.with_suffix(".partial")
        shutil.copyfile(original, staged)
        staged.replace(seal)
    return read_json(seal)


def load(settings):
    split, labels, data = read_json(REPORTS / "split.json"), read_json(REPORTS / "targets.json"), Data(settings)
    if object_hash(labels) != split["targets_sha256"] or object_hash(data.split["gallery"]) != split["gallery_sha256"]:
        raise ValueError("Frozen FashionIQ data contract has changed")
    # These are the source cohorts used by the current evaluation and visual replay.
    queries = {role: [Query(q["id"], q["category"], q["reference_id"], tuple(q["captions"])) for q in split["queries"][role]]
               for role in ("test", "visual", "efficiency", "dev", "check", "smoke")}
    return data, queries, labels, split
