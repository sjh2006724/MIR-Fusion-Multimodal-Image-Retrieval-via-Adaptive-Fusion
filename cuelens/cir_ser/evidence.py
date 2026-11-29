"""Adapt the frozen score and embedding caches to auxiliary ranking diagnostics."""

import numpy as np

from cuelens.cir.dataset import file_hash
from cuelens.cir.responses import stable_order
from cuelens.cir_dual.acm import family, measure_rows, plan_for
from cuelens.cir_dual.protocol import output as dual_output
from cuelens.cir_dual.rank import calibrated
from cuelens.cir_dual.study import Evidence, BASE, FASHION, QWEN
from utils.cache import read_json

FULL, CONDITIONS = "Qwen full", "Qwen conditions"
POSITIVE, CONTRAST = "Fashion positive", "Fashion contrast"
FUSION = "CSMCIR + Fashion simple"
AUXILIARIES = (FULL, CONDITIONS, POSITIVE, CONTRAST)
ROLES = ("dev", "check", "test")


def output(settings):
    return settings.results / "cuelens-cir-ser"


def load_frozen(settings):
    root = dual_output(settings)
    frozen = read_json(root / "frozen.json")
    if file_hash(root / "frozen.json") != read_json(root / "e1.json")["frozen_sha256"]:
        raise ValueError("Prior E1 and its frozen configuration differ")
    evidence = Evidence(settings)
    if frozen["gallery_sha256"] != {
        "fashion-siglip": evidence.freceipt["vectors_sha256"],
        "qwen-embedding": evidence.qreceipt["vectors_sha256"],
    }:
        raise ValueError("Gallery vector identity does not match the prior frozen study")
    return evidence, frozen


def order(scores, ids, eligible):
    return eligible[np.lexsort((ids[eligible], -scores[eligible]))]


def positions(ranking, n):
    ranks = np.full(n, n + 1, dtype=np.int32)
    ranks[ranking] = np.arange(1, len(ranking) + 1)
    return ranks


def absolute_scores(images, ref, space, plan, allowed, base, style):
    signals = [(c, values) for c, values in measure_rows(images, ref, space, plan, style)
               if c["operation"] == "set" and family(c) in allowed and c.get("supported", True)]
    if not signals:
        return None, ()
    matrix = np.stack([calibrated(v, base) for _, v in signals])
    return matrix.mean(axis=0), tuple(c["id"] for c, _ in signals)


def evidence_for(ready, query, role, allowed, new_plan=None):
    ids, scores, fv, ref, qg, views, _ = ready.query(query, role)
    base = stable_order(scores, ids, (query.reference_id,))
    base_z = calibrated(scores, base)
    complete = qg @ views["full"]
    diagnostic = new_plan is None
    columns = [calibrated(qg @ vec, base) for name, vec in views.items() if name.startswith("condition:")] if diagnostic else []
    plan = plan_for(query) if diagnostic else new_plan
    positive, active = absolute_scores(fv, ref, ready.space, plan, allowed, base, "positive")
    contrast = absolute_scores(fv, ref, ready.space, plan, allowed, base, "contrast")[0] if diagnostic else None
    return ids, scores, base, base_z, {
        BASE: scores, FULL: complete, CONDITIONS: np.mean(columns, axis=0) if columns else None,
        POSITIVE: positive, CONTRAST: contrast, FUSION: None if positive is None else base_z + .15 * positive,
    }, active


def pool_for(base, auxiliary, k, share):
    if auxiliary is None or share == 0:
        return base[:k]
    quota = round(k * share)
    combined = dict.fromkeys(map(int, base[:k - quota]))
    before_aux = len(combined)
    for idx in auxiliary:
        combined.setdefault(int(idx), None)
        if len(combined) - before_aux == quota:
            break
    for idx in base:
        if len(combined) == k:
            break
        combined.setdefault(int(idx), None)
    members = np.fromiter(combined, dtype=np.int32, count=k)
    return base[np.isin(base, members)]
