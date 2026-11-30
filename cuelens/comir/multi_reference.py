"""Independent, attribute-conditioned ranking over the existing Qwen image gallery."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from cuelens.cir.responses import stable_order
from cuelens.cir_dual.models import QwenEmbedding
from cuelens.cir_dual.rank import calibrated

ASPECTS = {
    "color": ("配色", "Retrieve clothing images with a similar color palette to the reference image."),
    "pattern": ("纹样", "Retrieve clothing images with a similar pattern, print, or texture to the reference image."),
    "style": ("款式", "Retrieve clothing images with a similar garment silhouette, cut, and style to the reference image."),
}
TEXT = "text"
TEXT_INSTRUCTION = "Retrieve a clothing image that matches the text description."
TEXT_WEIGHT = 0.25


@dataclass(frozen=True)
class Evidence:
    ids: np.ndarray
    scores: np.ndarray
    vector: np.ndarray
    elapsed_ms: float


@dataclass(frozen=True)
class JointRanking:
    ids: np.ndarray
    scores: np.ndarray
    order: np.ndarray
    calibrated: dict
    individual: dict


def encode_evidence(live, category, requests):
    """Reuse the running model and category vectors under its existing resource lock."""
    with live.lock:
        expected = live.gallery_receipt["config"]["model"]
        encoder = live.encoder
        if encoder is None:
            encoder = QwenEmbedding(live.settings)
        if encoder.identity != expected:
            raise ValueError("Qwen 模型与图库运行指纹不同，请使用对应缓存。")
        live.encoder = encoder

        ids = np.asarray(live.data.ids(category, "full"))
        if category not in live.qgal:
            live.qgal[category] = live.vectors[[live.index[image_id] for image_id in ids]]
        gallery = live.qgal[category]

        result = {}
        for aspect, (reference, text) in requests.items():
            start = perf_counter()
            if aspect == TEXT:
                payload = {"text": text, "instruction": TEXT_INSTRUCTION}
            else:
                payload = {"image": reference.image(live.data), "instruction": ASPECTS[aspect][1]}
            vector = encoder.encode([payload])[0]
            result[aspect] = Evidence(ids, gallery @ vector, vector, (perf_counter() - start) * 1000)
        return result


def joint_rank(branches, weights, exclude=()):
    if not branches or branches.keys() != weights.keys():
        raise ValueError("请为启用的条件提供匹配分数和权重。")
    ids = next(iter(branches.values())).ids
    weight = np.asarray([weights[name] for name in branches], dtype=float)
    if not np.isfinite(weight).all() or np.any(weight <= 0):
        raise ValueError("启用条件的权重必须为正数。")

    eligible = ~np.isin(ids, tuple(exclude))
    for branch in branches.values():
        if not np.array_equal(branch.ids, ids) or branch.scores.shape != ids.shape:
            raise ValueError("参考条件使用了不同的候选图库。")
        eligible &= np.isfinite(branch.scores)
    if not np.any(eligible):
        raise ValueError("所选图库没有可用于联合检索的有效候选。")

    ids = ids[eligible]
    eligible_rows = np.arange(len(ids))
    normalized = {
        name: calibrated(branch.scores[eligible], eligible_rows) for name, branch in branches.items()
    }
    combined = np.average(np.stack(tuple(normalized.values())), axis=0, weights=weight)
    return JointRanking(
        ids, combined, stable_order(combined, ids), normalized,
        {name: stable_order(values, ids) for name, values in normalized.items()},
    )
