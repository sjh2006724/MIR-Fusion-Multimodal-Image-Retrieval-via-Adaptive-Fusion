"""Cache full and conditional CSMCIR scores without exposing any target labels."""
import re
from time import perf_counter

import numpy as np
from filelock import FileLock

from config import Settings
from cuelens.cir.dataset import object_hash
from cuelens.cir.retrieval import MATURE, Ranker
from cuelens.cir.conditions import construction
from cuelens.cir.csm import WEIGHT, clean_caption
from cuelens.cir.responses import archive, cache_path

from .protocol import output

PREPROCESS = "Pinned CSMCIR EVA-G 224 and native tokenizer"
RULE_VERSION = "phase11-explicit-v1"
MODES = ("clauses", "attributes")
WORD = re.compile(r"[a-z0-9]+")


def canonical(condition):
    return condition["attribute"], condition["operation"], condition["target"]


def contradictory(plan):
    return any("conflict" in x["reason"] for x in plan["unknown"])


def template(condition):
    attr, op, value = canonical(condition)
    if op in ("increase", "decrease"):
        directions = {"brightness": ("lighter in color", "darker in color"),
                      "sleeve_length": ("longer sleeves", "shorter sleeves"),
                      "garment_length": ("a longer garment", "a shorter garment"),
                      "fit": ("a looser fit", "a more fitted cut")}
        return ("is " if attr == "brightness" else "has ") + directions[attr][op == "decrease"]
    if op == "preserve":
        subject = {"color": "color", "pattern": "pattern", "sleeve_length": "sleeve length", "neckline": "neckline"}
        return "keeps the same " + subject[attr] if attr in subject else None
    if op == "exclude":
        return "has no visible buttons" if attr == "buttons" else None
    edits = {"color": f"is {value} in color", "pattern": f"has a {value} pattern",
             "neckline": f"has a {value} neckline", "sleeve_length": f"has {value} sleeves"}
    if attr == "sleeve_length" and value == "sleeveless":
        return "is sleeveless"
    if attr == "pattern" and value == "plain":
        return "is plain without a print"
    return edits.get(attr)


def query_plan(q, mode):
    if mode not in MODES:
        raise ValueError("Unknown conditional mode")
    full = construction(q.category, q.captions)
    separate = [construction(q.category, (t,)) for t in q.captions]
    parts = [{canonical(x): x for x in arm["conditions"]} for arm in separate]
    attributes = [{x[0] for x in arm} for arm in parts]
    conflict = contradictory(full) or any(contradictory(arm) for arm in separate)
    complements = not conflict and bool(attributes[0] - attributes[1]) and bool(attributes[1] - attributes[0])
    a, b = ({*WORD.findall(t.casefold())} for t in q.captions)
    near_duplicate = bool(a | b) and len(a & b) / len(a | b) >= .83
    qualified = []
    if mode == "attributes" and not conflict:
        qualified = [t for x in full["conditions"] if canonical(x) in parts[0] or canonical(x) in parts[1]
                     if (t := template(x))]
        if len(qualified) < 2:
            qualified = []
    if qualified:
        return {"mode": "attributes", "texts": tuple(qualified[:2]), "complementary": True, "traits": full["traits"],
                "parsed_conditions": full["conditions"], "conflict": False}
    texts = () if conflict else tuple(dict.fromkeys(t for t in q.captions if clean_caption((t,))))
    if near_duplicate and texts:
        texts = texts[:1]
    return {"mode": "clauses", "texts": texts, "complementary": complements and len(texts) == 2,
            "traits": full["traits"], "parsed_conditions": full["conditions"], "conflict": conflict}


def condition_path(root, q, mode, alt=None):
    return root / "conditional" / mode / q.category / (q.id + ("--" + alt if alt else "") + ".npz")


def signature(q, plan, alt=None):
    return object_hash({"reference": alt or q.reference_id, "category": q.category, "captions": q.captions,
                        "conditions": plan["texts"], "checkpoint": WEIGHT, "preprocess": PREPROCESS,
                        "rules": RULE_VERSION, "mode": plan["mode"]})


def read_conditional(root, q, mode, alt=None):
    plan = query_plan(q, mode)
    if mode == "attributes" and plan["mode"] == "clauses":
        mode = "clauses"
    path = condition_path(root, q, mode, alt)
    with np.load(path, allow_pickle=False) as z:
        result = dict(z.items())
    if str(result["key"]) != signature(q, plan, alt) or tuple(result["texts"]) != plan["texts"]:
        raise ValueError(f"Conditional cache key differs for {q.id}")
    return result, plan


class Encoder:
    def __init__(self, settings, data, dual=True):
        self.ranker = Ranker(settings, data) if dual else Ranker(settings, data, (MATURE,))
        self.csm = self.ranker.csm
        self.torch = self.csm.torch

    def sync(self):
        if self.csm.device.type == "cuda":
            self.torch.cuda.synchronize()

    def gallery(self, category):
        g = self.ranker.multi(category)
        if g._tensor is None:
            g._tensor = self.torch.from_numpy(np.array(g.vectors)).to(self.csm.device)
            self.sync()
        return g

    def dot(self, gallery, vector):
        with self.torch.inference_mode():
            return (gallery._tensor @ vector).cpu().numpy()

    def query(self, image, category, captions, texts, full=True, parity=False, with_clip=True):
        g = self.gallery(category)
        tick = perf_counter()
        reference = self.csm.reference(image)
        self.sync()
        reference_ms = (perf_counter() - tick) * 1000
        prompts = (captions,) if full else ()
        prompts += tuple((t,) for t in texts)
        vectors, raw, enc_ms, score_ms, checks = [], [], [], [], []
        for prompt in prompts:
            tick = perf_counter()
            v = self.csm.query_from_reference(reference, prompt)
            vec = v.cpu().numpy()
            enc_ms.append((perf_counter() - tick) * 1000)
            tick = perf_counter()
            response = self.dot(g, v)
            score_ms.append((perf_counter() - tick) * 1000)
            if vec.shape != (256,) or not np.isfinite(response).all() or abs(np.linalg.norm(vec) - 1) > 2e-5:
                raise ValueError("The CSMCIR query embedding failed the smoke contract")
            vectors.append(vec)
            raw.append(response)
            if parity:
                torch = self.torch
                with torch.inference_mode():
                    expected = self.csm.upstream["inference"](self.csm, reference, g._tensor[:128],
                                                              [clean_caption(prompt)], [""]).cpu().numpy()
                score_delta = float(np.max(np.abs(expected - response[:128].max(axis=1))))
                image_reuse_delta = float(np.max(np.abs(self.csm.query(image, prompt).cpu().numpy() - vec)))
                if score_delta > 1e-5 or image_reuse_delta > 1e-5:
                    raise ValueError("Shared reference features differ from the unchanged model path")
                checks.append({"text": clean_caption(prompt), "upstream_delta": score_delta, "full_path_vector_delta": image_reuse_delta})
        clip_score, clip_ms, clip_match_ms = None, 0., 0.
        if full and with_clip:
            c = self.ranker.clip_gallery[category]
            if not np.array_equal(c.ids, g.ids):
                raise ValueError("CSMCIR and CLIP4Cir gallery IDs differ")
            tick = perf_counter()
            clip_vector = self.ranker.clip.compose(image, captions)
            clip_ms = (perf_counter() - tick) * 1000
            tick = perf_counter()
            clip_score = c.vectors @ clip_vector
            clip_match_ms = (perf_counter() - tick) * 1000
        extras = raw[int(full):]
        return {
            "full": {"responses": raw[0], "query": vectors[0], "clip": clip_score} if full else None,
            "conditions": {"responses": np.asarray(extras, dtype=np.float32).reshape(len(extras), len(g.ids), 32),
                           "vectors": np.asarray(vectors[int(full):], dtype=np.float32).reshape(-1, 256)},
            "timing": {"reference_ms": reference_ms, "text_fusion_ms": enc_ms, "token_match_ms": score_ms,
                       "clip_ms": clip_ms, "clip_match_ms": clip_match_ms},
            "checks": checks,
        }


def encode(settings, queries, role, mode, data, swaps=None):
    root = output(settings)
    base_only = mode == "base"
    work = []
    for q in queries:
        alt = swaps[q.id] if swaps else None
        base_path = cache_path(root, q, alt)
        plan = query_plan(q, mode) if not base_only else None
        cond_path = condition_path(root, q, plan["mode"], alt) if plan else None
        need_base = not base_path.is_file()
        need_arms = bool(cond_path and not cond_path.is_file())
        if need_base or need_arms:
            work.append((q, alt, plan, base_path, cond_path, need_base, need_arms))
    if not work:
        return
    with FileLock(str(root / "encoding.lock"), timeout=0):
        encoder = Encoder(settings, data, dual=any(x[5] for x in work))
        for i, (q, alt, plan, base_path, cond_path, need_base, need_arms) in enumerate(work, 1):
            reference = alt or q.reference_id
            tick = perf_counter()
            im = data.image(reference)
            decode_ms = (perf_counter() - tick) * 1000
            texts = plan["texts"] if plan and need_arms else ()
            calc = encoder.query(im, q.category, q.captions, texts, full=need_base, with_clip=need_base)
            timing = calc["timing"]
            if need_base:
                archive(base_path, **calc["full"], reference=reference, captions=np.asarray(q.captions),
                        timing=np.asarray([decode_ms, timing["reference_ms"] + timing["text_fusion_ms"][0],
                                           timing["token_match_ms"][0], timing["clip_ms"] + timing["clip_match_ms"]]))
            if need_arms:
                extra = calc["conditions"]
                archive(cond_path, **extra, texts=np.asarray(texts, dtype=str), key=signature(q, plan, alt),
                        reference=reference, timing=np.asarray([decode_ms, timing["reference_ms"],
                                                               sum(timing["text_fusion_ms"][int(need_base):]),
                                                               sum(timing["token_match_ms"][int(need_base):])]))
            if i % 50 == 0 or i == len(work):
                print("Encoded", role, mode, i, "/", len(work), flush=True)
