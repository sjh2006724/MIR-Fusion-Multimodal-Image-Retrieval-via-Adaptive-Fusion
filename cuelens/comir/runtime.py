"""Shared retrieval and boundary decision path for live and recorded queries."""

from dataclasses import replace
from threading import Lock
from time import perf_counter

import numpy as np

from config import ROOT
from cuelens.cir.csm import CSM
from cuelens.cir.dataset import CATEGORIES, Data, object_hash
from cuelens.cir.responses import stable_order
from cuelens.cir_bpl.actions import BASE, SIMPLE, Context
from cuelens.cir_bpl.data import check_release, gallery_contract
from cuelens.cir_bpl.learn import decide
from cuelens.cir_bpl.models import Model
from cuelens.cir_dual.base import MaxSim
from cuelens.cir_dual.cache import gallery
from cuelens.cir_dual.models import CIR_INSTRUCTION, QwenEmbedding
from utils.cache import read_json

IMAGE, TEXT, COMIR = "Image-only", "Text-only", "CoMIR"
QWEN = "Qwen 完整图文"
MODES = (IMAGE, TEXT, COMIR)
CONF = ROOT / "reports" / "cir-bpl"


def output(settings):
    return settings.results / "cuelens-comir"


def frozen_policy():
    check_release()
    frozen = read_json(CONF / "frozen.json")
    family, start, route, utility, risk = frozen["chosen_spec"]
    weights = read_json(CONF / "weights.json")["models"][family]
    return Model(**weights), family, start, route, utility, risk


def explain(query, ids, csm, qwen, policy, *, alpha=.15, utility=None, risk=None):
    model, family, start, route, default_utility, default_risk = policy
    mark = perf_counter()
    ctx = Context(query, ids, csm, qwen)
    if alpha != .15:
        pool = ctx.pool
        scores = ctx.bz + alpha * ctx.qz
        sorted_pool = pool[np.lexsort((ids[pool], -scores[pool]))]
        ctx.fused = np.concatenate((sorted_pool,ctx.base[len(pool):]))
    fusion_ms = (perf_counter() - mark) * 1000
    mark = perf_counter()
    timings = {}
    actions = ctx.propose(start,route,timing=timings)
    predict_start = perf_counter()
    result, choice, log = decide(ctx, model, actions, start, family,
                                 default_utility if utility is None else utility,
                                 default_risk if risk is None else risk)
    timings["predict_decide_insert_ms"] = (perf_counter()-predict_start)*1000
    records = []
    for i, (action, info) in enumerate(zip(actions,log,strict=True)):
        idx = action.candidate
        records.append({
            "id":str(ids[idx]), "anchor":str(ids[action.anchor]), "before":action.position,
            "csm_rank":int(ctx.br[idx]),"qwen_rank":int(ctx.qr[idx]),"boundary":action.boundary,
            "csm":float(csm[idx]),"qwen":float(qwen[idx]),
            "csm_delta":float(ctx.bz[idx]-ctx.bz[action.anchor]),
            "qwen_delta":float(ctx.qz[idx]-ctx.qz[action.anchor]),"overlap10":ctx.overlap,
            "selected":i==choice,**info})
    return ctx, result, actions[choice] if choice is not None else None, records, {
        "fusion_ms":fusion_ms, "bpl_ms":(perf_counter()-mark)*1000, **timings}


class Live:
    def __init__(self, settings):
        self.settings = settings
        self.data = Data(settings)
        self.index, self.vectors, self.gallery_receipt = gallery(settings,"qwen-embedding")
        registry = object_hash([[i,self.data.files[i]["sha256"]] for i in sorted(self.data.files)])
        if self.gallery_receipt["config"]["image_hash"] != registry:
            raise ValueError("Qwen 图库与当前 FashionIQ 图像清单不匹配")
        expected = read_json(ROOT/"reports/cir-dual/frozen.json")["model"]["qwen-embedding"]
        gallery_contract(expected,self.gallery_receipt["config"]["model"])
        self.encoder = None
        self.base_model = None
        self.maxsim = MaxSim(settings,self.data)
        self.qgal = {}
        self.cgal = {}
        self.lock = Lock()
        self.policy = frozen_policy()

    def infer_category(self, image, text):
        """Route inputs without a known case to the nearest FashionIQ gallery."""
        with self.lock:
            payload = {"image": image} if image is not None else {"text": text, "instruction": CIR_INSTRUCTION}
            vector = self._qwen_encoder().encode([payload])[0]
            return max(CATEGORIES, key=lambda category: float((self._qwen_gallery(category) @ vector).max()))

    def _qwen_encoder(self):
        if self.encoder is None:
            encoder = QwenEmbedding(self.settings)
            if encoder.identity != self.gallery_receipt["config"]["model"]:
                raise ValueError("Qwen 模型与图库运行指纹不同，请使用对应缓存。")
            self.encoder = encoder
        return self.encoder

    def _qwen_gallery(self, category, ids=None):
        if category not in self.qgal:
            if ids is None:
                ids = self.data.ids(category, "full")
            self.qgal[category] = self.vectors[[self.index[i] for i in ids]]
        return self.qgal[category]

    def qwen(self, image, text, category, mode):
        ids = np.asarray(self.data.ids(category, "full"))
        gallery_vectors = self._qwen_gallery(category, ids)
        payload = {}
        if mode != TEXT:
            payload["image"] = image
        if mode != IMAGE:
            payload.update(text=text, instruction=CIR_INSTRUCTION)
        encoder = self._qwen_encoder()
        start = perf_counter()
        vec = encoder.encode([payload])[0]
        encoded = perf_counter()
        scores = gallery_vectors @ vec
        return ids, scores, vec, {"qwen_encode_ms": (encoded-start)*1000, "qwen_match_ms": (perf_counter()-encoded)*1000}

    def csm(self, image, query):
        ids, values, _ = self.maxsim.gallery(query.category)
        if self.base_model is None:
            import torch
            use_cpu = (self.settings.device=="cpu" or torch.cuda.is_available()
                       and torch.cuda.mem_get_info()[0] < 4 * 1024**3)
            self.base_model = CSM(replace(self.settings,device="cpu") if use_cpu else self.settings)
        model = self.base_model
        if query.category not in self.cgal:
            self.cgal[query.category] = model.torch.from_numpy(np.array(values)).to(model.device)
        start = perf_counter()
        vector = model.query(image,query.captions)
        if model.device.type=="cuda":
            model.torch.cuda.synchronize()
        encoded = perf_counter()
        with model.torch.inference_mode():
            scores = (self.cgal[query.category] @ vector).max(dim=-1).values.float().cpu().numpy()
            qvec = vector.float().cpu().numpy()
        return ids,scores,qvec,{"csm_encode_ms":(encoded-start)*1000,"csm_match_ms":(perf_counter()-encoded)*1000}

    def search(self, query, image, mode):
        with self.lock:
            started = perf_counter()
            ids, qwen, qvec, timing = self.qwen(image,query.edit,query.category,mode)
            if mode == COMIR:
                cids,csm,cvec,ct = self.csm(image,query)
                if not np.array_equal(cids,ids):
                    raise ValueError("CSMCIR 与 Qwen 的图库顺序不同")
                ctx, after, _, actions, bt = explain(query,ids,csm,qwen,self.policy)
                return {"query":query,"ids":ids,"csm":csm,"qwen":qwen,"csm_vector":cvec,"qwen_vector":qvec,
                        "order":after,"stages":{BASE:ctx.base,QWEN:ctx.qwen,SIMPLE:ctx.fused,COMIR:after},
                        "decisions":actions,"timing":{**timing,**ct,**bt},
                        "elapsed_ms":(perf_counter()-started)*1000}
            tick = perf_counter()
            rank = stable_order(qwen,ids,(query.reference_id,))
            timing["ranking_ms"]=(perf_counter()-tick)*1000
            return {"query":query,"ids":ids,"qwen":qwen,"qwen_vector":qvec,"order":rank,
                    "timing":timing,"elapsed_ms":(perf_counter()-started)*1000}