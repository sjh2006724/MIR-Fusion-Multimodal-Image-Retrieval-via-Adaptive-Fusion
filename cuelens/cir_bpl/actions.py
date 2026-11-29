"""Build label-free actions, features and stable insertions within CSMCIR Top-100."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from cuelens.cir.responses import stable_order
from cuelens.cir_dual.rank import calibrated
from cuelens.cir_ser.evidence import positions
from cuelens.cir_ser.parse import parse
from cuelens.cir_ser.ranking import simple

CUTS = (10,50)
ROUTES = ("global20","pool10")
BASE, SIMPLE = "CSMCIR MaxSim", "Same-pool Qwen simple"
FEATURES = (
    "csm_B","log_csm_rank_B","csm_A","csm_delta","qwen_B","log_qwen_rank_B","log_qwen_rank_A",
    "qwen_delta","qwen_rank_advantage","boundary","log_distance","mean_csm_opposition","max_csm_opposition",
    "qwen_crossed_support","overlap10","csm_head_gap","qwen_head_gap","csm_local_density","qwen_local_density",
    "relative_edit","multiple_conditions","log_edit_words","unknown_fraction","qwen_delta_x_head_gap",
    "qwen_delta_x_disagreement")
QUERY_FEATURES = ("overlap10","csm_head_gap","qwen_head_gap","csm_density10","qwen_density10",
                  "relative_edit","multiple_conditions","log_edit_words","unknown_fraction")


@dataclass(frozen=True)
class Action:
    candidate: int
    anchor: int
    boundary: int
    position: int
    features: np.ndarray

    def maximum_gain(self):
        return .5 * sum(self.boundary <= cut < self.position for cut in CUTS)


class Context:
    def __init__(self, q, ids, raw_csm, raw_qwen):
        self.query, self.ids = q, ids
        self.base = stable_order(raw_csm, ids, (q.reference_id,))
        self.qwen = stable_order(raw_qwen, ids, (q.reference_id,))
        self.bz = calibrated(raw_csm, self.base)
        self.qz = calibrated(raw_qwen, self.base)
        self.br = positions(self.base,len(ids))
        self.qr = positions(self.qwen,len(ids))
        self.pool = self.base[:100]
        self.fused = simple(ids,self.base,self.bz,self.qz,self.pool)
        self.by_pool_q = self.pool[np.lexsort((ids[self.pool],self.qr[self.pool]))]
        self.overlap = len(set(self.base[:10]) & set(self.qwen[:10]))/10
        self.bg = self.bz[self.base[0]]-self.bz[self.base[4]]
        self.qg = self.qz[self.qwen[0]]-self.qz[self.qwen[4]]
        info = parse(q, ())
        self.relative = float(info["traits"]["relative"])
        self.multiple = float(len(info["conditions"])>1)
        self.word_count = np.log1p(len(q.edit.split()))
        self.unknown = len(info["unknown"])/max(1,len(info["unknown"])+len(info["conditions"]))
        self.logb = np.log1p(self.br)
        self.logq = np.log1p(self.qr)

    def ranking(self, start):
        return self.base if start == BASE else self.fused

    def item_features(self, items):
        return np.column_stack((self.bz[items], self.qz[items], -self.logb[items], -self.logq[items]))

    def query_features(self):
        nearby = self.base[6:13]
        return np.asarray([self.overlap,self.bg,self.qg,self.bz[nearby].std(),self.qz[nearby].std(),
                           self.relative,self.multiple,self.word_count,self.unknown])

    def propose(self, start, route, timing=None):
        begin = perf_counter()
        current = self.ranking(start)
        available = self.qwen[:20] if route == "global20" else self.by_pool_q[:10]
        current_ranks = positions(current,len(self.ids))
        plan = [(boundary,int(current[boundary-1]),int(b),int(current_ranks[b]))
                for boundary in CUTS
                for b in [candidate for candidate in available
                          if self.br[candidate]<=100 and current_ranks[candidate]>boundary][:5]]
        gen_ms = (perf_counter()-begin)*1000
        tick = perf_counter()
        result = []
        for boundary,a,b,pos in plan:
            neighborhood = current[boundary-4:boundary+3]
            crossed = current[boundary-1:pos-1]
            against = self.bz[crossed]-self.bz[b]
            qr_adv = self.logq[a]-self.logq[b]
            dq = self.qz[b]-self.qz[a]
            x = np.asarray([
                self.bz[b],self.logb[b],self.bz[a],self.bz[b]-self.bz[a],self.qz[b],self.logq[b],self.logq[a],
                dq,qr_adv,boundary/100,np.log1p(pos-boundary),against.mean(),against.max(),
                np.mean(self.qz[b]>self.qz[crossed]),self.overlap,self.bg,self.qg,
                self.bz[neighborhood].std(),self.qz[neighborhood].std(),self.relative,
                self.multiple,self.word_count,self.unknown,dq*self.qg,dq*(1-self.overlap)])
            result.append(Action(b,a,boundary,pos,x))
        if timing is not None:
            timing.update(action_generation_ms=gen_ms,feature_calculation_ms=(perf_counter()-tick)*1000)
        return result


def insert(ranking, action):
    if ranking[action.position-1] != action.candidate:
        raise ValueError("Action does not match the current rank")
    result = ranking.copy()
    result[action.boundary:action.position] = ranking[action.boundary-1:action.position-1]
    result[action.boundary-1] = action.candidate
    return result


def hit_score(rank):
    return .5 * sum(rank <= k for k in CUTS)


def acted_rank(action, target, rank):
    if action.candidate == target:
        return action.boundary
    return rank + int(action.boundary <= rank < action.position)
