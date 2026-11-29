"""Build automatic supervision and replay lightweight rankers without target input."""

from dataclasses import dataclass

import numpy as np

from cuelens.cir_ser.evidence import order
from .actions import BASE, SIMPLE, ROUTES, acted_rank, hit_score, insert
from .audit import contexts
from .models import Model, fit

LINEAR, ROUTER, PAIR, ACTION = "Linear pairwise", "Query router", "BPL-Pair", "BPL-Action"
TYPES = ("linear","router","pair","basic","context","full","balanced")
C_VALUES = (.01,.1,1.)
CLASSES = {-1:0,0:1,1:2}


@dataclass
class Example:
    ctx: object
    target: int
    starts: dict
    actions: dict

    @property
    def qid(self):
        return self.ctx.query.id


def examples(scores,role):
    result = []
    for ctx,target in contexts(scores,role):
        source = {start:int(np.flatnonzero(ctx.ranking(start)==target)[0])+1 for start in (BASE,SIMPLE)}
        actions = {(start,route):ctx.propose(start,route) for start in source for route in ROUTES}
        result.append(Example(ctx,target,source,actions))
    return result


def labels(example,start,a):
    before = example.starts[start]
    return int(np.sign(hit_score(acted_rank(a,example.target,before))-hit_score(before)))


def matrix(rows,family):
    x,y,weights = [],[],[]
    for e in rows:
        local_x,local_y = [],[]
        ctx,t = e.ctx,e.target
        if family == "linear":
            # The target must already have been retrieved. Hard comparisons share the same pool.
            if ctx.br[t] <= 100:
                hard = dict.fromkeys([*ctx.pool[:9],*ctx.by_pool_q[:9],
                                      *ctx.pool[7:13],*ctx.pool[46:53]])
                hard.pop(t,None)
                diffs = ctx.item_features([t])[0]-ctx.item_features(list(hard))
                local_x = [*diffs,*(-diffs)]
                local_y = [1]*len(diffs)+[0]*len(diffs)
        elif family == "router":
            delta = hit_score(e.starts[SIMPLE])-hit_score(e.starts[BASE])
            if delta:
                local_x,local_y = [ctx.query_features()],[int(delta>0)]
        else:
            for start in (BASE,SIMPLE):
                dedup = {}
                for route in ROUTES:
                    for a in e.actions[start,route]:
                        dedup[(a.boundary,a.candidate)] = a
                for a in dedup.values():
                    if family == "pair":
                        if t not in (a.candidate,a.anchor):
                            continue
                        local_y.append(int(t==a.candidate))
                    else:
                        local_y.append(labels(e,start,a))
                    local_x.append(feature_slice(a.features,family))
        if local_y:
            x.extend(local_x)
            y.extend(local_y)
            weights.extend([1/len(local_y)]*len(local_y))
    return np.asarray(x),np.asarray(y),np.asarray(weights)


def feature_slice(features,family):
    dims = 14 if family == "basic" else 23 if family=="context" else 25
    return features[:dims]


def train_model(rows,family,c):
    matrix_x,y,weights = matrix(rows,family)
    classes = (0,1) if family in ("linear","router","pair") else (-1,0,1)
    if family == "router" and len(set(y)) < 2:
        # A grouped fold can hold both of the rare opposing decisions. Preserve
        # that fold and use its training-only class prior without fitted slopes.
        prior = [int((y==label).sum())+1 for label in classes]
        width = len(rows[0].ctx.query_features())
        return Model(classes,[0.]*width,[1.]*width,[[0.]*width]*2,np.log(prior).tolist(),0)
    return fit(matrix_x,y,weights,classes,c,balanced=(family=="balanced"))


def predict_actions(model,actions,family):
    return model.predict(np.stack([feature_slice(a.features,family) for a in actions])) if actions else []


def decide(ctx, model, actions, start, family, utility=.003, risk=.18):
    current = ctx.ranking(start)
    probabilities = predict_actions(model,actions,family)
    log = []
    for a,p in zip(actions,probabilities,strict=True):
        if family=="pair":
            utility_value = float(p[1]-.5)
            permitted = utility_value>utility
            trace = {"probability_pair_preference":float(p[1]),"utility":utility_value,
                     "accepted":bool(permitted),"reason":"qualified" if permitted else "preference_below_floor"}
        else:
            utility_value = float(a.maximum_gain()*p[2]-.5*p[0])
            permitted = utility_value>utility and p[0]<risk
            trace = {"probability_negative":float(p[0]),"probability_zero":float(p[1]),"probability_positive":float(p[2]),
                     "maximum_gain":a.maximum_gain(),"utility":utility_value,"accepted":bool(permitted),
                     "reason":"qualified" if permitted else "negative_risk" if p[0]>=risk else "utility_below_floor"}
        log.append(trace)
    selected = max((index for index,v in enumerate(log) if v["accepted"]),
                   key=lambda i:(log[i]["utility"],-actions[i].boundary,-int(ctx.qr[actions[i].candidate])),default=None)
    return (current.copy() if selected is None else insert(current,actions[selected])),selected,log


def other(ctx,model,family):
    if family=="linear":
        features = (ctx.item_features(ctx.pool)-model.mean)/model.scale
        pair_weight = np.asarray(model.coef[1])-model.coef[0]
        values = np.zeros(len(ctx.ids))
        values[ctx.pool] = features @ pair_weight
        return np.concatenate((order(values,ctx.ids,ctx.pool),ctx.base[len(ctx.pool):]))
    if family=="router":
        return ctx.fused if model.predict(ctx.query_features()[None,:])[0,1]>.5 else ctx.base
    raise ValueError(f"Unknown ranking model {family}")
