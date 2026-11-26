"""ACBR-ALM scoring over image-only inputs. Ground truth never enters this module."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from cuelens.features import crop
from cuelens.opt_rank import FINAL as OLD, collect as old_scores, rerank as old_rank, relative, role, target_phrase
from cuelens.phase5.patch_matching import calibrated, components, evidence
from cuelens.search import Calibration, Match, Query, VISUAL_DEFAULTS
from utils.data_loader import decode_image

TEXT="Text-only"
IMAGE="Image-only"
CAPTION="Caption Rewrite"
FIXED="Fixed Fusion"
ALM="ACBR-ALM"
UNIFORM="ALM uniform MaxSim"
MEAN="ALM w/o local patches"
UNBOUND="ALM w/o target binding"
METHODS=(TEXT,IMAGE,CAPTION,FIXED,OLD,ALM,UNIFORM,MEAN,UNBOUND)


def allowed_region(region, target, catalog):
    if region.confidence is None:
        return False
    return region.confidence>=.42 if catalog else region.confidence>=.25 and role(region.label,target)


def raw_match(q,r,facet,query_shape,target_shape,save_evidence=True):
    reverse_ratio=min(np.prod(query_shape),np.prod(target_shape))/max(1,np.prod(query_shape),np.prod(target_shape))
    c=components(q,r,weighted=facet=="pattern",comparable_size=reverse_ratio>=.12)
    if c is None:
        return None
    record={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in c.items() if k!="closest"}
    record["matches"]=evidence(q,r,c,40) if save_evidence else []
    return record | {"lab":float(q.lab@r.lab),"hsv":float(q.hsv@r.hsv),
                     "gabor":float(q.texture@r.texture),"lbp":float(
                        np.dot(q.texture[:10],r.texture[:10])/max(1e-12,np.linalg.norm(q.texture[:10])*np.linalg.norm(r.texture[:10]))),
                     "cls":float(q.cls@r.cls),"mean":float(q.mean@r.mean),
                     "quality":float(r.foreground_score)}


def feature_score(record,spec,method=None):
    if record is None:
        return None
    if method==UNIFORM:
        return relative(record["maxsim"],spec["maxsim"])
    if method==MEAN:
        return relative(record["mean"],spec["mean"])
    weights=spec["visual_weights"]
    compact=record | {"maxima":np.asarray(record["maxima"],dtype="f"),
                      "weights":np.asarray(record["weights"],dtype="f")}
    if not spec["weighted"]:
        compact["forward"]=compact["unweighted_topk"]
        compact["weights"]=np.full(compact["q_n"],1/compact["q_n"],dtype="f")
    patch=calibrated(compact,spec)[0]
    scores={"patch":patch}
    for name in weights:
        if name!="patch":
            scores[name]=relative(record[name],spec[name])
    return sum(w*scores[n] for n,w in weights.items())/sum(weights.values())


def bounded_delta(text, category, confidence, visual, weight, neutral, gamma=1.):
    delta=weight*confidence*category**gamma*(visual-neutral)
    return text+float(np.clip(delta,-.5*weight,.5*weight))


class Matcher:
    def __init__(self, search, cache, phase4, captioner=None):
        self.search=search
        self.cache=cache
        self.phase4=phase4
        self.captioner=captioner
        self.g=search.gallery
        self.catalog=self.g.info["protocol"]=="catalog-image-only"
        self.ids={photo.id:i for i,photo in enumerate(self.g.photos)}
        self._photos={}

    def read(self, row):
        if row not in self._photos:
            data=self.g.raw(self.g.photos[row])
            if len(self._photos)>=100:
                self._photos.pop(next(iter(self._photos)))
            self._photos[row]=(sha256(data).hexdigest(),decode_image(data))
        return self._photos[row]

    def recall(self, query, features, permitted, depth=30):
        skip={i for i,photo in enumerate(self.g.photos)
              if photo.id not in permitted or photo.id in {query.reference_id,*query.exclude_ids}}
        text,v=self.search.candidates(query,features,depth)
        # The older shared recall supports explicit exclusions via Query, which we supply below.
        vision=list(self.search.recall("global",features["global_ref"],depth,skip))
        return {"text":text,"attribute":v,"global_visual":vision}

    def shortlist(self, routes, count):
        score={}
        for group in routes.values():
            for order,row in enumerate(group,1):
                score[row]=score.get(row,0.)+1/(15+order)
        ordered=sorted(score,key=lambda i:(-score[i],i))
        return ordered[:count],ordered

    def collect(self, query, image, image_hash, candidates, *, vectors=None, save_evidence=True):
        start=perf_counter()
        vectors=vectors or self.search.features(query,image,self.captioner)
        encoded=perf_counter()
        target=target_phrase(query.target_text,self.g.info.get("vocabulary",()))
        req={}
        ref=crop(image,query.box)
        qkey=self.cache.key(image_hash,query.box)
        req[qkey]=ref
        group={}
        decode_start=perf_counter()
        for row in candidates:
            whole=self.g.vectors["global"][row]
            global_text=float(whole@vectors["text"])
            roots=self.g.roots[row]
            text={p:float(self.g.vectors["semantic"][p]@vectors["text"]) for p in roots}
            rewrite=vectors.get("rewrite")
            c_score=(max(float(whole@rewrite),max((float(self.g.vectors["semantic"][p]@rewrite)
                       for p in roots),default=-1.)) if rewrite is not None else None)
            branches=[]
            raw=self.g.vectors[query.facet]
            representative=lambda p: max(self.g.children[p],key=lambda r:float(raw[r]@vectors["attribute"]))
            # Two objects at most. Include the visually strongest root as an unbound control.
            good=sorted((p for p in roots if allowed_region(self.g.regions[p],target,self.catalog)),
                        key=lambda r:-text[r])
            plausible=good[:2]
            visual_root=None
            if roots:
                visual_root=max(roots,key=lambda p:float(raw[representative(p)]@vectors["attribute"]))
                plausible=list(dict.fromkeys([*plausible,visual_root]))[:3]
            if plausible:
                ihash,source=self.read(row)
                for p in plausible:
                    parent=self.g.regions[p]
                    # At most four candidate windows overall. Retain the parent for controlled comparisons.
                    ids=[p]
                    best=representative(p)
                    if p==visual_root and best!=p:
                        ids.append(best)
                    for j in ids:
                        region=self.g.regions[j]
                        key=self.cache.key(ihash,region.box)
                        if key not in req: req[key]=crop(source,region.box)
                        branches.append({"parent":p,"child":j,"text_local":text[p],
                                         "eligible":p in good,"image_branch":p==visual_root,"region_id":region.id,"region_box":list(region.box),
                                         "object_box":list(parent.box),"object_id":parent.id,"key":key,
                                         "score_confidence":parent.confidence or .0})
            group[row]={"photo":row,"image_id":self.g.photos[row].id,"t_global":global_text,
                        "text_raw":max([global_text,*text.values()]),"caption":c_score,"branches":branches}
        cached=perf_counter()
        start_cache=self.cache.feature_ms
        bundles=self.cache.gather(req)
        fetched=perf_counter()
        for row in group.values():
            for branch in row["branches"]:
                target_shape=req[branch["key"]].size
                branch["patch"]=raw_match(bundles[qkey],bundles[branch.pop("key")],query.facet,ref.size,target_shape,save_evidence)
        scored=perf_counter()
        if self.catalog:
            for row in group.values():
                row["legacy_score"]=None  # Phase 4 patterns use text-only fallback, calibrated below for this domain.
        else:
            records,_=old_scores(self.search,query,vectors,candidates,None)
            cal=Calibration(visual=VISUAL_DEFAULTS[query.facet])
            old=old_rank(query,records,self.phase4,(OLD,),len(candidates),cal)[OLD]
            for hit in old: group[hit.photo]["legacy_score"]=hit.score
        stats={"encode_ms":(encoded-start)*1000,"prepare_regions_ms":(cached-decode_start)*1000,
               "patch_io_and_extract_ms":(fetched-cached)*1000,
               "patch_inference_and_store_ms":self.cache.feature_ms-start_cache,"local_match_ms":(scored-fetched)*1000}
        return list(group.values()),stats

    def query_input(self, row, permitted=None, alternate=False):
        spec=row["counterfactual"] if alternate else row
        ref=spec["reference_id"]
        box=tuple(spec["bbox"])
        excluded=tuple(p.id for p in self.g.photos if permitted is not None and p.id not in permitted)
        query=Query(box,row["facet"],row["target_text"],reference_id=ref,exclude_ids=excluded)
        h,image=self.read(self.ids[ref])
        return query,image,h


def rank(records, facet, config, methods=METHODS, *, k=None):
    spec=config["facets"].get(facet)
    text_cal=config["text"]
    output={method:[] for method in methods}
    for record in records:
        t=relative(record["text_raw"],text_cal)
        p_floor=config["category_floor"]
        rated=[]
        for branch in record["branches"]:
            if not branch["patch"] or spec is None:
                continue
            p=relative(branch["text_local"],config["category"])
            allowed=branch["eligible"] and branch["text_local"]>=p_floor
            item=branch|{"category":p,"allow":allowed}
            rated.append(item)
        for method in methods:
            score=0. if method==IMAGE else t
            best=None
            if method==CAPTION and record["caption"] is None:
                continue
            if method==CAPTION:
                score=record["caption"]
            elif method==OLD:
                if record.get("legacy_score") is not None: score=record["legacy_score"]
            elif method not in (TEXT,OLD,CAPTION) and spec and rated:
                choices=[(feature_score(b["patch"],spec,method),b) for b in rated]
                eligible=[(v,b) for v,b in choices if b["allow"]]
                if method in (IMAGE,UNBOUND):
                    pool=[(v,b) for v,b in choices if b.get("image_branch")] if method==IMAGE else choices
                    if not pool:
                        continue
                    v,best=max(pool,key=lambda x:x[0])
                    if method==IMAGE:
                        score=v
                    elif eligible and spec["lambda"]>0:
                        chosen=max((b for _,b in eligible),key=lambda r:r["category"])
                        score=bounded_delta(t,chosen["category"],best["patch"]["quality"],v,spec["lambda"],spec["neutral"])
                    else:
                        best=None
                elif eligible and (method==FIXED or spec["lambda"]>0):
                    v,best=max(eligible,key=lambda x:x[0] if method==FIXED else x[0]*x[1]["category"])
                    if method==FIXED:
                        score=.75*t+.25*v
                    else:
                        quality=best["patch"]["quality"]*min(1.,best["patch"]["r_n"]/24)
                        score=bounded_delta(t,best["category"],quality,v,spec["lambda"],spec["neutral"])
            if best is None:
                item=Match(record["photo"],float(score),None,None,text=t,text_raw=record["text_raw"],
                           global_text_raw=record["t_global"],visual_residual=0.,
                           unknown_reason=("facet not validated; text fallback" if not spec or spec["lambda"]==0
                                           else "no reliable target region") if method==ALM else None)
            else:
                pv,raw,coverage=calibrated(best["patch"]|{"weights":np.asarray(best["patch"]["weights"]),
                                                   "maxima":np.asarray(best["patch"]["maxima"])},spec)
                detail={"matches":best["patch"]["matches"],"valid_query":best["patch"]["q_n"],
                        "valid_candidate":best["patch"]["r_n"],"coverage":coverage,"patch_raw":raw,
                        "patch_calibrated":pv,"quality":best["patch"]["quality"],"feature_weights":spec["visual_weights"],
                        "branch_scores":{n:best["patch"][n] for n in ("lab","gabor","lbp","mean","cls")}}
                item=Match(record["photo"],float(score),best["parent"],best["child"],text=t,visual=v,text_raw=record["text_raw"],
                           global_text_raw=record["t_global"],visual_raw=raw,category_score=best["category"],
                           category_text_raw=best["text_local"],object_id=best["object_id"],
                           region_id=best["region_id"],object_box=best["object_box"],region_box=best["region_box"],
                           feature_type=("ALM Patch + "+",".join(spec["visual_weights"])),
                           visual_residual=float(score-t) if method!=IMAGE else None,
                           status="evaluated" if method not in (IMAGE,UNBOUND) else "visual only",
                           local_evidence=detail)
            output[method].append(item)
    return {method:sorted(values,key=lambda h:(-h.score,h.photo))[:k] for method,values in output.items()}
