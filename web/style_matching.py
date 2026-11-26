
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
from PIL import Image, ImageDraw
import streamlit as st
from config import ROOT
from cuelens.features import crop
from cuelens.style.attribute_ranking import ALM, IMAGE, TEXT, Matcher, rank
from cuelens.style.patch_matching import PatchCache
from utils.cache import read_json

METHOD_VERSION = "ACBR-ALM-v1"

def root(settings):
    return settings.results / "style"

def report(settings, name):
    try:
        return read_json(ROOT / "reports" / "style-matching.json")
    except FileNotFoundError:
        return None


def configuration(settings,path):
    frozen=report(settings,"frozen.json")
    if not frozen or frozen["version"]!=METHOD_VERSION:
        return None
    domain=next((k.split("/")[0] for k,v in frozen["scopes"].items() if v.get("name")==path.name),None)
    if domain is None:
        return None
    return frozen["parameters"][domain]["config"]


def render_overlay(image, points, coordinate):
    tile=image.convert("RGB").copy()
    tile.thumbnail((480,480),Image.Resampling.BILINEAR)
    layer=Image.new("RGBA",tile.size)
    draw=ImageDraw.Draw(layer)
    radius=max(3,round(min(tile.size)/30))
    weights=[max(0,p["similarity"])*p["weight"] for p in points]
    maximum=max(weights,default=1.) or 1.
    for item,w in sorted(zip(points,weights,strict=True),key=lambda pair:pair[1]):
        cx=int(item[coordinate][0]*tile.width)
        cy=int(item[coordinate][1]*tile.height)
        strength=w/maximum
        draw.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),
                     fill=(255,int(205-120*strength),36,int(55+140*strength)))
    return Image.alpha_composite(tile.convert("RGBA"),layer).convert("RGB")


def patch_evidence(hit,reference,original,query,region):
    data=hit.local_evidence
    if not data or not region:
        return
    st.caption(f"有效 Patch {data['valid_query']} / {data['valid_candidate']} · 覆盖 {data['coverage']:.1%} · "
               f"证据质量 {data['quality']:.3f} · Patch 原始分 {data['patch_raw']:.3f} · "
               f"校准分 {data['patch_calibrated']:.3f}")
    st.write("分支分数", {k:round(v,3) for k,v in data["branch_scores"].items()})
    if data["matches"]:
        left,right=st.columns(2)
        left.image(render_overlay(crop(reference,query.box),data["matches"],"query"),
                   caption="参考 Patch 匹配贡献",width="stretch")
        right.image(render_overlay(crop(original,region),data["matches"],"candidate"),
                    caption="候选局部匹配贡献",width="stretch")
        st.caption("热图显示模型使用的局部相似证据。")


def live(settings,engine,config,query,image,raw,depth,k,joint):
    from cuelens.search import Calibration,VISUAL_DEFAULTS

    start=perf_counter()
    cache=PatchCache(engine.appearance,engine.gallery.info["appearance_model"],root(settings)/"patch-cache",
                     config["resolution"])
    old=read_json(ROOT / "reports" / "style-calibration.json")["parameters"]
    runner=Matcher(engine,cache,old)
    features=engine.features(query,image)
    encoded=perf_counter()
    routes=runner.recall(query,features,set(runner.ids),depth)
    candidates,union=runner.shortlist(routes,max(12,k))
    recalled=perf_counter()
    legacy = Calibration(visual=VISUAL_DEFAULTS[query.facet])
    if query.facet in config["facets"] and candidates:
        records, stages = runner.collect(query, image, sha256(raw).hexdigest(), candidates, vectors=features)
        results = rank(records, query.facet, config, (TEXT, IMAGE, joint), k=k)
    else:
        results, _ = engine.rank_pool(query, features, candidates, legacy, (TEXT, IMAGE), k)
        results[joint] = [replace(h, object_row=None, region_row=None, text_raw=h.score,
                                 unknown_reason="facet not validated; text fallback", status="Unknown", visual=None)
                          for h in results[TEXT]]
        stages = {}
    end=perf_counter()
    return results,stages|{"text_candidates":len(routes["text"]),"visual_candidates":len(routes["attribute"]),
                  "overlap":len(set(routes["text"])&set(routes["attribute"])),"union":len(union),
                  "encode_ms":(encoded-start)*1000,"recall_ms":(recalled-encoded)*1000,
                  "rank_ms":(end-recalled)*1000,"total_ms":(end-start)*1000,
                  "shortlist":len(candidates),"local_match":True}
