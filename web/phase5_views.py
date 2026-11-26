"""Phase 5 reporting and live comparison on the existing CueLens workbench."""

from dataclasses import replace
from hashlib import sha256
from time import perf_counter
from threading import Lock

import pandas as pd
import plotly.express as px
from PIL import Image,ImageDraw
import streamlit as st

from config import ROOT
from cuelens.features import crop
from cuelens.opt_rank import FINAL
from cuelens.phase5.attribute_ranking import ALM,CAPTION,FIXED,IMAGE,TEXT,Matcher,rank
from cuelens.phase5.evaluate import METHOD_VERSION
from cuelens.phase5.multimodal import Reranker
from cuelens.phase5.patch_matching import PatchCache
from cuelens.search import Match
from utils.cache import read_json


def root(settings):
    return settings.results/"cuelens-phase5"


def report(settings,name):
    try:
        return read_json(root(settings)/name)
    except (OSError,ValueError,TypeError):
        return None


def native_qwen(settings):
    comparison = report(settings, "qwen-native/e1-test-primary.json")
    if comparison and comparison["status"] == "completed":
        return comparison
    return None


def qwen_available(settings):
    smoke = report(settings, "qwen-native/smoke.json")
    return bool(native_qwen(settings) and smoke and (ROOT / smoke["model_dir"] / "model.safetensors").is_file())


@st.cache_resource(max_entries=1, show_spinner=False)
def _native_model(path, device, resolution):
    return Reranker(path, device, resolution), Lock()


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
    old=read_json(settings.results/"cuelens-opt-frozen.json")["parameters"]
    runner=Matcher(engine,cache,old)
    features=engine.features(query,image)
    encoded=perf_counter()
    routes=runner.recall(query,features,set(runner.ids),depth)
    candidates,union=runner.shortlist(routes,max(12,k))
    recalled=perf_counter()
    legacy = Calibration(visual=VISUAL_DEFAULTS[query.facet])
    if joint == "Qwen-TV" and candidates:
        if not qwen_available(settings):
            raise OSError("Qwen 本地权重不可用")
        mark = perf_counter()
        smoke = report(settings, "qwen-native/smoke.json")
        endpoint, lock = _native_model(ROOT / smoke["model_dir"], engine.encoder.device, smoke["model"]["max_input_image_side"])
        ready = perf_counter()
        images = [runner.read(i)[1] for i in candidates]
        with lock:
            scores, profile = endpoint.scores("TV", query.target_text, query.facet, crop(image, query.box), images)
        results, _ = engine.rank_pool(query, features, candidates, legacy, (TEXT, IMAGE), k)
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda pair: (-pair[0], runner.g.photos[pair[1]].id))
        results[joint] = [Match(i, score, None, None, status="Qwen relevance score") for score, i in ranked[:k]]
        stages = {"qwen_ms": profile["ms"], "qwen_model_ready_ms": (ready - mark) * 1000}
    elif query.facet in config["facets"] and candidates:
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
                  "shortlist":len(candidates),"phase5":True}


def overview(settings):
    audit=report(settings,"data_audit.json")
    if not audit:
        return
    st.subheader("Phase 5 · 商品与服饰图库试点")
    st.write("DINOv2 局部 Patch 匹配与目标对象内的有界视觉残差。沿用 CLIP 和 FAISS 粗召回。")
    data=[]
    for name,x in audit["selected_counts"].items():
        data.append({"数据":audit["selected"],"划分":name,"图片":x["images"],"固定池查询":sum(x["queries"].values())})
    st.dataframe(pd.DataFrame(data),hide_index=True,width="stretch")
    if audit.get("migration_passed") is False:
        st.caption("PACO 仍是主图库。Fashionpedia 为公开标注 Mask 离线裁块试点。ABO 试点未达到纹理覆盖门槛。")
    p=audit["PACO"]["geometry"]["test"];pilot=audit["ABO"]["initial_pilot"]
    st.caption(f"PACO 对象前景面积中位数 {p['mask_fraction'][2]:.2%}。ABO 初批清晰前景 "
               f"{pilot['reliable_foregrounds']}/{pilot['unique_groups']}。"
               f"短边中位数 {pilot['image_resolution_min_side']['0.5']:.0f}px。")
    e=report(settings,"e1-test-primary.json")
    if e:
        m=e["summaries"]
        st.caption(f"{e['sample_count']} 条独立纹理代理查询中，ACBR-ALM {m[ALM]['ndcg3']:.4f}，"
                   f"纯文字 {m[TEXT]['ndcg3']:.4f}，Caption Rewrite {m[CAPTION]['ndcg3']:.4f}。")
    if comparison := native_qwen(settings):
        score = comparison["summaries"]["Qwen-TV"]["ndcg3"]
        st.caption(f"Qwen-TV 已在同池补测，代理 nDCG@3 {score:.4f}。")


def _download(settings,name,label):
    path=root(settings)/name
    if path.is_file():
        st.download_button(label,path.read_bytes(),path.name,key="phase5-download-"+name)


def _summary_frame(data):
    names={"ndcg3":"代理 nDCG@3","positive3":"P@3（已判断）","coverage3":"前三判断覆盖",
           "conservative_ndcg3":"保守 nDCG@3","binding_intrusion":"绑定负例前三侵入","visual_active":"残差参与率"}
    frame=pd.DataFrame(data).T.reindex(columns=list(names)).rename(columns=names)
    # Legacy ACBR preserves saved rank scores but does not report a reconstructed residual.
    for method in frame.index:
        if method == "ACBR" or method.startswith("Qwen-"):
            frame.loc[method, "残差参与率"] = None
    return frame


def _cases(settings,e1,search,open_case,qwen=None):
    path=root(settings)/e1["per_query_file"]
    if not path.is_file():return
    from cuelens.opt_experiments import jsonl
    rows={r["id"]:r for r in jsonl(path)}
    paired=e1["paired"].get(CAPTION) or e1["paired"].get(TEXT)
    if not paired:return
    values=paired["per_query"]
    choices=[("改善案例",max(values,key=values.get)),("退化案例",min(values,key=values.get))]
    for name,qid in choices:
        row=rows[qid]
        q=row["query"]
        st.write(f"{name} · {q['target_text']} · 相对 Caption/文字基线 {values[qid]:+.3f}")
        if st.button(f"回放{name}",key=f"phase5-{name}-{qid}"):
            methods=[m for m in (ALM,TEXT,IMAGE,FIXED) if m in row["rankings"]]
            ranks = {m:row["rankings"][m][:3] for m in methods}
            if qwen:
                qwen_rows = root(settings) / "qwen-native" / qwen["per_query_file"]
                extra = next((r for r in jsonl(qwen_rows) if r["id"] == qid), None)
                if extra and "Qwen-TV" in extra["rankings"]:
                    ranks["Qwen-TV"] = extra["rankings"]["Qwen-TV"][:3]
            open_case(q|{"gallery_key":e1["config"]["gallery_key"],
                "note":"Phase 5 固定候选池代理评测。服饰试点输入为公开 Mask 裁块。",
                "report_replay":{"run_id":e1["run_id"],"protocol":"Phase 5 代理标签固定池",
                                 "review_protocol":"phase5-proxy-fixed","depth":len(q["candidate_ids"]),
                                 "rankings":ranks}},search)


def experiments(settings,search,open_case):
    audit=report(settings,"data_audit.json")
    if not audit:
        st.info("Phase 5 数据审计待完成。")
        return
    domain=st.selectbox("Phase 5 数据和协议",("primary","paco-color"),
                        format_func=lambda k:"Fashionpedia 分割服饰 · 纹理" if k=="primary" else "PACO 未分析留出集 · 配色")
    st.caption("候选仅有图像及模型特征。固定池代理排序、真实图库召回与盲审分别报告。")
    with st.expander("数据覆盖与前景诊断"):
        st.write("ABO 迁移门槛",audit["ABO"]["gate"])
        st.write("Fashionpedia 试点",audit["selected_counts"])
        rows=audit["Fashionpedia"]["metadata"]["attribute_coverage"]
        frame=pd.DataFrame(rows).pivot_table(index="category",columns="attribute",values="annotations",fill_value=0)
        shown = frame.loc[frame.sum(axis=1).nlargest(9).index,frame.sum(axis=0).nlargest(9).index]
        st.plotly_chart(px.imshow(shown,aspect="auto",color_continuous_scale="Teal",
                                  labels={"x":"纹样","y":"服饰类别","color":"标注数"}),width="stretch")
        _download(settings,"paco-coverage.csv","下载 PACO 覆盖")
        _download(settings,"abo-coverage.csv","下载 ABO 覆盖")
    e0=report(settings,f"e0-frozen-test-{domain}.json")
    if e0:
        st.subheader("E0 · 属性配对")
        for facet,row in e0["summaries"].items():
            st.caption(f"{facet} · {row['valid']}/{row['n']} 组有效 · {row['groups']} 个参考组")
            st.dataframe(pd.DataFrame(row["methods"]).T,width="stretch")
        _download(settings,f"e0-test-{domain}.jsonl","下载 E0 逐配对")

    qwen = native_qwen(settings) if domain == "primary" else None
    e1=report(settings,f"e1-test-{domain}.json")
    if e1:
        st.subheader("E1 · 固定候选池")
        summary = e1["summaries"]
        if qwen:
            summary = summary | {"Qwen-TV": qwen["summaries"]["Qwen-TV"]}
        st.dataframe(_summary_frame(summary), width="stretch")
        if qwen:
            st.caption("Qwen-TV 补测复用已发布的 Phase 5 测试候选。此前的自主算法及配置按原报告保留。")
            with st.expander("Qwen T / V / TV · 预登记同池子集"):
                st.caption(f"{len(qwen['config']['modal_subset_ids'])} 条查询。表中所有方法均按这个子集重算。")
                st.dataframe(_summary_frame(qwen["modality_subset"]), width="stretch")
                _download(settings, "qwen-native/dev.json", "下载 Qwen 开发门控")
                _download(settings, "qwen-native/" + qwen["per_query_file"], "下载 Qwen 逐查询得分")
        st.caption(f"ALM 与纯文字的前三顺序有变化 {e1['changed_top3']}/{e1['sample_count']} 条。"
                   "保守指标按原始排名将 Unknown 暂时计零。")
        if e1["counterfactual"]:
            st.subheader("更换参考属性")
            table=[]
            for qid,row in e1["counterfactual"].items():
                measure=row["metrics"][ALM]
                table.append({"查询":qid,"前三顺序变化":not measure["same_top3"],
                              "新属性正例平均提前":measure["alternative_positive_promoted"],
                              "原属性正例平均后移":measure["original_positive_demoted"]})
            st.dataframe(pd.DataFrame(table),hide_index=True,width="stretch")
        _cases(settings,e1,search,open_case,qwen)
        _download(settings,e1["per_query_file"],"下载 E1 候选和真实证据")
    e2=report(settings,f"e2-test-{domain}.json")
    if e2:
        st.subheader("E2 · 匹配及对象绑定消融")
        st.dataframe(_summary_frame(e2["summaries"]),width="stretch")
    e3=report(settings,"e3-test.json")
    if e3 and domain=="primary":
        st.subheader("E3 · 全图库候选与效率")
        rows=[]
        for mode,x in e3["summaries"].items():
            times=x["times"]["total_ms"]
            rows.append({"方法":mode,"中位耗时 ms":times["p50_ms"],"P95 ms":times["p95_ms"],
                         "已知正例并集覆盖":x["union_recall"],"精排已知正例覆盖":x["shortlist_recall"]})
        added = report(settings, "qwen-native/e3.json")
        if added and added["status"] == "completed":
            times = added["timings"]["total_ms"]
            rows.append({"方法": "Qwen-TV（模型已加载）", "中位耗时 ms": times["p50_ms"], "P95 ms": times["p95_ms"],
                         "已知正例并集覆盖": added["union_recall"], "精排已知正例覆盖": added["shortlist_recall"]})
            _download(settings, "qwen-native/" + added["per_query_file"], "下载 Qwen 端到端计时")
        st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
        st.caption(f"{e3['actual_gallery_size']} 张试点图库 · {e3['sample_count']} 条查询 · 真实 HNSW 召回")
        _download(settings,e3["per_query_file"],"下载 E3 逐查询计时")
    if domain == "primary":
        history = report(settings, "qwen.json")
        if not qwen and history and history["status"] == "blocked":
            st.info("冻结主报告记录的 Qwen 精排处于阻塞状态。")
        queue_dir = ("qwen-native/human-review" if qwen and report(settings, "qwen-native/human-review/status.json")
                     else "human-review")
        review = report(settings, f"{queue_dir}/status.json")
        if review and review["status"] == "pending":
            st.info(f"人工盲审待提交 · {review['queries']} 条 · {review['primary_pairs']} 项初评。")
            _download(settings, f"{queue_dir}/queue.csv", "下载当前 Phase 5 盲审队列")
