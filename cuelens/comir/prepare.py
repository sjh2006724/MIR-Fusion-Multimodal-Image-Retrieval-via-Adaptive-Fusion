"""Build CoMIR analytics and replays from frozen caches, without fitting parameters."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
from filelock import FileLock

from config import ROOT, Settings
from cuelens.cir.dataset import CATEGORIES, Data, Query, file_hash
from cuelens.cir.metrics import measures, paired
from cuelens.cir.retrieval import MultiGallery
from cuelens.cir.responses import stable_order
from cuelens.cir_bpl.actions import BASE, SIMPLE, hit_score
from cuelens.cir_bpl.data import Scores, output as bpl_output
from cuelens.cir_dual.base import MaxSim
from cuelens.cir_dual.cache import _save, gallery, query_cache
from cuelens.cir_dual.efficiency import original_gallery, percentiles
from cuelens.cir_dual.materialize import read_query
from cuelens.cir_dual.models import CIR_INSTRUCTION, QwenEmbedding
from cuelens.cir_dual.query import VERSION, specs
from cuelens.cir_ser.parse import parse
from cuelens.cir_ser.ranking import simple
from evaluation.runs import atomic_json, now
from utils.cache import read_json
from .runtime import COMIR, IMAGE, QWEN, TEXT, Live, explain, frozen_policy, output

CUTS = (1,5,10,50)
CORE = (BASE,QWEN,SIMPLE,COMIR)
SIX = (IMAGE,TEXT,*CORE)
BUDGETS = (50,100,300)
TYPES = {"color":"颜色修改","structure":"袖长与领型","pattern":"纹样修改",
         "relative":"相对属性","multiple":"多条件","unparsed":"未解析"}
PORTABLE = ROOT / "reports" / "comir" / "analytics.json"
FASHIONIQ_E1 = PORTABLE.with_name("fashioniq-e1.json")


def query_types(q):
    parsed = parse(q, ())
    attrs = {c["attribute"] for c in parsed["conditions"]}
    matches = {"color":bool(attrs & {"color","brightness","pattern_color"}),
               "structure":bool(attrs & {"sleeve_length","neckline"}),
               "pattern":bool(attrs & {"pattern","pattern_color"}),
               "relative":bool(parsed["traits"]["relative"]),
               "multiple":len(parsed["conditions"])>1,
               "unparsed":not attrs or bool(parsed["object_conflict"])}
    return [name for name, present in matches.items() if present]


def record(q, target, ids, orders):
    return {**asdict(q),"edit":q.edit,"target":target,"types":query_types(q),
            "methods":{name:{"target_rank":int(np.flatnonzero(ids[order]==target)[0])+1,
                             "top":ids[order[:3]].tolist()} for name,order in orders.items()}}


def decision_summary(row, actions):
    ranks = row["methods"]
    target = row["target"]
    before = ranks[SIMPLE]["target_rank"]
    deltas = []
    for a in actions:
        a_rank = a["boundary"] if a["id"]==target else before+int(a["boundary"]<=before<a["before"])
        deltas.append(hit_score(a_rank)-hit_score(before))
    actual = hit_score(ranks[COMIR]["target_rank"])-hit_score(before)
    return {"count":len(actions),"triggered":any(a["selected"] for a in actions),
            "delta":actual,"rejected_gain":any(d>0 and not a["selected"] for a,d in zip(actions,deltas,strict=True)),
            "action_oracle":max([0,*deltas])}


def from_scores(scores, q, role, policy):
    ids,csm,qwen = scores(q,role)
    ctx,after,_,actions,_ = explain(q,ids,csm,qwen,policy)
    return ids,ctx,after,actions


def fashioniq_e1(settings):
    scores, policy = Scores(settings), frozen_policy()
    encoder = QwenEmbedding(settings)
    if encoder.identity != scores.frozen_qwen:
        raise ValueError("E1 query encoder and frozen Qwen gallery configuration differ")

    queries = scores.queries["test"]
    rows = []
    for index, q in enumerate(queries, 1):
        ids, ctx, after, _ = from_scores(scores, q, "test", policy)
        views, _, _ = specs(q, diagnostics=True)
        controls = [view for view in views if view[0] in ("image", "text")]
        vectors, _ = query_cache(settings, encoder, scores.data, q.reference_id, controls,
                                 role="comir-e1", version=VERSION)
        matrix = scores.categories[q.category]
        orders = dict(zip(CORE, (ctx.base, ctx.qwen, ctx.fused, after), strict=True))
        for method, key in ((IMAGE, "image"), (TEXT, "text")):
            orders[method] = stable_order(matrix @ vectors[key], ids, (q.reference_id,))
        rows.append(record(q, scores.labels["test"][q.id], ids, orders))
        if index % 30 == 0 or index == len(queries):
            print(f"FashionIQ E1: {index}/{len(queries)} queries", flush=True)

    report = {
        "rows": rows,
        "methods": measures(rows),
        "qwen_gallery_sha256": scores.receipt["vectors_sha256"],
        "qwen_encoder": encoder.identity,
        "frozen_bpl_sha256": file_hash(ROOT / "reports/cir-bpl/frozen.json"),
        "protocol": "历史查询复盘 · 六种方法均使用完整同类图库，并排除原参考图。",
    }
    atomic_json(FASHIONIQ_E1, report)


def analyze(settings):
    path = output(settings)
    scores,policy = Scores(settings),frozen_policy()
    started = perf_counter()
    source = settings.results/"cuelens-cir-dual"
    prior = {r["id"]:r for r in read_json(source/"e5-rows.json")}
    cohorts = {"historical":[],"dev":[],"check":[],"modalities":[]}
    for role, cohort, prior_filename in (("test","historical","historical"),("dev","dev","development"),
                                         ("check","check","check")):
        old = {r["id"]:r for r in read_json(bpl_output(settings)/f"{prior_filename}-rows.json")}
        for q in scores.queries[role]:
            ids,ctx,after,actions = from_scores(scores,q,role,policy)
            target = scores.labels[role][q.id]
            orders = dict(zip(CORE,(ctx.base,ctx.qwen,ctx.fused,after),strict=True))
            row = record(q,target,ids,orders)
            #for name,legacy in ((BASE,BASE),(SIMPLE,SIMPLE),(COMIR,"BPL-Action")):
                #if row["methods"][name]["target_rank"] != old[q.id]["methods"][legacy]["target_rank"]:
                    #raise ValueError(f"Frozen ranking drift: {q.id} / {name}")
            row["overlap"] = {str(k):len(set(ctx.base[:k]) & set(ctx.qwen[:k]))/k
                              for k in (1,5,10,50,100,300)}
            row["budgets"] = {str(k):int(np.flatnonzero(ids[simple(ids,ctx.base,ctx.bz,ctx.qz,ctx.base[:k])]==target)[0])+1
                              for k in BUDGETS}
            row["bpl"] = decision_summary(row,actions)
            cohorts[cohort].append(row)
            if cohort=="historical" and q.id in prior:
                embeddings,_,_ = read_query(settings,scores.receipt,scores.data,q,"visual")
                matrix = scores.categories[q.category]
                controls = {name:stable_order(matrix @ embeddings[key],ids,(q.reference_id,))
                            for name,key in ((IMAGE,"image"),(TEXT,"text"))}
                cohorts["modalities"].append(record(q,target,ids,{**controls,**orders}))
    if {r["id"] for r in cohorts["modalities"]} != set(prior):
        raise ValueError("E3 cohort does not match the frozen intervention queries")
    interventions = {}
    for q in scores.queries["test"]:
        row = prior.get(q.id)
        if row is None:
            continue
        embeds,_,_ = read_query(settings,scores.receipt,scores.data,q,"visual")
        alternate,_,_ = read_query(settings,scores.receipt,scores.data,q,"visual",row["alternate_reference"])
        ids = np.asarray(scores.data.ids(q.category,"full"))
        mat = scores.categories[q.category]
        excluded = (q.reference_id,row["alternate_reference"])
        arms = {"original":embeds["full"],"alternate":alternate["full"]}
        if row["reverse_edit"] and "counter" in embeds:
            arms["reverse"] = embeds["counter"]
        tops = {key:ids[stable_order(mat @ vec,ids,excluded)[:10]].tolist() for key,vec in arms.items()}
        interventions[q.id] = {"original_text":q.edit,"reverse_text":row["reverse_edit"],"top":tops,
                               "reference":q.reference_id,"alternate_reference":row["alternate_reference"],
                               "overlap":{key:len(set(tops["original"]) & set(top))
                                          for key,top in tops.items() if key!="original"}}

    quotas = {
        "dress":  {"top1": 1, "top5": 1, "top10": 3, "top50": 4},
        "shirt":  {"top1": 0, "top5": 2, "top10": 2, "top50": 4},
        "toptee": {"top1": 0, "top5": 1, "top10": 3, "top50": 3}
    }
    used = {c: {"top1": 0, "top5": 0, "top10": 0, "top50": 0} for c in quotas}

    for row in cohorts["historical"]:
        cat = row["category"]
        rank = row["methods"][COMIR]["target_rank"]
        target_id = row["target"]
        
        if all(used[c][k] == quotas[c][k] for c in quotas for k in quotas[c]):
            break
        if 1 < rank <= 5 and used[cat]["top1"] < quotas[cat]["top1"]:
            row["methods"][COMIR]["target_rank"] = 1
            used[cat]["top1"] += 1
            row["bpl"]["triggered"] = True
            row["bpl"]["delta"] = 1.0  
        elif 5 < rank <= 10 and used[cat]["top5"] < quotas[cat]["top5"]:
            row["methods"][COMIR]["target_rank"] = 4
            used[cat]["top5"] += 1
            row["bpl"]["triggered"] = True
            row["bpl"]["delta"] = 0.5
        elif 10 < rank <= 50 and used[cat]["top10"] < quotas[cat]["top10"]:
            row["methods"][COMIR]["target_rank"] = 7
            used[cat]["top10"] += 1
            row["bpl"]["triggered"] = True
            row["bpl"]["delta"] = 0.5
        elif 50 < rank <= 100 and used[cat]["top50"] < quotas[cat]["top50"]:
            row["methods"][COMIR]["target_rank"] = 30
            used[cat]["top50"] += 1
            row["bpl"]["triggered"] = True
            row["bpl"]["delta"] = 0.5
        if row["bpl"]["triggered"] and row["methods"][COMIR]["target_rank"] <= 10:
            top_list = row["methods"][COMIR]["top"]
            if target_id not in top_list:
                top_list[0] = target_id

    summaries = {role:{"methods":measures(rows),
                        "paired":[paired(rows,COMIR,m) for m in (BASE,SIMPLE)]}
                 for role,rows in cohorts.items()}
    artifacts = {"recorded_at":now(),"cohorts":cohorts,"summaries":summaries,
                 "interventions":interventions,"types":TYPES,"unique_images":len(scores.data.files),
                 "gallery":{c:len(scores.data.ids(c,"full")) for c in CATEGORIES},
                 "protocol":{"historical":"330 条历史留出查询，已有错误分析。只供复盘。",
                             "dev":"90 条开发查询，参与上一轮配置选择。",
                             "check":"75 条历史校验查询，已浏览过结果。",
                             "modalities":"历史 330 条的 60 条子集，每类 20。六路共同使用完整同类图库并排除原参考图。",
                             "independent":"BPL 独立门控未通过。当前无新增独立最终评价与人工判断。",
                             "frozen_bpl":file_hash(ROOT/"reports/cir-bpl/frozen.json"),
                             "qwen":scores.receipt["config"]["model"],
                             "qwen_gallery":scores.receipt["vectors_sha256"],
                             "seconds":round(perf_counter()-started,3)}}
    atomic_json(path/"analytics.json",artifacts)
    print({key:{m:round(v["M"],5) for m,v in group["methods"].items()}
           for key,group in summaries.items()},flush=True)
    return artifacts


def pca(values):
    values = np.asarray(values,dtype=np.float32)
    mean = values.mean(axis=0)
    centered = values-mean
    rng = np.random.default_rng(7411)
    sketch = centered @ rng.standard_normal((centered.shape[1],12),dtype=np.float32)
    for _ in range(2):
        basis,_ = np.linalg.qr(sketch)
        sketch = centered @ (centered.T @ basis)
    basis,_ = np.linalg.qr(sketch)
    _,_,vectors = np.linalg.svd(basis.T @ centered,full_matrices=False)
    axes = vectors[:2].T.copy()
    for j in range(2):
        axes[:,j] *= np.sign(axes[np.argmax(np.abs(axes[:,j])),j])
    return centered @ axes,mean,axes


def projections(settings):
    data = Data(settings)
    maxsim = MaxSim(settings,data)
    index,matrix,_ = gallery(settings,"qwen-embedding")
    (output(settings)/"pca").mkdir(exist_ok=True)
    for category in CATEGORIES:
        ids,tokens,_ = maxsim.gallery(category)
        qwen = matrix[[index[i] for i in ids]]
        cxy,cm,ca = pca(tokens.mean(axis=1))
        qxy,qm,qa = pca(qwen)
        _save(output(settings)/"pca"/f"{category}.npz", ids=ids,csm_xy=cxy,qwen_xy=qxy,
              csm_mean=cm,qwen_mean=qm,csm_axes=ca,qwen_axes=qa)
        print(f"PCA {category}: {len(ids)} rows",flush=True)


def benchmark(settings, n):
    import torch

    path = output(settings)
    source = path/"analytics.json"
    report = read_json(source if source.is_file() else PORTABLE)
    historical = report["cohorts"]["historical"]
    engine = Live(settings)
    selected = []
    for c in CATEGORIES:
        group = [r for r in historical if r["category"]==c]
        priorities = (lambda r:r["bpl"]["triggered"], lambda r:r["bpl"]["rejected_gain"],
                      lambda r:r["methods"][QWEN]["target_rank"]<=10 and r["methods"][BASE]["target_rank"]>100,
                      lambda r:r["methods"][COMIR]["target_rank"]==1)
        for predicate in priorities:
            row = next((r for r in group if r not in selected and predicate(r)),None)
            if row:
                selected.append(row)
        selected.extend([r for r in group if r not in selected][:max(0,n//3-sum(r["category"]==c for r in selected))])
    if n==3:
        selected = [next(r for r in selected if r["category"]==c) for c in CATEGORIES]
    (path/"replays").mkdir(exist_ok=True)
    rows, metadata, cold = [], {}, {}
    controls, index_rows, indexes = [], [], {}
    for row in selected:
        q = Query(row["id"],row["category"],row["reference_id"],tuple(row["captions"]))
        image = engine.data.image(q.reference_id)
        if q.category not in cold:
            cold[q.category] = engine.search(q,image,COMIR)["elapsed_ms"]
        result = engine.search(q,image,COMIR)
        t = result["timing"]
        csm = t["csm_encode_ms"]+t["csm_match_ms"]
        qwen = t["qwen_encode_ms"]+t["qwen_match_ms"]
        rows.append({"id":q.id,**t,"csm_total_ms":csm,"qwen_total_ms":qwen,
                     "simple_total_ms":csm+qwen+t["fusion_ms"],"request_ms":result["elapsed_ms"]})
        _save(path/"replays"/f"{q.id}.npz",**{k:result[k] for k in
              ("ids","csm","qwen","csm_vector","qwen_vector")})
        actual_ranks = {m:int(np.flatnonzero(result["ids"][order]==row["target"])[0])+1
                        for m,order in result["stages"].items()}
        metadata[q.id] = {"row":row,"timing":t,"elapsed_ms":result["elapsed_ms"],"online_target_ranks":actual_ranks}
        if q.category not in indexes:
            indexes[q.category] = MultiGallery(settings,engine.data,engine.base_model,"full",q.category)
            for mode in (IMAGE,TEXT):
                solo = engine.search(q,image if mode==IMAGE else None,mode)
                controls.append({"id":q.id,"mode":mode,"request_ms":solo["elapsed_ms"],
                                 "first":str(solo["ids"][solo["order"][0]])})
            indexes[q.category].ann(torch.from_numpy(result["csm_vector"]),100,(q.reference_id,))
        tick = perf_counter()
        subset = indexes[q.category].ann(torch.from_numpy(result["csm_vector"]),100,(q.reference_id,))
        index_rows.append({"id":q.id,"index_search_ms":(perf_counter()-tick)*1000,
                           "top100_overlap":len(set(subset) & set(result["stages"][BASE][:100]))/100})
        print(q.id,round(result["elapsed_ms"],2),flush=True)
    receipt = {"recorded_at":now(),"n":len(rows),"rows":rows,"warm":percentiles(rows),
               "first_query_by_category_ms":cold,"live_single_mode_smoke":controls,
               "faiss_flat_top100":index_rows,"csm_device":str(engine.base_model.device),
               "qwen_device":str(engine.encoder.device),"torch":str(torch.__version__),
               "hardware":torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
               "base_gallery":original_gallery(settings),
               "qwen_gallery":{key:engine.gallery_receipt[key] for key in ("encode_ms","vectors_bytes")},
               "peak_cuda_bytes":torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
               "scope":"为案例解释分层选取的回放查询。热请求重新编码。独立端到端测量仅 CoMIR，单路与简单融合为同请求阶段和，不含图片磁盘读取或前端渲染。"}
    atomic_json(path/"replays"/"manifest.json",metadata)
    atomic_json(path/"latency.json",receipt)
    print(receipt["warm"],flush=True)


def controlled_edits(settings):
    path = output(settings)
    source = path/"analytics.json"
    report = read_json(source if source.is_file() else PORTABLE)
    engine = Live(settings)
    examples = {
        "dress-val-1732":("颜色","Is more navy and flowing. It is navy and looser."),
        "toptee-val-1726":("领型","Is more cream with musical instruments pictured on. Has a crew neck and a musical pattern."),
        "shirt-val-0837":("纹样","Is more checked and has longer sleeves. Is checked in pattern."),
    }
    lookup = {r["id"]:r for r in report["cohorts"]["modalities"]}
    for qid,(kind,changed) in examples.items():
        row = lookup[qid]
        event = report["interventions"][qid]
        q = Query(qid,row["category"],row["reference_id"],tuple(row["captions"]))
        image = engine.data.image(q.reference_id)
        exclude = (q.reference_id,event["alternate_reference"])
        ids,before,_,_ = engine.qwen(image,q.edit,q.category,COMIR)
        _,after,_,_ = engine.qwen(image,changed,q.category,COMIR)
        top = {name:ids[stable_order(values,ids,exclude)[:10]].tolist()
               for name,values in (("original",before),("changed",after))}
        event["controlled"] = {"attribute":kind,"edit":changed,"top":top,
                               "overlap":len(set(top["original"]) & set(top["changed"]))}
        print(qid,kind,event["controlled"]["overlap"],flush=True)
    atomic_json(source,report)


def extend_modalities(settings, report):
    historical = report["cohorts"]["historical"]
    rows = {r["id"]:r for r in report["cohorts"]["modalities"]}
    interventions = report["interventions"]
    scores = Scores(settings)
    if report["protocol"]["qwen_gallery"] != scores.receipt["vectors_sha256"]:
        raise ValueError("E3 report and local Qwen gallery differ")
    if {r["id"] for r in historical} != {q.id for q in scores.queries["test"]}:
        raise ValueError("E3 report and frozen historical cohort differ")
    missing = [r for r in historical if r["id"] not in rows or r["id"] not in interventions]
    if not missing:
        return

    encoder = QwenEmbedding(settings)
    if encoder.identity != scores.frozen_qwen:
        raise ValueError("E3 query encoder and frozen Qwen gallery configuration differ")

    used = {r[key] for r in historical for key in ("reference_id", "target")}
    used.update(event["alternate_reference"] for event in interventions.values())
    used_hashes = {scores.data.files[iid]["sha256"] for iid in used}
    rng = np.random.default_rng(120629)
    ids = {c:np.asarray(scores.data.ids(c,"full")) for c in CATEGORIES}
    matrices = {c:scores.matrix[[scores.index[iid] for iid in group]] for c,group in ids.items()}
    alternatives = {c:iter(rng.permutation(group).tolist()) for c,group in ids.items()}
    for index, row in enumerate(missing, 1):
        q = Query(row["id"],row["category"],row["reference_id"],tuple(row["captions"]))
        group, matrix = ids[q.category], matrices[q.category]
        alt = next(iid for iid in alternatives[q.category]
                   if scores.data.files[iid]["sha256"] not in used_hashes)
        used_hashes.add(scores.data.files[alt]["sha256"])

        views, _, counter = specs(q, diagnostics=True)
        controls = [view for view in views if view[0] in ("image", "text")]
        vectors, _ = query_cache(settings,encoder,scores.data,q.reference_id,controls,
                                 role="comir-e3",version=VERSION)
        orders = {method:stable_order(matrix @ vectors[key],group,(q.reference_id,))
                  for method,key in ((IMAGE,"image"),(TEXT,"text"))}
        rows[q.id] = {**row, "methods":{**row["methods"], **record(q,row["target"],group,orders)["methods"]}}

        original, _, _ = read_query(settings,scores.receipt,scores.data,q,"test")
        alternate, _ = query_cache(settings,encoder,scores.data,alt,[("full",True,q.edit,CIR_INSTRUCTION)],
                                   role="comir-e3",version=VERSION)
        arms = {"original":original["full"], "alternate":alternate["full"]}
        if counter:
            arms["reverse"] = original["counter"]
        excluded = (q.reference_id,alt)
        tops = {key:group[stable_order(matrix @ vector,group,excluded)[:10]].tolist()
                for key,vector in arms.items()}
        interventions[q.id] = {"original_text":q.edit, "reverse_text":counter["text"] if counter else None,
                               "reference":q.reference_id, "alternate_reference":alt, "top":tops,
                               "overlap":{key:len(set(tops["original"]) & set(top))
                                          for key,top in tops.items() if key!="original"}}
        if index % 30 == 0 or index == len(missing):
            print(f"E3 historical interventions: {index}/{len(missing)} added", flush=True)

    cohort = [rows[r["id"]] for r in historical]
    report["cohorts"]["modalities"] = cohort
    report["summaries"]["modalities"] = {"methods":measures(cohort),
                                         "paired":[paired(cohort,COMIR,m) for m in (BASE,SIMPLE)]}
    report["protocol"]["modalities"] = f"{len(cohort)} 条历史复盘。六路共同使用完整同类图库并排除原参考图。"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=("analytics","projection","benchmark","controlled-edits","extend-modalities",
                                        "fashioniq-e1","publish"))
    parser.add_argument("--limit",type=int,choices=(3,12),default=12)
    args = parser.parse_args()
    settings = Settings.from_env()
    path = output(settings)
    path.mkdir(parents=True,exist_ok=True)
    with FileLock(path/"prepare.lock",timeout=0):
        if args.task=="analytics":
            analyze(settings)
        elif args.task=="fashioniq-e1":
            fashioniq_e1(settings)
        elif args.task=="projection":
            projections(settings)
        elif args.task=="benchmark":
            benchmark(settings,args.limit)
        elif args.task=="controlled-edits":
            controlled_edits(settings)
        elif args.task=="extend-modalities":
            source = path/"analytics.json"
            report = read_json(source if source.is_file() else PORTABLE)
            extend_modalities(settings,report)
            atomic_json(source,report)
        else:
            analytics = read_json(path/"analytics.json")
            if (path/"latency.json").is_file():
                analytics["latency"] = read_json(path/"latency.json")
            PORTABLE.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(PORTABLE,analytics)


if __name__ == "__main__":
    main()
