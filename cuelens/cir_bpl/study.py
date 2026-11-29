"""Train, select on development, check stability, and replay historical queries."""

from time import perf_counter

import numpy as np
from filelock import FileLock

from config import ROOT, Settings
from cuelens.cir.dataset import CATEGORIES, file_hash, object_hash
from cuelens.cir.metrics import paired
from cuelens.cir_dual.study import metrics
from evaluation.runs import atomic_json
from utils.cache import read_json
from .actions import BASE, SIMPLE, FEATURES, QUERY_FEATURES, acted_rank, hit_score
from .data import Scores, output
from .learn import (ACTION, LINEAR, PAIR, ROUTER, TYPES, C_VALUES, decide, examples, labels, matrix, other, train_model)
from .models import grouped_folds

SER = "SER-Q Local"
MODERATE = (.003,.18)
CONSERVATIVE = (.02,.10)
MAIN = (BASE,SIMPLE,SER,LINEAR,ROUTER,PAIR,ACTION)
DEV_PROFILES = {
    "basic":("basic",SIMPLE,"global20",*MODERATE),
    "context":("context",SIMPLE,"global20",*MODERATE),
    "full":("full",SIMPLE,"global20",*MODERATE),
    "balanced":("balanced",SIMPLE,"global20",*MODERATE),
    "full_csm_start":("full",BASE,"global20",*MODERATE),
    "full_pool10":("full",SIMPLE,"pool10",*MODERATE),
    "full_conservative":("full",SIMPLE,"global20",*CONSERVATIVE),
    "full_no_risk":("full",SIMPLE,"global20",MODERATE[0],1.),
}


def percentile(values):
    return {"p50":float(np.percentile(values,50)),"p95":float(np.percentile(values,95)),"mean":float(np.mean(values))}


def rank_at(ranking,target):
    return int(np.flatnonzero(ranking==target)[0])+1


def record(case, r):
    return {"id":case.qid,"category":case.ctx.query.category,
            "methods":{k:{"target_rank":v} for k,v in r.items()}}


def oof_rank(e, model, family):
    if family in ("linear","router"):
        return rank_at(other(e.ctx,model,family),e.target)
    result,_,_=decide(e.ctx,model,e.actions[SIMPLE,"global20"],SIMPLE,family,
                      .05 if family=="pair" else MODERATE[0],MODERATE[1])
    return rank_at(result,e.target)


def oof(train, groups):
    folds = grouped_folds([groups[e.qid] for e in train])
    results, choices, fit_times, models = {}, {}, {}, {}
    started = perf_counter()
    for family in TYPES:
        results[family],fit_times[family] = {}, {}
        for c in C_VALUES:
            predictions = np.zeros(len(train),dtype=int)
            fold_report = []
            for validation in folds:
                test = set(map(int,validation))
                part = [e for i,e in enumerate(train) if i not in test]
                tick = perf_counter()
                model = train_model(part,family,c)
                fit_ms = (perf_counter()-tick)*1000
                for i in validation:
                    predictions[i] = oof_rank(train[i],model,family)
                fold_report.append({"validation_query_ids":[train[i].qid for i in validation],
                                    "train_groups":len(set(groups[e.qid] for e in part)),"fit_ms":fit_ms,
                                    "training_prior_only":model.optimizer_iterations==0})
            rows = [record(e,{"model":int(r)}) for e,r in zip(train,predictions,strict=True)]
            results[family][str(c)] = {"metrics":metrics(rows,"model"),"folds":fold_report,
                            "target_rank_oof":{e.qid:int(r) for e,r in zip(train,predictions,strict=True)}}
        choice = max(C_VALUES,key=lambda c:(results[family][str(c)]["metrics"]["M"],
                       results[family][str(c)]["metrics"]["r10"],-c))
        choices[family] = choice
        tick = perf_counter()
        models[family] = train_model(train,family,choice)
        fit_times[family] = (perf_counter()-tick)*1000
    return models,choices,results,fit_times,perf_counter()-started


def replay_action(e,models,configuration,detail=False):
    family,start,route,u,r = configuration
    timings = {}
    actions = e.ctx.propose(start,route,timing=timings)
    before = e.starts[start]
    tick = perf_counter()
    order,choice,log = decide(e.ctx,models[family],actions,start,family,u,r)
    predict_ms = (perf_counter()-tick)*1000
    after = rank_at(order,e.target)
    actual = hit_score(after)-hit_score(before)
    if choice is not None and after != acted_rank(actions[choice],e.target,before):
        raise ValueError("Insertion differs from exact rank-simulation")
    entry = {"start":start,"route":route,"triggered":choice is not None,"actual_delta_from_start":actual,
             "num_actions":len(actions),**timings,"predict_decide_insert_ms":predict_ms}
    if detail:
        entry["actions"] = [
            {"image_id":str(e.ctx.ids[a.candidate]),"anchor_id":str(e.ctx.ids[a.anchor]),"boundary":a.boundary,
             "start_rank":a.position,"base_rank":int(e.ctx.br[a.candidate]),"qwen_rank":int(e.ctx.qr[a.candidate]),
             "features":dict(zip(FEATURES,a.features.tolist(),strict=True)),**p,
             "selected":i==choice,"target_rank_if_applied":acted_rank(a,e.target,before),
             "actual_delta_M":hit_score(acted_rank(a,e.target,before))-hit_score(before)}
            for i,(a,p) in enumerate(zip(actions,log,strict=True))]
    return after,entry


def retention(rows, reference, method=ACTION):
    answer={}
    for k in (1,5,10,50):
        b=np.asarray([r["methods"][reference]["target_rank"] for r in rows])
        a=np.asarray([r["methods"][method]["target_rank"] for r in rows])
        hit, keep = int((b<=k).sum()),int(((b<=k)&(a<=k)).sum())
        gained,lost=int(((b>k)&(a<=k)).sum()),int(((b<=k)&(a>k)).sum())
        answer[str(k)] = {"before":hit,"after":int((a<=k).sum()),"retained":keep,
                    "retention":keep/hit if hit else None,"gained":gained,"lost":lost,"net":gained-lost}
    return answer


def profile_stats(rows,name):
    applied=[r["profiles"][name] for r in rows if r["profiles"][name]["triggered"]]
    return {"actions":len(applied),"trigger_rate":len(applied)/len(rows),
            "positive":sum(x["actual_delta_from_start"]>0 for x in applied),
            "neutral":sum(x["actual_delta_from_start"]==0 for x in applied),
            "negative":sum(x["actual_delta_from_start"]<0 for x in applied),
            "mean_candidates":float(np.mean([r["profiles"][name]["num_actions"] for r in rows])),
            "retention_vs_simple":retention(rows,SIMPLE,name),
            "retention_vs_base":retention(rows,BASE,name)}


def evaluate(rows,models,profiles,ser,chosen=None,details=False):
    pass_rows=[]
    for e in rows:
        ranks={**e.starts,SER:ser[e.qid],LINEAR:rank_at(other(e.ctx,models["linear"],"linear"),e.target),
               ROUTER:rank_at(other(e.ctx,models["router"],"router"),e.target)}
        ranks[PAIR],_=replay_action(e,models,("pair",SIMPLE,"global20",.05,1.))
        logs={}
        for tag,cfg in profiles.items():
            ranks[tag], logs[tag] = replay_action(e,models,cfg,details and tag==chosen)
        row = record(e,ranks)
        row["profiles"] = logs
        if chosen is not None:
            row["methods"][ACTION] = row["methods"][chosen]
        if details:
            row.update({"reference":e.ctx.query.reference_id,"official_target":str(e.ctx.ids[e.target]),
                       "edit":e.ctx.query.edit,"qwen_target_rank":int(e.ctx.qr[e.target])})
        pass_rows.append(row)
    return pass_rows


def metrics_by(rows):
    return {method:metrics(rows,method) for method in rows[0]["methods"]}


def ser_research(settings):
    local = settings.results / "cuelens-cir-ser"
    path = local / "research.json"
    return read_json(path if path.is_file() else ROOT / "reports" / "cir-ser" / "research.json")


def ser_records(settings,role,items):
    local = settings.results / "cuelens-cir-ser" / "p1-rows.json"
    if role == "test" and local.is_file():
        return {row["id"]:row["methods"]["SER-Q"]["target_rank"] for row in read_json(local)}
    from cuelens.cir_ser.ranking import Policy, rerank
    frozen = ser_research(settings)["frozen"]
    cfg = Policy(**frozen["profiles"][frozen["selected_local"]])
    return {e.qid:rank_at(rerank(e.ctx.ids,e.ctx.base,e.ctx.bz,e.ctx.qz,e.ctx.qwen,cfg)[0],e.target) for e in items}


def adjusted_m(rows,left,right):
    rng=np.random.default_rng(120629)
    parts=[]
    for category in CATEGORIES:
        values=np.asarray([hit_score(r["methods"][left]["target_rank"])-hit_score(r["methods"][right]["target_rank"])
                           for r in rows if r["category"]==category])
        if len(values):
            parts.append(values[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1))
    return np.quantile(np.mean(parts,axis=0),[.05/6,1-.05/6]).tolist()


def claims(rows):
    report = metrics_by(rows)
    promotion = all(report[ACTION]["M"] > report[m]["M"] + 1e-9 for m in (BASE,SIMPLE,LINEAR))
    retained = min(retention(rows,m)["10"]["retention"] for m in (BASE,SIMPLE))
    movement = {m:retention(rows,m) for m in (BASE,SIMPLE)}
    improves_cuts = all(sum(b[str(k)]["net"] for k in (10,50))>0 for b in movement.values())
    head = min(report[ACTION][k]-report[m][k] for k in ("r1","r5") for m in (BASE,SIMPLE))
    return {"passed":bool(promotion and retained>=.98 and improves_cuts and head>=-.02),
            "above_base_simple_linear":bool(promotion),"minimum_retention10":retained,
            "positive_net_at_key_cuts":bool(improves_cuts),"worst_R1_R5_delta":head}


def cases(rows,chosen,scores):
    kinds={n:[] for n in ("recovered10","recovered50","protected_vs_simple","lost","rejected_beneficial")}
    for row in rows:
        r={m:row["methods"][m]["target_rank"] for m in (ACTION,BASE,SIMPLE)}
        p=row["profiles"][chosen]
        start=r[p["start"]]
        after=r[ACTION]
        if after<=10<start:
            kinds["recovered10"].append((start-after,row))
        if after<=50<start:
            kinds["recovered50"].append((start-after,row))
        if r[BASE]<=10<r[SIMPLE] and after<=10:
            kinds["protected_vs_simple"].append((r[SIMPLE]-after,row))
        if hit_score(after)<hit_score(start):
            kinds["lost"].append((after-start,row))
        if p["actions"] and any(a["actual_delta_M"]>max(p["actual_delta_from_start"],0) and not a["selected"] for a in p["actions"]):
            kinds["rejected_beneficial"].append((max(a["actual_delta_M"] for a in p["actions"]),row))
    return {name:{"total":len(candidates),"examples":[
              {**entry,"reference_path":str(scores.data.path(entry["reference"])),
                       "official_target_path":str(scores.data.path(entry["official_target"]))}
              for _,entry in sorted(candidates,key=lambda z:(-z[0],z[1]["id"]))[:3]]}
            for name,candidates in kinds.items()}


def main(settings):
    root = output(settings)
    audit = read_json(root/"training-audit.json")
    if not audit["gate"]["continue_minimal_training"]:
        raise ValueError("P2.0 does not support a supervised replay")
    with FileLock(str(root/"train.lock"),timeout=0):
        ready=Scores(settings)
        design={"training_groups":len(set(ready.groups.values())),"candidates":"CSMCIR Top-100 only",
                "starts":[BASE,SIMPLE],"threshold_tiers":{"moderate":MODERATE,"conservative":CONSERVATIVE},
                "profiles":DEV_PROFILES,"cv_folds":5,"l2_C":C_VALUES,"features":FEATURES,
                "router_features":QUERY_FEATURES,"max_actions":1,"manual_labels":0,
                "formal_gate":"Dev and historical check above CSMCIR, same-pool simple, linear; Top-10 retention >=98% vs base/simple; positive net over 10 and 50; R1/R5 drop <=2 pp.",
                "multiplicity":"Three historical diagnostic comparisons, two-sided Bonferroni 98.33% M confidence intervals.",
                "audit_sha256":file_hash(root/"training-audit.json"),"training_manifest_sha256":file_hash(root/"supervision-manifest.json")}
        atomic_json(root/"experiment-design.json",design)
        train=examples(ready,"train")
        models,c,cv,fit_times,cv_seconds=oof(train,ready.groups)
        atomic_json(root/"grouped-cv.json",{"selections":c,"models":cv,"duration_s":cv_seconds,
                "training_counts":{family: {str(label):int((matrix(train,family)[1]==label).sum())
                    for label in models[family].classes} for family in TYPES}})
        weights=root/"weights.json"
        atomic_json(weights,{"models":{name:model.dump() for name,model in models.items()},"C":c})
        print("Grouped CV complete",c,flush=True)
        dev=examples(ready,"dev")
        dev_rows=evaluate(dev,models,DEV_PROFILES,ser_records(settings,"dev",dev))
        m=metrics_by(dev_rows)
        variants=tuple(k for k in DEV_PROFILES if k!="full_no_risk")
        chosen=max(variants,key=lambda k:(m[k]["M"],m[k]["r10"],m[k]["r50"],-profile_stats(dev_rows,k)["actions"]))
        for row in dev_rows:
            row["methods"][ACTION]=row["methods"][chosen]
        check=examples(ready,"check")
        check_rows=evaluate(check,models,{chosen:DEV_PROFILES[chosen]},ser_records(settings,"check",check),chosen,details=True)
        development_detail=evaluate(dev,models,{chosen:DEV_PROFILES[chosen]},ser_records(settings,"dev",dev),chosen,details=True)
        gate={"dev":claims(dev_rows),"historical_check":claims(check_rows)}
        authorization=all(g["passed"] for g in gate.values())
        frozen={"selection":"train CV for regularization, dev for profile, historical check for stability",
                "chosen":chosen,"chosen_spec":DEV_PROFILES[chosen],"gate":gate,"independent_holdout_authorized":authorization,
                "weights_sha256":file_hash(weights),"design_sha256":file_hash(root/"experiment-design.json")}
        atomic_json(root/"frozen.json",frozen)
        print("Gate",frozen,flush=True)
        history=examples(ready,"test")
        hist_rows=evaluate(history,models,{chosen:DEV_PROFILES[chosen]},ser_records(settings,"test",history),chosen,details=True)
        roles={"dev":dev_rows,"check":check_rows,"historical":hist_rows}
        aggregate={role:metrics_by(rows) for role,rows in roles.items()}
        atomic_json(root/"e1-metrics.json",aggregate)
        atomic_json(root/"e2-ablation.json",{k:{"metrics":m[k],"action_behavior":profile_stats(dev_rows,k)} for k in DEV_PROFILES})
        atomic_json(root/"e3-boundaries.json",{role:{r:retention(rows,r) for r in (BASE,SIMPLE)} for role,rows in roles.items()})
        atomic_json(root/"e4-decisions.json",{role:profile_stats(rows,chosen) for role,rows in roles.items()})
        atomic_json(root/"e5-cases.json",{name:cases(rows,chosen,ready) for name,rows in
                    (("dev",development_detail),("check",check_rows),("historical",hist_rows))})
        atomic_json(root/"e6-paired.json",{role:[
                {**paired(rows,ACTION,m),"bonferroni98_33_M":adjusted_m(rows,ACTION,m)} for m in (BASE,SIMPLE,LINEAR)]
                for role,rows in roles.items()})
        atomic_json(root/"development-rows.json",development_detail)
        atomic_json(root/"check-rows.json",check_rows)
        atomic_json(root/"historical-rows.json",hist_rows)
        ser_receipt=ser_research(settings)
        ser_tally=ser_receipt["p1"]["historical"][ser_receipt["frozen"]["selected_local"]]["behavior"]
        timing={key:percentile([r["profiles"][chosen][key] for r in hist_rows])
                for key in ("action_generation_ms","feature_calculation_ms","predict_decide_insert_ms","num_actions")}
        timing["total_added_ms"]=percentile([sum(r["profiles"][chosen][key] for key in
            ("action_generation_ms","feature_calculation_ms","predict_decide_insert_ms")) for r in hist_rows])
        atomic_json(root/"efficiency.json",{"CPU_cached_historical_330":timing,"cv_fit_and_replay_s":cv_seconds,
                    "final_fit_ms":fit_times,"all_weights_bytes":weights.stat().st_size,
                    "selected_weight_count":sum(len(v) for v in models[DEV_PROFILES[chosen][0]].coef)+
                                            len(models[DEV_PROFILES[chosen][0]].bias),
                    "historical_ser_promotions":ser_tally["promotions"]})
        for role,stats in aggregate.items():
            print(role,{n:round(stats[n]["M"]*100,3) for n in MAIN},flush=True)
        print("Selected decision counts", {role:profile_stats(rows,chosen) for role,rows in roles.items()},flush=True)


if __name__=="__main__":
    main(Settings.from_env())
