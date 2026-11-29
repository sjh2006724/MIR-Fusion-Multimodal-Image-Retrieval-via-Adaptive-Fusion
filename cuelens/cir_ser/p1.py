"""Run the small SER research matrix and seal the development decision."""

from collections import Counter
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
from filelock import FileLock

from config import Settings
from cuelens.cir.dataset import file_hash, object_hash
from cuelens.cir.metrics import paired
from cuelens.cir_dual.protocol import output as dual_output
from cuelens.cir_dual.rank import Config, calibrated
from cuelens.cir_dual.study import interval, metrics
from evaluation.runs import atomic_json
from utils.cache import read_json
from .evidence import BASE, FASHION, FULL, POSITIVE, QWEN, evidence_for, load_frozen, order, output, positions
from .parse import parse
from .ranking import Policy, rerank, simple

Q = "SER-Q"
F = "SER-F"
SIMPLE = "Same applied pool + simple fusion"
PROPOSED = "Same proposed pool + simple fusion"
POOL = "Same proposed pool + CSM ordering"
Q_FIXED = "Fixed CSM Top-100 + simple Qwen fusion"
FSIMPLE = "Fixed CSM Top-100 + simple Fashion fusion"
ANCHORS = ("dress-val-1115", "dress-val-1040", "dress-val-1977", "shirt-val-0093", "toptee-val-1324")
STRICT = Policy("local", .65, 1.10, .25)
MID = Policy("local", .35, .70, .50)
PROFILES = {
    "local-conservative": STRICT,
    "local-moderate": MID,
    "local-moderate-one": replace(MID, challengers=1, aux_top=5),
    "local-moderate-k300": replace(MID, budget=300),
    "rescue-conservative": replace(STRICT, mode="rescue"),
    "rescue-moderate": replace(MID, mode="rescue"),
    "rescue-moderate-aggregate": replace(MID, mode="rescue", interval_min=.8),
    "rescue-moderate-share10": replace(MID, mode="rescue", interval_min=.8, share=.1),
}


def distribution(values):
    return {"p50":float(np.median(values)), "p95":float(np.percentile(values,95)),
            "mean":float(np.mean(values)), "max":float(np.max(values))}


def partition(pool, base):
    return np.concatenate((pool, base[~np.isin(base, pool)]))


def subset(result, ids, target, pool):
    index = int(np.flatnonzero(result == target)[0])
    return {"target_rank":index+1,"target_in_pool":bool(target in pool),"pool_size":len(pool),
            "top10":ids[result[:10]].tolist()}


def evaluate(ready, role, profiles, reliable, old_cfg, old_rows=None, audit_profiles=()):
    rows = {name: [] for name in profiles}
    for query in ready.queries[role]:
        parsed = parse(query, reliable)
        ids, _, base, bz, evidence, attrs = evidence_for(ready, query, role, reliable, parsed)
        qraw = evidence[FULL]
        az = calibrated(qraw, base)
        aux = order(qraw, ids, base)
        qmix = simple(ids, base, bz, az, base[:100])
        fashion_raw = evidence[POSITIVE] if any(c["supported"] for c in parsed["conditions"]) else None
        fz = calibrated(fashion_raw, base) if fashion_raw is not None else None
        fmix = simple(ids, base, bz, fz, base[:100]) if fz is not None else base
        f_aux = order(fashion_raw, ids, base) if fashion_raw is not None else None
        fallback_f, _ = rerank(ids, base, bz, fz, f_aux, STRICT, enabled=False)
        prior = old_rows[query.id]["methods"] if old_rows is not None else None
        if prior is None:
            _, old, _, _ = ready.variants(query, role, *old_cfg)
        label = ready.labels[role][query.id]
        target = int(np.flatnonzero(ids == label)[0])
        baseline = {name:subset(array, ids, target, base[:100]) for name, array in
                    ((BASE,base),(F,fallback_f),(Q_FIXED,qmix),(FSIMPLE,fmix))}
        for method in (FASHION,QWEN):
            baseline[method] = prior[method] if prior is not None else subset(old[method].order, ids, target, old[method].pool)
        for name, profile in profiles.items():
            result, raw = rerank(ids, base, bz, az, aux, profile)
            proposed = raw["pool"]
            applied = proposed if raw["changed"] else base[:profile.budget]
            tick = perf_counter()
            match = simple(ids, base, bz, az, applied)
            simple_ms = (perf_counter() - tick) * 1000
            same_proposed = match if np.array_equal(applied, proposed) else simple(ids, base, bz, az, proposed)
            if not raw["changed"] and not np.array_equal(result, base):
                raise ValueError("SER fallback is not exact")
            methods = {**baseline, **{m:subset(array, ids, target, pool) for m, array, pool in (
                 (Q,result,applied),(SIMPLE,match,applied),(PROPOSED,same_proposed,proposed),
                 (POOL,partition(proposed, base),proposed))}}
            row = {"id":query.id,"category":query.category, "methods":methods,"triggered":raw["changed"],
                   "moves":raw["moves"],"comparisons":raw["comparisons"],"replaced":raw["replaced"],
                   "time_ms":{**raw["time_ms"],"simple_applied":simple_ms},
                   "effective_pool_replacements":len(raw["replaced"]) if raw["changed"] else 0}
            if name in audit_profiles:
                row.update(reference=query.reference_id,reference_path=str(ready.data.path(query.reference_id)),
                           official_target=label,target_path=str(ready.data.path(label)),edit=query.edit, parse=parsed,
                           fashion_support_ids=list(attrs),aux_target_rank=int(positions(aux,len(ids))[target]),
                           target_in_proposed_pool=bool(target in proposed),target_in_applied_pool=bool(target in applied),
                           base_target_score=float(bz[target]),aux_target_score=float(az[target]),
                           proposal_ranks={"base":list(ids[base[:10]]),"auxiliary":list(ids[aux[:10]])},
                           gate_log=raw["log"],aux_top5_gap=raw["aux_top5_gap"],
                           no_target_promotion_reason=(
                               "target_promoted" if any(m["image"]==label for m in raw["moves"])
                               else "target_outside_pool" if target not in proposed else
                               "target_did_not_pass_pair_gates" if any(g["candidate"]==label for g in raw["log"]) else
                               "target_not_a_qualified_challenger"))
            rows[name].append(row)
    return rows


def behavior(rows):
    result = {}
    for k in (1,5,10,50):
        before = [r["methods"][BASE]["target_rank"] for r in rows]
        after = [r["methods"][Q]["target_rank"] for r in rows]
        hit = sum(b <= k for b in before)
        keep = sum(b <= k and a <= k for b,a in zip(before,after,strict=True))
        result[str(k)] = {"baseline_hits":hit,"ser_hits":sum(a<=k for a in after),"retained":keep,
                          "gained":sum(a<=k<b for b,a in zip(before,after,strict=True)),
                          "lost":hit-keep,"retention":keep/hit if hit else None}
    active = [r for r in rows if r["triggered"]]
    previously_outside = [r for r in rows if r["methods"][BASE]["target_rank"]>100]
    moves = [move for r in rows for move in r["moves"]]
    return {"by_k":result,"queries":len(rows),"triggered":len(active),"trigger_rate":len(active)/len(rows),
            "promotions":len(moves),"local_promotions":sum(m["stage"]=="local" for m in moves),
            "rescue_promotions":sum(m["stage"]=="rescue" for m in moves),"moves_mean":len(moves)/len(rows),
            "mean_positions_per_promotion":float(np.mean([m["from"]-m["to"] for m in moves])) if moves else 0,
            "outside100_in_proposed":sum(r["methods"][PROPOSED]["target_in_pool"] for r in previously_outside),
            "outside100_in_effective":sum(r["methods"][Q]["target_in_pool"] for r in previously_outside),
            "outside100_final_top10":sum(r["methods"][Q]["target_rank"]<=10 for r in previously_outside),
            "outside100_final_top50":sum(r["methods"][Q]["target_rank"]<=50 for r in previously_outside),
            "proposed_candidate_replacements":sum(len(r["replaced"]) for r in rows),
            "applied_candidate_replacements":sum(r["effective_pool_replacements"] for r in rows)}


def summarize(rows):
    variants = {name:metrics(rows,name) for name in rows[0]["methods"]}
    pairs = [paired(rows,Q,against) for against in (BASE,Q_FIXED,SIMPLE,PROPOSED,POOL)]
    pairs.append(paired(rows,F,BASE))
    pairs.append(paired(rows,F,FSIMPLE))
    for pair in pairs:
        if pair["left"] in (F,Q) and pair["right"] == BASE:
            pair["bonferroni97_5_M"] = interval(rows,pair["left"],BASE)
    return {"metrics":variants,"paired":pairs,"behavior":behavior(rows),
            "efficiency":{**{key:distribution([r["time_ms"][key] for r in rows])
                              for key in rows[0]["time_ms"]},
                          "net_over_simple_ms":distribution([r["time_ms"]["total"]-r["time_ms"]["simple_applied"] for r in rows]),
                          "candidate_pair_comparisons":distribution([r["comparisons"] for r in rows])}}


def can_promote(report):
    m = report["metrics"]
    return (all(m[Q]["M"] > m[name]["M"] + 1e-10 for name in (BASE,Q_FIXED,SIMPLE))
            and all(m[Q][metric] + 1e-10 >= m[BASE][metric] for metric in ("r1","r5","r10"))
            and report["behavior"]["by_k"]["10"]["retention"] >= .98)


def cases_for(rows):
    groups = {kind:[] for kind in ("gain_top10","outside100_to50","protected_vs_simple","lost_top10","gain_top1","lost_top1")}
    for row in rows:
        methods = row["methods"]
        before, after, fused = (methods[m]["target_rank"] for m in (BASE,Q,SIMPLE))
        if after <= 10 < before:
            groups["gain_top10"].append((before-after,row))
        if before > 100 and after <= 50:
            groups["outside100_to50"].append((before-after,row))
        if before <= 10 and after <= 10 < fused:
            groups["protected_vs_simple"].append((fused-after,row))
        if before <= 10 < after:
            groups["lost_top10"].append((after-before,row))
        if after == 1 < before:
            groups["gain_top1"].append((before-after,row))
        if before == 1 < after:
            groups["lost_top1"].append((after-before,row))
    return {k:{"total":len(group), "examples":[r for _,r in sorted(group,key=lambda tup:(-tup[0],tup[1]["id"]))[:3]]}
            for k,group in groups.items()}


def main(settings):
    root = output(settings)
    gate = read_json(root / "p0-evidence-diagnostics.json")
    if not gate["gates"][Q]["proceed_with_bounded_P1"]:
        raise ValueError("P0 did not authorize SER-Q experiments")
    if gate["gates"][F]["proceed_with_bounded_P1"]:
        raise ValueError("This experiment manifest has only a Qwen P1 matrix")
    started = perf_counter()
    with FileLock(str(root/"run.lock"),timeout=0):
        ready, prior = load_frozen(settings)
        reliable = tuple(gate["allowed_absolute_families"])
        old_cfg = [Config(**prior["methods"][name]["config"]) for name in (FASHION,QWEN)]
        previous_rows = {r["id"]:r for r in read_json(dual_output(settings)/"evaluation-rows.json")}
        design = {"profiles":{name:asdict(v) for name,v in PROFILES.items()},
                  "gate":"On both dev and historical check, M above CSMCIR and both simple controls; R1/R5/R10 no reduction; Top-10 retention >= 98%.",
                  "comparisons":"Two primary comparisons vs CSMCIR. Category-stratified paired bootstrap; Bonferroni 97.5% CI for M.",
                  "ser_f":"Stopped at P0; shared ranker available, reference fallback evaluated; no sweep.",
                  "roles":{"dev":90,"check":75,"historical":330},
                  "parent_frozen_sha256":gate["frozen_parent_sha256"],
                  "p0_evidence_sha256":file_hash(root/"p0-evidence-diagnostics.json"),
                  "input_split_sha256":object_hash(ready.split),"max_profiles":8,
                  "threshold_rule":"Conservative and moderate tiers use the P0 development pair bands.",
                  "new_model_encodings":0,"human_judgments":0}
        atomic_json(root/"experiment-design.json",design)
        dev = {name:summarize(rows) for name,rows in evaluate(ready,"dev",PROFILES,reliable,old_cfg).items()}
        def key(name):
            scores = dev[name]["metrics"]
            return (scores[Q]["M"],scores[Q]["r10"],scores[Q]["r1"],
                    -dev[name]["behavior"]["by_k"]["10"]["lost"],-dev[name]["behavior"]["promotions"])
        local = max((n for n in dev if n.startswith("local")),key=key)
        rescue = max((n for n in dev if n.startswith("rescue")),key=key)
        winner = max((local,rescue),key=key)
        picked = {n:PROFILES[n] for n in (local,rescue)}
        # Historical check confirms one development-selected winner; it never selects a substitute.
        check = {name:summarize(rows) for name,rows in evaluate(ready,"check",picked,reliable,old_cfg).items()}
        passed = can_promote(dev[winner]) and can_promote(check[winner])
        frozen = {"selection":"dev only","selected_research_profile":winner,"selected_local":local,"selected_rescue":rescue,
                  "profiles":{n:asdict(prof) for n,prof in picked.items()},
                  "adoption":{"SER-F":False,"SER-Q":bool(passed)},"independent_holdout_authorized":bool(passed),
                  "decision":{"dev_passed":bool(can_promote(dev[winner])), "check_passed":bool(can_promote(check[winner]))},
                  "experiment_design_sha256":file_hash(root/"experiment-design.json")}
        atomic_json(root/"ser-frozen.json",frozen)
        history = evaluate(ready,"test",picked,reliable,old_cfg,previous_rows,audit_profiles=picked)
        atomic_json(root/"p1-metrics.json",{"dev":dev,"check":check,
                                          "historical":{name:summarize(rows) for name,rows in history.items()}})
        atomic_json(root/"p1-rows.json",history[winner])
        atomic_json(root/"p1-rescue-rows.json",history[rescue])
        atomic_json(root/"p1-cases.json",{
            "source":"Previously analyzed historical 330. Deterministic selection by rank movement then ID.",
            "groups":cases_for(history[winner]),
            "rescue_groups":cases_for(history[rescue]),
            "earlier_diagnostic_anchors":[r for r in history[winner] if r["id"] in ANCHORS],
            "rescue_diagnostic_anchors":[r for r in history[rescue] if r["id"] in ANCHORS]})
        atomic_json(root/"p1-efficiency.json",{"device":"CPU, cached evidence and order inputs; no encoding or dot product timing",
                     "development":{name:r["efficiency"] for name,r in dev.items()},
                     "historical":{name:summarize(rows)["efficiency"] for name,rows in history.items()},
                     "online":"Only enter the live timing gate after development qualification.",
                     "total_wall_seconds":perf_counter()-started})
        print(frozen, flush=True)
        for role, data in (("dev",dev[winner]),("check",check[winner]),("historical",summarize(history[winner]))):
            print(role, {k:v["M"] for k,v in data["metrics"].items()},data["behavior"],flush=True)


if __name__ == "__main__":
    main(Settings.from_env())
