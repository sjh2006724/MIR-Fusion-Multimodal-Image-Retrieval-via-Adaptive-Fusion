"""Replay selected holdout cases from frozen CIR caches without model inference."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from config import Settings
from cuelens.cir.dataset import file_hash
from cuelens.cir.responses import stable_order
from cuelens.cir_dual.acm import family, measure_rows
from cuelens.cir_dual.materialize import query_arms, seal_for
from cuelens.cir_dual.models import FashionSigLIP, QwenEmbedding
from cuelens.cir_dual.protocol import output
from cuelens.cir_dual.rank import Config, acm, calibrated, icr
from cuelens.cir_dual.study import BASE, FASHION, MAIN, QWEN, Evidence
from evaluation.runs import atomic_json
from utils.cache import read_json


WINDOW = 100
ANCHORS = (
    ("dress-val-0192", "ACM first E7 gain at R@10"),
    ("dress-val-1115", "Both frozen rerankers lose a boundary hit at R@10"),
    ("dress-val-1977", "ICR first E7 loss at R@10 with category/text conflict"),
    ("toptee-val-0232", "Both frozen rerankers promote the target from rank 2 to rank 1"),
    ("shirt-val-0093", "Largest rank improvement among the frozen ICR R@50 gains"),
    ("dress-val-1040", "Largest rank drop among the frozen ACM R@50 losses"),
    ("shirt-val-0837", "E5 reference swap and directional edit with a native counterfactual"),
)


def rank_positions(order, count):
    positions = np.zeros(count, dtype=np.int32)
    positions[order] = np.arange(1, len(order) + 1)
    return positions


def checked_ranks(ids, variants, record):
    ix = int(np.flatnonzero(ids == record["target"])[0])
    for name, result in variants.items():
        positions = rank_positions(result.order, len(ids))
        summary = record["methods"][name]
        if (int(positions[ix]) != summary["target_rank"]
                or bool(ix in result.pool) != summary["covered"]
                or len(result.pool) != summary["pool_size"]
                or ids[result.order[:10]].tolist() != summary["top10"]):
            raise ValueError(f"Published result differs from cached replay: {record['id']} / {name}")
    return ix


def describe_scores(result, matched, config, base, candidate_rows):
    positions = rank_positions(result.order, len(base))
    deltas = result.detail.get("residual")
    in_pool = {int(idx): offset for offset, idx in enumerate(result.pool)}
    median = None if matched is None else float(np.median(matched[result.pool]))
    if deltas is not None:
        np.testing.assert_allclose(deltas, np.clip(config.strength * (matched[result.pool] - median),
                                                  -config.bound, config.bound), atol=3e-7)
        np.testing.assert_allclose(result.scores[result.pool], base[result.pool] + deltas, atol=3e-7)
    return {idx: {
        "rank": int(positions[idx]),
        "in_pool": idx in in_pool,
        "match": float(matched[idx]) if matched is not None else None,
        "pool_match_median": median,
        "applied_residual": float(deltas[in_pool[idx]]) if idx in in_pool and deltas is not None else 0.,
        "stored_score": float(result.scores[idx]),
        "stored_score_scale": "raw MaxSim" if deltas is None else "calibrated MaxSim plus pool residual",
    } for idx in candidate_rows}


def explain(ready, query, record, label, fc, qc, visuals):
    ids, variants, plan, counter = ready.variants(query, "test", fc, qc)
    target = checked_ranks(ids, variants, record)
    _, raw_base, fgallery, fref, qgallery, vectors, _ = ready.query(query, "test")
    excluded = (query.reference_id,)
    base, fashion, qwen = (variants[name] for name in MAIN)
    source_positions = rank_positions(base.order, len(ids))
    base_z = calibrated(raw_base, base.order)
    q25, center, q75 = np.quantile(raw_base[base.order], (.25, .5, .75))
    signals = measure_rows(fgallery, fref, ready.space, plan, fc.style)
    fdetail = fashion.detail
    selected_conditions = {condition["id"]: attributes for condition, attributes in
                           zip(fdetail["conditions"], fdetail.get("evidence", ()), strict=True)}
    fmatched = fdetail["evidence"].mean(axis=0) if selected_conditions else None
    if selected_conditions and fc.beta and len({c["attribute"] for c in fdetail["conditions"]}) > 1:
        fmatched = (1 - fc.beta) * fmatched + fc.beta * fdetail["evidence"].min(axis=0)
    qdetail = qwen.detail
    qmatched = qc.eta * qdetail["full"] + (1 - qc.eta) * qdetail["condition"]
    if qc.full_only or "views" not in qc.permitted:
        qmatched = qdetail["full"]
    if not qc.full_only and "contrast" in qc.permitted and qdetail["contrast"] is not None:
        conditional = qdetail["condition"] if "views" in qc.permitted else qdetail["full"]
        qmatched = qc.eta * qdetail["full"] + (1 - qc.eta) * (
            (1 - qc.gamma) * conditional + qc.gamma * qdetail["contrast"])
    if not qc.permitted:
        qmatched = None

    expanded_f = acm(raw_base, ids, excluded, signals, replace(fc, expand=True))
    expanded_q = icr(raw_base, ids, excluded, qgallery, vectors, replace(qc, expand=True))
    candidate_rows = sorted({target, *map(int, base.pool), *map(int, expanded_f.pool), *map(int, expanded_q.pool)},
                            key=lambda idx: source_positions[idx])
    fscore = describe_scores(fashion, fmatched, fc, base_z, candidate_rows)
    qscore = describe_scores(qwen, qmatched, qc, base_z, candidate_rows)
    fexpanded = describe_scores(expanded_f, fmatched, fc, base_z, candidate_rows)
    qexpanded = describe_scores(expanded_q, qmatched, qc, base_z, candidate_rows)
    routes = {"CSMCIR": source_positions}
    order = fdetail.get("aux_order")
    if order is not None:
        routes["ACM prototype recall"] = rank_positions(order, len(ids))
    if expanded_q.detail["aux_orders"]:
        for name, route in zip(("ICR full", "ICR conditions"), expanded_q.detail["aux_orders"]):
            routes[name] = rank_positions(route, len(ids))
    qviews = qdetail["raw_cosines"]
    qz = {name: calibrated(values, base.order) for name, values in qviews.items()}
    for name, values in qviews.items():
        routes[f"Qwen view {name}"] = rank_positions(stable_order(values, ids, excluded), len(ids))
    if qdetail["contrast"] is not None:
        contrast_order = stable_order(qdetail["contrast"], ids, excluded)
        routes["Qwen diagnostic contrast"] = rank_positions(contrast_order, len(ids))
    f_raw = {condition["id"]: values for condition, values in signals}

    def trace_candidate(idx):
        return {
            "image_id": str(ids[idx]),
            "image_path": str(ready.data.path(str(ids[idx]))),
            "is_official_target": idx == target,
            "csmcir_rank": int(source_positions[idx]),
            "csmcir_maxsim": float(raw_base[idx]),
            "csmcir_calibrated": float(base_z[idx]),
            "route_ranks": {name: int(positions[idx]) for name, positions in routes.items()},
            FASHION: {**fscore[idx], "raw_attributes": {name: float(values[idx]) for name, values in f_raw.items()},
                      "active_calibrated_attributes": {name: float(values[idx]) for name, values in selected_conditions.items()},
                      "expanded_k100": fexpanded[idx]},
            QWEN: {**qscore[idx], "view_cosines": {name: float(values[idx]) for name, values in qviews.items()},
                   "view_calibrated": {name: float(values[idx]) for name, values in qz.items()},
                   "conditional_mean": float(qdetail["condition"][idx]),
                   "diagnostic_calibrated_contrast": (
                       None if qdetail["contrast"] is None else float(qdetail["contrast"][idx])),
                   "expanded_k100": qexpanded[idx]},
        }

    qspec, qplan, _ = query_arms(query, "test")
    input_views = [{"name": name, "use_reference": use_ref, "text": body, "instruction": instruction,
                    "active": name == "full" or (name.startswith("condition:") and "views" in qc.permitted)
                    or (name == "counter" and "contrast" in qc.permitted)}
                   for name, use_ref, body, instruction in qspec]
    f_conditions = [{**condition, "family": family(condition),
                     "prototype_available": condition["id"] in f_raw,
                     "active": condition["id"] in selected_conditions}
                    for condition in plan["conditions"]]
    ranks = {name: int(rank_positions(res.order, len(ids))[target]) for name, res in variants.items()}
    expansions = {}
    for name, res in ((FASHION, expanded_f), (QWEN, expanded_q)):
        expansions[name] = {
            "target_rank": int(rank_positions(res.order, len(ids))[target]),
            "target_in_pool": bool(target in res.pool),
            "added_image_ids": ids[res.pool[~np.isin(res.pool, base.pool)]].tolist(),
            "removed_image_ids": ids[base.pool[~np.isin(base.pool, res.pool)]].tolist(),
        }
    position_changes = {}
    for name in (FASHION, QWEN):
        final = rank_positions(variants[name].order, len(ids))
        before = source_positions[target]
        after = final[target]
        permitted = source_positions > 0
        passed = (source_positions < before) & (final > after) & permitted
        passed_by = (source_positions > before) & (final < after) & permitted
        position_changes[name] = {
            "target_passed_baseline_predecessors": ids[base.order[passed[base.order]]].tolist(),
            "target_passed_by_baseline_successors": ids[base.order[passed_by[base.order]]].tolist(),
        }
        if int(passed.sum() - passed_by.sum()) != before - after:
            raise ValueError(f"Rank movement decomposition does not balance: {query.id} / {name}")
    return {
        "id": query.id, "selection_reason": label, "category": query.category,
        "captions": list(query.captions), "edit": query.edit, "eligible_gallery": len(base.order),
        "reference": {"id": query.reference_id, "path": str(ready.data.path(query.reference_id))},
        "official_target": {"id": str(ids[target]), "path": str(ready.data.path(str(ids[target])))},
        "base_calibration": {"q25": float(q25), "median": float(center), "q75": float(q75)},
        "acm_conditions": f_conditions, "acm_unknown": plan["unknown"], "icr_unknown": qplan["unknown"],
        "qwen_specs": input_views, "generated_counterfactual": counter,
        "frozen_and_ablation_ranks": ranks,
        "frozen_pools": {name: ids[variants[name].pool].tolist() for name in MAIN},
        "expanded_pool_ablation": expansions,
        "rank_movement": position_changes,
        "top10": {name: ids[variants[name].order[:10]].tolist() for name in MAIN},
        "target": trace_candidate(target),
        "candidates": [trace_candidate(idx) for idx in candidate_rows],
        "e5_if_preselected": visuals.get(query.id),
        "checked_against_published_ranks_pools_and_top10": len(variants),
    }


def main(settings):
    root = output(settings)
    frozen_path = root / "frozen.json"
    frozen = read_json(frozen_path)
    if read_json(root / "e1.json")["frozen_sha256"] != file_hash(frozen_path):
        raise ValueError("E1 and frozen configuration differ")
    here = Path(__file__).resolve().parents[1] / "cuelens" / "cir_dual"
    for filename, digest in frozen["code_sha256"].items():
        if file_hash(here / filename) != digest:
            raise ValueError(f"Frozen source changed: {filename}")
    seal_for(settings, "test")
    ready = Evidence(settings)
    if frozen["gallery_sha256"] != {
        FashionSigLIP.name: ready.freceipt["vectors_sha256"], QwenEmbedding.name: ready.qreceipt["vectors_sha256"]
    }:
        raise ValueError("Frozen vector checksums differ from current gallery")
    fc, qc = (Config(**frozen["methods"][name]["config"]) for name in (FASHION, QWEN))
    records_path = root / "evaluation-rows.json"
    by_id = {row["id"]: row for row in read_json(records_path)}
    queries = {q.id: q for q in ready.queries["test"]}
    visuals_path = root / "e5-rows.json"
    visuals = {row["id"]: row for row in read_json(visuals_path)}
    over = []
    for row in by_id.values():
        if row["methods"][BASE]["target_rank"] <= WINDOW:
            continue
        query = queries[row["id"]]
        ids, scores, _, _, gallery, views, _ = ready.query(query, "test")
        ranking = icr(scores, ids, (query.reference_id,), gallery, views, replace(qc, expand=True))
        ix = int(np.flatnonzero(ids == row["target"])[0])
        if ix in ranking.pool:
            over.append({"id": query.id, "before": row["methods"][BASE]["target_rank"],
                         "after": int(rank_positions(ranking.order, len(ids))[ix])})
    count_e3 = read_json(root / "e3.json")["coverage"][str(WINDOW)][QWEN]["auxiliary_only"]
    if len(over) != count_e3:
        raise ValueError("ICR expansion only hits differ from E3")
    rescued = min(over, key=lambda item: (item["after"], item["id"]))
    to_trace = (*ANCHORS, (rescued["id"], "Best final rank among ICR's three K=100 coverage rescues"))
    if len({case_id for case_id, _ in to_trace}) != len(to_trace):
        raise ValueError("Identical query selected for separate trace slots")
    cases = []
    for case_id, why in to_trace:
        row = by_id[case_id]
        if row["target"] != ready.labels["test"][case_id]:
            raise ValueError(f"Official target mismatch: {case_id}")
        cases.append(explain(ready, queries[case_id], row, why, fc, qc, visuals))
    atomic_json(root / "case-trajectories.json", {
        "schema": 1, "scope": "Post-hoc replay of the frozen FashionIQ test split, cached inference only.",
        "frozen_sha256": file_hash(frozen_path), "evaluation_rows_sha256": file_hash(records_path),
        "e5_rows_sha256": file_hash(visuals_path), "gallery_sha256": frozen["gallery_sha256"],
        "config": {FASHION: asdict(fc), QWEN: asdict(qc)},
        "expanded_icr_k100_official_target_rescues": over, "cases": cases,
    })
    print(f"Replayed {len(cases)} cases and verified {sum(c['checked_against_published_ranks_pools_and_top10'] for c in cases)} published case-method records.")


if __name__ == "__main__":
    main(Settings.from_env())
