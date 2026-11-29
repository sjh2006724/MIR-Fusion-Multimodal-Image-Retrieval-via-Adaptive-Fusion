"""Assemble a compact, portable exhibit from finished SER experiment receipts."""

from config import Settings
from cuelens.cir.dataset import file_hash
from evaluation.runs import atomic_json
from utils.cache import read_json
from .evidence import AUXILIARIES, BASE, output
from .p1 import F, Q, SIMPLE


def build(settings):
    root = output(settings)
    reads = (
        "p0-branch-performance", "p0-complementarity", "p0-candidate-coverage",
        "p0-oracle", "p1-metrics", "p1-cases", "ser-frozen", "p1-efficiency",
    )
    raw = {name:read_json(root/f"{name}.json") for name in reads}
    frozen = raw["ser-frozen"]
    if file_hash(root / "experiment-design.json") != frozen["experiment_design_sha256"]:
        raise ValueError("The SER receipt and experiment design differ")
    p0 = {}
    for name in AUXILIARIES:
        p0[name] = {}
        for role in ("dev","check","test"):
            stats = raw["p0-branch-performance"][role][name]
            coverage = raw["p0-candidate-coverage"][role][name]
            p0[name][role] = {
                "metrics":{k:v for k,v in stats.items() if k != "target_ranks_by_query"},
                "oracle_delta_M":raw["p0-oracle"][role][name]["query_delta_M"],
                "hits10":raw["p0-complementarity"][role][name]["by_k"]["10"],
                "base_window":raw["p0-candidate-coverage"][role]["CSM windows"],
                "pools":{k:{x:v for x,v in values.items() if x != "unique_candidates_by_query"}
                          for k,values in coverage.items()},
            }
    p1 = {}
    for role, values in raw["p1-metrics"].items():
        p1[role] = {profile:{"metrics":r["metrics"],"behavior":r["behavior"],"paired":r["paired"]}
                    for profile,r in values.items()
                    if profile in (frozen["selected_local"], frozen["selected_rescue"])}
    full = raw["p1-cases"]
    chosen = []
    seen = set()
    for group_name, group in full["groups"].items():
        for row in group["examples"]:
            if row["id"] not in seen:
                seen.add(row["id"])
                chosen.append((group_name,row))
    for row in full["rescue_diagnostic_anchors"]:
        if row["target_in_proposed_pool"] and row["methods"][BASE]["target_rank"] > 100:
            chosen.append(("rescue_blocked",row))
    cases = [{
        "kind":kind,"id":r["id"],"category":r["category"],"edit":r["edit"],
        "reference":r["reference"],"target":r["official_target"],"aux_target_rank":r["aux_target_rank"],
        "target_in_proposed_pool":r["target_in_proposed_pool"],
        "methods":{name:r["methods"][name] for name in (BASE,Q,SIMPLE)},
        "moves":r["moves"],"failure_reason":r["no_target_promotion_reason"],
        "gates":[g for g in r["gate_log"] if g["candidate"]==r["official_target"]][:3],
    } for kind,r in chosen]
    atomic_json(root/"research.json",{"frozen":frozen,"p0":p0,"p1":p1,"cases":cases,
                 "case_counts":{name:group["total"] for name,group in full["groups"].items()},
                 "efficiency":raw["p1-efficiency"]["historical"],
                 "sources":{name:file_hash(root/f"{name}.json") for name in reads}})


if __name__ == "__main__":
    build(Settings.from_env())
