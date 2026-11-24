"""Aggregate offline support and model evidence by high-dimensional community."""

from collections import Counter, defaultdict

from evaluation.runs import duration_stats


def evidence_groups(rows):
    groups = defaultdict(lambda: {"queries": set(), "evidence": Counter(), "kinds": defaultdict(Counter),
                                  "ranks": [], "times": []})
    for row in rows:
        result = row["result"]
        trace = result["trace"]
        touched = set()
        for item in trace["evidence_candidates"]:
            community = item["community_id"]
            if community is None:
                continue
            key = (community, trace["applied_action"])
            g = groups[key]
            g["queries"].add(row["id"])
            touched.add(key)
            if item["base_rank"] is not None:
                g["ranks"].append(item["base_rank"] - item["rank"])
            for signal in item["evidence"]:
                g["evidence"][signal["state"]] += 1
                g["kinds"][signal["kind"]][signal["state"]] += 1
        for key in touched:
            groups[key]["times"].append(result["timing"]["total_ms"] - result["timing"].get("ground_model_loading_ms", 0))
    return [{"community_id": community, "action": action, "query_support": len(g["queries"]),
             "model_evidence_states": dict(g["evidence"]), "model_evidence_by_kind": dict(g["kinds"]),
             "rank_delta_mean": sum(g["ranks"]) / len(g["ranks"]) if g["ranks"] else None,
             "warm_timing": duration_stats(g["times"])} for (community, action), g in sorted(groups.items())]


def paired_groups(rows, action_names):
    groups = defaultdict(list)
    for row in rows:
        if row["target_community"] is not None:
            groups[row["target_community"]].append(row)
    return [{"community_id": community, "query_support": len(rows),
             "actions": {a: {"r10": sum(0 < row["actions"][a]["rank"] <= 10 for row in rows) / len(rows),
                             "wins_vs_fast": sum(0 < row["actions"][a]["rank"] <= 10
                                                 and not 0 < row["actions"]["F"]["rank"] <= 10 for row in rows),
                             "warm_timing": duration_stats([row["actions"][a]["cost_ms"] for row in rows])}
                         for a in action_names}} for community, rows in sorted(groups.items())]
