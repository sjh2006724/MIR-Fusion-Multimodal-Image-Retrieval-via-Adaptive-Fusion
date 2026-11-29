"""E5: paired input sensitivity, with the official target scored only for original input."""

from collections import Counter

import numpy as np

from config import Settings
from cuelens.cir.metrics import paired
from cuelens.cir.responses import stable_order
from evaluation.runs import atomic_json
from utils.cache import read_json
from .materialize import seal_for
from .protocol import output
from .query import reversed_query
from .rank import Config
from .study import BASE, FASHION, MAIN, QWEN, Evidence, metrics


def top(ids, order, exclude, n):
    return [str(ids[i]) for i in order if ids[i] not in exclude][:n]


def overlap(left, right):
    return len(set(left).intersection(right))


def visual(settings):
    seal_for(settings, "visual")
    out = output(settings)
    frozen = read_json(out / "frozen.json")
    configs = [Config(**frozen["methods"][name]["config"]) for name in (FASHION, QWEN)]
    evidence = Evidence(settings)
    rows = []
    for query in evidence.queries["visual"]:
        wrong = evidence.split["wrong_reference"][query.id]
        ids, original, plan, _ = evidence.variants(query, "visual", *configs)
        alternate_ids, replacement, _, _ = evidence.variants(query, "visual", *configs, alt=wrong)
        if not np.array_equal(ids, alternate_ids):
            raise ValueError("Paired input did not share the official gallery")
        changed = reversed_query(query, plan)
        direction = None
        if changed is not None:
            changed_ids, direction, _, _ = evidence.variants(changed, "visual", *configs)
            if not np.array_equal(ids, changed_ids):
                raise ValueError("Reverse query did not share the official gallery")
        jointly_exclude = (query.reference_id, wrong)
        _, _, _, _, qgallery, queries, _ = evidence.query(query, "visual")
        text_order = stable_order(qgallery @ queries["text"], ids, jointly_exclude)
        target = evidence.labels["visual"][query.id]
        target_row, = np.flatnonzero(ids == target)
        matched_controls = {}
        for view in ("full", "text", "image"):
            rank = stable_order(qgallery @ queries[view], ids, jointly_exclude)
            position, = np.flatnonzero(rank == target_row)
            matched_controls[f"Qwen · {view}"] = {"target_rank": int(position) + 1}
        result = {"id": query.id, "category": query.category, "edit": query.edit,
                  "reverse_edit": changed.edit if changed else None,
                  "reference": query.reference_id, "alternate_reference": wrong,
                  "target": target, "methods": {}, "same_qwen_gallery": matched_controls,
                  "text_control_top10": top(ids, text_order, (), 10)}
        for method in MAIN:
            order = original[method].order
            correct, = np.flatnonzero(order == target_row)
            first = top(ids, order, jointly_exclude, 10)
            second = top(ids, replacement[method].order, jointly_exclude, 10)
            third = top(ids, direction[method].order, jointly_exclude, 10) if direction else None
            result["methods"][method] = {
                "target_rank": int(correct) + 1, "original_top10": first,
                "alternate_top10": second, "reversed_top10": third,
                "shared_with_alternate": overlap(first, second), "shared_with_text": overlap(first, result["text_control_top10"]),
                "shared_with_reverse": overlap(first, third) if third is not None else None,
                "reference_relative_conditions": [condition for condition in original[method].detail.get("conditions", [])
                                                    if condition["operation"] in ("increase", "decrease")],
            }
        rows.append(result)
    aggregate = {}
    for method in MAIN:
        cases = [r["methods"][method] for r in rows]
        summary = {}
        for name in ("alternate", "text", "reverse"):
            values = [r["shared_with_" + name] for r in cases if r["shared_with_" + name] is not None]
            summary[name] = {"n": len(values), "mean_top10_shared": float(np.mean(values)) if values else None,
                             "count_by_overlap": dict(Counter(values))}
        aggregate[method] = {"original_retrieval": metrics(rows, method), "sensitivity": summary}
    control_rows = [{"category": r["category"], "methods": r["same_qwen_gallery"]} for r in rows]
    control = {name: metrics(control_rows, name) for name in control_rows[0]["methods"]}
    atomic_json(out / "e5-rows.json", rows)
    atomic_json(out / "e5.json", {"n": len(rows), "methods": aggregate,
                                "same_qwen_gallery": control,
                                "full_vs_text": paired(control_rows, "Qwen · full", "Qwen · text"),
                                "text_control": "Same Qwen encoder, instruction and full image gallery for full and text queries.",
                                "scope": "Original input uses the official target. Altered inputs and the text control are compared by Top-10 identity overlap."})
    print(f"E5: {len(rows)} paired reference cues; {sum(r['reverse_edit'] is not None for r in rows)} direction reversals.", flush=True)


if __name__ == "__main__":
    visual(Settings.from_env())
