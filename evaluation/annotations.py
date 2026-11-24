"""Shared validation for human CSV labels, including partial annotation batches."""

import csv
import json

from constraints.compiler import compile_query

STATES = ("SATISFIED", "VIOLATED", "UNKNOWN")


def constraint_descriptions(query):
    spec = compile_query(query)
    objects = {obj.id: obj.type for obj in spec.objects}
    descriptions = {obj.id: f"存在 {obj.type}" for obj in spec.objects}
    for obj in spec.objects:
        descriptions.update({f"{obj.id}:color:{color}": f"{obj.type}（{obj.id}）是 {color}" for color in obj.attributes})
    for relation in spec.relations:
        descriptions[relation.id] = (f"{objects[relation.subject]}（{relation.subject}） {relation.predicate} "
                                     f"{objects[relation.object]}（{relation.object}）")
    descriptions.update({exclusion.id: f"画面中没有 {exclusion.type}" for exclusion in spec.excludes})
    return descriptions


def read_judgments(stream, queries, allowed, *, allow_unmatched=False, existing=None):
    """Return a fresh merged map, preserving unfilled fields and rejecting conflicting labels."""
    reader = csv.DictReader(stream)
    required = {"query_id", "image_id", "grade", "constraint_states"}
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise ValueError("Missing annotation CSV columns")
    judgments = dict(existing or {})
    unmatched = 0
    descriptions = {}
    for record in reader:
        grade_text = (record.get("grade") or "").strip()
        state_text = (record.get("constraint_states") or "").strip()
        if not grade_text and not state_text:
            continue
        key = (record["query_id"], record["image_id"])
        if key not in allowed:
            if allow_unmatched:
                unmatched += 1
                continue
            raise ValueError(f"Judgment outside the frozen pool: {key}")
        query = queries[key[0]]
        if record.get("query") and record["query"] != query:
            raise ValueError(f"Query wording differs from the frozen pool: {key[0]}")
        if key[0] not in descriptions:
            descriptions[key[0]] = constraint_descriptions(query)
        grade = int(grade_text) if grade_text else None
        states = json.loads(state_text) if state_text else {}
        if ((grade is not None and grade not in range(3)) or not isinstance(states, dict)
                or set(states) - descriptions[key[0]].keys() or any(state not in STATES for state in states.values())):
            raise ValueError(f"Invalid grade or constraint states: {key}")
        if grade is None and not states:
            continue
        previous = judgments.get(key, {"grade": None, "states": {}, "notes": ""})
        if grade is not None and previous["grade"] is not None and grade != previous["grade"]:
            raise ValueError(f"Conflicting relevance grades: {key}")
        if any(field in previous["states"] and previous["states"][field] != state for field, state in states.items()):
            raise ValueError(f"Conflicting constraint labels: {key}")
        judgments[key] = {"grade": previous["grade"] if grade is None else grade,
                          "states": previous["states"] | states, "notes": record.get("notes") or previous["notes"]}
    return judgments, unmatched
