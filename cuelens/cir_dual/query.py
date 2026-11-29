"""Reference-only query construction shared by the diagnostic and ICR."""

import re
from dataclasses import replace

from cuelens.cir.conditions import construction
from .models import CIR_INSTRUCTION, CONDITION_INSTRUCTION, DEFAULT, PRESERVE_INSTRUCTION


VERSION = "dual-queries-v1"
BRIGHT = re.compile(r"\b(lighter|darker)\b", re.I)
SLEEVES = re.compile(r"\b(?:longer|shorter)\s+(?:\w+\s+)?sleeves?\b|\bsleeves?\s+(?:(?:are|is|look)\s+)?(?:longer|shorter)\b", re.I)
OPPOSITE = {"longer": "shorter", "shorter": "longer", "lighter": "darker", "darker": "lighter"}


def conditions(q):
    return construction(q.category, q.captions)


def reverse(q, plan):
    for c in plan["conditions"]:
        if c["operation"] not in ("increase", "decrease"):
            continue
        pattern = {"brightness": BRIGHT, "sleeve_length": SLEEVES}.get(c["attribute"])
        if not pattern:
            continue
        edit = q.edit
        matches = [m for m in pattern.finditer(edit)]
        if not matches:
            continue
        terms = {name.lower() for match in matches
                 for name in re.findall(r"\b(longer|shorter|lighter|darker)\b", match.group(), re.I)}
        if len(terms) != 1:
            continue

        def swap(match):
            return re.sub(r"\b(longer|shorter|lighter|darker)\b",
                          lambda word: OPPOSITE[word[0].lower()], match.group(), flags=re.I)

        return {"condition": c["id"], "attribute": c["attribute"], "text": pattern.sub(swap, edit)}
    return None


def reversed_query(q, plan):
    counter = reverse(q, plan)
    if counter is None:
        return None
    # Keep both caption slots and boundaries so the CSMCIR tokenizer sees the same separator.
    condition = next(c for c in plan["conditions"] if c["id"] == counter["condition"])
    pattern = {"brightness": BRIGHT, "sleeve_length": SLEEVES}[condition["attribute"]]
    captions = tuple(pattern.sub(lambda m: re.sub(
        r"\b(longer|shorter|lighter|darker)\b",
        lambda word: OPPOSITE[word[0].lower()], m.group(), flags=re.I), caption) for caption in q.captions)
    changed = replace(q, captions=captions)
    if changed.edit != counter["text"]:
        raise ValueError("Counterfactual caption boundary changed")
    return changed


def specs(q, *, diagnostics=False):
    plan = conditions(q)
    counter = reverse(q, plan)
    primary = ("full", True, q.edit, CIR_INSTRUCTION)
    rows = [primary]
    seen = set()
    for condition in plan["conditions"]:
        text = condition["question"]
        if text in seen:
            continue
        seen.add(text)
        instruction = PRESERVE_INSTRUCTION if condition["operation"] == "preserve" else CONDITION_INSTRUCTION
        rows.append((f"condition:{condition['id']}", True, text, instruction))
        if len(rows) == 3:
            break
    if counter:
        rows.append(("counter", True, counter["text"], CIR_INSTRUCTION))
    if diagnostics:
        rows.extend((("default", True, q.edit, DEFAULT), ("image", True, "", ""), ("text", False, q.edit, CIR_INSTRUCTION)))
    return rows, plan, counter
