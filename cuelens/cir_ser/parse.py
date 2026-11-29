"""Trace bounded, object-aware attribute rules without changing the original text."""

import re

from cuelens.cir.attributes import COLOR, COLOR_ALIASES, PATTERN, BRIGHTER, DARKER
from cuelens.cir_dual.acm import family, plan_for

SHOES = re.compile(r"\b(?:shoes?|sneakers?|heels?|sandals?|loafers?|pumps?|footwear|boots?)\b", re.I)
ONE_SHOULDER = re.compile(r"\b(?:one|single)[ -]shoulder(?:ed)?\b", re.I)
LENGTH = re.compile(r"\b(shorter|longer)\s+(?:skirt\s+)?(?:hem(?:line)?|skirt|dress)\b"
                    r"|\b(?:hem(?:line)?|skirt|dress)\s+(?:is\s+)?(shorter|longer)\b"
                    r"|\b(?:is|looks|appears)\s+(short|long)\b", re.I)
DETAIL = re.compile(r"\b(" + COLOR.pattern[3:-3] +
                    r")\s+(?:pol[kk]a\s+dots?|spots?|stripes?|lettering|letters?|graphics?|print|pattern|trim)\b", re.I)
TOKENS = {
    "color": COLOR, "pattern": PATTERN, "sleeve_length": re.compile(r"\b(?:(?:longer|shorter|short|long)[ -]+)?sleeves?\b|\bsleeveless\b", re.I),
    "neckline": re.compile(r"\b(?:v[ -]neck|crew[ -]neck|scoop[ -]neck|turtle[ -]?neck|neckline|collar)\b", re.I),
    "garment_length": LENGTH, "fit": re.compile(r"\b(?:looser|tighter|fitted|tight)\b", re.I),
    "buttons": re.compile(r"\bbuttons?\b", re.I),
}


def parse(query, reliable):
    old = plan_for(query)
    original = query.edit
    object_hits = SHOES.findall(original)
    conflict = bool(object_hits)
    conditions = [dict(item) for item in old["conditions"]]
    unknown = [dict(item) for item in old["unknown"]]
    details = list(DETAIL.finditer(original))
    if details:
        bodies = {COLOR_ALIASES.get(m[0].casefold(), m[0].casefold())
                  for m in COLOR.finditer(original)
                  if not any(d.start() <= m.start() < d.end() for d in details)}
        if len(bodies) == 1 and not conflict:
            conditions = [c for c in conditions if c["attribute"] != "color"]
            conditions.append({"id":"body-color","attribute":"color","operation":"set","target":next(iter(bodies)),
                               "question":None,"source":"SER rule"})
            unknown = [item for item in unknown if item["attribute"] != "color"]
        for hit in details:
            conditions.append({"id":f"detail-{hit.start()}","attribute":"pattern_color","operation":"set",
                               "target":hit.group(1).casefold(),"question":None,"source":"SER rule",
                               "raw_text":[hit[0]]})
    one_shoulder = ONE_SHOULDER.findall(original)
    if one_shoulder:
        conditions.append({"id":"one-shoulder","attribute":"shoulder","operation":"set","target":"one shoulder",
                           "question":None,"source":"SER rule","raw_text":one_shoulder})
    for hit in LENGTH.finditer(original):
        term = next(group.casefold() for group in hit.groups() if group)
        if query.category != "dress" and hit.group(3):
            continue
        op = {"shorter":"decrease","longer":"increase"}.get(term, "set")
        value = term if op == "set" else None
        # Do not add contradictory arms when the existing parser already resolved this facet.
        if not any(c["attribute"] == "garment_length" and c["operation"] == op and c["target"] == value for c in conditions):
            conditions.append({"id":f"hem-{hit.start()}","attribute":"garment_length","operation":op,
                               "target":value,"question":None,"source":"SER rule","raw_text":[hit[0]]})
    for condition in conditions:
        attr = condition["attribute"]
        pattern = (BRIGHTER if condition["operation"] == "increase" else DARKER) if attr == "brightness" else TOKENS.get(attr)
        spans = [m[0] for m in pattern.finditer(original)] if pattern else []
        if attr == "color" and details:
            spans = [m[0] for m in COLOR.finditer(original)
                     if not any(d.start() <= m.start() < d.end() for d in details)]
        condition.setdefault("raw_text", spans)
        condition["object_conflict"] = conflict
        condition["supported"] = not conflict and condition["operation"] == "set" and family(condition) in reliable
        condition["unknown_reason"] = ("object_conflict" if conflict else None if condition["supported"]
                                       else "relative_or_nonabsolute_disabled" if condition["operation"] != "set"
                                       else "absolute_prototype_not_validated")
    raw_spans = {span.casefold() for c in conditions for span in c["raw_text"]}
    fragments = [frag.strip() for frag in re.split(r"[.;,]|\band\b", original, flags=re.I) if frag.strip()]
    for frag in fragments:
        if not any(span in frag.casefold() for span in raw_spans):
            unknown.append({"attribute":"unparsed","reason":"no_supported_rule_match","raw_text":frag})
    return {**old, "conditions":conditions,"unknown":unknown,"object_conflict":conflict,
            "object_tokens":object_hits,"original_edit":original}
