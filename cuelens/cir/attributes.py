"""Conservative reading of explicit FashionIQ edits."""
from dataclasses import asdict, dataclass
import re

COLORS = ("black","white","gray","blue","red","pink","green","purple",
          "orange","yellow","brown","beige","navy","ivory","cream","teal","gold","silver")
PATTERNS = ("plain","floral","striped","checked","polka dot","graphic","plaid","animal print")

COLOR = re.compile(r"\b("+"|".join(COLORS)+r"|grey|burgundy|khaki)\b",re.I)
PATTERN = re.compile(r"\b(pol[kk]a dots?|animal print|floral|flowery|striped|stripes?|plaid|check(?:ed|ered|s)?|graphic(?:s)?|plain|solid(?: colou?red)?)\b",re.I)
BRIGHTER = re.compile(r"\b(brighter|lighter|paler|more bright|less dark)\b",re.I)
DARKER = re.compile(r"\b(darker|deeper colou?r|more dark|less bright)\b",re.I)
STRUCTURE = re.compile(r"\b(sleeve(?:s|less)?|straps?|neck(?:line)?|collar|length|longer|shorter|hem|long dress|short dress)\b",re.I)
PRESERVE = re.compile(r"\b(?:same|similar|keep|preserve|retain)\s+(?:the\s+)?(?:reference\s+)?(?:(?:floral|striped)\s+)?(colou?r|pattern|print|design|graphic)\b",re.I)
VOID = re.compile(r"\b(?:different|another|less|more)\s+(?:colou?r|pattern|print|design|formal|feminine|casual)\b",re.I)
NEGATIVE = re.compile(r"\b(?:no|without|remove|not|lack(?:ing|s)?)\s+(?:any\s+|a\s+|the\s+)?$",re.I)
ORIGIN = re.compile(r"\b(?:instead of|rather than|from|replace)\s+(?:the\s+)?$",re.I)
COLOR_ALIASES = {"grey":"gray","burgundy":"red","khaki":"beige"}

@dataclass(frozen=True)
class Condition:
    attribute: str
    operation: str
    target: str | None = None


def pattern_name(value):
    if value.startswith(("strip","check","pol","flow")):
        return next(name for p,name in (("strip","striped"),("check","checked"),("pol","polka dot"),("flow","floral")) if value.startswith(p))
    if value.startswith("solid"):
        return "plain"
    return value.removesuffix("s")


def parse(category,captions):
    """Keep original captions verbatim, run matching on a normalized copy."""
    text = " . ".join(c.strip() for c in captions).casefold()
    proposals = []
    for facet,regex,canonical in (("color",COLOR,lambda x:COLOR_ALIASES.get(x,x)),
                                  ("pattern",PATTERN,pattern_name)):
        for item in regex.finditer(text):
            before = text[max(0,item.start()-32):item.start()]
            if ORIGIN.search(before) or re.search(r"\b(?:same|similar|keep|retain|preserve)\s+(?:the\s+)?$",before):
                continue
            if re.search(r"\b(?:more|less)\s+$",before):
                continue
            op = "exclude" if NEGATIVE.search(before) else "set"
            proposals.append(Condition(facet,op,canonical(item[1])))
    if BRIGHTER.search(text):
        proposals.append(Condition("brightness","increase"))
    if DARKER.search(text):
        proposals.append(Condition("brightness","decrease"))
    for item in PRESERVE.finditer(text):
        attr = "color" if item[1] in ("color","colour") else "pattern"
        proposals.append(Condition(attr,"preserve"))
    unknown = []
    conditions = []
    for attr in ("color","brightness","pattern"):
        list_for_attr = sorted(set(x for x in proposals if x.attribute==attr),key=lambda x:(x.operation,x.target or ""))
        desired = {x for x in list_for_attr if x.operation!="exclude"}
        conflicts = len(desired)>1 or any(Condition(attr,"exclude",x.target) in list_for_attr for x in desired)
        if conflicts:
            unknown.append({"attribute":attr,"reason":"conflicting_or_multiple_values"})
        else:
            conditions.extend(list_for_attr)
    if VOID.search(text) or re.search(r"\b(?:more|less)\s+"+COLOR.pattern,text):
        unknown.append({"attribute":"ambiguous_edit","reason":"relative_without_supported_measure"})
    if STRUCTURE.search(text):
        unknown.append({"attribute":"structure","reason":"structure evidence is optional and disabled"})
    active = {x.attribute for x in conditions if x.operation!="exclude"}
    traits = {"absolute_color":any(x.attribute=="color" and x.operation=="set" for x in conditions),
              "relative_brightness":any(x.attribute=="brightness" for x in conditions),
              "pattern":bool(PATTERN.search(text) or any(x.attribute=="pattern" for x in proposals)
                             or re.search(r"\b(pattern|print)\b",text)),
              "structure":bool(STRUCTURE.search(text)),"multiple":len(active)>=2 or len(active)>=1 and bool(STRUCTURE.search(text)),
              "short":len(" ".join(captions).split())<=8}
    return {"category":category,"captions":list(captions),"conditions":[asdict(x) for x in conditions],
            "unknown":unknown,"traits":traits}
