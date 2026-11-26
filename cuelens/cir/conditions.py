"""Compose bounded visual questions from explicit edits only."""
from dataclasses import asdict, dataclass
import re

from cuelens.cir.attributes import parse

@dataclass(frozen=True)
class Condition:
    id: str
    attribute: str
    operation: str
    target: str | None
    question: str
    source: str = "explicit"


RELATIVE = {
    "brightness":("be lighter in color than A","be darker in color than A"),
    "sleeve_length":("have longer sleeves than A","have shorter sleeves than A"),
    "garment_length":("have a longer garment body than A","have a shorter garment body than A"),
    "fit":("look visibly looser than A","look visibly more fitted than A"),
}
NAMES={"sleeve_length":"sleeves","garment_length":"garment length","fit":"fit","color":"color",
       "pattern":"pattern","neckline":"neckline","buttons":"visible buttons"}
ORDER=("sleeve_length","brightness","pattern","neckline","color","garment_length","fit","buttons")
UNOBSERVABLE=re.compile(r"\b(cotton|polyester|silk|wool|genuine leather|size (?:small|medium|large)|comfortable|durable|more formal)\b",re.I)


def question(attr,op,target):
    if op in ("increase","decrease"):
        predicate=RELATIVE[attr][0 if op=="increase" else 1]
        return f"Does the garment in B {predicate}?"
    if op=="preserve":
        return f"Do garments A and B have visually similar {NAMES[attr]}?"
    if op=="exclude":
        value=target or NAMES[attr]
        return f"Is {value} absent from the garment in B?"
    if attr=="sleeve_length":
        predicate="be sleeveless" if target=="sleeveless" else f"have {target} sleeves"
    elif attr=="pattern":
        predicate="be plain without a visible print" if target=="plain" else f"have a visible {target} pattern"
    elif attr=="neckline":
        predicate=f"have a {target} neckline"
    else:
        predicate=f"be {target} in color"
    return f"Does the garment in B {predicate}?"


def construction(category,captions):
    edit=" . ".join(captions).casefold()
    old=parse(category,captions)
    proposals={(x["attribute"],x["operation"],x["target"]) for x in old["conditions"]}
    for word,pattern in (("increase",r"\blonger(?:\s+\w+){0,1}\s+sleeves?\b"),
                         ("decrease",r"\bshorter(?:\s+\w+){0,1}\s+sleeves?\b")):
        if re.search(pattern,edit):
            proposals.add(("sleeve_length",word,None))
    for value,pattern in (("sleeveless",r"\b(sleeveless|no sleeves|without sleeves)\b"),
                          ("short",r"\bshort[ -]sleeve[ds]?\b"),
                          ("long",r"\blong[ -]sleeve[ds]?\b")):
        if re.search(pattern,edit):
            proposals.add(("sleeve_length","set",value))
    for target,pattern in (("V-neck",r"\bv[ -]neck\b"),("crew",r"\bcrew[ -]neck\b"),
                           ("scoop",r"\bscoop[ -]neck\b"),("turtleneck",r"\bturtle[ -]?neck\b")):
        hits=list(re.finditer(pattern,edit))
        if any(not re.search(r"\b(?:same|similar|keep|retain|preserve|no|not|without)\s+(?:the\s+)?$",
                             edit[max(0,x.start()-36):x.start()]) for x in hits):
            proposals.add(("neckline","set",target))
    for attr,phrase in (("neckline","(?:neckline|neck)"),("sleeve_length","(?:sleeves|sleeve length)")):
        if re.search(r"\b(?:same|similar|keep|retain|preserve)\s+(?:the\s+)?"+phrase+r"\b",edit):
            proposals.add((attr,"preserve",None))
    for attr,op,pattern in (
        ("garment_length","increase",r"\b(?:longer (?:dress|skirt|shirt|hemline|top)|(?:dress|skirt|shirt|hemline|top) (?:is )?longer)\b"),
        ("garment_length","decrease",r"\b(?:shorter (?:dress|skirt|shirt|hemline|top)|(?:dress|skirt|shirt|hemline|top) (?:is )?shorter)\b"),
        ("fit","increase",r"\b(?:looser|less fitted|less tight)\b"),
        ("fit","decrease",r"\b(?:tighter|more fitted|less loose)\b")):
        if re.search(pattern,edit):
            proposals.add((attr,op,None))
    if re.search(r"\b(?:no|without|remove)\s+(?:the\s+)?buttons\b",edit):
        proposals.add(("buttons","exclude","visible buttons"))
    if re.search(r"\b(?:no|without|remove)\s+(?:a\s+|the\s+)?(?:print|graphic|logo)\b",edit):
        proposals.add(("pattern","exclude","a visible print or logo"))
    unknown=[x for x in old["unknown"] if x["attribute"]!="structure"]
    if UNOBSERVABLE.search(edit):
        unknown.append({"attribute":"unobservable","reason":"physical material, size or subjective quality"})
    chosen=[]
    for name in ORDER:
        values=sorted((x for x in proposals if x[0]==name),key=lambda x:(x[1],x[2] or ""))
        if len(values)>1:
            unknown.append({"attribute":name,"reason":"conflicting or multiple conditions"})
        elif values:
            chosen.append(values[0])
    for extra in chosen[3:]:
        unknown.append({"attribute":extra[0],"reason":"beyond three-condition budget"})
    conditions=[asdict(Condition(f"c{i}",attr,op,tar,question(attr,op,tar)))
                for i,(attr,op,tar) in enumerate(chosen[:3],1)]
    traits={"color":old["traits"]["absolute_color"] or old["traits"]["relative_brightness"],
            "structure":old["traits"]["structure"] or any(x[0] in ("sleeve_length","neckline","garment_length","fit") for x in proposals),
            "pattern":old["traits"]["pattern"],"relative":any(x[1] in ("increase","decrease") for x in proposals),
            "multiple":len(proposals)>1,"short":len(" ".join(captions).split())<=8}
    return {"category":category,"captions":list(captions),"conditions":conditions,"unknown":unknown,"traits":traits}
