"""FashionSigLIP attribute prototypes and reference-relative evidence."""

import re
from dataclasses import dataclass

import numpy as np

from cuelens.cir.attributes import COLORS
from .models import unit
from .query import conditions


# Relative scales are ordered low to high. Brightness "increase" means lighter.
VALUES = {
    "color": COLORS,
    "brightness": ("dark", "light"),
    "sleeve_length": ("sleeveless", "short", "long"),
    "neckline": ("round neck", "V-neck", "crew", "scoop", "turtleneck", "collared"),
    "pattern": ("plain", "striped", "floral", "plaid", "checked", "polka dot", "graphic", "animal print"),
    "garment_length": ("short", "midi", "long"),
    "fit": ("fitted", "loose"),
    "buttons": ("none", "buttons"),
}
DESCRIPTION = {
    "color": lambda value: f"is {value} in color",
    "brightness": lambda value: f"has a {value} color",
    "sleeve_length": lambda value: "is sleeveless" if value == "sleeveless" else f"has {value} sleeves",
    "neckline": lambda value: f"has a {value} neckline",
    "pattern": lambda value: "is plain without a visible pattern" if value == "plain" else f"has a {value} pattern",
    "garment_length": lambda value: f"has a {value} garment body length",
    "fit": lambda value: f"has a {value} silhouette",
    "buttons": lambda value: "has no visible buttons" if value == "none" else "has visible buttons",
}
RELATIVE = frozenset(("brightness", "sleeve_length", "garment_length", "fit"))
TEMPLATES = ("a garment that {}", "a clothing item that {}", "a product photo of clothing that {}")
REPLACE_COLOR = re.compile(
    r"\b(?:from|replace)\s+(?:the\s+)?(" + "|".join(COLORS) + r")\s+(?:to|with)\s+(" + "|".join(COLORS) + r")\b",
    re.I,
)
PRESERVE_PATTERN = re.compile(r"\b(?:keep|preserve|retain)\s+(?:the\s+)?(?:same\s+)?(stripes|plaid|floral print)\b", re.I)
COLOR_CONTROLS = {
    "black": ("white", "ivory"), "white": ("black", "navy"),
    "gray": ("orange", "purple"), "navy": ("white", "yellow"),
    "blue": ("orange", "red"), "red": ("green", "blue"),
    "pink": ("green", "navy"), "green": ("red", "purple"),
    "purple": ("yellow", "green"), "orange": ("blue", "gray"),
    "yellow": ("navy", "purple"), "brown": ("blue", "white"),
    "beige": ("blue", "black"), "ivory": ("black", "navy"),
    "cream": ("black", "purple"), "teal": ("orange", "red"),
    "gold": ("gray", "blue"), "silver": ("orange", "brown"),
}


@dataclass(frozen=True)
class AttributeSpace:
    vectors: dict

    @classmethod
    def build(cls, encoder):
        values = {}
        for attr, choices in VALUES.items():
            texts = [template.format(DESCRIPTION[attr](value)) for value in choices for template in TEMPLATES]
            embedded = encoder.texts(texts).reshape(len(choices), len(TEMPLATES), -1)
            values[attr] = unit(embedded.mean(axis=1))
        return cls(values)


def plan_for(query):
    raw = conditions(query)
    planned = [dict(c) for c in raw["conditions"]]
    color_edits = {tuple(x.lower() for x in hit.groups()) for hit in REPLACE_COLOR.finditer(query.edit)}
    if len(color_edits) == 1:
        old, new = next(iter(color_edits))
        for c in planned:
            if c["attribute"] == "color" and c["operation"] == "set" and c["target"] == new and old != new:
                c.update(operation="replace", old=old)
    keep = {m[1].casefold() for m in PRESERVE_PATTERN.finditer(query.edit)}
    if len(keep) == 1:
        term = {"stripes": "striped", "plaid": "plaid", "floral print": "floral"}[next(iter(keep))]
        patterns = [c for c in planned if c["attribute"] == "pattern"]
        if not patterns and not any(c["attribute"] == "pattern" for c in raw["unknown"]):
            planned.append({"id": "preserve-pattern", "attribute": "pattern", "operation": "preserve",
                            "target": None, "source": "explicit",
                            "question": "Do garments A and B have a visually similar pattern?"})
        for c in patterns:
            if c["operation"] == "set" and c["target"] == term:
                c.update(operation="preserve", target=None)
    return {**raw, "conditions": planned}


def family(condition):
    op = condition["operation"]
    return condition["attribute"] + ":" + ("relative" if op in ("increase", "decrease") else op)


def _controls(attribute, target, names):
    if attribute == "color":
        return [names.index(x) for x in COLOR_CONTROLS.get(target, ())]
    if attribute == "pattern":
        # Other prints can coexist. Contrast a visibly specified print against plain.
        return [names.index("plain")] if target != "plain" else [names.index(x) for x in ("striped", "floral", "plaid")]
    return [i for i, value in enumerate(names) if value != target]


def _response(scores):
    centered = (scores - scores.max(axis=-1, keepdims=True)) / .1
    probs = np.exp(centered)
    return probs / probs.sum(axis=-1, keepdims=True)


def evidence(pool, reference, space, condition, style="contrast"):
    attribute, operation, target = (condition[k] for k in ("attribute", "operation", "target"))
    if attribute not in VALUES:
        return None
    prototypes, names = space.vectors[attribute], VALUES[attribute]
    if operation in ("increase", "decrease") and attribute in RELATIVE:
        if style == "positive":
            return pool @ prototypes[-1 if operation == "increase" else 0]
        d = unit((prototypes[-1] - prototypes[0])[None])[0]
        result = (pool - reference) @ d
        return result if operation == "increase" else -result
    if operation == "preserve":
        return -np.abs(_response(pool @ prototypes.T) - _response(reference @ prototypes.T)).sum(axis=-1)
    if attribute == "buttons" and operation == "exclude":
        target = "buttons"
    if operation not in ("set", "replace", "exclude") or target not in names:
        return None
    positive = prototypes[names.index(target)]
    if style == "positive":
        return pool @ positive * (-1 if operation == "exclude" else 1)
    controls = [names.index(condition["old"])] if operation == "replace" else _controls(attribute, target, names)
    if not controls:
        return None
    contrast = positive - prototypes[controls].mean(axis=0)
    if style == "direction":
        contrast = unit(contrast[None])[0]
    result = pool @ contrast
    return -result if operation == "exclude" else result


def measure_rows(images, reference, space, plan, style="contrast"):
    rows = []
    for condition in plan["conditions"]:
        signal = evidence(images, reference, space, condition, style)
        if signal is not None:
            rows.append((condition, signal))
    return rows
