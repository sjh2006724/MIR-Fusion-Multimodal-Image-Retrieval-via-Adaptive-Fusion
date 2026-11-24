"""Conservative, instance-consistent visual evidence and ranking terms."""

from dataclasses import asdict
from itertools import product

import numpy as np

from constraints.grounder import iou

SATISFIED, VIOLATED, UNKNOWN = "SATISFIED", "VIOLATED", "UNKNOWN"
OBJECT_MIN = .35
EXCLUDE_MIN = .58
MARGIN = .07


def _item(identity, kind, state, score, method, reason, boxes, required, **details):
    return {"id": identity, "kind": kind, "state": state, "score": score, "method": method,
            "reason": reason, "boxes": [asdict(box) for box in boxes if box], "required": required} | details


def color_fractions(image, box):
    x1, y1, x2, y2 = box.xyxy
    inset_x, inset_y = (x2 - x1) * .15, (y2 - y1) * .15
    crop = image.crop((int((x1 + inset_x) * image.width), int((y1 + inset_y) * image.height),
                       int(np.ceil((x2 - inset_x) * image.width)), int(np.ceil((y2 - inset_y) * image.height))))
    crop.thumbnail((128, 128))
    if min(crop.size) < 6:
        return {}
    h, s, v = np.asarray(crop.convert("HSV"), dtype=float).transpose(2, 0, 1) / 255
    color = (s >= .26) & (v >= .24)
    masks = {
        "black": v < .24, "white": (s < .22) & (v >= .76),
        "red": color & ((h < .035) | (h > .94)), "orange": color & (h >= .035) & (h < .10) & (v >= .60),
        "brown": color & (h >= .035) & (h < .14) & (v < .60),
        "yellow": color & (h >= .10) & (h < .18) & (v >= .60),
        "green": color & (h >= .18) & (h < .47), "blue": color & (h >= .47) & (h < .73),
    }
    return {key: float(mask.mean()) for key, mask in masks.items()}


def _attribute(obj, color, box, fractions):
    state, score, reason = UNKNOWN, None, "No confident object crop"
    if fractions:
        score = fractions[color]
        strongest = max(fractions, key=fractions.get)
        if score >= .45 and strongest == color:
            state, reason = SATISFIED, "Requested HSV color occupies at least 45% of the inner crop"
        elif score <= .08 and fractions[strongest] >= .65:
            state, reason = VIOLATED, "Requested color is scarce and another HSV color dominates"
        else:
            reason = "Mixed colors or insufficient crop coverage"
    return _item(f"{obj.id}:color:{color}", "attribute", state, score, "inner-crop HSV fraction",
                 reason, [box], obj.required, attribute=color, fractions=fractions)


def _relation(relation, subject, obj):
    state, score, reason = UNKNOWN, None, "One or both distinct regions are unavailable"
    if subject and obj:
        axis = 0 if relation.predicate in ("left of", "right of") else 1
        sign = 1 if relation.predicate in ("left of", "above") else -1
        score = sign * (obj.xyxy[axis] + obj.xyxy[axis + 2] - subject.xyxy[axis] - subject.xyxy[axis + 2]) / 2
        if score >= MARGIN:
            state, reason = SATISFIED, "Normalized center gap passes the spatial margin"
        elif score <= -MARGIN:
            state, reason = VIOLATED, "Centers are separated in the opposite direction"
        else:
            reason = "Center gap is within the uncertainty margin"
    return _item(relation.id, "relation", state, score, "normalized bounding box centers", reason,
                 [subject, obj], relation.required, predicate=relation.predicate, margin=MARGIN)


def score_terms(evidence, global_score):
    weights = [1. if item["required"] else .5 for item in evidence]
    total = sum(weights) or 1.
    reward, penalty = (sum(weight for item, weight in zip(evidence, weights) if item["state"] == state) / total
                       for state in (SATISFIED, VIOLATED))
    # UNKNOWN contributes zero reward and zero penalty in a fixed-denominator mean.
    return {"global": .55 * global_score, "satisfied": .45 * reward, "violation": -.70 * penalty}


def verify(spec, image, detections, detector, exclusion_threshold=EXCLUDE_MIN):
    by_type = {label: [box for box in detections if box.label == label and box.score >= OBJECT_MIN][:4]
               for label in spec.labels}
    fractions = {box: color_fractions(image, box) for obj in spec.objects if obj.attributes for box in by_type[obj.type]}
    excludes = []
    for excluded in spec.excludes:
        found = next((box for box in by_type[excluded.type] if box.score >= exclusion_threshold), None)
        excludes.append(_item(excluded.id, "exclusion", VIOLATED if found else UNKNOWN,
                             found.score if found else None, detector,
                             "Excluded object detected above threshold" if found else "Absence cannot be established",
                             [found], excluded.required, object_type=excluded.type, threshold=exclusion_threshold))
    winner, optimum = [], None
    opts = [by_type[obj.type] + [None] for obj in spec.objects]
    for assignment in product(*opts):
        boxes = [box for box in assignment if box]
        if any(a.label == b.label and iou(a.xyxy, b.xyxy) >= .55
               for i, a in enumerate(boxes) for b in boxes[i+1:]):
            continue
        matched = {obj.id: box for obj, box in zip(spec.objects, assignment, strict=True)}
        evidence = []
        for obj in spec.objects:
            box = matched[obj.id]
            evidence.append(_item(obj.id, "object", SATISFIED if box else UNKNOWN, box.score if box else None,
                                  detector, "Matched an object region" if box else "No confident distinct region assigned",
                                  [box], obj.required, object_type=obj.type))
            evidence.extend(_attribute(obj, color, box, fractions.get(box, {})) for color in obj.attributes)
        evidence.extend(_relation(rel, matched[rel.subject], matched[rel.object]) for rel in spec.relations)
        terms = score_terms(evidence, 0.)
        # Prefer full, confident assignments before resolving compatible attributes and relations.
        objective = (len(boxes), terms["satisfied"] + terms["violation"], sum(box.score for box in boxes))
        if optimum is None or objective > optimum:
            winner, optimum = evidence, objective
    return winner + excludes
