"""Small, versioned English compiler for editable visual constraints."""

import re
from dataclasses import asdict, dataclass

ALIASES = {
    "person": ("person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "human"),
    "dog": ("dog", "dogs", "puppy", "puppies"), "cat": ("cat", "cats", "kitten"),
    "bicycle": ("bicycle", "bicycles", "bike", "bikes"), "car": ("car", "cars", "automobile"),
    "horse": ("horse", "horses"), "bus": ("bus", "buses"), "ball": ("ball", "balls"),
    "chair": ("chair", "chairs"), "boat": ("boat", "boats"), "bird": ("bird", "birds"),
    "motorcycle": ("motorcycle", "motorcycles", "motorbike"),
}
CANONICAL = {term: label for label, terms in ALIASES.items() for term in terms}
COLORS = ("black", "white", "red", "blue", "green", "yellow", "orange", "brown")
RELATIONS = ("left of", "right of", "above", "below")
WORD = "|".join(sorted(CANONICAL, key=lambda word: (-len(word), word)))
COLOR = "|".join(COLORS)
OBJECT = re.compile(rf"\b(?:(?P<color>{COLOR})\s+)?(?P<object>{WORD})\b")
NEGATIVE = re.compile(r"\b(?:without|no)\s+(?:(?:a|an|any|the)\s+)?\Z")
RELATION = re.compile(r"\b(?:(?:to|on) the )?(left of|right of|above|below)\b")
UNSUPPORTED = re.compile(r"\b(?:not\s+\w+|not|never|except|exactly|at least|at most|two|three|four|five|\d+|behind|in front of|next to|between|holding|riding|running|jumping)\b")
OBJECT_LIMIT = 4


@dataclass(frozen=True)
class Object:
    id: str
    type: str
    attributes: tuple[str, ...] = ()
    required: bool = True


@dataclass(frozen=True)
class Relation:
    id: str
    subject: str
    predicate: str
    object: str
    required: bool = True


@dataclass(frozen=True)
class Exclusion:
    id: str
    type: str
    required: bool = True


@dataclass(frozen=True)
class QuerySpec:
    objects: tuple[Object, ...] = ()
    relations: tuple[Relation, ...] = ()
    excludes: tuple[Exclusion, ...] = ()
    unsupported: tuple[str, ...] = ()
    parse_confidence: float = 0.
    schema_version: int = 1

    @property
    def explicit_constraints(self):
        return len(self.relations) + len(self.excludes) + sum(len(obj.attributes) for obj in self.objects)

    @property
    def labels(self):
        return sorted({item.type for item in (*self.objects, *self.excludes)})

    @property
    def positive_query(self):
        return ", ".join(" ".join((*obj.attributes, obj.type)) for obj in self.objects) if self.excludes else ""

    def to_dict(self):
        return asdict(self) | {"counts": []}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) - {
            "objects", "relations", "excludes", "unsupported", "parse_confidence", "schema_version", "counts",
        } or data.get("schema_version") != 1 or data.get("counts", []):
            raise ValueError("Invalid query schema or unsupported count constraint")
        try:
            objects = tuple(Object(**(item | {"attributes": tuple(item.get("attributes", ())) }))
                            for item in data.get("objects", ()))
            relations = tuple(Relation(**item) for item in data.get("relations", ()))
            excludes = tuple(Exclusion(**item) for item in data.get("excludes", ()))
            unsupported = tuple(data.get("unsupported", ()))
            confidence = float(data.get("parse_confidence", 0))
        except (TypeError, AttributeError) as exc:
            raise ValueError("Malformed query constraint") from exc
        entries = (*objects, *relations, *excludes)
        if (len(objects) > OBJECT_LIMIT or len(entries) > 12 or not 0 <= confidence <= 1
                or any(not isinstance(entry.id, str) or not re.fullmatch(r"[\w-]{1,40}", entry.id)
                       or type(entry.required) is not bool for entry in entries)
                or len({entry.id for entry in entries}) != len(entries)
                or any(not isinstance(obj.type, str) or obj.type not in ALIASES or len(obj.attributes) > 1
                       or any(a not in COLORS for a in obj.attributes)
                       for obj in objects)
                or any(not isinstance(exclude.type, str) or exclude.type not in ALIASES for exclude in excludes)
                or any(not isinstance(item, str) for item in unsupported)):
            raise ValueError("Invalid or duplicated constraint fields")
        ids = {obj.id for obj in objects}
        if any(r.predicate not in RELATIONS or not isinstance(r.subject, str) or not isinstance(r.object, str)
               or r.subject not in ids or r.object not in ids or r.subject == r.object
               for r in relations):
            raise ValueError("Relation endpoints or predicate are invalid")
        return cls(objects, relations, excludes, unsupported, confidence)


def compile_query(query):
    query = " ".join(query.casefold().split())
    objects, relations, excludes, spans = [], [], [], []
    unresolved = [match.group() for match in UNSUPPORTED.finditer(query)]
    consumed_negatives = set()
    for match in OBJECT.finditer(query):
        label, color = CANONICAL[match["object"]], match["color"]
        prefix = query[:match.start()]
        neg = NEGATIVE.search(prefix)
        if neg:
            consumed_negatives.add(neg.start())
            tail = query[match.end():]
            if color or re.match(r"\s+(?:and|or)\b", tail):
                unresolved.append(query[neg.start():match.end()] + " (exclusion scope)")
                if re.match(r"\s+(?:and|or)\b", tail):
                    # The rest of this clause may also fall under negation.
                    break
            else:
                excludes.append(Exclusion(f"x{len(excludes) + 1}", label))
            continue
        if re.search(r"\b(?:not|except)\s+(?:(?:a|an|any|the)\s+)?$", prefix):
            unresolved.append(match.group())
            continue
        if len(objects) == OBJECT_LIMIT:
            unresolved.append(match.group() + " (instance limit)")
            continue
        identity = f"o{len(objects) + 1}"
        objects.append(Object(identity, label, (color,) if color else ()))
        spans.append((match.start(), match.end(), identity))
    for match in re.finditer(r"\b(?:without|no)\b", query):
        if match.start() not in consumed_negatives:
            unresolved.append(query[match.start():].split(",", 1)[0])
    for match in RELATION.finditer(query):
        left = [span for span in spans if span[1] <= match.start()]
        right = [span for span in spans if span[0] >= match.end()]
        if left and right:
            relations.append(Relation(f"r{len(relations)+1}", left[-1][2], match[1], right[0][2]))
        else:
            unresolved.append(match.group())
    if len(objects) + len(relations) + len(excludes) > 12:
        unresolved.append("constraint limit")
        excludes = excludes[:max(0, 12 - len(objects))]
        relations = relations[:12 - len(objects) - len(excludes)]
    unresolved = tuple(dict.fromkeys(unresolved))
    confidence = 0.55 if unresolved else (0.9 if objects or excludes else 0.)
    return QuerySpec(tuple(objects), tuple(relations), tuple(excludes), unresolved, confidence)
