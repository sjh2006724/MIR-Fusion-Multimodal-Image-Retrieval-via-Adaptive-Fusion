"""Capture the result of a normal frozen MIR-Fusion query for session replay."""

from dataclasses import dataclass

from cuelens.cir.dataset import Query
from cuelens.comir.experimental_inputs import Reference
from cuelens.comir.runtime import COMIR


@dataclass(frozen=True)
class JourneyRound:
    node_id: int
    parent: int | None
    depth: int
    category: str
    reference: Reference
    edit: str
    ranked_ids: tuple[str, ...]
    elapsed_ms: float


def search_round(live, *, node_id, parent, category, reference, edit, on_result=None):
    edit = edit.strip()
    if not edit:
        raise ValueError("请输入这一轮的修改要求。")
    if reference.image_id and reference.image_id not in live.data.ids(category, "full"):
        raise ValueError("参考图与当前服装类别不一致。")
    query = Query(f"journey-{node_id}", category, reference.image_id, (edit, ""))
    run = live.search(query, reference.image(live.data), COMIR)
    result = JourneyRound(
        node_id, parent.node_id if parent else None, parent.depth + 1 if parent else 1,
        category, reference, edit, tuple(str(run["ids"][i]) for i in run["order"]), run["elapsed_ms"],
    )
    if on_result is not None:
        on_result(run)
    return result
