"""Regression coverage for experimental query routing and independent ranking."""

from threading import Lock
from types import SimpleNamespace
import unittest

import numpy as np

from cuelens.comir.experimental_inputs import Reference
from cuelens.comir.multi_reference import ASPECTS, Evidence, encode_evidence, joint_rank
from cuelens.comir.runtime import COMIR
from cuelens.comir.visual_journey import search_round


class ExperimentalSearchChecks(unittest.TestCase):
    def test_journey_uses_selected_gallery_id_in_each_frozen_query(self):
        class Gallery:
            def ids(self, category, scope):
                return ("a", "b", "c")

            def image(self, image_id):
                return f"image:{image_id}"

        calls = []

        def search(query, picture, mode):
            calls.append((query.reference_id, picture, query.edit, mode))
            ids = np.asarray(("a", "b", "c"))
            return {"ids": ids, "order": np.flatnonzero(ids != query.reference_id), "elapsed_ms": 12.5}

        live = SimpleNamespace(data=Gallery(), search=search)
        first = search_round(live, node_id=1, parent=None, category="dress", reference=Reference("a"), edit="Darker.")
        second = search_round(live, node_id=2, parent=first, category="dress",
                              reference=Reference(first.ranked_ids[0]), edit="Longer sleeves")
        third = search_round(live, node_id=3, parent=second, category="dress",
                             reference=Reference(second.ranked_ids[-1]), edit="Smaller print")

        self.assertEqual(second.parent, first.node_id)
        self.assertEqual(third.parent, second.node_id)
        self.assertEqual(third.depth, 3)
        self.assertEqual(calls, [
            ("a", "image:a", "Darker.", COMIR), ("b", "image:b", "Longer sleeves.", COMIR),
            ("c", "image:c", "Smaller print.", COMIR),
        ])
        for item in (first, second, third):
            self.assertNotIn(item.reference.image_id, item.ranked_ids)

    def test_each_condition_supplies_its_own_image_and_system_instruction(self):
        seen = []

        def encode(inputs):
            seen.extend(inputs)
            return np.array([[0.5, 0.5]])

        encoder = SimpleNamespace(identity={"version": 1}, encode=encode)
        live = SimpleNamespace(
            lock=Lock(), gallery_receipt={"config": {"model": encoder.identity}}, encoder=encoder,
            data=SimpleNamespace(ids=lambda *_: ["a", "b"], image=lambda image_id: f"image:{image_id}"),
            qgal={}, index={"a": 0, "b": 1}, vectors=np.eye(2),
        )
        result = encode_evidence(live, "dress", {
            "color": (Reference("a"), ""), "pattern": (Reference("b"), ""), "style": (Reference("a"), ""),
        })
        self.assertEqual(set(result), set(ASPECTS))
        self.assertEqual(seen, [
            {"image": "image:a", "instruction": ASPECTS["color"][1]},
            {"image": "image:b", "instruction": ASPECTS["pattern"][1]},
            {"image": "image:a", "instruction": ASPECTS["style"][1]},
        ])

    def test_weight_changes_rank_and_filters_all_reference_ids_and_invalid_scores(self):
        ids = np.asarray(["ref-a", "candidate-a", "candidate-b", "ref-b", "invalid"])
        scores = {
            "color": Evidence(ids, np.array([50, 5, 1, 50, np.nan]), np.ones(2), 1.0),
            "pattern": Evidence(ids, np.array([50, 1, 5, 50, 8]), np.ones(2), 1.0),
        }
        exclusions = {"ref-a", "ref-b"}
        color = joint_rank(scores, {"color": 3, "pattern": 1}, exclusions)
        pattern = joint_rank(scores, {"color": 1, "pattern": 3}, exclusions)
        self.assertEqual(list(color.ids[color.order]), ["candidate-a", "candidate-b"])
        self.assertEqual(list(pattern.ids[pattern.order]), ["candidate-b", "candidate-a"])

        zeros = Evidence(ids, np.zeros(len(ids)), np.ones(2), 1.0)
        single = joint_rank({"style": zeros}, {"style": 1}, exclusions)
        np.testing.assert_array_equal(single.scores, 0.0)
        self.assertEqual(len(single.order), 3)


if __name__ == "__main__":
    unittest.main()
