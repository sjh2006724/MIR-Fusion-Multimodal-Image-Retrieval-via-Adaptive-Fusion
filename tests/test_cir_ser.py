import unittest

import numpy as np

from cuelens.cir.dataset import Query
from cuelens.cir_ser.evidence import order, pool_for
from cuelens.cir_ser.parse import parse
from cuelens.cir_ser.ranking import Policy, rerank


class SelectiveEvidence(unittest.TestCase):
    def setUp(self):
        self.base = np.arange(120, dtype=np.int32)
        self.ids = np.array([f"{i:04}" for i in self.base])
        self.zero = np.zeros(120)

    def score(self, row, value=3.):
        scores = self.zero.copy()
        scores[row] = value
        return scores, order(scores, self.ids, self.base)

    def test_equal_budget_routes_are_unique_and_respect_head(self):
        aux = np.r_[self.base[80:95], self.base[:8], self.base[100:120]]
        chosen = pool_for(self.base, aux, 100, .2)
        self.assertEqual(len(set(chosen)), 100)
        np.testing.assert_array_equal(chosen[:80], self.base[:80])
        self.assertTrue(set(range(100, 105)).issubset(chosen))

    def test_local_determinism_and_relative_order_of_other_items(self):
        az, aux = self.score(8)
        profile = Policy("local", .35, .7, .5, challengers=1)
        first, detail = rerank(self.ids, self.base, self.zero, az, aux, profile)
        replay, _ = rerank(self.ids, self.base, self.zero, az, aux, profile)
        self.assertGreater(len(detail["moves"]), 0)
        np.testing.assert_array_equal(replay, first)
        np.testing.assert_array_equal(first[first != 8], self.base[self.base != 8])

    def test_rescue_checks_crossed_interval_and_can_enter_at_five(self):
        az, aux = self.score(110)
        profile = Policy("rescue", .35, .7, .5, challengers=1)
        ranking, detail = rerank(self.ids, self.base, self.zero, az, aux, profile)
        self.assertEqual(ranking[4], 110)
        self.assertEqual(detail["moves"][0]["stage"], "rescue")
        self.assertGreater(detail["comparisons"], 40)
        self.assertEqual(len(set(ranking)), len(self.base))

    def test_rejected_expansion_returns_exact_base_and_lists_proposals(self):
        az, aux = self.score(110)
        bp = self.zero.copy()
        bp[110] = -3
        ranking, detail = rerank(self.ids, self.base, bp, az, aux, Policy("rescue", .35, .7, .5))
        np.testing.assert_array_equal(ranking, self.base)
        self.assertFalse(detail["changed"])
        self.assertIn(110, detail["pool"])
        self.assertTrue(any(g["reason"] == "main_protection" for g in detail["log"]))

    def test_parser_tracks_garment_length_and_shoulder_without_enabling_them(self):
        q = Query("1", "dress", "r", ("solid black and one shouldered", "is white with a shorter hem"))
        result = parse(q, ("color:set", "pattern:set"))
        by = {c["attribute"]:c for c in result["conditions"]}
        self.assertIn("one shouldered", by["shoulder"]["raw_text"])
        self.assertIn("shorter hem", by["garment_length"]["raw_text"])
        self.assertEqual(by["garment_length"]["operation"], "decrease")
        self.assertFalse(by["garment_length"]["supported"])
        self.assertEqual(result["original_edit"], q.edit)

    def test_parser_distinguishes_body_color_and_detail_color(self):
        q = Query("1","toptee","r",("The tank top is red with white polka dots.", "is sleeveless and red pattern."))
        result = parse(q, ("color:set","pattern:set","sleeve_length:set"))
        by = {c["attribute"]:c for c in result["conditions"] if c["attribute"] != "pattern_color"}
        self.assertEqual(by["color"]["target"], "red")
        self.assertTrue(any(c["target"] == "white" and not c["supported"] for c in result["conditions"]
                            if c["attribute"] == "pattern_color"))

    def test_parser_disables_conditions_on_object_conflict_preserving_raw_input(self):
        q = Query("1","dress","r",("is blue high platoo shoes","shoes are more blue"))
        result = parse(q, ("color:set",))
        self.assertTrue(result["object_conflict"])
        self.assertFalse(any(c["supported"] for c in result["conditions"]))
        self.assertEqual(result["original_edit"], q.edit)


if __name__ == "__main__":
    unittest.main()
