import unittest

import numpy as np

from cuelens.cir.dataset import Query
from cuelens.cir_dual.acm import AttributeSpace, evidence, plan_for
from cuelens.cir_dual.protocol import EndpointIsolation
from cuelens.cir_dual.query import reversed_query, specs
from cuelens.cir_dual.rank import Config, acm, baseline, icr, normalized_attribute


class DualCIR(unittest.TestCase):
    def test_image_endpoint_isolation_sees_content_pixels_and_near_duplicates(self):
        signatures = {name: {"sha256": keys[0], "rgb": keys[1], "phash": keys[2]}
                      for name, keys in {"seen":("a","a",0),"file":("a","e",255),
                                         "rgb":("e","a",255),"near":("n","n",7),
                                         "far":("f","f",255)}.items()}
        checked = EndpointIsolation(signatures, ["seen"])
        self.assertEqual(checked.reject_reason(("seen",)), "id")
        self.assertEqual(checked.reject_reason(("file",)), "file_or_pixels")
        self.assertEqual(checked.reject_reason(("rgb",)), "file_or_pixels")
        self.assertEqual(checked.reject_reason(("near",)), "near_duplicate")
        self.assertIsNone(checked.reject_reason(("far",)))

    def test_relative_projection_uses_correct_direction_and_original(self):
        values = np.array([[1.,0.],[0.,1.]])
        space = AttributeSpace({"brightness": values})
        light_to_dark = {"attribute":"brightness","operation":"decrease","target":None}
        np.testing.assert_allclose(evidence(values, values[1], space, light_to_dark), [np.sqrt(2.), 0.])

    def test_color_replacement_and_explicit_pattern_preservation(self):
        query = Query("local", "dress", "ref", ("Change from red to blue.", "Keep the stripes."))
        plan = plan_for(query)
        effects = {(c["attribute"],c["operation"],c["target"]) for c in plan["conditions"]}
        self.assertIn(("color","replace","blue"), effects)
        self.assertIn(("pattern","preserve",None), effects)

    def test_counter_changes_one_relative_condition_with_same_instruction(self):
        q = Query("q","shirt","ref",("is darker in color", "has longer sleeves and stripes"))
        rows, _, counter = specs(q)
        source, negative = rows[0], rows[-1]
        self.assertEqual(negative[3],source[3])
        self.assertEqual(negative[1],source[1])
        self.assertEqual(negative[2], q.edit.replace("longer sleeves", "shorter sleeves"))
        self.assertEqual(counter["attribute"], "sleeve_length")
        self.assertLessEqual(len(rows),4)
        self.assertIsNone(specs(Query("q","shirt","ref",("it is more formal",)))[2])

    def test_reversed_query_keeps_caption_slots_and_other_clause(self):
        q = Query("q","shirt","ref",("is darker in color", "has longer sleeves and stripes"))
        _, plan, reverse = specs(q)
        changed = reversed_query(q, plan)
        self.assertEqual(changed.captions, ("is darker in color", "has shorter sleeves and stripes"))
        self.assertEqual(changed.edit, reverse["text"])

    def test_reference_relative_signal_keeps_zero_after_gallery_scaling(self):
        condition = {"operation": "increase"}
        values = np.array([-.4, -.2, 0., .2])
        eligible = np.arange(len(values))
        different_ref = values - .2
        actual = normalized_attribute(condition, values, eligible, False)
        alternate = normalized_attribute(condition, different_ref, eligible, False)
        self.assertEqual(actual[2], 0.)
        self.assertEqual(alternate[3], 0.)
        self.assertNotAlmostEqual(float(actual[2]-actual[1]), float(alternate[2]-alternate[1]))

    def test_icr_unaccepted_condition_does_not_change_full_ranking(self):
        ids = np.array(list("abcd"))
        scores = np.array([1., .81, .8, .79])
        vectors = np.array([[1, 0], [.8, .1], [.7, .2], [0, 1.]])
        full = {"full": np.array([0.,1.])}
        config = Config(3, permitted=("full",))
        original = icr(scores, ids, ("a",), vectors, full, config)
        condition = icr(scores, ids, ("a",), vectors, {**full, "condition:one": np.array([1.,0.])}, config)
        np.testing.assert_array_equal(original.order, condition.order)
        np.testing.assert_array_equal(original.scores, condition.scores)

    def test_acm_gate_falls_back_exactly_even_for_large_evidence(self):
        ids = np.array(list("abcd"))
        base = np.array([.8,.7,.6,.5])
        cond = {"attribute":"color","operation":"set","target":"blue"}
        result = acm(base, ids, ("a",), [(cond,np.array([0.,0.,0.,20.]))], Config(2,expand=True))
        self.assertEqual(ids[result.order].tolist(),["b","c","d"])
        np.testing.assert_array_equal(result.scores,base)

    def test_icr_candidate_budget_shared_reference_exclusion_and_residual_bound(self):
        ids = np.array(list("abcdef"))
        scores = np.array([1.,.81,.8,.79,.75,.7])
        gallery = np.array([[1,0],[.8,.1],[.7,.2],[.6,.3],[.5,.4],[0,1.]])
        views = {"full":np.array([0.,1.]),"counter":np.array([1.,0.])}
        config = Config(5,expand=True,strength=1,bound=.15,permitted=("full","contrast"))
        result = icr(scores,ids,("a",),gallery,views,config)
        self.assertEqual(len(np.unique(result.pool)),5)
        self.assertNotIn(0,result.order)
        self.assertLessEqual(np.abs(result.detail["residual"]).max(),.15)
        fallback = icr(scores,ids,("a",),gallery,views,Config(5,expand=True))
        np.testing.assert_array_equal(fallback.order, baseline(scores,ids,("a",),5).order)


if __name__ == "__main__":
    unittest.main()
