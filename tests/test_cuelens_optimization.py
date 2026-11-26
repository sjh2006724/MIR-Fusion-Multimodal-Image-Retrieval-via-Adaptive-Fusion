import unittest
from types import SimpleNamespace

import numpy as np

from cuelens.features import HSV
from cuelens.opt_rank import FINAL, NO_BINDING, V1, base_config, collect, relative, rerank, role
from cuelens.search import Calibration, Query, Search, scale


class OptimizedRankTests(unittest.TestCase):
    def test_category_phrases(self):
        self.assertTrue(role("Cup GLASS mugs", "a mug"))
        self.assertTrue(role("coffee table; dining tables", "a dining table"))
        self.assertTrue(role("purse", "black handbags", ("handbag",)))
        self.assertFalse(role("cupboard", "cup"))
        self.assertFalse(role("sweatshirt", "shirt"))
        self.assertFalse(role("dining chair", "dining table"))

    def test_smooth_calibration_recovers_order_below_old_floor(self):
        self.assertEqual(scale(.1, (.25, 1)), scale(.2, (.25, 1)))
        self.assertLess(relative(.1, (.2, .06)), relative(.2, (.2, .06)))
        self.assertLess(relative(.6, (.2, .06)), relative(.7, (.2, .06)))

    def test_unknown_preserves_global_text_and_binding(self):
        regions = [
            SimpleNamespace(id="m", box=(0, 0, 5, 5), label="cup glass mug", confidence=.7),
            SimpleNamespace(id="t", box=(5, 5, 10, 10), label="table", confidence=.8),
        ]
        g = SimpleNamespace(info={"vocabulary": ["mug", "table"]}, roots=[[0, 1], []],
                            photos=[SimpleNamespace(id="x"), SimpleNamespace(id="y")], regions=regions,
                            vectors={"global": np.array([[.28, 0.], [.45, 0.]]),
                                     "semantic": np.array([[.25, 0.], [.29, 0.]]),
                                     "color": np.array([[.2, 0.], [.98, 0.]])},
                            children={0: [0], 1: [1]})
        engine = Search(g, None)
        query = Query((0, 0, 10, 10), "color", "a mug")
        values = {"text": np.array([1., 0.]), "attribute": np.array([1., 0.]), "scene": None}
        records, _ = collect(engine, query, values, [0, 1])
        config = base_config(records)
        output = rerank(query, records, config, (V1,), 2, Calibration())[V1]
        fallback, match = output
        self.assertEqual(fallback.photo, 1)
        self.assertEqual(fallback.score, fallback.text)
        self.assertEqual(fallback.global_text_raw, .45)
        self.assertEqual(fallback.unknown_reason, "no reliable target region")
        self.assertIsNone(fallback.visual)
        self.assertEqual(match.object_id, "m")
        self.assertEqual(match.region_id, "m")
        self.assertEqual(match.visual_raw, .2)
        self.assertEqual(match.text_raw, .29)

    def test_acbr_keeps_semantic_and_visual_evidence_on_same_object(self):
        query = Query((0, 0, 10, 10), "color", "mug")
        photo = {"photo": 0, "text_raw": .35, "text_global_raw": .35, "scene_raw": None,
                 "redetection_attempted": False, "facet": "color"}
        for index, (label, affinity) in enumerate((("cup glass mug", .18), ("table", .95))):
            box = (index, 0, index + 1, 1)
            photo.setdefault("regions", []).append({
                "row": index, "id": label, "box": box, "confidence": .8, "lexical": role(label, query.target_text),
                "text_raw": .32, "visual_raw": [affinity], "color_raw": [], "extra_raw": [],
                "child_rows": [index], "child_ids": [label], "child_boxes": [box], "redetected": False,
            })
        config = base_config([photo])
        config |= {"reliable": {"color": True}, "lambda_by_facet": {"color": .25},
                   "feature_choice": {"color": HSV}, "selected_visual": config["visual"]}
        results = rerank(query, [photo], config, (FINAL, NO_BINDING), 1, Calibration())
        bound, unbound = results[FINAL][0], results[NO_BINDING][0]
        self.assertEqual(bound.object_id, bound.region_id)
        self.assertEqual(unbound.object_id, "cup glass mug")
        self.assertEqual(unbound.region_id, "table")
        self.assertLess(bound.visual_residual, 0)
        self.assertGreater(unbound.visual_residual, 0)
        config["reliable"]["color"] = False
        fallback = rerank(query, [photo], config, (FINAL,), 1, Calibration())[FINAL][0]
        self.assertEqual(fallback.score, fallback.text)
        self.assertIsNone(fallback.object_box)


if __name__ == "__main__":
    unittest.main()
