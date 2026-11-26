import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from cuelens.features import crop, describe
from cuelens.metrics import quality
from cuelens.paco import Paco
from cuelens.regions import propose
from cuelens.search import IMAGE, JOINT, REWRITE, TEXT, UNBOUND, Calibration, Query, Search
from evaluation.runs import atomic_json


class CueLensTests(unittest.TestCase):
    def test_local_descriptors_and_parent_bounds(self):
        image = Image.new("RGB", (100, 80), "red")
        regions = propose(image, 0, 0, region_cap=2)
        for index, region in enumerate(regions):
            self.assertLessEqual(region.parent, index)
            parent = regions[region.parent].box
            box = region.box
            self.assertTrue(parent[0] <= box[0] < box[2] <= parent[2])
            self.assertTrue(parent[1] <= box[1] < box[3] <= parent[3])
        for facet, dimension in (("color", 152), ("pattern", 26)):
            vector = describe(crop(image, regions[1].box), facet)
            self.assertEqual(vector.shape, (dimension,))
            self.assertAlmostEqual(float(np.linalg.norm(vector)), 1., places=6)

    def test_binding_uses_attribute_from_same_parent(self):
        region = SimpleNamespace(label="Unknown", confidence=None)
        gallery = SimpleNamespace(
            vectors={"semantic": np.array([[1., 0], [0, 1.], [.75, .25]]),
                     "global": np.array([[1., 0], [.75, .25]]),
                     "color": np.array([[0, 1.], [1., 0], [.75, .25]])},
            regions=[region, region, region],
            roots=[[0, 1], [2]], children={0:[0], 1:[1], 2:[2]}, info={"vocabulary":[]},
        )
        features = {"text": np.array([1., 0]), "attribute": np.array([1., 0]),
                    "region_ref": np.array([1., 0]), "scene":None}
        query = Query((0, 0, 10, 10), "color", "a handbag")
        result = Search(gallery, None)._rank(query, features, [JOINT, UNBOUND], [0, 1],
                                             Calibration(text=(0, 1), visual=(0, 1)), [], [], 2)
        self.assertEqual(result[JOINT][0].photo, 1)
        self.assertEqual(result[UNBOUND][0].photo, 0)
        self.assertEqual(result[JOINT][0].object_row, result[JOINT][0].region_row)

    def test_unknown_is_not_labeled_negative(self):
        pool = {"a":{"grade":None}, "b":{"grade":2, "joint":True}, "c":{"grade":1, "joint":True}}
        score = quality([{"image_id":"a"}, {"image_id":"unjudged"}, {"image_id":"b"}], pool)
        self.assertEqual(score["precision10_judged"], 1)
        self.assertAlmostEqual(score["unknown_rate"], 2 / 3)
        self.assertEqual(score["pool_recall10"], .5)

    def test_caption_rewrite_uses_own_recall_and_joins_fixed_pool(self):
        engine = Search(None, None)
        engine.candidates = lambda *args: ([0], [1])
        engine.rewrite_candidates = lambda *args: [2]
        engine._rank = lambda q, features, methods, candidates, *args: {method: candidates for method in methods}
        query = Query((0, 0, 10, 10), "color", "a handbag")
        methods = (TEXT, IMAGE, REWRITE, JOINT)
        ranked, _ = engine.run(query, None, k=1, depth=1, methods=methods, prepared={})
        self.assertEqual(ranked, {TEXT: [0], IMAGE: [1], REWRITE: [2], JOINT: [0, 1]})
        fixed, _ = engine.run(query, None, k=1, depth=1, methods=methods, fixed=True, prepared={})
        self.assertEqual(fixed, dict.fromkeys(methods, [0, 1, 2]))

    def test_low_confidence_target_and_second_reference_use_parent_binding(self):
        candidate = SimpleNamespace(label="handbag", confidence=.26)
        gallery = SimpleNamespace(
            vectors={"semantic": np.array([[1., 0], [1., 0], [1., 0]]),
                     "global": np.array([[1., 0], [1., 0]]),
                     "color": np.array([[1., 0], [0., 1.], [.8, .6]]),
                     "pattern": np.array([[0., 1.], [1., 0], [.9, .4]])},
            regions=[candidate] * 3, roots=[[0, 1], [2]], children={0: [0], 1: [1], 2: [2]},
            info={"vocabulary": ["handbag"]},
        )
        query = Query((0, 0, 10, 10), "color", "a handbag", extra_box=(0, 0, 10, 10), extra_facet="pattern")
        features = {key: np.array([1., 0]) for key in ("text", "attribute", "region_ref", "extra_attribute")}
        features["scene"] = None
        result = Search(gallery, None)._rank(query, features, (JOINT,), [0, 1], Calibration(), [], [], 2)[JOINT]
        self.assertEqual(result[0].photo, 1)
        self.assertEqual(result[0].extra_region_row, 2)
        self.assertEqual(result[0].status, "Unknown")

    def test_paco_reads_object_and_part_coverage(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            images = root / "train2017"
            images.mkdir()
            Image.new("RGB", (20, 20)).save(images / "000001.jpg")
            metadata = root / "annotations.json"
            atomic_json(metadata, {
                "images": [{"id": 1, "coco_url": "https://images.cocodataset.org/train2017/000001.jpg"}],
                "categories": [{"id": 1, "name": "handbag"}, {"id": 2, "name": "handbag:strap"}],
                "attributes": [{"id": 1, "name": "striped"}],
                "annotations": [
                    {"image_id": 1, "category_id": 1, "attribute_ids": [1]},
                    {"image_id": 1, "category_id": 2, "attribute_ids": []},
                ],
            })
            paco = Paco(metadata, "val")
            self.assertEqual(paco.object_names(), ["handbag"])
            self.assertEqual(list(paco.images(root))[0].file, images / "000001.jpg")
            info = paco.coverage()
            self.assertEqual((info["objects"], info["parts"], info["without_known_attributes"]), (1, 1, 1))
            self.assertEqual(info["coverage"][0]["count"], 1)
