import unittest

import numpy as np

from cuelens.cir.fashionpedia_experiment import quality, query_cohort


class FashionpediaEvaluationTests(unittest.TestCase):
    def test_cohort_uses_opposite_accessory_state_as_relevance(self):
        annotations = {str(i): {0, 24} if i < 12 else {0} for i in range(24)} | {"25": {4}, "26": {4, 24}}
        queries = query_cohort(annotations)
        self.assertEqual(len(queries), 4)
        self.assertEqual(queries, query_cohort(dict(reversed(list(annotations.items())))))
        for query in queries:
            adding = query["operation"] == "add"
            self.assertEqual(24 in annotations[query["reference"]], not adding)
            self.assertEqual(24 in annotations[query["alternate"]], not adding)
            self.assertNotIn(query["alternate"], query["candidates"])
            self.assertNotIn(query["reference"], query["positives"])
            self.assertEqual(len(query["positives"]), 12)
            self.assertTrue(all((24 in annotations[iid]) == adding for iid in query["positives"]))

    def test_quality_counts_multiple_relevant_images(self):
        ids = np.array([str(i) for i in range(12)])
        result = quality(ids, np.arange(len(ids)), ["0", "3", "11"])
        self.assertEqual(result["hit10"], 1)
        self.assertAlmostEqual(result["recall10"], 2 / 3)
        self.assertAlmostEqual(result["recall50"], 1)
        self.assertAlmostEqual(result["map"], (1 + 2 / 4 + 3 / 12) / 3)
        self.assertLess(result["ndcg10"], 1)
        with self.assertRaises(ValueError):
            quality(ids, np.arange(10), ["0", "11"])
