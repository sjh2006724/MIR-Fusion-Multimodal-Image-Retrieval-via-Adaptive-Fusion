"""Phase 11 candidate boundaries and split-condition fallback regressions."""
import unittest

import numpy as np

from cuelens.cir.dataset import Query
from cuelens.cir.scoring import evidence
from cuelens.cir.care import combine_qualified, condition_statistics, corrected
from cuelens.cir.encoding import query_plan
from cuelens.cir.ranking import candidate_pool, ordered_window, partition_rank


class Phase11Ranking(unittest.TestCase):
    def test_union_quota_deduplicates_and_refills(self):
        a = np.arange(8)
        b = np.array([7, 0, 6, 1, 3, 2, 5, 4])
        k = candidate_pool((a,b),(2,2),4)
        np.testing.assert_array_equal(k,[0,1,7,2])
        pool = candidate_pool((a,b),(3,2),5)
        self.assertEqual(set(pool),{0,1,2,3,7})
        with self.assertRaises(ValueError):
            candidate_pool((a,b),(2,2),3)

    def test_partition_rank_preserves_tail_and_id_ties(self):
        base = np.array([0,1,2,3,4])
        scores = np.array([.4,.3,.6,.2,.6])
        ids = np.array(['b','c','d','e','a'])
        order = partition_rank(base,ids,np.array([4,2]),scores)
        np.testing.assert_array_equal(order,[4,2,0,1,3])

    def test_window_amendment_is_bounded(self):
        gen = np.random.default_rng(15)
        raw = gen.normal(.4,.12,(400,32)).astype(np.float32)
        ids = np.array([f"i{i:04}" for i in range(400)])
        ev = evidence(raw,raw.max(axis=1),ids,(),6,2)
        pool = ev["order"][::2][:100]
        order,score = ordered_window(ev,ids,pool,.65,100)
        self.assertEqual(set(order[:100]),set(pool))
        np.testing.assert_array_equal(order[100:],ev["order"][~np.isin(ev["order"],pool)])
        self.assertLessEqual(float(np.abs(score-ev["features"][:,0]).max()),.200001)

    def test_conditions_preserve_comparisons_and_fall_back_on_conflict(self):
        q = Query("example","shirt","photo",("has longer sleeves","is darker"))
        self.assertEqual(query_plan(q,"clauses")["texts"],q.captions)
        self.assertEqual(set(query_plan(q,"attributes")["texts"]),{"has longer sleeves","is darker in color"})
        bad = Query("example","shirt","photo",("is red","is blue"))
        self.assertEqual(query_plan(bad,"attributes")["texts"],())
        same = Query("example","shirt","photo",("is darker","is darker"))
        self.assertEqual(len(query_plan(same,"clauses")["texts"]),1)
        self.assertFalse(query_plan(same,"clauses")["complementary"])

    def test_consistency_requires_complementary_arms(self):
        stats = {"means":np.array([.5,1.]),"minima":np.array([.1,.9]),"active":False}
        np.testing.assert_array_equal(combine_qualified(stats,.5),stats["means"])
        np.testing.assert_allclose(combine_qualified(stats | {"active":True},.5),[.30,.95])
        grid = np.zeros((0,4,32))
        v = np.eye(1,256).reshape(-1)
        ids = np.array(["a","b","c","d"])
        full = np.arange(4,dtype=np.float32)
        ev = {"order":np.array([3,2,1,0])}
        st = condition_statistics(grid,np.empty((0,256)),full,ev,v,ids,(),{"complementary":False})
        rank, scores = corrected(ev,ids,ev["order"],full,ev["order"][:2],st,.5,.35)
        np.testing.assert_array_equal(rank,ev["order"])
        np.testing.assert_array_equal(scores,full)


if __name__=="__main__":
    unittest.main()
