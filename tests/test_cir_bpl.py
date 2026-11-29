import unittest

import numpy as np

from cuelens.cir.dataset import Query
from cuelens.cir_bpl.actions import Action, Context, BASE, insert, acted_rank, hit_score
from cuelens.cir_bpl.data import check_release, gallery_contract
from cuelens.cir_bpl.models import fit, grouped_folds


class BoundaryPreference(unittest.TestCase):
    def test_single_insertion_preserves_remaining_order_and_counts_both_cutoffs(self):
        ranking = np.arange(100)
        action = Action(54,9,10,55,np.zeros(25))
        result = insert(ranking,action)
        self.assertEqual(result[9],54)
        np.testing.assert_array_equal(result[result!=54],ranking[ranking!=54])
        self.assertEqual(action.maximum_gain(),1.)
        for target in (9,49,54,55,91):
            exact = int(np.flatnonzero(result==target)[0])+1
            self.assertEqual(acted_rank(action,target,target+1),exact)
        self.assertEqual(hit_score(acted_rank(action,9,10))-hit_score(10),-.5)

    def test_routes_use_same_pool_and_do_not_add_outside_targets(self):
        ids = np.array([f"{i:05}" for i in range(120)])
        q = Query("test","dress",ids[-1],("is darker","shorter hem"))
        csm = np.linspace(1,0,120)
        qwen = np.linspace(0,1,120)
        ctx = Context(q,ids,csm,qwen)
        for route in ("global20","pool10"):
            actions = ctx.propose(BASE,route)
            self.assertTrue(all(a.candidate in ctx.pool and a.position>a.boundary for a in actions))
            self.assertLessEqual(max((sum(a.boundary==k for a in actions) for k in (10,50))),5)
            self.assertTrue(all(a.features.shape==(25,) for a in actions))
        self.assertGreater(len(ctx.propose(BASE,"pool10")),len(ctx.propose(BASE,"global20")))

    def test_cross_validation_keeps_endpoint_groups_together(self):
        groups = np.array(["a","a","b","b","c","d","e","f"])
        folds = grouped_folds(groups,5)
        self.assertEqual(sorted(np.concatenate(folds).tolist()),list(range(len(groups))))
        for group in set(groups):
            self.assertEqual(sum(group in groups[fold] for fold in folds),1)
        for first, second in zip(folds,grouped_folds(groups,5),strict=True):
            np.testing.assert_array_equal(first,second)

    def test_portable_release_has_checked_weights_and_supervision(self):
        files = check_release()
        self.assertIn("weights.json", files)
        self.assertIn("supervision-manifest.json", files)
        self.assertIn("training-targets.json", files)

    def test_rebuilt_gallery_allows_runtime_changes_but_preserves_model_contract(self):
        expected = {"checkpoint_sha256":"frozen", "precision":"bfloat16", "torch":"1"}
        gallery_contract(expected, {**expected, "torch":"2"})
        with self.assertRaisesRegex(ValueError, "precision"):
            gallery_contract(expected, {**expected, "precision":"float32"})

    def test_train_only_scaling_and_normalized_logistic_output(self):
        x = np.array([[-3.,0.],[-2.,0.],[0.,0.],[.25,0.],[2.,0.],[3.,0.]])
        model = fit(x,np.array([-1,-1,0,0,1,1]),np.ones(6),(-1,0,1),1.)
        p = model.predict(np.array([[-10.,0.],[10.,0.]]))
        np.testing.assert_allclose(p.sum(axis=1),np.ones(2))
        np.testing.assert_allclose(model.mean,x.mean(axis=0))
        self.assertGreater(p[1,2],p[0,2])


if __name__ == "__main__":
    unittest.main()
