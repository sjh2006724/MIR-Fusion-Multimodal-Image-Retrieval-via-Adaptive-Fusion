import unittest

import numpy as np

from cuelens.cir.dataset import Query
from cuelens.cir_bpl.actions import BASE, SIMPLE, Context
from cuelens.comir.prepare import pca
from cuelens.comir.runtime import explain, frozen_policy


class CoMIRChecks(unittest.TestCase):
    def test_frozen_fusion_and_perturbed_alpha(self):
        rng = np.random.default_rng(17)
        ids = np.array([f"img{i:03d}" for i in range(150)])
        csm,qwen = rng.random((2,len(ids)))
        q = Query("case","dress","img006",("make it red","long sleeves"))
        policy = frozen_policy()
        baseline = Context(q,ids,csm,qwen)
        ctx,result,_,records,_ = explain(q,ids,csm,qwen,policy)
        np.testing.assert_array_equal(ctx.fused,baseline.fused)
        self.assertNotIn("img006",ids[result])
        self.assertEqual(set(result),set(baseline.base))
        self.assertLessEqual(sum(r["selected"] for r in records),1)
        no_aux,after,_,_,_ = explain(q,ids,csm,qwen,policy,alpha=0.,utility=1.)
        np.testing.assert_array_equal(no_aux.fused[100:],baseline.base[100:])
        np.testing.assert_array_equal(after,no_aux.fused)

    def test_stable_pca_replays_query_coordinates(self):
        x = np.random.default_rng(17).random((100,16)).astype(np.float32)
        projected,mean,axes = pca(x)
        self.assertEqual(projected.shape,(100,2))
        np.testing.assert_allclose((x-mean) @ axes,projected)
        np.testing.assert_allclose(axes.T @ axes,np.eye(2),atol=1e-6)
