import unittest

import numpy as np
from PIL import Image

from cuelens.phase5.attribute_ranking import bounded_delta
from cuelens.phase5.patch_matching import Patches,PatchCache,components,evidence,letterbox,spatial_weights


def bundle(vectors):
    n=len(vectors)
    return Patches(np.asarray(vectors,dtype="f"),np.stack((np.arange(n),np.arange(n)),axis=-1),
                   np.ones(n,dtype="f"),None,None,None,None,None,1.)


class Phase5Patches(unittest.TestCase):
    def test_maxsim_and_short_topk(self):
        q=bundle([[1.,0.]])
        same=bundle([[1.,0.]])
        other=bundle([[0.,1.]])
        self.assertGreater(components(q,same,k=3)["forward"],components(q,other)["forward"])
        self.assertIsNone(components(q,bundle([])))
        self.assertEqual(evidence(q,same,components(q,same))[0]["candidate"],[0.,0.])

    def test_letterbox_does_not_score_padding(self):
        _,keep,coords,_,_=letterbox(Image.new("RGB",(112,224),"red"),224,14)
        self.assertEqual(int(keep.sum()),128)
        self.assertTrue(np.all((coords>=0)&(coords<=1)))

    def test_weight_normalisation_and_cache_coordinates(self):
        np.testing.assert_allclose(spatial_weights(np.array([0,.5,1.]),True).sum(),1.)
        first=PatchCache(None,"model","test",224)
        second=PatchCache(None,"model","test",336)
        self.assertNotEqual(first.key("a",(0,0,10,10)),second.key("a",(0,0,10,10)))
        self.assertNotEqual(first.key("a",(0,0,10,10)),first.key("a",(0,0,9,10)))
        self.assertAlmostEqual(bounded_delta(.5,1.,1.,1.,.3,.5),.65)
        self.assertEqual(bounded_delta(.5,0.,1.,1.,.3,.5),.5)


    def test_target_binding_does_not_borrow_a_stronger_patch(self):
        from cuelens.phase5.attribute_ranking import ALM, UNBOUND, rank

        def region(identifier, score, eligible):
            return {"parent": identifier, "child": identifier, "text_local": .2, "eligible": eligible,
                    "region_id": f"region-{identifier}", "object_id": f"object-{identifier}",
                    "region_box": [0, 0, 10, 10], "object_box": [0, 0, 10, 10],
                    "patch": {"forward": score, "unweighted_topk": score, "reverse": score,
                              "maxima": [score], "weights": [1.], "reverse_allowed": True, "q_n": 1, "r_n": 32,
                              "matches": [], "quality": 1., "lab": .5, "gabor": .4, "lbp": .4, "mean": .5, "cls": .5}}

        cfg = {"text": [.2, .1], "category": [.2, .1], "category_floor": .0,
               "facets": {"pattern": {"patch": [.5, .1], "weighted": True, "rho": 0.,
                                      "beta": 0., "tau": .55, "visual_weights": {"patch": 1.},
                                      "lambda": .3, "neutral": .5}}}
        row = {"photo": 0, "caption": None, "t_global": .2, "text_raw": .2,
               "branches": [region(0, .4, True), region(1, .9, False)]}
        outcomes=rank([row],"pattern",cfg,(ALM,UNBOUND))
        self.assertEqual(outcomes[ALM][0].object_id, "object-0")
        self.assertEqual(outcomes[UNBOUND][0].object_id, "object-1")
        self.assertLess(outcomes[ALM][0].visual_residual, 0.)
        changed=row | {"branches": [region(0,.72,True), region(1,.95,False)]}
        self.assertGreater(rank([changed],"pattern",cfg,(ALM,))[ALM][0].score,outcomes[ALM][0].score)
        missing=row | {"branches": [region(1,.95,False)]}
        self.assertIsNone(rank([missing],"pattern",cfg,(ALM,))[ALM][0].visual)

    def test_native_modalities_do_not_share_withheld_input(self):
        from cuelens.phase5.multimodal import pair_messages

        for mode in ("T", "V", "TV"):
            chat, images=pair_messages(mode,"target distinctive","pattern","reference","candidate")
            self.assertEqual("target distinctive" in str(chat), mode!="V")
            self.assertEqual("reference" in images, mode!="T")
            self.assertIn("candidate", images)
