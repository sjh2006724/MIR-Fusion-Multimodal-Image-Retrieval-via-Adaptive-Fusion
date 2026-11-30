"""Regression coverage for replaying real Ranking Decision Lab evidence."""

import unittest

import numpy as np

from cuelens.cir.dataset import Query
from cuelens.cir_bpl.actions import BASE, SIMPLE, hit_score, insert
from cuelens.comir.decision_lab import REPORTS, Parameters, contribution, describe, fixed_pair
from cuelens.comir.runtime import frozen_policy
from utils.cache import read_json


class DecisionLabChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = frozen_policy()
        cls.frozen = Parameters(.15,*cls.policy[-2:])

    def load(self, qid):
        row=read_json(REPORTS/"catalog.json")["cases"][qid]
        with np.load(REPORTS/"scores"/f"{qid}.npz",allow_pickle=False) as f:
            blob={k:f[k] for k in ("ids","csm","qwen")}
        blob["query"]=Query(qid,row["category"],row["reference_id"],tuple(row["captions"]))
        return row,blob

    def test_missed_opportunity_and_label_isolation(self):
        row,blob=self.load("dress-val-1230")
        ctx,result,selected,entries=describe(blob,self.policy,self.frozen,row["target"])
        _,other,_,without_labels=describe(blob,self.policy,self.frozen)
        self.assertIsNone(selected)
        np.testing.assert_array_equal(result,ctx.fused)
        np.testing.assert_array_equal(other,result)
        key=f"10:{row['target']}"
        a=entries[key]
        self.assertAlmostEqual(a["utility"],without_labels[key]["utility"])
        self.assertIsNone(without_labels[key]["actual"])
        self.assertEqual(a["actual"],1)
        self.assertEqual(a["actual_rank"],10)
        expected=insert(ctx.fused,a["action"])
        self.assertEqual(blob["ids"][expected[9]],row["target"])
        self.assertEqual(int(np.flatnonzero(ctx.fused==a["action"].candidate)[0])+1,54)
        by_feature=contribution(self.policy[0],a["features"])
        model=self.policy[0]
        log_odds=np.log(a["probability_positive"]/a["probability_negative"])
        self.assertAlmostEqual(sum(by_feature.values())+model.bias[2]-model.bias[0],log_odds)

    def test_weight_reorders_and_risk_can_disallow_all(self):
        row,blob=self.load("dress-val-1230")
        ctx,_,_,record=describe(blob,self.policy,self.frozen,row["target"])
        changed,end,chosen,updated=describe(blob,self.policy,Parameters(0.,-.05,0.),row["target"])
        self.assertTrue(np.any(ctx.fused!=changed.fused))
        self.assertIsNone(chosen)
        np.testing.assert_array_equal(end,changed.fused)
        self.assertFalse(any(v["accepted"] for v in updated.values()))
        sample=next(iter(record.values()))
        a=sample["action"]
        dc,dq,total,cross=fixed_pair(ctx,a.anchor,a.candidate,.15)
        self.assertAlmostEqual(total,dc+.15*dq)
        if cross is not None:
            self.assertAlmostEqual(dc+cross*dq,0.)

    def test_pool_limited_and_no_actions(self):
        row,blob=self.load("dress-val-1651")
        ctx,_,_,actions=describe(blob,self.policy,self.frozen,row["target"])
        idx=int(np.flatnonzero(ctx.ids==row["target"])[0])
        self.assertGreater(ctx.br[idx],100)
        self.assertTrue(all(a["actual"]<=0 for a in actions.values()))
        ids=np.asarray([f"I{i:03d}" for i in range(130)])
        csm=-np.arange(len(ids),dtype=float)
        qwen=csm.copy()
        qwen[100:110]=np.arange(10)+130
        blob={"query":Query("synthetic","dress","different",("longer sleeves","")),"ids":ids,"csm":csm,"qwen":qwen}
        ctx,result,chosen,entries=describe(blob,self.policy,Parameters(0.,.02,.10))
        self.assertEqual(entries,{})
        self.assertIsNone(chosen)
        np.testing.assert_array_equal(result,ctx.fused)
