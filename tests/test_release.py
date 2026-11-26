import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cuelens.cir.metrics import jsonl
from cuelens.cir.protocol import REPORTS, check_release, freeze
from cuelens.cir.ranking import candidate_pool, partition_rank
from config import ROOT, Settings
from utils.cache import read_json


class ReleaseChecks(unittest.TestCase):
    def test_frozen_release_and_replay(self):
        receipt = check_release()
        e1 = read_json(REPORTS / "e1.json")
        split = read_json(REPORTS / "split.json")
        self.assertEqual(receipt["test_queries"], e1["n"])
        self.assertEqual(len(split["queries"]["test"]), e1["n"])
        replay = jsonl(REPORTS / "e3.jsonl")
        self.assertEqual(len(replay), receipt["visual_queries"])
        for row in replay:
            excluded = {row["reference"], row["alternate"]}
            self.assertTrue(all(excluded.isdisjoint({x["image_id"] for x in v["top"]})
                                for v in row["methods"].values()))
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"VECTO_ARTIFACTS": folder}):
            self.assertEqual(freeze(Settings.from_env())["method"], read_json(REPORTS / "frozen.json")["method"])
            self.assertTrue((Path(folder) / "results/phase11/frozen.json").is_file())

    def test_fixed_candidate_budget_and_stable_order(self):
        full = np.arange(8)
        auxiliary = np.array([7,0,6,1,3,2,5,4])
        pool = candidate_pool((full,auxiliary),(2,2),4)
        np.testing.assert_array_equal(pool,[0,1,7,2])
        order = partition_rank(full,np.array(list("abcdefgh")),pool,np.zeros(8))
        self.assertEqual(len(set(order)),len(full))
        np.testing.assert_array_equal(order[:4],[0,1,2,7])

    def test_demo_without_external_assets(self):
        from streamlit.testing.v1 import AppTest
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"VECTO_ARTIFACTS": folder, "VECTO_FASHIONIQ": folder}):
            overview = AppTest.from_file(ROOT / "app.py", default_timeout=45).run()
            self.assertFalse(overview.exception,[e.message for e in overview.exception])
            self.assertIn("条件化多查询检索",[w.value for w in overview.subheader])
            source = """
from config import Settings
from web.cir_experiments import experiments
experiments(Settings.from_env())
"""
            reports = AppTest.from_string(source, default_timeout=45).run()
            self.assertFalse(reports.exception,[e.message for e in reports.exception])
            self.assertIn("E1 新留出集检索质量",[w.value for w in reports.subheader])
            for section in ("RQ2 多向量聚合","RQ3 可靠性排序","RQ4 质量与效率"):
                reports.radio(key="p11-rq").set_value(section).run()
                self.assertFalse(reports.exception,[e.message for e in reports.exception])
            search = AppTest.from_string("from config import Settings\nfrom web.cuelens_pages import search_hub\nsearch_hub(Settings.from_env())", default_timeout=45).run()
            self.assertFalse(search.exception,[e.message for e in search.exception])
            for option in ("跨类别样式", "传统文本 / 整图搜索"):
                search.radio(key="cue-mode").set_value(option).run()
                self.assertFalse(search.exception,[e.message for e in search.exception])
