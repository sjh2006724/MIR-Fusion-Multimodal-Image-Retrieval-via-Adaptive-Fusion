import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from evaluation.retrieval_benchmark import held_out_queries
from retrieval.bm25 import BM25Index, load_or_build_bm25, tokenize
from retrieval.text_search import reciprocal_rank_fusion


class RetrievalV2Tests(unittest.TestCase):
    def test_bm25_persistence_and_image_deduplication(self):
        records = [
            SimpleNamespace(captions=("dog dog on grass", "dog grass", "dog jumps")),
            SimpleNamespace(captions=("dog at home", "cat outside")),
        ]
        bundle = SimpleNamespace(manifest={"key": "gallery"}, records=records)
        with TemporaryDirectory() as directory:
            first = load_or_build_bm25(Path(directory), bundle)
            second = load_or_build_bm25(Path(directory), bundle)
            self.assertEqual(first.search("DOG!", 10), second.search("DOG!", 10))
            self.assertEqual([row for row, _ in first.search("dog", 10)], [0, 1])
            self.assertEqual(second.search("???", 10), [])
            self.assertEqual(second.search("nonexistent", 10), [])

    def test_holdout_excludes_normalized_copies_from_other_images(self):
        base = ["caption alpha", "caption beta", "caption gamma", "caption delta", "caption epsilon"]
        records = [SimpleNamespace(captions=tuple(base)) for _ in range(3)]
        queries, excluded = held_out_queries(records, seed=42, limit=1)
        for row in range(len(records)):
            self.assertTrue(any(tokenize(caption) in excluded for caption in records[row].captions))
        query_tokens = tokenize(queries[0][2])
        records.append(SimpleNamespace(captions=(" ".join(query_tokens).upper() + "!",)))
        index = BM25Index.build(records, excluded)
        self.assertNotIn(3, index.owners)
        self.assertEqual(len(index.owners), 3 * (len(base) - len(excluded)))

    def test_rrf_uses_both_image_ranks_and_keeps_branch_scores(self):
        hits = reciprocal_rank_fusion([(0, 0.9), (1, 0.8)], [(2, 10.0), (1, 8.0)], 60)
        self.assertEqual([hit.row for hit in hits], [1, 0, 2])
        self.assertAlmostEqual(hits[0].score, 2 / 62)
        self.assertEqual((hits[0].clip_rank, hits[0].clip_score), (2, 0.8))
        self.assertEqual((hits[0].bm25_rank, hits[0].bm25_score), (2, 8.0))


if __name__ == "__main__":
    unittest.main()
