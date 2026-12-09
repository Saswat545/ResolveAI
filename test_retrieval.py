import unittest

from resolveai import BM25


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = BM25({"a": "queue manager restart", "b": "database restart"})

    def test_discriminating_term(self):
        self.assertEqual(self.index.search("QUEUE!")[0][0], "a")

    def test_no_matching_evidence(self):
        self.assertEqual(self.index.search("unknown"), [])
        self.assertEqual(self.index.search(""), [])

    def test_ties_and_limit(self):
        index = BM25({"z": "queue", "a": "queue"})
        self.assertEqual([key for key, _ in index.search("queue", 1)], ["a"])
