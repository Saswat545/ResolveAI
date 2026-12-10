from unittest import TestCase
from unittest.mock import MagicMock

import numpy as np

from src.multi_candidate import select_answer, version_consistent


class MultiCandidateTests(TestCase):
    def test_explicit_version_conflict(self):
        self.assertFalse(
            version_consistent("How do I update version 5.3?", "Use version 5.2.")
        )
        self.assertTrue(
            version_consistent("How do I update version 5.3?", "Use version 5.3.")
        )

    def test_abstains_if_relevance_and_entailment_filters_remove_all(self):
        pipeline = MagicMock()
        pipeline.retrieval.reranker.predict.return_value = np.array([[1.0], [-0.1]])
        pipeline.check.return_value = [{"supported": False, "relation": "neutral"}]
        passages = {
            "a": "The backup server requires a supported remote storage configuration.",
            "b": "The update service accepts a new credential from the administrator.",
        }
        answer, audit = select_answer(
            pipeline, "How does the backup update work?", passages
        )
        self.assertEqual(answer, [])
        self.assertEqual(len(audit), 2)
        self.assertEqual(pipeline.check.call_count, 1)
