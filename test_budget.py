import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.budget import reserve, settle


class BudgetTests(TestCase):
    def test_concurrent_reservations_and_settlement(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "RESOLVEAI_LEDGER": str(Path(tmp) / "budget.db"),
                    "GEMINI_BUDGET_INR": "0.1",
                    "GEMINI_ECONOMICAL_INPUT_INR_PER_MILLION": "100",
                    "GEMINI_ECONOMICAL_OUTPUT_INR_PER_MILLION": "100",
                },
            ),
        ):

            def attempt(_):
                try:
                    return reserve("economical", 100)
                except RuntimeError:
                    return None

            with ThreadPoolExecutor(max_workers=2) as pool:
                reservations = [r for r in pool.map(attempt, range(2)) if r]
            self.assertEqual(len(reservations), 1)
            self.assertAlmostEqual(
                settle(
                    reservations[0], {"promptTokenCount": 10, "totalTokenCount": 20}
                ),
                0.002,
            )
            self.assertIsNotNone(reserve("economical", 100))
