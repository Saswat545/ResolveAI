from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.validate_sufficiency import validate


class SufficiencyReviewTests(TestCase):
    def test_requires_complete_distinct_ratings(self):
        with TemporaryDirectory() as folder:
            bundles = Path(folder) / "bundles.jsonl"
            bundles.write_text('{"id":"one"}\n{"id":"two"}\n', encoding="utf8")
            ratings = Path(folder) / "ratings.csv"
            headers = "id,label,reason\n"
            first = "one,sufficient,Complete evidence\n"
            ratings.write_text(headers + first, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Missing ratings"):
                validate(bundles, ratings)
            ratings.write_text(headers + first + first, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                validate(bundles, ratings)
            ratings.write_text(
                headers + first + "two,incomplete,Missing version\n", encoding="utf8"
            )
            self.assertEqual(validate(bundles, ratings), 2)
