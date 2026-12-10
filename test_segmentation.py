from unittest import TestCase

from src.pipeline import claim_sentences


class ClaimSegmentationTests(TestCase):
    def test_versions_negation_and_command(self):
        self.assertEqual(
            list(
                claim_sentences(
                    "Version 5.2.1 supports the driver. Do not run `tool --reset`."
                )
            ),
            ["Version 5.2.1 supports the driver.", "Do not run `tool --reset`."],
        )

    def test_abbreviation(self):
        self.assertEqual(
            len(list(claim_sentences("Use a supported version, e.g. 5.2."))), 1
        )
