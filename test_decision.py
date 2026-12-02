import unittest

from decision import decide


class DecisionTests(unittest.TestCase):
    def test_high_confidence_and_known_vocabulary(self):
        self.assertEqual(decide([0.1, 0.1, 0.8, 0], 0.8)["category"], "business")

    def test_vocabulary_gate_is_independent(self):
        item = decide([0.1, 0.1, 0.8, 0], 0.2)
        self.assertIsNone(item["category"])
        self.assertEqual(item["review_reasons"], ["unusual_vocabulary"])

    def test_invalid_probabilities_are_rejected(self):
        with self.assertRaises(ValueError):
            decide([1.0] * 4, 0.8)
