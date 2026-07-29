"""
Unit tests for metrics.precision_recall_at_k.

Run with:  python -m unittest tests.py -v
or simply: python tests.py

Each test's expected value is computed by hand in the docstring/comments
so that a reader can verify the implementation independently, rather than
trusting the code to check itself.
"""
import unittest
from metrics import precision_recall_at_k


class TestPrecisionRecallAtK(unittest.TestCase):

    def test_hand_worked_single_user(self):
        """
        One synthetic user, 5 rated items, k=3, threshold=3.5.

        (est, true) pairs, in the order given to the function:
          item1: est=4.8, true=5.0   -> relevant (true>=3.5)
          item2: est=4.5, true=2.0   -> NOT relevant
          item3: est=4.0, true=4.0   -> relevant
          item4: est=3.0, true=4.5   -> relevant, but est below threshold
          item5: est=1.0, true=1.0   -> NOT relevant

        Sorted by est descending: item1 (4.8), item2 (4.5), item3 (4.0),
        item4 (3.0), item5 (1.0).

        Top-3 by predicted rating: item1, item2, item3.

        n_rel (true >= 3.5, over ALL items) = item1, item3, item4 -> 3
        n_rec_k (top-3 items with est >= 3.5) = item1, item2, item3 -> 3
        n_rel_and_rec_k (top-3 AND true>=3.5 AND est>=3.5)
            = item1 (yes), item2 (true=2.0, no), item3 (yes) -> 2

        Expected precision@3 = 2 / 3 = 0.6667
        Expected recall@3    = 2 / 3 = 0.6667
        """
        predictions = [
            ("u1", "item1", 5.0, 4.8, None),
            ("u1", "item2", 2.0, 4.5, None),
            ("u1", "item3", 4.0, 4.0, None),
            ("u1", "item4", 4.5, 3.0, None),
            ("u1", "item5", 1.0, 1.0, None),
        ]
        precisions, recalls = precision_recall_at_k(predictions, k=3, threshold=3.5)

        self.assertAlmostEqual(precisions["u1"], 2 / 3, places=4)
        self.assertAlmostEqual(recalls["u1"], 2 / 3, places=4)

    def test_perfect_predictions(self):
        """
        If predicted ratings exactly match true ratings and all are above
        threshold, precision and recall must both be 1.0.
        """
        predictions = [
            ("u2", "item1", 5.0, 5.0, None),
            ("u2", "item2", 4.0, 4.0, None),
            ("u2", "item3", 4.5, 4.5, None),
        ]
        precisions, recalls = precision_recall_at_k(predictions, k=3, threshold=3.5)
        self.assertAlmostEqual(precisions["u2"], 1.0, places=4)
        self.assertAlmostEqual(recalls["u2"], 1.0, places=4)

    def test_no_relevant_items(self):
        """
        If a user has no items with true rating >= threshold, recall's
        denominator (n_rel) is 0. The implementation must guard against
        division by zero and return 0.0 rather than raising or returning NaN.
        """
        predictions = [
            ("u3", "item1", 1.0, 4.0, None),
            ("u3", "item2", 2.0, 3.9, None),
        ]
        precisions, recalls = precision_recall_at_k(predictions, k=2, threshold=3.5)
        self.assertEqual(recalls["u3"], 0.0)

    def test_no_recommended_items(self):
        """
        If none of a user's top-K predictions clear the threshold,
        precision's denominator (n_rec_k) is 0. Must return 0.0, not raise.
        """
        predictions = [
            ("u4", "item1", 5.0, 2.0, None),
            ("u4", "item2", 4.5, 1.5, None),
        ]
        precisions, recalls = precision_recall_at_k(predictions, k=2, threshold=3.5)
        self.assertEqual(precisions["u4"], 0.0)

    def test_multiple_users_are_independent(self):
        """Metrics for one user must not be affected by another user's data."""
        predictions = [
            ("u5", "item1", 5.0, 5.0, None),
            ("u6", "item1", 1.0, 4.5, None),  # bad prediction for u6
        ]
        precisions, recalls = precision_recall_at_k(predictions, k=1, threshold=3.5)
        self.assertAlmostEqual(precisions["u5"], 1.0, places=4)
        self.assertAlmostEqual(precisions["u6"], 0.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
