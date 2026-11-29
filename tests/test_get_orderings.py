import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np

from rbr_weight_fitter import RBR_ExampleWithMetadata, RBRWeightFitter


class GetOrderingsTest(unittest.TestCase):
    def test_grouped_pairs_match_original_order_and_orientation(self):
        orderings = {"best": ["middle", "worst"], "middle": ["worst"], "worst": []}
        rows = [
            ("a", "worst"),
            ("b", "best"),
            ("a", "best"),
            ("b", "worst"),
            ("a", "middle"),
            ("c", "best"),
            ("a", "best"),
        ]
        examples = [
            RBR_ExampleWithMetadata(prompt, str(i), "type", label)
            for i, (prompt, label) in enumerate(rows)
        ]
        fitter = RBRWeightFitter([], examples, orderings)
        expected = []
        for i1, i2 in combinations(range(len(examples)), 2):
            first, second = examples[i1], examples[i2]
            if first.convo_prompt != second.convo_prompt:
                continue
            if second.completion_label in orderings[first.completion_label]:
                expected.append([i1, i2, 1])
            elif first.completion_label in orderings[second.completion_label]:
                expected.append([i2, i1, 1])

        original_rng = np.random.default_rng
        with patch("rbr_weight_fitter.np.random.default_rng", side_effect=lambda: original_rng(73)):
            actual = fitter.get_orderings().tolist()
        original_rng(73).shuffle(expected)
        self.assertEqual(actual, expected)

    def test_no_comparable_pairs(self):
        examples = [RBR_ExampleWithMetadata(str(i), "", "type", "best") for i in range(3)]
        fitter = RBRWeightFitter([], examples, {"best": []})
        self.assertEqual(fitter.get_orderings().numel(), 0)


if __name__ == "__main__":
    unittest.main()
