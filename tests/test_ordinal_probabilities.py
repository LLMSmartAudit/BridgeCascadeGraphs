import sys
import unittest
from pathlib import Path

import torch


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from models import ordered_ordinal_logits, ordinal_depth_logits_to_probs


class OrdinalProbabilityTests(unittest.TestCase):
    def test_cumulative_logits_are_ordered(self):
        raw = torch.tensor([[0.2, -4.0, 3.0], [-1.0, 2.0, -2.0]])
        ordered = ordered_ordinal_logits(raw)
        self.assertTrue(torch.all(ordered[:, 0] >= ordered[:, 1]))
        self.assertTrue(torch.all(ordered[:, 1] >= ordered[:, 2]))

    def test_class_probabilities_are_valid(self):
        raw = torch.randn(32, 3)
        probs = ordinal_depth_logits_to_probs(raw)
        self.assertTrue(torch.all(probs >= 0))
        self.assertTrue(torch.allclose(
            probs.sum(dim=1), torch.ones(32), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
