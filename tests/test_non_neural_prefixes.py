import sys
import unittest
from pathlib import Path

import numpy as np


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from run_non_neural_cv import AGGREGATE_FEATURE_DIM, aggregate_features


def edge(arrival, src="weibo", dst="zhihu", score=0.5):
    return {
        "src_platform": src, "dst_platform": dst,
        "s1": score, "s2": score, "s3": score, "s4": score,
        "phase": "emergence", "dt_hours": 1.0,
        "arrival_hour": arrival,
    }


class NonNeuralPrefixTests(unittest.TestCase):
    def test_schema_dimension(self):
        self.assertEqual(len(aggregate_features([edge(1.0)], 0)),
                         AGGREGATE_FEATURE_DIM)

    def test_future_edge_cannot_change_prefix_features(self):
        edges = [edge(1.0), edge(20.0, dst="bilibili", score=0.9)]
        before = aggregate_features(edges, 0)
        edges[1].update(dst_platform="douyin", score=0.0, arrival_hour=200.0)
        after = aggregate_features(edges, 0)
        np.testing.assert_array_equal(before, after)

    def test_empty_prefix_is_zero_vector(self):
        np.testing.assert_array_equal(
            aggregate_features([edge(20.0)], -1),
            np.zeros(AGGREGATE_FEATURE_DIM, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
