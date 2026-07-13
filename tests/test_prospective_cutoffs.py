import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from hawkes_baseline import predict_final_depth, predict_reach24h
from train_eval import derive_targets


class ProspectiveCutoffTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.DiGraph()
        self.graph.add_node("a", platform="weibo", hours_since_t0=0.0)
        self.graph.add_node("b", platform="zhihu", hours_since_t0=10.0)
        self.graph.add_node("c", platform="bilibili", hours_since_t0=20.0)
        self.graph.add_node("d", platform="douyin", hours_since_t0=30.0)
        self.edges = [
            {"arrival_hour": 10.0},
            {"arrival_hour": 20.0},
            {"arrival_hour": 30.0},
        ]

    def test_task_cutoffs_precede_targets(self):
        _, reach_cutoff, depth_cutoff, final_depth = derive_targets(
            self.graph, self.edges)
        self.assertEqual(reach_cutoff, 0)  # only the 10h edge is visible at 12h
        self.assertEqual(depth_cutoff, 1)  # 10h and 20h edges are visible at 24h
        self.assertEqual(final_depth, 4)

    def test_hawkes_forecasts_condition_only_on_prefix(self):
        mu = np.zeros(4)
        excitation = np.zeros((4, 4))
        hours = np.array([0.0, 20.0, 30.0])
        marks = np.array([0, 1, 2])

        reach = predict_reach24h(
            mu, excitation, 1.0, hours, marks,
            observation_hour=12.0, target_hour=24.0, n_sims=2)
        depth, _ = predict_final_depth(
            mu, excitation, 1.0, hours, marks,
            observation_hour=24.0, horizon=504.0, n_sims=2)

        self.assertEqual(reach, 0.0)
        self.assertEqual(depth, 2)  # the 30h platform is not visible at 24h


if __name__ == "__main__":
    unittest.main()
