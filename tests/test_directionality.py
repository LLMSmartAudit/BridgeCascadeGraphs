import sys
import unittest
from pathlib import Path


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from build_cascade_graphs import build_event_graph
from train_eval import platform_influence_score, platforms_observed_by


class DirectionalityTests(unittest.TestCase):
    def setUp(self):
        self.event = {
            "posts": [
                {"post_id": "late", "platform": "weibo",
                 "timestamp": "2025-01-01T10:00:00+00:00"},
                {"post_id": "early", "platform": "zhihu",
                 "timestamp": "2025-01-01T00:00:00+00:00"},
            ],
            "bridge_pairs": [["late", "early"]],
            "scored_pairs": [{
                "post_a_id": "late", "post_b_id": "early", "label": 1,
                "s1": 0.1, "s2": 0.2, "s3": 0.3, "s4": 0.4,
                "phase": "emergence",
            }],
        }

    def test_reverse_ordered_pair_is_oriented_not_dropped(self):
        graph = build_event_graph("event", self.event)
        self.assertEqual(list(graph.edges()), [("early", "late")])
        self.assertEqual(graph.edges["early", "late"]["dt_hours"], 10.0)

    def test_pis_uses_temporal_edge_direction(self):
        graph = build_event_graph("event", self.event)
        rows = {row["platform"]: row for row in
                platform_influence_score({"event": graph})}
        self.assertEqual(rows["zhihu"]["originations"], 1)
        self.assertEqual(rows["weibo"]["receptions"], 1)

    def test_platform_visibility_uses_post_time(self):
        graph = build_event_graph("event", self.event)
        self.assertEqual(platforms_observed_by(graph, 5.0), {"zhihu"})
        self.assertEqual(platforms_observed_by(graph, 10.0), {"zhihu", "weibo"})


if __name__ == "__main__":
    unittest.main()
