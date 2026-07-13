"""
feature_engineering.py -- enriched (24-dim) causal edge features for Bridge Cascade
Graphs, extending the base 18-dim featurize_edge() in train_eval.py with three
previously-unused corpus signal families, each computed strictly causally (using
only information available at or before the destination post's arrival time):

  (a) volume-velocity   -- z-score and 12h trailing slope of the event's hourly_volumes
                            post-count time series at the destination post's arrival hour
  (b) negative-pair density -- log-count and mean-s1 of label=0 (rejected candidate
                            bridge) scored_pairs touching either endpoint, causal
  (c) running degree    -- in-degree of the destination node, out-degree of the source
                            node, computed over strictly earlier edges only

The cross-validation scripts evaluate this feature set against the base edge
features. See results/tables/table_enhanced_features_cv_summary.csv for the
corresponding aggregated results.

Depends on: build_cascade_graphs.py (PLATFORM_IDX, PLATFORMS) and the raw CPHot
event dict for each event (for hourly_volumes and scored_pairs -- not derivable
from the cascade graph alone).
"""
import numpy as np
from dateutil import parser as dtparser

PLATFORMS = ["weibo", "zhihu", "bilibili", "douyin"]
PLATFORM_IDX = {p: i for i, p in enumerate(PLATFORMS)}
PHASES = ["emergence", "pre_event", "diffusion", "peak", "decline"]
PHASES_IDX = {p: i for i, p in enumerate(PHASES)}

ENH_FEAT_DIM = 24  # base 18 dims (see train_eval.featurize_edge) + 6 enriched dims


def build_enhanced_edge_sequence(d, G):
    """Time-ordered list of edge dicts with the 6 enriched feature values attached,
    for a single event. d: raw CPHot event JSON dict (needs 'posts', 'hourly_volumes',
    'scored_pairs'). G: the event's cascade graph from build_cascade_graphs.py."""
    posts_by_id = {p["post_id"]: p for p in d.get("posts", [])}
    all_timestamps = [dtparser.isoparse(p["timestamp"]) for p in d.get("posts", [])]
    t_min = min(all_timestamps)
    hv = d.get("hourly_volumes", [])
    hv_arr = np.array(hv, dtype=np.float64) if hv else np.array([])

    # Index rejected-candidate (label=0) scored_pairs by post, for causal negative-pair density
    neg_by_post = {}
    for s in d.get("scored_pairs", []):
        if s.get("label") != 0:
            continue
        a, b = s["post_a_id"], s["post_b_id"]
        pa, pb = posts_by_id.get(a), posts_by_id.get(b)
        if pa is None or pb is None:
            continue
        ta = dtparser.isoparse(pa["timestamp"])
        tb = dtparser.isoparse(pb["timestamp"])
        neg_by_post.setdefault(a, []).append((tb, s.get("s1", 0.0)))
        neg_by_post.setdefault(b, []).append((ta, s.get("s1", 0.0)))

    def volume_features(abs_time):
        """Z-score (24h trailing window) and 12h trailing linear slope of the hourly
        post-volume series at abs_time's hour bucket."""
        if hv_arr.size == 0:
            return 0.0, 0.0
        bucket = int((abs_time - t_min).total_seconds() // 3600)
        bucket = min(bucket, len(hv_arr) - 1)
        if bucket < 0:
            return 0.0, 0.0
        win_start = max(0, bucket - 24)
        trailing = hv_arr[win_start:bucket + 1]
        cur = hv_arr[bucket]
        mean_, std_ = trailing.mean(), trailing.std()
        z = (cur - mean_) / (std_ + 1e-6)
        slope_win_start = max(0, bucket - 12)
        slope_win = hv_arr[slope_win_start:bucket + 1]
        if len(slope_win) >= 2:
            x = np.arange(len(slope_win))
            slope = np.polyfit(x, slope_win, 1)[0]
        else:
            slope = 0.0
        return float(z), float(slope)

    def negpair_features(post_id, cutoff_time):
        """log1p(count) and mean-s1 of rejected candidate bridges touching post_id,
        counting only those whose OTHER endpoint's post occurred at or before cutoff_time
        (causal)."""
        entries = neg_by_post.get(post_id, [])
        causal = [s1 for (other_t, s1) in entries if other_t <= cutoff_time]
        cnt = len(causal)
        mean_s1 = float(np.mean(causal)) if causal else 0.0
        return np.log1p(cnt), mean_s1

    edges = []
    for u, v, attrs in G.edges(data=True):
        edges.append({
            "src": u, "dst": v,
            "src_platform": G.nodes[u]["platform"], "dst_platform": G.nodes[v]["platform"],
            "s1": attrs["s1"], "s2": attrs["s2"], "s3": attrs["s3"], "s4": attrs["s4"],
            "phase": attrs["phase"], "dt_hours": attrs["dt_hours"],
            "arrival_hour": G.nodes[v]["hours_since_t0"],
            "dst_abs_time": G.nodes[v]["timestamp"],
        })
    edges.sort(key=lambda e: e["arrival_hour"])

    indeg, outdeg = {}, {}
    for e in edges:
        u, v = e["src"], e["dst"]
        # running degree computed BEFORE incrementing for this edge -> strictly causal
        e["in_deg_dst"] = indeg.get(v, 0)
        e["out_deg_src"] = outdeg.get(u, 0)
        vz, vs = volume_features(e["dst_abs_time"])
        e["vol_zscore"] = vz
        e["vol_slope"] = vs
        npc, npm = negpair_features(v, e["dst_abs_time"])
        e["negpair_count"] = npc
        e["negpair_meanscore"] = npm
        indeg[v] = indeg.get(v, 0) + 1
        outdeg[u] = outdeg.get(u, 0) + 1

    return edges


def featurize_edge_enhanced(e):
    """24-dim edge feature vector: the base 18 dims (src/dst platform onehot, s1-s4,
    phase onehot, log1p(dt_hours)) plus the 6 enriched dims (vol_zscore, vol_slope,
    negpair_count, negpair_meanscore, log1p(in_deg_dst), log1p(out_deg_src))."""
    v = np.zeros(ENH_FEAT_DIM, dtype=np.float32)
    v[PLATFORM_IDX[e["src_platform"]]] = 1.0
    v[4 + PLATFORM_IDX[e["dst_platform"]]] = 1.0
    v[8] = e["s1"]; v[9] = e["s2"]; v[10] = e["s3"]; v[11] = e["s4"]
    v[12 + PHASES_IDX.get(e["phase"], 0)] = 1.0
    v[17] = np.log1p(max(e["dt_hours"], 0.0))
    v[18] = e["vol_zscore"]
    v[19] = e["vol_slope"]
    v[20] = e["negpair_count"]
    v[21] = e["negpair_meanscore"]
    v[22] = np.log1p(e["in_deg_dst"])
    v[23] = np.log1p(e["out_deg_src"])
    return v


# Feature-family -> zero-out dimensions, for the leave-one-family-out ablation
# (see run_cv_feature_ablation.py and results/tables/table_feature_ablation_cv.csv).
FAMILY_DIMS = {
    "no_volume": [18, 19],
    "no_negpair": [20, 21],
    "no_degree": [22, 23],
}


def build_enhanced_event_tensors(raw_events, cascade_graphs, event_ids):
    """Convenience wrapper: build {feats, arrival_hours} tensors for every event_id,
    using build_enhanced_edge_sequence + featurize_edge_enhanced."""
    event_tensors = {}
    for eid in event_ids:
        d = raw_events[eid]
        G = cascade_graphs[eid]
        edges = build_enhanced_edge_sequence(d, G)
        feats = (np.stack([featurize_edge_enhanced(e) for e in edges])
                 if edges else np.zeros((0, ENH_FEAT_DIM), dtype=np.float32))
        arrival_hours = (np.array([e["arrival_hour"] for e in edges], dtype=np.float32)
                          if edges else np.zeros(0, dtype=np.float32))
        event_tensors[eid] = {"feats": feats, "arrival_hours": arrival_hours}
    return event_tensors


def make_ablated_tensors(event_tensors, zero_dims):
    """Return a copy of event_tensors with the given feature dimensions zeroed out
    (for the leave-one-family-out ablation)."""
    out = {}
    for eid, t in event_tensors.items():
        feats = t["feats"].copy()
        if feats.shape[0] > 0:
            feats[:, zero_dims] = 0.0
        out[eid] = {"feats": feats, "arrival_hours": t["arrival_hours"]}
    return out
