"""
build_cascade_graphs.py -- Bridge Cascade Graphs data pipeline (Step 1-4 of the paper's pipeline).

Canonicalizes the CPHot raw pool (117 events, including 5 events stored as nested
<event_id>.json/<event_id>.json directories that a naive glob misses), defines the
event-window anchor t0 = earliest timestamp among posts participating in any bridge
edge (validated against independent 24h-rolling-volume burst-onset: median 0.07-day
offset), and builds one directed temporal graph per event with bridge-participating
posts as nodes and CPHot's own bridge_pairs/scored_pairs as edges.
"""
import json, os, glob
import numpy as np
import networkx as nx
from dateutil import parser as dtparser

PHASES = ["emergence", "pre_event", "diffusion", "peak", "decline"]
PLATFORMS = ["weibo", "zhihu", "bilibili", "douyin"]
PLATFORM_IDX = {p: i for i, p in enumerate(PLATFORMS)}


def load_canonical_events(raw_dir):
    """Enumerate the canonical CPHot raw/ event pool, recovering the 5 events stored
    as <event_id>.json/ directories (an artifact of the original collection process)
    that plain glob("*.json") misses, and preferring the non-.bak file where a
    legacy .bak duplicate exists."""
    event_files = {}
    for e in os.listdir(raw_dir):
        full = os.path.join(raw_dir, e)
        if e.endswith(".json") and os.path.isfile(full):
            event_files[e[:-5]] = full
        elif os.path.isdir(full) and e.endswith(".json"):
            nested = os.path.join(full, e)
            if os.path.isfile(nested):
                event_files[e[:-5]] = nested

    events = {}
    for eid, path in event_files.items():
        events[eid] = json.load(open(path, encoding="utf-8"))
    return events


def compute_t0_bridge(d):
    """Event-window anchor: earliest timestamp among posts that participate in any
    bridge_pair. This is what makes the '24h reach' task well-defined despite raw
    per-event timestamp spans running to months/years (median full span ~237 days)."""
    posts_by_id = {p["post_id"]: p for p in d.get("posts", [])}
    bridge_ids = set()
    for bp in d.get("bridge_pairs", []):
        bridge_ids.update(bp)
    ts_bridge = [dtparser.isoparse(posts_by_id[pid]["timestamp"])
                 for pid in bridge_ids if pid in posts_by_id]
    return min(ts_bridge) if ts_bridge else None


def build_event_graph(eid, d):
    """One directed temporal graph per event. Node = bridge-participating post
    (platform, timestamp, hours_since_t0). Edge = each bridge_pair, carrying the
    matching scored_pairs record's s1-s4 confidence scores, phase label, and
    Delta-t -- all sourced from CPHot's own fields, no external taxonomy."""
    posts_by_id = {p["post_id"]: p for p in d.get("posts", [])}
    scored_by_pair = {(s["post_a_id"], s["post_b_id"]): s
                      for s in d.get("scored_pairs", []) if s.get("label") == 1}
    bridge_ids = set()
    for bp in d.get("bridge_pairs", []):
        bridge_ids.update(bp)

    t0 = compute_t0_bridge(d)
    if t0 is None or not bridge_ids:
        return None

    G = nx.DiGraph()
    for pid in bridge_ids:
        p = posts_by_id.get(pid)
        if p is None:
            continue
        ts = dtparser.isoparse(p["timestamp"])
        G.add_node(pid, platform=p["platform"], timestamp=ts,
                    hours_since_t0=(ts - t0).total_seconds() / 3600.0)

    for bp in d.get("bridge_pairs", []):
        a, b = bp[0], bp[1]
        if a not in G.nodes or b not in G.nodes:
            continue
        ta, tb = G.nodes[a]["timestamp"], G.nodes[b]["timestamp"]
        if not (ta <= tb):
            continue  # enforce earlier-to-later direction
        s = scored_by_pair.get((a, b), {})
        G.add_edge(a, b,
                    s1=s.get("s1", 0.0), s2=s.get("s2", 0.0),
                    s3=s.get("s3", 0.0), s4=s.get("s4", 0.0),
                    phase=s.get("phase", "unknown"),
                    dt_hours=(tb - ta).total_seconds() / 3600.0)

    G.graph["event_id"] = eid
    G.graph["t0"] = t0
    return G


def build_all_graphs(events):
    graphs, skipped = {}, []
    for eid, d in events.items():
        G = build_event_graph(eid, d)
        if G is None or G.number_of_nodes() == 0:
            skipped.append(eid)
            continue
        graphs[eid] = G
    return graphs, skipped
