"""
train_eval.py -- dataset construction, training loop, task-head losses, and the three
new evaluation metrics (Cascade Accuracy@K, Early Stabilization Fraction,
Platform Influence Score)
for Bridge Cascade Graphs. Depends on models.py (Tier0GraphMixer, Tier1FreqTransformer,
CascadeModel, ordinal_loss, ordinal_depth_logits_to_probs) and on cascade graphs built
by build_cascade_graphs.py.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

from models import FEAT_DIM, ordinal_loss, ordinal_depth_logits_to_probs, CascadeModel

PLATFORMS = ["weibo", "zhihu", "bilibili", "douyin"]
PLATFORM_IDX = {p: i for i, p in enumerate(PLATFORMS)}
PHASES = ["emergence", "pre_event", "diffusion", "peak", "decline"]
PHASES_IDX = {p: i for i, p in enumerate(PHASES)}
REACH_OBSERVATION_HOURS = 12.0
REACH_TARGET_HOURS = 24.0
DEPTH_OBSERVATION_HOURS = 24.0


def featurize_edge(e):
    """18-dim edge feature: src-platform onehot(4) + dst-platform onehot(4) + s1-4(4)
    + phase onehot(5) + log1p(dt_hours)(1)."""
    v = np.zeros(FEAT_DIM, dtype=np.float32)
    v[PLATFORM_IDX[e["src_platform"]]] = 1.0
    v[4 + PLATFORM_IDX[e["dst_platform"]]] = 1.0
    v[8] = e["s1"]; v[9] = e["s2"]; v[10] = e["s3"]; v[11] = e["s4"]
    v[12 + PHASES_IDX.get(e["phase"], 0)] = 1.0
    v[17] = np.log1p(max(e["dt_hours"], 0.0))
    return v


def build_edge_sequence(G):
    """Time-ordered list of edge dicts (src/dst id+platform, s1-s4, phase, dt_hours,
    arrival_hour) from a cascade graph built by build_cascade_graphs.py."""
    edges = []
    for u, v, attrs in G.edges(data=True):
        edges.append({
            "src": u, "dst": v,
            "src_platform": G.nodes[u]["platform"], "dst_platform": G.nodes[v]["platform"],
            "s1": attrs["s1"], "s2": attrs["s2"], "s3": attrs["s3"], "s4": attrs["s4"],
            "phase": attrs["phase"], "dt_hours": attrs["dt_hours"],
            "arrival_hour": G.nodes[v]["hours_since_t0"],
        })
    edges.sort(key=lambda e: e["arrival_hour"])
    return edges


def _cutoff_position(edges, observation_hour):
    """Index of the last edge available at ``observation_hour``, or -1 if none."""
    cutoff = -1
    for i, edge in enumerate(edges):
        if edge["arrival_hour"] <= observation_hour:
            cutoff = i
        else:
            break
    return cutoff


def platforms_observed_by(G, cutoff_hour):
    """Platforms with a bridge-participating post timestamped by a cutoff."""
    return {
        attrs["platform"] for _, attrs in G.nodes(data=True)
        if attrs["hours_since_t0"] <= cutoff_hour
    }


def derive_targets(G, edges):
    """Build prospective observation cutoffs and event-level targets.

    Reach@24h is forecast from the edge prefix observed through 12h. Final cascade
    depth is forecast from the prefix observed through 24h. Next-hop transitions use
    only edges strictly preceding each new platform's arrival.
    """
    nodes_sorted = sorted(G.nodes(data=True), key=lambda x: x[1]["hours_since_t0"])
    seen = set()
    transitions = []
    for n, attrs in nodes_sorted:
        plat, h = attrs["platform"], attrs["hours_since_t0"]
        if plat not in seen:
            if seen:
                n_obs = sum(1 for e in edges if e["arrival_hour"] < h)
                transitions.append((n_obs, PLATFORM_IDX[plat], h))
            seen.add(plat)
    reach_observation_cutoff = _cutoff_position(edges, REACH_OBSERVATION_HOURS)
    depth_observation_cutoff = _cutoff_position(edges, DEPTH_OBSERVATION_HOURS)
    final_depth = len(set(attrs["platform"] for _, attrs in G.nodes(data=True)))
    return transitions, reach_observation_cutoff, depth_observation_cutoff, final_depth


class CascadeEventDataset(Dataset):
    """event_tensors/event_targets/labels_by_event are precomputed dicts keyed by event_id
    (see build_pipeline_inputs below)."""
    def __init__(self, event_ids_list, event_tensors, event_targets, labels_by_event):
        self.event_ids = event_ids_list
        self.event_tensors = event_tensors
        self.event_targets = event_targets
        self.labels_by_event = labels_by_event

    def __len__(self):
        return len(self.event_ids)

    def __getitem__(self, idx):
        eid = self.event_ids[idx]
        feats = self.event_tensors[eid]["feats"]
        arrival_hours = self.event_tensors[eid]["arrival_hours"]
        tgt = self.event_targets[eid]
        return {
            "eid": eid, "feats": torch.from_numpy(feats), "arrival_hours": torch.from_numpy(arrival_hours),
            "T": feats.shape[0], "transitions": tgt["transitions"],
            "reach_cutoff": tgt["reach_observation_cutoff"],
            "depth_cutoff": tgt["depth_observation_cutoff"],
            "final_depth": tgt["final_depth"] - 1, "reach24h": self.labels_by_event[eid]["reach24h"],
        }


def collate_fn(batch):
    maxT = max(b["T"] for b in batch)
    B, feat_dim = len(batch), batch[0]["feats"].shape[1]
    feats_padded = torch.zeros(B, maxT, feat_dim)
    hours_padded = torch.zeros(B, maxT)
    mask = torch.zeros(B, maxT, dtype=torch.bool)
    for i, b in enumerate(batch):
        T = b["T"]
        feats_padded[i, :T] = b["feats"]; hours_padded[i, :T] = b["arrival_hours"]; mask[i, :T] = True
    return {"feats": feats_padded, "hours": hours_padded, "mask": mask, "meta": batch}


def compute_losses_and_preds(model, batch):
    feats, hours, mask, meta = batch["feats"], batch["hours"], batch["mask"], batch["meta"]
    states = model.encode(feats, hours, mask)

    reach_cutoff_pos = torch.tensor([m["reach_cutoff"] for m in meta], dtype=torch.long)
    reach_state = model.state_at(states, mask, reach_cutoff_pos)
    reach_logit = model.reach_head(reach_state).squeeze(-1)
    reach_target = torch.tensor([float(m["reach24h"]) for m in meta])
    reach_loss = F.binary_cross_entropy_with_logits(reach_logit, reach_target)
    reach_pred = (torch.sigmoid(reach_logit) > 0.5).long()

    depth_cutoff_pos = torch.tensor([m["depth_cutoff"] for m in meta], dtype=torch.long)
    depth_state = model.state_at(states, mask, depth_cutoff_pos)
    depth_logits = model.depth_head(depth_state)
    depth_target = torch.tensor([m["final_depth"] for m in meta], dtype=torch.long)
    depth_loss = ordinal_loss(depth_logits, depth_target)
    depth_pred = ordinal_depth_logits_to_probs(depth_logits).argmax(dim=1)

    nh_states_list, nh_targets_list = [], []
    for i, m in enumerate(meta):
        for n_obs, target_plat, hour in m["transitions"]:
            pos = min(n_obs - 1, m["T"] - 1)
            s = states[i, pos] if pos >= 0 else model.zero_state
            nh_states_list.append(s); nh_targets_list.append(target_plat)
    if nh_states_list:
        nh_logits = model.nexthop_head(torch.stack(nh_states_list, dim=0))
        nh_targets = torch.tensor(nh_targets_list, dtype=torch.long)
        nh_loss = F.cross_entropy(nh_logits, nh_targets)
        nh_pred = nh_logits.argmax(dim=1)
    else:
        nh_loss, nh_pred, nh_targets = torch.tensor(0.0), torch.tensor([]), torch.tensor([])

    return {
        "total_loss": reach_loss + depth_loss + nh_loss,
        "reach_pred": reach_pred, "reach_target": reach_target.long(),
        "depth_pred": depth_pred, "depth_target": depth_target,
        "nh_pred": nh_pred, "nh_target": nh_targets,
    }


def evaluate(model, loader):
    model.eval()
    buf = {"reach_pred": [], "reach_tgt": [], "depth_pred": [], "depth_tgt": [], "nh_pred": [], "nh_tgt": []}
    total_loss, n_batches = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            out = compute_losses_and_preds(model, batch)
            total_loss += out["total_loss"].item(); n_batches += 1
            buf["reach_pred"] += out["reach_pred"].tolist(); buf["reach_tgt"] += out["reach_target"].tolist()
            buf["depth_pred"] += out["depth_pred"].tolist(); buf["depth_tgt"] += out["depth_target"].tolist()
            buf["nh_pred"] += out["nh_pred"].tolist(); buf["nh_tgt"] += out["nh_target"].tolist()
    return {
        "loss": total_loss / max(n_batches, 1),
        "reach_acc": accuracy_score(buf["reach_tgt"], buf["reach_pred"]) if buf["reach_tgt"] else float("nan"),
        "reach_f1": f1_score(buf["reach_tgt"], buf["reach_pred"], zero_division=0) if buf["reach_tgt"] else float("nan"),
        # Bridge-active cross-platform graphs have supported depths 2--4,
        # represented internally by zero-based classes 1--3.
        "depth_macrof1": f1_score(buf["depth_tgt"], buf["depth_pred"], labels=[1, 2, 3], average="macro", zero_division=0) if buf["depth_tgt"] else float("nan"),
        "depth_mae": np.mean(np.abs(np.array(buf["depth_pred"]) - np.array(buf["depth_tgt"]))) if buf["depth_tgt"] else float("nan"),
        "nexthop_acc": accuracy_score(buf["nh_tgt"], buf["nh_pred"]) if buf["nh_tgt"] else float("nan"),
    }


def train_model(encoder_ctor, train_ds, val_ds, epochs=60, lr=1e-3, patience=10, seed=0):
    torch.manual_seed(seed)
    model = CascadeModel(encoder_ctor())
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)

    best_val_loss, best_state, no_improve, history = float("inf"), None, 0, []
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            opt.zero_grad()
            out = compute_losses_and_preds(model, batch)
            out["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        val_metrics = evaluate(model, val_loader)
        history.append(val_metrics)
        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss, best_state, no_improve = val_metrics["loss"], {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ---- New evaluation metrics (outline S7) ----

def cascade_accuracy_at_k(model, ids, event_tensors, event_targets, max_k=3):
    """Correctness of the K-th distinct-platform hop, K=1..max_k, averaged over events
    with cascade depth >= K+1 (sample size shrinks with K)."""
    model.eval()
    results_by_k = {k: [] for k in range(1, max_k + 1)}
    with torch.no_grad():
        for eid in ids:
            feats = torch.from_numpy(event_tensors[eid]["feats"]).unsqueeze(0)
            hours = torch.from_numpy(event_tensors[eid]["arrival_hours"]).unsqueeze(0)
            mask = torch.ones(1, feats.shape[1], dtype=torch.bool)
            states = model.encode(feats, hours, mask)
            for k_idx, (n_obs, target_plat, hour) in enumerate(event_targets[eid]["transitions"], start=1):
                if k_idx > max_k:
                    break
                pos = min(n_obs - 1, feats.shape[1] - 1)
                s = states[0, pos] if pos >= 0 else model.zero_state
                pred = model.nexthop_head(s.unsqueeze(0)).argmax(dim=1).item()
                results_by_k[k_idx].append(int(pred == target_plat))
    return {k: (np.mean(v) if v else float("nan"), len(v)) for k, v in results_by_k.items()}


def early_stabilization_fraction(model, ids, event_tensors, labels_by_event,
                                 window_hours=504, step_hours=6):
    """Mean normalized earliest stable snapshot for the binary decision depth >= 3.

    Prefix predictions are evaluated every ``step_hours`` within ``window_hours``.
    For each cascade whose decision eventually stabilizes to the correct target, the
    earliest stable snapshot index is divided by the total number of snapshots. The
    returned count is the coverage (number of cascades that stabilize). Lower values
    indicate earlier stabilization. This is a timing fraction, not a rate of cascades.
    """
    from models import ordinal_depth_logits_to_probs
    snapshot_hours = list(range(1, window_hours + 1, step_hours))
    model.eval()
    fracs = []
    with torch.no_grad():
        for eid in ids:
            hours_np = event_tensors[eid]["arrival_hours"]
            feats = torch.from_numpy(event_tensors[eid]["feats"]).unsqueeze(0)
            hours_t = torch.from_numpy(hours_np).unsqueeze(0)
            mask = torch.ones(1, feats.shape[1], dtype=torch.bool)
            states = model.encode(feats, hours_t, mask)
            gt_final = int(labels_by_event[eid]["final_depth"] >= 3)
            preds = []
            for h in snapshot_hours:
                pos = -1
                for i, ah in enumerate(hours_np):
                    if ah <= h:
                        pos = i
                    else:
                        break
                s = states[0, pos] if pos >= 0 else model.zero_state
                probs = ordinal_depth_logits_to_probs(model.depth_head(s.unsqueeze(0)))
                preds.append(int(probs.argmax(dim=1).item() + 1 >= 3))
            stable_idx = next((i for i in range(len(preds)) if all(p == gt_final for p in preds[i:])), None)
            if stable_idx is not None:
                fracs.append(stable_idx / len(snapshot_hours))
    return (np.mean(fracs) if fracs else float("nan")), len(fracs)


# Backward-compatible alias for callers using the earlier, inaccurate name.
early_stop_rate = early_stabilization_fraction


def platform_influence_score(graphs):
    """Per-platform origination/reception ratio from timestamp-directed graph edges."""
    origin_count, receive_count = {}, {}
    for G in graphs.values():
        for u, v in G.edges():
            src = G.nodes[u]["platform"]
            dst = G.nodes[v]["platform"]
            origin_count[src] = origin_count.get(src, 0) + 1
            receive_count[dst] = receive_count.get(dst, 0) + 1
    rows = []
    for p in PLATFORMS:
        o, r = origin_count.get(p, 0), receive_count.get(p, 0)
        rows.append({"platform": p, "originations": o, "receptions": r,
                      "influence_score": (o / r if r > 0 else float("inf"))})
    return rows
