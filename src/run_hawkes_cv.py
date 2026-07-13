"""
run_hawkes_cv.py -- fits and evaluates the marked Hawkes-process baseline
(hawkes_baseline.py) under the identical depth-stratified 5-fold CV protocol
(cv_protocol.py) used for every graph-based model, and writes a table directly
comparable to results/tables/table2_cv_5fold_detail.csv.

Per fold: pool all training events' (hours, marks) sequences, fit one population-
level Hawkes model (fit_hawkes), then evaluate on each held-out test event via
Monte Carlo forward simulation (predict_reach24h / predict_final_depth) and
intensity-ranking (predict_next_hop_unrestricted -- the fair, unrestricted 4-way
variant that matches the graph models' next-hop head exactly; see
hawkes_baseline.predict_next_hop_restricted's docstring for why the restricted
variant is NOT used here).

Usage:
    python run_hawkes_cv.py --raw_dir /path/to/corpus_release/cphot/raw \\
        --out results/tables/table_hawkes_baseline_cv_detail.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from build_cascade_graphs import load_canonical_events, build_all_graphs, PLATFORM_IDX
from train_eval import build_edge_sequence, derive_targets, platforms_observed_by
from train_eval import REACH_OBSERVATION_HOURS, REACH_TARGET_HOURS, DEPTH_OBSERVATION_HOURS
from cv_protocol import make_fold_assignment, NFOLDS
from hawkes_baseline import (
    build_marked_sequence, fit_hawkes, predict_reach24h, predict_final_depth,
    predict_next_hop_unrestricted,
)


def build_labels_and_transitions(graphs):
    """Reach24h/final_depth labels + next-hop transition examples (platform-index,
    hour) for every event, derived the same way as train_eval.derive_targets."""
    labels_by_event, transitions_by_event = {}, {}
    for eid, G in graphs.items():
        edges = build_edge_sequence(G)
        transitions, _, _, final_depth = derive_targets(G, edges)
        platforms_at_24h = platforms_observed_by(G, REACH_TARGET_HOURS)
        labels_by_event[eid] = {"reach24h": int(len(platforms_at_24h) >= 3), "final_depth": final_depth}
        # transitions: (n_obs, target_platform_idx, hour) -> keep (hour, target_platform_idx)
        transitions_by_event[eid] = [(hour, target_plat) for (_, target_plat, hour) in transitions]
    return labels_by_event, transitions_by_event


def evaluate_hawkes_on_events(mu, A, beta, test_eids, graphs, labels_by_event,
                               transitions_by_event, n_sims=200, seed=0):
    reach_preds, reach_tgts = [], []
    depth_preds, depth_tgts = [], []
    nh_preds, nh_tgts = [], []
    rng = np.random.default_rng(seed)

    for eid in test_eids:
        hours, marks = build_marked_sequence(graphs[eid])
        if len(hours) == 0:
            continue
        p_reach = predict_reach24h(
            mu, A, beta, hours, marks,
            observation_hour=REACH_OBSERVATION_HOURS,
            target_hour=REACH_TARGET_HOURS,
            n_sims=n_sims, rng=rng)
        reach_preds.append(int(p_reach > 0.5))
        reach_tgts.append(labels_by_event[eid]["reach24h"])

        depth_pred, _ = predict_final_depth(
            mu, A, beta, hours, marks,
            observation_hour=DEPTH_OBSERVATION_HOURS,
            horizon=504.0, n_sims=n_sims, rng=rng)
        depth_pred = max(1, min(4, depth_pred))
        depth_preds.append(depth_pred - 1)
        depth_tgts.append(labels_by_event[eid]["final_depth"] - 1)

        for hour, target_plat in transitions_by_event[eid]:
            pred = predict_next_hop_unrestricted(mu, A, beta, hours, marks, hour - 1e-6)
            nh_preds.append(pred)
            nh_tgts.append(target_plat)

    return {
        "reach_acc": accuracy_score(reach_tgts, reach_preds) if reach_tgts else float("nan"),
        "reach_f1": f1_score(reach_tgts, reach_preds, zero_division=0) if reach_tgts else float("nan"),
        "depth_macrof1": f1_score(depth_tgts, depth_preds, labels=[1, 2, 3], average="macro", zero_division=0) if depth_tgts else float("nan"),
        "depth_mae": np.mean(np.abs(np.array(depth_preds) - np.array(depth_tgts))) if depth_tgts else float("nan"),
        "nexthop_acc": accuracy_score(nh_tgts, nh_preds) if nh_tgts else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out", default="results/tables/table_hawkes_baseline_cv_detail.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_sims", type=int, default=200)
    args = ap.parse_args()

    events = load_canonical_events(args.raw_dir)
    graphs, skipped = build_all_graphs(events)
    print(f"events={len(events)} graphs={len(graphs)} skipped(zero-bridge)={len(skipped)}")

    labels_by_event, transitions_by_event = build_labels_and_transitions(graphs)
    usable_events = list(graphs.keys())
    fold_assignment = make_fold_assignment(usable_events, labels_by_event, seed=args.seed)

    t_start = time.time()
    results = []
    for fold_i in range(NFOLDS):
        train_eids = [eid for eid in usable_events if fold_assignment[eid] != fold_i]
        test_eids = [eid for eid in usable_events if fold_assignment[eid] == fold_i]

        train_seqs = [build_marked_sequence(graphs[eid]) for eid in train_eids]
        fit = fit_hawkes(train_seqs)
        print(f"[{time.time()-t_start:.1f}s] fold={fold_i} fit: beta={fit['beta']}, nll={fit['nll']:.1f}", flush=True)

        metrics = evaluate_hawkes_on_events(
            fit["mu"], fit["A"], fit["beta"], test_eids, graphs, labels_by_event,
            transitions_by_event, n_sims=args.n_sims, seed=fold_i)
        metrics.update(fold=fold_i, n_test=len(test_eids))
        results.append(metrics)
        print(f"[{time.time()-t_start:.1f}s] fold={fold_i} eval: {metrics}", flush=True)

    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s. Wrote {args.out}")
    print("\nMean +/- std across folds:")
    print(df[["reach_acc", "reach_f1", "depth_macrof1", "depth_mae", "nexthop_acc"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
