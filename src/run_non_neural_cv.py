"""Prospective event-disjoint CV for the non-neural manuscript baselines.

Implements the fixed-configuration XGBoost, transition-frequency lookup, and
majority-class baselines. Every feature vector is rebuilt from the applicable
prefix: 12h for Reach@24h, 24h for final depth, and the edges strictly before a
target transition for next-hop prediction.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from build_cascade_graphs import load_canonical_events, build_all_graphs
from cv_protocol import make_fold_assignment, NFOLDS
from train_eval import (
    DEPTH_OBSERVATION_HOURS,
    PHASES,
    PLATFORMS,
    REACH_OBSERVATION_HOURS,
    REACH_TARGET_HOURS,
    build_edge_sequence,
    derive_targets,
    platforms_observed_by,
)


AGGREGATE_FEATURE_DIM = 35


def aggregate_features(edges, cutoff_position):
    """Build the documented 35-dim aggregate vector from one causal prefix.

    Layout: log edge count (1), platform count (1), source/destination presence
    (8), source/destination log-counts (8), confidence mean/std (8), phase
    fractions (5), and log-time summary statistics (4).
    """
    prefix = edges[:cutoff_position + 1] if cutoff_position >= 0 else []
    out = np.zeros(AGGREGATE_FEATURE_DIM, dtype=np.float32)
    if not prefix:
        return out

    platform_idx = {p: i for i, p in enumerate(PLATFORMS)}
    phase_idx = {p: i for i, p in enumerate(PHASES)}
    src_counts = np.zeros(4)
    dst_counts = np.zeros(4)
    confidences = []
    phase_counts = np.zeros(5)
    arrivals, gaps = [], []
    for edge in prefix:
        src_counts[platform_idx[edge["src_platform"]]] += 1
        dst_counts[platform_idx[edge["dst_platform"]]] += 1
        confidences.append([edge[f"s{i}"] for i in range(1, 5)])
        if edge["phase"] in phase_idx:
            phase_counts[phase_idx[edge["phase"]]] += 1
        arrivals.append(edge["arrival_hour"])
        gaps.append(np.log1p(max(edge["dt_hours"], 0.0)))

    cursor = 0
    out[cursor] = np.log1p(len(prefix)); cursor += 1
    out[cursor] = np.count_nonzero(src_counts + dst_counts); cursor += 1
    out[cursor:cursor + 4] = src_counts > 0; cursor += 4
    out[cursor:cursor + 4] = dst_counts > 0; cursor += 4
    out[cursor:cursor + 4] = np.log1p(src_counts); cursor += 4
    out[cursor:cursor + 4] = np.log1p(dst_counts); cursor += 4
    conf = np.asarray(confidences, dtype=np.float32)
    out[cursor:cursor + 4] = conf.mean(axis=0); cursor += 4
    out[cursor:cursor + 4] = conf.std(axis=0); cursor += 4
    out[cursor:cursor + 5] = phase_counts / len(prefix); cursor += 5
    arrivals = np.asarray(arrivals)
    gaps = np.asarray(gaps)
    out[cursor:cursor + 4] = [
        gaps.mean(), gaps.std(), np.log1p(arrivals.max() - arrivals.min()),
        np.log1p(max(arrivals.mean(), 0.0)),
    ]
    assert cursor + 4 == AGGREGATE_FEATURE_DIM
    return out


def _xgb_predict(x_train, y_train, x_test, seed):
    """Fit fixed XGBoost parameters, robustly handling absent training classes."""
    from xgboost import XGBClassifier

    y_train = np.asarray(y_train)
    classes = np.unique(y_train)
    if len(classes) == 1:
        return np.full(len(x_test), classes[0], dtype=y_train.dtype)
    class_to_local = {label: i for i, label in enumerate(classes)}
    local_to_class = np.asarray(classes)
    y_local = np.asarray([class_to_local[label] for label in y_train])
    params = {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "random_state": seed,
        "n_jobs": 1,
    }
    if len(classes) == 2:
        params.update(objective="binary:logistic", eval_metric="logloss")
    else:
        params.update(
            objective="multi:softprob", eval_metric="mlogloss",
            num_class=len(classes))
    model = XGBClassifier(**params)
    model.fit(np.asarray(x_train), y_local)
    return local_to_class[model.predict(np.asarray(x_test)).astype(int)]


def _majority(values):
    labels, counts = np.unique(values, return_counts=True)
    return labels[np.argmax(counts)]


def build_examples(graphs):
    examples = {}
    labels = {}
    for eid, graph in graphs.items():
        edges = build_edge_sequence(graph)
        transitions, reach_pos, depth_pos, final_depth = derive_targets(graph, edges)
        labels[eid] = {
            "reach": int(len(platforms_observed_by(graph, REACH_TARGET_HOURS)) >= 3),
            "depth": final_depth - 1,
        }
        next_hop = []
        for n_obs, target, hour in transitions:
            seen = tuple(sorted({
                attrs["platform"] for _, attrs in graph.nodes(data=True)
                if attrs["hours_since_t0"] < hour}))
            next_hop.append({
                "features": aggregate_features(edges, n_obs - 1),
                "seen": seen,
                "target": target,
            })
        examples[eid] = {
            "reach_features": aggregate_features(edges, reach_pos),
            "depth_features": aggregate_features(edges, depth_pos),
            "next_hop": next_hop,
        }
    return examples, labels


def _transition_arrays(event_ids, examples):
    rows = [row for eid in event_ids for row in examples[eid]["next_hop"]]
    return (
        np.asarray([row["features"] for row in rows]),
        np.asarray([row["target"] for row in rows]),
        [row["seen"] for row in rows],
    )


def evaluate_fold(fold, train_ids, test_ids, examples, labels, seed):
    x_reach_train = np.asarray([examples[e]["reach_features"] for e in train_ids])
    x_reach_test = np.asarray([examples[e]["reach_features"] for e in test_ids])
    y_reach_train = np.asarray([labels[e]["reach"] for e in train_ids])
    y_reach_test = np.asarray([labels[e]["reach"] for e in test_ids])
    x_depth_train = np.asarray([examples[e]["depth_features"] for e in train_ids])
    x_depth_test = np.asarray([examples[e]["depth_features"] for e in test_ids])
    y_depth_train = np.asarray([labels[e]["depth"] for e in train_ids])
    y_depth_test = np.asarray([labels[e]["depth"] for e in test_ids])
    x_nh_train, y_nh_train, seen_train = _transition_arrays(train_ids, examples)
    x_nh_test, y_nh_test, seen_test = _transition_arrays(test_ids, examples)

    gbdt_reach = _xgb_predict(x_reach_train, y_reach_train, x_reach_test, seed)
    gbdt_depth = _xgb_predict(x_depth_train, y_depth_train, x_depth_test, seed)
    gbdt_nh = _xgb_predict(x_nh_train, y_nh_train, x_nh_test, seed)
    results = [{
        "model": "GBDT_XGBoost",
        "fold": fold,
        "n_test": len(test_ids),
        "reach_acc": accuracy_score(y_reach_test, gbdt_reach),
        "depth_macrof1": f1_score(
            y_depth_test, gbdt_depth, labels=[1, 2, 3], average="macro",
            zero_division=0),
        "depth_mae": np.mean(np.abs(y_depth_test - gbdt_depth)),
        "nexthop_acc": accuracy_score(y_nh_test, gbdt_nh),
    }]

    global_nh = _majority(y_nh_train)
    lookup = {}
    for seen, target in zip(seen_train, y_nh_train):
        lookup.setdefault(seen, []).append(target)
    lookup = {key: _majority(values) for key, values in lookup.items()}
    lookup_pred = np.asarray([lookup.get(seen, global_nh) for seen in seen_test])
    results.append({
        "model": "Heuristic_lookup", "fold": fold, "n_test": len(test_ids),
        "reach_acc": np.nan, "depth_macrof1": np.nan, "depth_mae": np.nan,
        "nexthop_acc": accuracy_score(y_nh_test, lookup_pred),
    })

    majority_reach = np.full(len(y_reach_test), _majority(y_reach_train))
    majority_depth = np.full(len(y_depth_test), _majority(y_depth_train))
    majority_nh = np.full(len(y_nh_test), global_nh)
    results.append({
        "model": "Majority_class", "fold": fold, "n_test": len(test_ids),
        "reach_acc": accuracy_score(y_reach_test, majority_reach),
        "depth_macrof1": f1_score(
            y_depth_test, majority_depth, labels=[1, 2, 3], average="macro",
            zero_division=0),
        "depth_mae": np.mean(np.abs(y_depth_test - majority_depth)),
        "nexthop_acc": accuracy_score(y_nh_test, majority_nh),
    })
    return results


def summarize(df):
    return df.groupby("model", dropna=False).agg(
        reach_acc_mean=("reach_acc", "mean"),
        reach_acc_std=("reach_acc", "std"),
        depth_macrof1_mean=("depth_macrof1", "mean"),
        depth_macrof1_std=("depth_macrof1", "std"),
        depth_mae_mean=("depth_mae", "mean"),
        depth_mae_std=("depth_mae", "std"),
        nexthop_acc_mean=("nexthop_acc", "mean"),
        nexthop_acc_std=("nexthop_acc", "std"),
    ).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--out_dir", default="results/tables")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    events = load_canonical_events(args.raw_dir)
    graphs, _ = build_all_graphs(events)
    examples, labels = build_examples(graphs)
    event_ids = list(graphs)
    fold_assignment = make_fold_assignment(
        event_ids, {eid: {"final_depth": labels[eid]["depth"] + 1}
                    for eid in event_ids}, seed=args.seed)
    rows = []
    for fold in range(NFOLDS):
        train_ids = [eid for eid in event_ids if fold_assignment[eid] != fold]
        test_ids = [eid for eid in event_ids if fold_assignment[eid] == fold]
        rows.extend(evaluate_fold(
            fold, train_ids, test_ids, examples, labels, args.seed + fold))
    detail = pd.DataFrame(rows)
    detail.to_csv(
        os.path.join(args.out_dir, "table_non_neural_cv_detail.csv"), index=False)
    summarize(detail).to_csv(
        os.path.join(args.out_dir, "table_non_neural_cv_summary.csv"), index=False)


if __name__ == "__main__":
    main()
