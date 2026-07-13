"""
run_cv_experiments.py -- reproduces every cross-validated comparison reported in the
paper, under the identical depth-stratified 5-fold protocol (cv_protocol.py):

  1. Main comparison   -- Tier0_GraphMixer / Tier1_FreqTransformer / Legacy_StaticGraphSAGE
                          / Legacy_TGN_lite, on the base 18-dim edge feature
                          (-> results/tables/table2_cv_5fold_*.csv)
  2. Temporal-encoding ablation -- Tier1_FreqTransformer vs Tier1_NoTimeAblation
                          (-> results/tables/ablation_cv_5fold_*.csv)
  3. Enriched-feature comparison -- all 4 models, base 18-dim vs enriched 24-dim
                          (-> results/tables/table_enhanced_features_cv_*.csv)
  4. Feature-family ablation -- Tier0/Tier1 only, leave-one-family-out (24-dim minus
                          volume-velocity / minus negative-pair / minus running-degree)
                          (-> results/tables/table_feature_ablation_cv.csv)

Each experiment trains fresh per fold (no weight sharing across folds) with
early stopping on validation loss (patience=10, max 60 epochs), matching the
protocol used to produce every number in the manuscript's Experiments section.

Usage:
    python run_cv_experiments.py --raw_dir /path/to/corpus_release/cphot/raw \\
        --experiment {main,ablation,enriched,feature_ablation,all} \\
        --out_dir results/tables

Runtime note: `all` trains dozens of models (4 models x 5 folds for `main`,
2 x 5 for `ablation`, 4 x 5 x 2 feature-sets for `enriched`, 2 x 5 x 3 families
for `feature_ablation`) -- expect ~30-100 minutes on CPU depending on the
experiment subset selected; each is independent and can be run separately.
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from build_cascade_graphs import load_canonical_events, build_all_graphs
from models import (
    Tier0GraphMixer, Tier1FreqTransformer, Tier1NoTimeAblation,
    StaticGraphSAGE, TGNLiteMemory,
)
from train_eval import (
    build_edge_sequence, derive_targets, featurize_edge, collate_fn,
    train_model, evaluate, CascadeEventDataset, platforms_observed_by,
    REACH_TARGET_HOURS,
)
from feature_engineering import (
    build_enhanced_edge_sequence, featurize_edge_enhanced, ENH_FEAT_DIM, FAMILY_DIMS,
    build_enhanced_event_tensors, make_ablated_tensors,
)
from cv_protocol import make_fold_assignment, make_datasets_for_fold, NFOLDS


def build_base_inputs(events, graphs):
    """18-dim base features + targets + reach24h/final_depth labels, for every
    event with a non-empty cascade graph."""
    event_tensors, event_targets, labels_by_event = {}, {}, {}
    for eid, G in graphs.items():
        edges = build_edge_sequence(G)
        feats = np.stack([featurize_edge(e) for e in edges])
        arrival_hours = np.array([e["arrival_hour"] for e in edges], dtype=np.float32)
        event_tensors[eid] = {"feats": feats, "arrival_hours": arrival_hours}
        transitions, reach_cutoff, depth_cutoff, final_depth = derive_targets(G, edges)
        event_targets[eid] = {
            "transitions": transitions,
            "reach_observation_cutoff": reach_cutoff,
            "depth_observation_cutoff": depth_cutoff,
            "final_depth": final_depth,
        }
        platforms_at_24h = platforms_observed_by(G, REACH_TARGET_HOURS)
        labels_by_event[eid] = {"reach24h": int(len(platforms_at_24h) >= 3), "final_depth": final_depth}
    return event_tensors, event_targets, labels_by_event


def run_cv(model_ctors, fold_assignment, usable_events, event_tensors, event_targets,
           labels_by_event_simple, epochs=60, lr=1e-3, patience=10):
    """Train+evaluate every (model, fold) pair; returns a list of per-fold metric dicts."""
    results = []
    t_start = time.time()
    for fold_i in range(NFOLDS):
        train_ds, val_ds, test_ds, test_ids = make_datasets_for_fold(
            fold_i, fold_assignment, usable_events, event_tensors, event_targets,
            labels_by_event_simple)
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
        for model_name, ctor in model_ctors.items():
            model, _ = train_model(ctor, train_ds, val_ds, epochs=epochs, lr=lr,
                                    patience=patience, seed=fold_i)
            metrics = evaluate(model, test_loader)
            metrics.update(model=model_name, fold=fold_i, n_test=len(test_ids))
            results.append(metrics)
            print(f"[{time.time()-t_start:.1f}s] fold={fold_i} model={model_name} "
                  f"reach_acc={metrics['reach_acc']:.3f} depth_f1={metrics['depth_macrof1']:.3f} "
                  f"nexthop_acc={metrics['nexthop_acc']:.3f}", flush=True)
    return results


def summarize(df, group_cols=("model",)):
    return df.groupby(list(group_cols)).agg(
        reach_acc_mean=("reach_acc", "mean"), reach_acc_std=("reach_acc", "std"),
        depth_macrof1_mean=("depth_macrof1", "mean"), depth_macrof1_std=("depth_macrof1", "std"),
        nexthop_acc_mean=("nexthop_acc", "mean"), nexthop_acc_std=("nexthop_acc", "std"),
        depth_mae_mean=("depth_mae", "mean"), depth_mae_std=("depth_mae", "std"),
    ).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--experiment", choices=["main", "ablation", "enriched", "feature_ablation", "all"],
                    default="all")
    ap.add_argument("--out_dir", default="results/tables")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    events = load_canonical_events(args.raw_dir)
    graphs, skipped = build_all_graphs(events)
    print(f"events={len(events)} graphs={len(graphs)} skipped(zero-bridge)={len(skipped)}")

    event_tensors, event_targets, labels_by_event = build_base_inputs(events, graphs)
    usable_events = list(graphs.keys())
    fold_assignment = make_fold_assignment(usable_events, labels_by_event, seed=args.seed)
    labels_by_event_simple = {eid: {"reach24h": labels_by_event[eid]["reach24h"]}
                               for eid in usable_events}

    run_main = args.experiment in ("main", "all")
    run_ablation = args.experiment in ("ablation", "all")
    run_enriched = args.experiment in ("enriched", "all")
    run_feat_abl = args.experiment in ("feature_ablation", "all")

    if run_main:
        print("\n=== Experiment 1: main comparison (base 18-dim features) ===")
        ctors = {
            "Tier0_GraphMixer": lambda: Tier0GraphMixer(),
            "Tier1_FreqTransformer": lambda: Tier1FreqTransformer(),
            "Legacy_StaticGraphSAGE": lambda: StaticGraphSAGE(),
            "Legacy_TGN_lite": lambda: TGNLiteMemory(),
        }
        results = run_cv(ctors, fold_assignment, usable_events, event_tensors,
                          event_targets, labels_by_event_simple)
        df = pd.DataFrame(results)
        df.to_csv(f"{args.out_dir}/table2_cv_5fold_detail.csv", index=False)
        summarize(df).to_csv(f"{args.out_dir}/table2_cv_5fold_summary.csv", index=False)

    if run_ablation:
        print("\n=== Experiment 2: temporal-encoding ablation ===")
        ctors = {
            "Tier1_FreqTransformer": lambda: Tier1FreqTransformer(),
            "Tier1_NoTimeAblation": lambda: Tier1NoTimeAblation(),
        }
        results = run_cv(ctors, fold_assignment, usable_events, event_tensors,
                          event_targets, labels_by_event_simple)
        df = pd.DataFrame(results)
        df.to_csv(f"{args.out_dir}/ablation_cv_5fold_detail.csv", index=False)
        summarize(df).to_csv(f"{args.out_dir}/ablation_cv_5fold_summary.csv", index=False)

    if run_enriched or run_feat_abl:
        print("\n=== Building enriched (24-dim) edge features ===")
        event_tensors_enh = build_enhanced_event_tensors(events, graphs, usable_events)

    if run_enriched:
        print("\n=== Experiment 3: enriched-feature comparison (18-dim vs 24-dim) ===")
        ctors = {
            "Tier0_GraphMixer": lambda: Tier0GraphMixer(feat_dim=ENH_FEAT_DIM),
            "Tier1_FreqTransformer": lambda: Tier1FreqTransformer(feat_dim=ENH_FEAT_DIM),
            "Legacy_StaticGraphSAGE": lambda: StaticGraphSAGE(feat_dim=ENH_FEAT_DIM),
            "Legacy_TGN_lite": lambda: TGNLiteMemory(feat_dim=ENH_FEAT_DIM),
        }
        results = run_cv(ctors, fold_assignment, usable_events, event_tensors_enh,
                          event_targets, labels_by_event_simple)
        df = pd.DataFrame(results)
        df["feature_set"] = "enhanced_24dim"
        df.to_csv(f"{args.out_dir}/table_enhanced_features_cv_detail.csv", index=False)
        summarize(df, group_cols=("model", "feature_set")).to_csv(
            f"{args.out_dir}/table_enhanced_features_cv_summary.csv", index=False)

    if run_feat_abl:
        print("\n=== Experiment 4: feature-family ablation (Tier0/Tier1 only) ===")
        ctors = {
            "Tier0_GraphMixer": lambda: Tier0GraphMixer(feat_dim=ENH_FEAT_DIM),
            "Tier1_FreqTransformer": lambda: Tier1FreqTransformer(feat_dim=ENH_FEAT_DIM),
        }
        all_results = []
        for family_name, dims in FAMILY_DIMS.items():
            tensors = make_ablated_tensors(event_tensors_enh, dims)
            results = run_cv(ctors, fold_assignment, usable_events, tensors,
                              event_targets, labels_by_event_simple)
            for r in results:
                r["ablated_family"] = family_name
            all_results += results
        df = pd.DataFrame(all_results)
        df.to_csv(f"{args.out_dir}/table_feature_ablation_cv.csv", index=False)

    print("\nDone. Outputs written to", args.out_dir)


if __name__ == "__main__":
    main()
