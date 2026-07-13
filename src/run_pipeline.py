"""
run_pipeline.py -- end-to-end driver: load CPHot -> build cascade graphs -> derive labels
-> event-disjoint split -> train Tier0/Tier1/legacy baselines -> evaluate -> print Table 2/3.

Usage: python run_pipeline.py --raw_dir /path/to/corpus_release/cphot/raw
"""
import argparse, random, json
import numpy as np
import torch
from torch.utils.data import DataLoader

from build_cascade_graphs import load_canonical_events, build_all_graphs, PLATFORM_IDX
from models import Tier0GraphMixer, Tier1FreqTransformer, Tier1NoTimeAblation, StaticGraphSAGE, TGNLiteMemory
from train_eval import (
    build_edge_sequence, derive_targets, featurize_edge, CascadeEventDataset, collate_fn,
    train_model, evaluate, cascade_accuracy_at_k, early_stabilization_fraction,
    platform_influence_score, platforms_observed_by, REACH_TARGET_HOURS,
)


def main(raw_dir, seed=42):
    events = load_canonical_events(raw_dir)
    graphs, skipped = build_all_graphs(events)
    print(f"events={len(events)} graphs={len(graphs)} skipped(zero-bridge)={len(skipped)}")

    edge_seqs = {eid: build_edge_sequence(G) for eid, G in graphs.items()}
    event_tensors, event_targets, labels_by_event = {}, {}, {}
    for eid, G in graphs.items():
        edges = edge_seqs[eid]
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

    # depth-stratified event-disjoint split
    rng = random.Random(seed)
    by_depth = {}
    for eid in graphs:
        by_depth.setdefault(labels_by_event[eid]["final_depth"], []).append(eid)
    train_ids, val_ids, test_ids = [], [], []
    for depth, ids in by_depth.items():
        ids = ids[:]; rng.shuffle(ids)
        n_test = max(1, round(len(ids) * 0.15)); n_val = max(1, round(len(ids) * 0.15))
        test_ids += ids[:n_test]; val_ids += ids[n_test:n_test + n_val]; train_ids += ids[n_test + n_val:]
    print(f"train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}")

    train_ds = CascadeEventDataset(train_ids, event_tensors, event_targets, labels_by_event)
    val_ds = CascadeEventDataset(val_ids, event_tensors, event_targets, labels_by_event)
    test_ds = CascadeEventDataset(test_ids, event_tensors, event_targets, labels_by_event)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)

    model_configs = {
        "Tier0_GraphMixer": lambda: Tier0GraphMixer(),
        "Tier1_FreqTransformer": lambda: Tier1FreqTransformer(),
        "Legacy_StaticGraphSAGE": lambda: StaticGraphSAGE(),
        "Legacy_TGN_lite": lambda: TGNLiteMemory(),
    }
    trained = {}
    for name, ctor in model_configs.items():
        model, history = train_model(ctor, train_ds, val_ds, epochs=60, lr=1e-3, patience=10, seed=0)
        trained[name] = model
        final_loss = history[-1]["loss"]
        print(f"{name}: {len(history)} epochs, final val_loss={final_loss:.4f}")

    print("\n=== Table 2: main results (test set) ===")
    for name, model in trained.items():
        m = evaluate(model, test_loader)
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})

    print("\n=== Table 3: new metrics (test set) ===")
    for name, model in trained.items():
        acc_by_k = cascade_accuracy_at_k(model, test_ids, event_tensors, event_targets)
        esf, n_stable = early_stabilization_fraction(
            model, test_ids, event_tensors, labels_by_event)
        print(name, "CascadeAcc@K:", {k: round(v[0], 3) for k, v in acc_by_k.items()},
              "EarlyStabilizationFraction:", round(esf, 3),
              "StabilizationCoverage:", n_stable)

    print("\nPlatform Influence Score:")
    for row in platform_influence_score(graphs):
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.raw_dir, args.seed)
