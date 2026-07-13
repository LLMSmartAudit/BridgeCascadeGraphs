"""
cv_protocol.py -- the depth-stratified, event-disjoint 5-fold cross-validation
protocol used for every reported comparison in this paper (Table 2, the
temporal-encoding ablation, the enriched-feature comparison, the feature-family
ablation, and the Hawkes-baseline comparison). Reproducing this exact fold
assignment (seed=42 for the fold split, seed=1000+fold for the train/val split
within each fold) is what makes those tables' numbers reproducible bit-for-bit.

Usage:
    fold_assignment = make_fold_assignment(usable_events, labels_by_event, n_folds=5, seed=42)
    for fold_i in range(5):
        train_ds, val_ds, test_ds, test_ids = make_datasets_for_fold(
            fold_i, fold_assignment, usable_events, event_tensors, event_targets, labels_by_event_simple)
        ...
"""
import random
from train_eval import CascadeEventDataset

NFOLDS = 5


def make_fold_assignment(usable_events, labels_by_event, n_folds=NFOLDS, seed=42):
    """Depth-stratified fold assignment: round-robin within each final_depth group,
    after an independent shuffle per group (so fold sizes are as balanced as the
    depth-group sizes allow, and every fold sees a mix of depths)."""
    depth_groups = {}
    for eid in usable_events:
        d = labels_by_event[eid]["final_depth"]
        depth_groups.setdefault(d, []).append(eid)

    rng = random.Random(seed)
    fold_assignment = {}
    for depth, evs in depth_groups.items():
        evs_shuffled = evs[:]
        rng.shuffle(evs_shuffled)
        for i, eid in enumerate(evs_shuffled):
            fold_assignment[eid] = i % n_folds
    return fold_assignment


def make_datasets_for_fold(test_fold, fold_assignment, usable_events, event_tensors,
                            event_targets, labels_by_event_simple, val_frac=0.15,
                            min_val=8, val_seed_offset=1000):
    """Split into (train_ds, val_ds, test_ds, test_ids) for one CV fold: events with
    fold_assignment[eid] == test_fold are held out as test; the rest are split into
    fit/val (val drawn via an independent per-fold shuffle, seed=val_seed_offset+test_fold)."""
    train_ids = [eid for eid in usable_events if fold_assignment[eid] != test_fold]
    test_ids = [eid for eid in usable_events if fold_assignment[eid] == test_fold]

    rng2 = random.Random(val_seed_offset + test_fold)
    train_shuffled = train_ids[:]
    rng2.shuffle(train_shuffled)
    n_val = max(min_val, int(val_frac * len(train_shuffled)))
    val_ids = train_shuffled[:n_val]
    fit_ids = train_shuffled[n_val:]

    train_ds = CascadeEventDataset(fit_ids, event_tensors, event_targets, labels_by_event_simple)
    val_ds = CascadeEventDataset(val_ids, event_tensors, event_targets, labels_by_event_simple)
    test_ds = CascadeEventDataset(test_ids, event_tensors, event_targets, labels_by_event_simple)
    return train_ds, val_ds, test_ds, test_ids
