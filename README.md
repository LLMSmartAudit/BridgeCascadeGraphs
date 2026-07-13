# Bridge Cascade Graphs

Code and reproducibility materials for modeling cross-platform diffusion as
directed temporal cascade graphs.

The repository builds one graph for each hot event in the CPHot corpus. Nodes
represent bridge-participating posts, and directed edges represent temporal
bridges between platforms. The experiments evaluate three event-level tasks:

- whether an event reaches at least three platforms by 24 hours, forecast from
  the first 12 hours;
- which platform the event reaches next; and
- how many platforms the event ultimately reaches, forecast from the first
  24 hours.

The task cutoffs are strictly prospective: no edge after the applicable
observation horizon is available to the prediction head.

> **Protocol migration:** the checked-in result CSV files were generated before
> these prospective cutoffs were introduced. Rerun the cross-validation commands
> below before using the numerical results in a manuscript.

## Framework

![Bridge Cascade Graph framework](results/figures/method_framework_aaai.png)

The framework converts CPHot bridge annotations into post-level directed
temporal graphs, constructs causal observation views, and evaluates shared task
heads across alternative graph encoders.

## Requirements

Create a Python environment and install the dependencies from the repository
root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The provided scripts run on CPU without additional device configuration.

## Data preparation

The CPHot corpus is not redistributed in this repository. Obtain access through
the [M-BridgeNet repository](https://github.com/LLMSmartAudit/M-BridgeNet-ch),
then locate its raw data directory. The commands below refer to this directory
as:

```text
/path/to/corpus_release/cphot/raw
```

The loader constructs the canonical pool of 117 events. It includes five
events stored in nested `.json/` directories and excludes a duplicate `.bak`
entry.

| Events | Posts | Bridge pairs | Scored pairs |
|---:|---:|---:|---:|
| 117 | 150,649 | 12,949 | 69,558 |

A flat `*.json` scan finds only 112 events because it misses the five nested
event files. `src/build_cascade_graphs.py` handles both layouts and selects the
canonical JSON file instead of the backup duplicate.

Bridge-pair storage order is not treated as diffusion direction. Each pair is
oriented from the earlier timestamp to the later timestamp; reverse-ordered
pairs are swapped, not discarded. Platform Influence Score uses these directed
graph edges as well.

## Quick start

Run the single-split pipeline to verify the installation and data path:

```bash
python src/run_pipeline.py \
  --raw_dir /path/to/corpus_release/cphot/raw
```

This command builds the cascade graphs, derives the three prediction targets,
trains the graph models and legacy baselines, and prints the evaluation results.

## Reproduce the cross-validation experiments

Run all graph-model comparisons under the depth-stratified, event-disjoint
five-fold protocol:

```bash
python src/run_cv_experiments.py \
  --raw_dir /path/to/corpus_release/cphot/raw \
  --experiment all \
  --out_dir results/tables
```

Experiments can also be run separately:

```bash
# Main model comparison
python src/run_cv_experiments.py \
  --raw_dir /path/to/corpus_release/cphot/raw \
  --experiment main

# Temporal-encoding ablation
python src/run_cv_experiments.py \
  --raw_dir /path/to/corpus_release/cphot/raw \
  --experiment ablation

# Base versus enriched edge features
python src/run_cv_experiments.py \
  --raw_dir /path/to/corpus_release/cphot/raw \
  --experiment enriched

# Leave-one-feature-family-out ablation
python src/run_cv_experiments.py \
  --raw_dir /path/to/corpus_release/cphot/raw \
  --experiment feature_ablation
```

The default random seed is `42`. Use `--seed` to run the protocol with another
seed. Each experiment trains new models independently for every fold.

The depth head uses three ordered cumulative thresholds. Its parameterization
guarantees that `P(depth > 1) >= P(depth > 2) >= P(depth > 3)` and that the four
derived depth-class probabilities are non-negative and sum to one.

## Reproduce the aggregate and frequency baselines

```bash
python src/run_non_neural_cv.py \
  --raw_dir /path/to/corpus_release/cphot/raw \
  --out_dir results/tables
```

This runs XGBoost, transition-frequency lookup, and majority-class baselines.
XGBoost receives a 35-dimensional vector computed independently for each task
prefix: log edge count (1), platform count (1), source/destination presence
(8), source/destination log-counts (8), bridge-confidence mean/std (8), phase
fractions (5), and time statistics (4). No full-cascade aggregate is reused for
a prospective prediction.

## Reproduce the Hawkes-process baseline

```bash
python src/run_hawkes_cv.py \
  --raw_dir /path/to/corpus_release/cphot/raw \
  --out results/tables/table_hawkes_baseline_cv_detail.csv
```

The Hawkes parameters are fitted jointly to the training-event sequences in
each fold. The baseline uses 200 Monte Carlo simulations by default. Change
this with `--n_sims` if required.

## Tests and environment capture

Run the regression suite after installing the requirements:

```bash
python -m unittest discover -s tests -v
```

The tests cover prospective cutoffs, post-cutoff feature invariance, monotonic
ordinal probabilities, timestamp-based bridge direction, and PIS direction.
For an archival experiment, capture the resolved environment alongside the
outputs:

```bash
python -m pip freeze > environment-lock.txt
```

## Outputs

Generated cross-validation tables are written to `results/tables/`. The main
output files are:

| Experiment | Output |
|---|---|
| Main comparison | `table2_cv_5fold_detail.csv`, `table2_cv_5fold_summary.csv` |
| Temporal ablation | `ablation_cv_5fold_detail.csv`, `ablation_cv_5fold_summary.csv` |
| Enriched features | `table_enhanced_features_cv_detail.csv`, `table_enhanced_features_cv_summary.csv` |
| Feature-family ablation | `table_feature_ablation_cv.csv` |
| Hawkes baseline | `table_hawkes_baseline_cv_detail.csv` |
| XGBoost, lookup, and majority baselines | `table_non_neural_cv_detail.csv`, `table_non_neural_cv_summary.csv` |

The manuscript-facing aggregate CSVs are synchronized to the paper, which is
the source of truth for the historical results. See
[`results/tables/README.md`](results/tables/README.md) for the exact file list
and provenance. Detail and diagnostic CSVs come from earlier, incompatible runs
and must not be used to reconstruct the reported aggregates. Rerunning an
experiment with the default output path overwrites the corresponding CSV files.

## Repository structure

```text
github_repo/
├── src/                 Graph construction, models, training, and experiments
├── results/
│   ├── figures/         Framework overview
│   └── tables/          Reference results and generated CSV outputs
├── tests/                Prospective-protocol regression tests
├── requirements.txt     Python dependencies
└── README.md
```

## Code guide

| File | Role |
|---|---|
| `src/build_cascade_graphs.py` | Loads the canonical CPHot events and builds directed temporal cascade graphs. |
| `src/train_eval.py` | Creates datasets and targets, trains models, and computes evaluation metrics. |
| `src/models.py` | Defines the temporal graph encoders, ablation model, and legacy neural baselines. |
| `src/feature_engineering.py` | Builds the enriched edge features and feature-family ablations. |
| `src/cv_protocol.py` | Implements depth-stratified, event-disjoint five-fold cross-validation. |
| `src/run_pipeline.py` | Runs the quick single-split experiment. |
| `src/run_cv_experiments.py` | Runs the main comparison and graph-model ablations. |
| `src/hawkes_baseline.py` | Implements the marked multivariate Hawkes process. |
| `src/run_hawkes_cv.py` | Evaluates the Hawkes baseline with the same cross-validation protocol. |
| `src/run_non_neural_cv.py` | Evaluates XGBoost, transition-frequency, and majority baselines from causal prefixes. |
