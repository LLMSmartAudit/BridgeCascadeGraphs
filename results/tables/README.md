# Result-table provenance

The aggregate CSV files below are synchronized to the numerical values printed
in `bridge_cascade_graphs.tex`. The manuscript is the source of truth for these
historical results:

- `table2_main_results.csv`
- `table2_cv_5fold_summary.csv`
- `table2_cv_significance_test.csv`
- `ablation_table.csv`
- `ablation_cv_5fold_summary.csv`
- `table_enhanced_features_cv_summary.csv`
- `table3_new_metrics.csv`
- `table_hawkes_vs_all_baselines_cv.csv`

Blank cells denote metrics not reported in the manuscript. They are left blank
rather than populated from incompatible runs.

The `*_detail.csv`, feature-ablation, comparison, diagnostic, case-study, and
appendix files were produced by earlier runs and do not reconstruct the
manuscript aggregates. Means, standard deviations, or fold values must not be
reverse-engineered from the paper because the required observations are not
recoverable from summary statistics.

The task protocol has since changed to prospective 12-hour-to-24-hour reach
forecasting and 24-hour-prefix final-depth forecasting. Therefore, all current
result CSVs are historical until the full experiment suite is rerun under the
prospective protocol.

The revised code also enforces monotonic ordinal thresholds, timestamp-based
bridge direction, node-time Reach@24h labels, and timestamp-directed Platform
Influence Score. These changes make previously checked-in fold outputs
incompatible with the current implementation. New prospective outputs should
be generated with `run_cv_experiments.py`, `run_hawkes_cv.py`, and
`run_non_neural_cv.py` as one versioned experiment batch.
