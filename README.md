# 3W score audit

Reproducibility materials for *Auditing Temporal Alignment in Agent-Generated Programs for Oil Well Fault Diagnosis* by Hong Wang.

How much does a diagnostic score tell us about when a program changes its predictions? This audit compares published scores with restricted predictors and recomputes the credit for temporal alignment from grouped counts for 40 oil wells. It runs offline without API calls, model weights, Docker or training data.

## Run

Download the [v1.0.1 source archive](https://github.com/wanghong5233/3w-score-audit/archive/refs/tags/v1.0.1.zip) or clone the repository. Extract the files together and run the following command in the directory containing `counts.npz`.

```text
python -B recompute.py
```

Use Python 3.11 with NumPy 1.26.4 for the tested random-number stream. NumPy is the only third-party dependency. If needed, install it in a separate environment with `python -m pip install numpy==1.26.4` before going offline. Use an ordinary interpreter with assertions enabled. The program checks SHA256SUMS, prints the results and writes no files. It normalizes Windows line endings in text files and verifies the numerical file byte for byte.

## What to compare

- **Table I and Eqs. (3) and (6).** Recompute fixed partitions, mixed scoring weights and counts above the four ceilings. The exact arbitrary-cut optima are supplied per well. To independently check the zero exceedances, the script optimizes one cut per recording over eighth boundaries using only grouped counts. These feasible scores (86.18%, 87.21%, 91.72%) already exceed the highest public score in each fold. Allowing other cuts can only increase them. The script also checks that Astra's fold 3 score requires label changes in at least two recordings.
- **Table II.** Recompute the metrics for five sets of frozen programs or forests and three simple controls. The published reference forest contributes three supplied fold scores. The script checks that all six common-interface programs score below their fold's constant-label ceiling yet gain from alignment. They share a post hoc safeguard for infinite features. Originally three DeepSeek programs and two Qwen programs ran successfully. Qwen fold 3 required the safeguard. Staged delivery and interface A are exploratory.
- **Fig. 1.** Read the rows as balanced accuracy, within-recording gain and within-eighth gain. Each compares frozen programs with the pointwise forest on matched wells. NumPy `default_rng(20261219)` draws 2,000 bootstrap samples with replacement in fold order, keeping each fold size. The percentile limits condition on the fitted programs.
- **Fig. 2.** Check the single-recording example from staged DeepSeek, fold 1, against always-normal predictions. The counts recover the scores and binary recall. The individual row order in the plot is outside this archive.

Useful checks are 16 of 102 completed public runs above the constant ceiling, 0 above the one-switch ceiling, and mean within-recording gains of 10.77 and 7.66 points for the common-interface programs. The position control gains 7.20 points. The first two mean gains differ by 3.11 points with an interval of [-2.43, 8.98]. Differences use unrounded inputs.

## Counts and units

All arrays in `counts.npz` contain numbers only. Well and recording indices are local to this release. Compute recall for each class present in each well, average classes, then wells within each fold, then the three folds equally. A fold score is not a pooled average over 40 wells. For binary recall, subtract false normal predictions from the abnormal count. For alignment, subtract the expected score under uniform permutations within each group. Eq. (4) uses both class margins. Recover the original score from correct counts, never from margins alone.

| Array | Meaning |
|---|---|
| classes, fold, well | Ordered 17 class codes, 40 well-to-fold assignments (1, 2, 3), 1,119 recording-to-well indices (zero-based). |
| truth | Reference counts by recording, eighth and class. Bin boundaries are floor(j times the requested length divided by eight). |
| pred | Same counts for original-input predictions. Leading axis in order is common DeepSeek, common Qwen, pointwise forest, staged DeepSeek, Qwen A. Each well uses only the program for its fold. |
| hits | Correct counts by predictor, well, condition, class. Conditions are original followed by shifts with seeds 20261219, 20261220 and 20261221. |
| flips | Number of changed predictions by predictor, well and shift. Drop and flip are averaged over the three shifts per well. |
| switch | Optimal single-cut balanced accuracy contribution summed over recordings within each well before fold averaging. |
| example | Zero-based well index for Fig. 2. |
| scores, public_fold | Completed public scores before normalization (one minus loss) and fold indices. Failures are excluded, with 41 failures among 143 runs. |
| reference, astra | Three unnormalized fold scores for the published random forest and Astra replicate 1. |

The two length controls select all nearest-length development recordings from the other folds. Each record has 3,600 context rows, so distances in requested length equal distances in total length. Ties in pooled label counts favor the smaller code. Each shift leaves length and position unchanged.

## Sources, licenses and scope

The [MIT license](LICENSE) covers the scoring script and its documentation. The numerical file contains aggregates. The following attributions and source terms apply to the derived data.

- **3W.** Petrobras and the 3W contributors, [3W Dataset 2.0.0](https://github.com/petrobras/3W/tree/main/dataset), R. E. Vaz Vargas et al., [dataset article](https://doi.org/10.1038/s41597-026-07225-z). The data files are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected real recordings, grouped requested rows, replaced identifiers and aggregated labels. No sensor time series are included.
- **NextUnit-Bench.** Z. Chen, Z. Zeng and A. Barros, [NextUnit-Bench v1.0](https://github.com/JialingRichard/nextunit-bench/tree/0a85e91809e87753fc531923728e22f474874ed9), [paper](https://arxiv.org/abs/2611.25252). The [paper data](https://github.com/JialingRichard/nextunit-bench/tree/0a85e91809e87753fc531923728e22f474874ed9/paper/data) and [benchmark reference scores](https://github.com/JialingRichard/nextunit-bench/blob/0a85e91809e87753fc531923728e22f474874ed9/nextunit/benchmark/reference_scores.csv) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected completed THREEW runs from `trajectories.csv`, grouped them by fold and converted published losses to scores. Reference forest and Astra scores are stored separately. The new programs were generated independently of the public runs.

The remaining statistics summarize the author's frozen predictions. Use the archive only for retrospective evaluation. Its aggregates depend on test labels and must stay out of agent development and model selection. The audit checks scores and reported uncertainty for fixed outputs. It does not regenerate programs, fit models or reconstruct the sensor shifts.
