# Evidence for the course paper

The CSVs are snapshots of validation experiments. No sample from the official test splits is required to audit these claims. Run `python -m evaluation.audit` from the repository root. The manifest covers the exact released CSV bytes, including header and row order. Local paths, hardware strings where unnecessary and the packaging directory have been removed. Source hashes in the tables refer to the original runs.

| Question | Files under `data/` unless indicated | Interpretation |
|---|---|---|
| Does multiplication help? | experiment_master, paired_comparison, curves, architecture, model_summary | Original CIFAR-10 schedule. S versus M uses the same parameter count. Blank A43 is a failed run. |
| Why keep the spatial resolution? | s4, s4pairs | S4 depth with final spatial side 1 or 4, trained on CIFAR-10. |
| Where did the triple product fail? | r2_onset, layers, intervention | Same pre-validation weights at epochs 114/115. First detected nonfinite value per affected image. |
| Does bounding help at equal capacity? | gates, gate_math, paired_comparison | G and W each have 2,127,690 parameters. Conv/linear MAC excludes elementwise, pooling and activation costs. FLOPs = 2 MAC. |
| Does a gate help during prediction? | paired, states, snapshots, snapshots_mean | Matched G and M. D inherits G's shared state. All reported gaps use percentage points. |
| What happens after training with a decaying gate? | exit_final | P has the G prefix and reaches zero modulation at epoch 180. |
| Does deletion transfer? | c100_accuracy, c100_runs, c100_by_id, c100_pairs, c100_deletion, c100_timing_of_deletion | The cross-dataset pair file contains a dataset column. Use it before filtering by contrast. |
| Can BN account for the deficit? | data_extra/bn_summary, bn_D_vs_G, progress_intervals | Compare native to new3. Average views 2027–2029 within each seed first. |
| Can the starting function explain the effect? | data_extra/zero_summary, zero_switches, zero_bn_summary, trajectory, curves | Z starts with zero third projections. ZD is the pruned graph. |
| Does the intact model resist perturbations? | data_extra/verified | All four strengths per perturbation, plus clean and average rows. Raw RGB in [0, 1]. |
| What predictions change? | stage, stage_ids, confusion_pairs, device_pairs | Fixed original validation-best G at epoch 186, seed 42. Early keeps blocks 1–2, late keeps blocks 3–5. |
| How much time is saved? | latency, benchmark_ids | The latter contains only original sample indices. Pooled P95 uses 4,000 requests per model per CPU. |

The stage and CPU comparisons use FP32 deployment weights. Never combine their predictions with the BF16 epoch-200 paired table. Timing is hardware and session specific. The Intel experiment rotated additional models. The portable timing script implements the three-model rotation from the other device.

Plot programs read this directory and write to the ignored `figures/` subdirectory. The optional image example is rebuilt from the official CIFAR-10 archive.

## Presentation and learned strengths

The [course guide](../docs/course.md) maps each table and figure to its files. Under `talk/`, `independent.csv` contains the original CIFAR-10 counts and contrasts. `original_by_id.csv` contains the argmax predictions from the archived BF16 G and D score arrays. `matched_by_id.csv` separately stores matched M, G and D labels. Each covers the same 5,000 images at each of three seeds. The remaining files concern matched seed 42 with learned strengths. Use `python -m evaluation.talk` to verify counts, label switches, final strengths and the BF16 cross-check against the stored precision comparison.
