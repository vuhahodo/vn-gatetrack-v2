---
permalink: computervision-workplace-safety/runs/kaggle-wreg-out-v3/final-report
title: FINAL_REPORT
type: note
---

# VN GateTrack V2 / WREG - Kaggle V3 final report

## Execution

Kernel dophucvuha/wreg-v2-vn-license-plate-benchmark completed successfully. Kaggle returned the metrics, ablations, manifests, caches, failure lists, gate artifacts, and kernel log into this directory. The captured kernel log ends after evaluation and notebook export, with no runtime exception.

## Executive conclusion

V3 shows a descriptive increase in accepted exact-pass recall for two-line burst plates at r=0.05, while synthetic both-glare false emissions fell. The changes do not establish the WREG hypothesis: on the V3 paired analysis, WREG does not improve recall over global or WREG-without-row, and K=1/K=3 exceed the 5% risk target in the shared max-K gate evaluation. Separate per-budget calibration abstains on every WREG test item at K=1 and K=3, with the K=3 WREG artifact marked insufficient_calibration. At r=0.02, WREG recall is low and AURC is materially worse than V2.

Recommended claim: the preprocessing changes improved some measured recognition outcomes and reduced synthetic both-glare emissions; an incremental selective-risk benefit from row evidence remains unproven and requires more calibration data and a fixed, paired evaluation set.

## Dataset and comparison limits

V3 changed the sample caps, so the V2 and V3 summary metrics do not use identical test sets. The overlap counts below are based on source_id in the returned manifests.

| Track | Total manifest V2 - V3 | Test V2 - V3 | Layout V2 - V3 | Shared test IDs |
|---|---:|---:|---|---:|
| Burst | 600 - 750 | 194 - 248 | 60 one / 134 two - 78 one / 170 two | 194 |
| Natural | 1500 - 1000 | 442 - 300 | 136 one / 306 two - 97 one / 203 two | 300 |

Burst V2 test IDs are all included in V3, with 54 additional burst test tracks. V3 natural test IDs are a subset of V2, with 142 fewer natural test tracks. These comparisons are descriptive; sample composition and calibration sets changed alongside preprocessing. Top-level manifest counts were 600 - 750 burst tracks and 1,500 - 1,000 natural tracks.

## Burst ablations

Each cell is exact-pass recall / selective risk / AURC. Recall and risk are percentages; lower AURC is better. NA risk means no verifiable outputs were accepted. The first two tables apply the gate calibrated for max K=5 at that risk target. The third table uses a separately calibrated gate for each K.

### r=0.02, shared max-K=5 calibration

| K | Variant | V2: recall / risk / AURC | V3: recall / risk / AURC |
|---:|---|---:|---:|
| 1 | v1 | 14.9% / 25.7% / 0.511 | 22.4% / 18.0% / 0.303 |
| 1 | global | 10.9% / 20.8% / 0.176 | 7.2% / 0.0% / 0.404 |
| 1 | wreg | 14.4% / 24.2% / 0.152 | 6.7% / 6.2% / 0.439 |
| 1 | wreg_no_row | 10.9% / 20.8% / 0.176 | 7.2% / 0.0% / 0.404 |
| 3 | v1 | 14.9% / 7.1% / 0.474 | 24.2% / 14.3% / 0.337 |
| 3 | global | 10.3% / 0.0% / 0.239 | 6.3% / 0.0% / 0.659 |
| 3 | wreg | 13.2% / 4.2% / 0.149 | 6.7% / 0.0% / 0.642 |
| 3 | wreg_no_row | 10.3% / 0.0% / 0.239 | 6.3% / 0.0% / 0.659 |
| 5 | v1 | 17.8% / 11.4% / 0.408 | 24.2% / 15.6% / 0.339 |
| 5 | global | 9.8% / 0.0% / 0.320 | 6.7% / 0.0% / 0.670 |
| 5 | wreg | 11.5% / 0.0% / 0.260 | 6.3% / 0.0% / 0.685 |
| 5 | wreg_no_row | 9.8% / 0.0% / 0.320 | 6.7% / 0.0% / 0.670 |


### r=0.05, shared max-K=5 calibration

| K | Variant | V2: recall / risk / AURC | V3: recall / risk / AURC |
|---:|---|---:|---:|
| 1 | v1 | 14.9% / 25.7% / 0.511 | 22.4% / 18.0% / 0.303 |
| 1 | global | 14.9% / 25.7% / 0.137 | 22.9% / 17.7% / 0.068 |
| 1 | wreg | 14.9% / 25.7% / 0.150 | 22.4% / 16.7% / 0.076 |
| 1 | wreg_no_row | 14.9% / 25.7% / 0.137 | 22.9% / 17.7% / 0.068 |
| 3 | v1 | 14.9% / 7.1% / 0.474 | 24.2% / 14.3% / 0.337 |
| 3 | global | 16.7% / 12.1% / 0.082 | 21.5% / 7.7% / 0.277 |
| 3 | wreg | 14.9% / 7.1% / 0.111 | 21.1% / 7.8% / 0.283 |
| 3 | wreg_no_row | 16.7% / 12.1% / 0.082 | 21.5% / 7.7% / 0.277 |
| 5 | v1 | 17.8% / 11.4% / 0.408 | 24.2% / 15.6% / 0.339 |
| 5 | global | 15.5% / 0.0% / 0.150 | 19.7% / 2.2% / 0.345 |
| 5 | wreg | 13.2% / 0.0% / 0.208 | 19.3% / 2.3% / 0.353 |
| 5 | wreg_no_row | 15.5% / 0.0% / 0.150 | 19.7% / 2.2% / 0.345 |


### r=0.05, per-budget calibration

| K | Variant | V2: recall / risk / AURC | V3: recall / risk / AURC |
|---:|---|---:|---:|
| 1 | v1 | 14.9% / 25.7% / 0.511 | 22.4% / 18.0% / 0.303 |
| 1 | global | 12.6% / 24.1% / 0.125 | 0.0% / NA / 1.000 |
| 1 | wreg | 12.1% / 25.0% / 0.111 | 0.0% / NA / 1.000 |
| 1 | wreg_no_row | 12.6% / 24.1% / 0.125 | 0.0% / NA / 1.000 |
| 3 | v1 | 14.9% / 7.1% / 0.474 | 24.2% / 14.3% / 0.337 |
| 3 | global | 6.9% / 0.0% / 0.389 | 0.9% / 0.0% / 0.928 |
| 3 | wreg | 8.6% / 0.0% / 0.307 | 0.0% / NA / 1.000 |
| 3 | wreg_no_row | 6.9% / 0.0% / 0.389 | 0.9% / 0.0% / 0.928 |
| 5 | v1 | 17.8% / 11.4% / 0.408 | 24.2% / 15.6% / 0.339 |
| 5 | global | 15.5% / 0.0% / 0.150 | 19.7% / 2.2% / 0.345 |
| 5 | wreg | 13.2% / 0.0% / 0.208 | 19.3% / 2.3% / 0.353 |
| 5 | wreg_no_row | 15.5% / 0.0% / 0.150 | 19.7% / 2.2% / 0.345 |


In the shared max-K=5 r=0.05 results, WREG risk was 16.7% at K=1, 7.8% at K=3, and 2.3% at K=5; only K=5 met the 5% target. Its V3 exact-pass recall was higher than V2 at all three budgets, but AURC improved only at K=1 and worsened at K=3 and K=5. At r=0.02, WREG V3 exact-pass recall fell to 6.7%, 6.7%, and 6.3% at K=1/3/5, and AURC rose to 0.439/0.642/0.685.

The per-budget r=0.05 results need separate interpretation. V3 WREG accepted no test items at K=1 or K=3, so recall is zero, risk is NA, and AURC is 1.0; these are abstention outcomes, not evidence of a safe useful operating point. The K=3 WREG calibration artifact reports insufficient_calibration. At K=5, V3 WREG recall rose to 19.3% with 2.3% risk, but AURC worsened from V2's 0.208 to 0.353.

## Layout and condition breakdown

WREG exact-pass recall by layout for the shared max-K=5 r=0.05 results:

| K | Layout | V2 exact / GT (recall) | V3 exact / GT (recall) | Change |
|---:|---|---:|---:|---:|
| 1 | one_line | 8/54 (14.8%) | 18/70 (25.7%) | +10.9 pp |
| 1 | two_line | 18/120 (15.0%) | 32/153 (20.9%) | +5.9 pp |
| 3 | one_line | 9/54 (16.7%) | 17/70 (24.3%) | +7.6 pp |
| 3 | two_line | 17/120 (14.2%) | 30/153 (19.6%) | +5.4 pp |
| 5 | one_line | 8/54 (14.8%) | 14/70 (20.0%) | +5.2 pp |
| 5 | two_line | 15/120 (12.5%) | 29/153 (19.0%) | +6.5 pp |

Thus two-line recall increased by 5.4-6.5 percentage points across K=1/3/5, from 12.5-15.0% in V2 to 19.0-20.9% in V3. One-line recall also increased. The sample caps and test composition changed, so this is a descriptive run-to-run delta rather than a controlled estimate of the image-preparation change alone.

Synthetic both-glare unreadable false emissions under the same shared-gate evaluations:

| Risk target | K | V2 false / unreadable | V3 false / unreadable |
|---:|---:|---:|---:|
| 0.02 | 1 | 4/20 (20.0%) | 0/25 (0.0%) |
| 0.02 | 3 | 3/20 (15.0%) | 0/25 (0.0%) |
| 0.02 | 5 | 3/20 (15.0%) | 0/25 (0.0%) |
| 0.05 | 1 | 4/20 (20.0%) | 2/25 (8.0%) |
| 0.05 | 3 | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.05 | 5 | 3/20 (15.0%) | 1/25 (4.0%) |

The r=0.05 false-emission rate improved from 15-20% in V2 to 4-8% in V3, but did not reach zero. At r=0.02, V3 WREG recorded 0/25 in all three budgets. These are synthetic stress cases whose unreadable labels are condition-assigned, not an independent human readability audit. In the per-budget r=0.05 WREG run, K=1/K=3 also had no accepted predictions, so their zero emissions are explained by abstention.

WREG V2 versus V3 by burst condition at K=5, r=0.05:

| Condition | Items | Verifiable GT | Exact-pass recall | Selective risk | AURC | Unreadable false emissions |
|---|---:|---:|---:|---:|---:|---:|
| both_glare | 20 | 0 | NA | NA | NA | 3/20 |
| bottom_glare | 39 | 39 | 10.3% | 0.0% | 0.294 | 0/0 |
| clean | 38 | 38 | 26.3% | 0.0% | 0.106 | 0/0 |
| top_glare | 58 | 58 | 3.4% | 0.0% | 0.601 | 0/0 |
| uniform_blur | 39 | 39 | 17.9% | 0.0% | 0.111 | 0/0 |

| Condition | Items | Verifiable GT | Exact-pass recall | Selective risk | AURC | Unreadable false emissions |
|---|---:|---:|---:|---:|---:|---:|
| both_glare | 25 | 0 | NA | NA | NA | 1/25 |
| bottom_glare | 50 | 50 | 10.0% | 0.0% | 0.571 | 0/0 |
| clean | 49 | 49 | 42.9% | 4.5% | 0.150 | 0/0 |
| top_glare | 74 | 74 | 8.1% | 0.0% | 0.638 | 0/0 |
| uniform_blur | 50 | 50 | 22.0% | 0.0% | 0.207 | 0/0 |

Natural-crop WREG condition breakdown at r=0.05, K=1:

| Condition | V2 n | V2 recall / risk / AURC | V3 n | V3 recall / risk / AURC |
|---|---:|---:|---:|---:|
| natural_car | 254 | 18.5% / 0.0% / 0.089 | 174 | 31.6% / 14.1% / 0.067 |
| natural_lowres | 110 | 10.0% / 0.0% / 0.110 | 73 | 28.8% / 8.7% / 0.044 |
| natural_phm | 78 | 34.6% / 0.0% / 0.082 | 53 | 71.7% / 0.0% / 0.000 |

Natural V3 WREG recall increased, but selective risk rose to 8.8% overall, above the 5% target. The rise is concentrated in natural_car (14.1% risk) and natural_lowres (8.7%); natural_phm had no wrong accepted outputs in this sample.

## Gate coefficients and calibration

Coefficients are from the standardized linear gates fit for burst r=0.05 with max K=5. They are model coefficients after per-run scaler fitting and should be read as within-run weights, not direct causal effects.

WREG row-evidence gate:

| Feature | V2 coefficient | V3 coefficient |
|---|---:|---:|
| min_row_agreement | +0.771 | +1.132 |
| min_row_support | +0.679 | +0.629 |
| row_support_gap | +0.211 | +0.232 |
| fusion_margin | +1.209 | +1.326 |
| grammar_edits | +0.541 | -0.141 |
| row_split_missing_flag | -0.129 | +0.034 |
| alignment_ambiguous_flag | +0.000 | -0.212 |
| layout_two_line_flag | +0.526 | +0.578 |

Global comparator gate:

| Feature | V2 coefficient | V3 coefficient |
|---|---:|---:|
| global_agreement | +1.352 | +1.392 |
| global_support | +0.189 | +0.585 |
| fusion_margin | +1.177 | +1.346 |
| grammar_edits | +0.582 | -0.178 |
| row_split_missing_flag | -0.125 | +0.103 |
| alignment_ambiguous_flag | +0.000 | -0.211 |
| layout_two_line_flag | +0.217 | +0.250 |

The WREG-without-row gate has the same effective global features as the global comparator and a zero-valued zero_row_gap feature. In the V3 r=0.05 paired analysis, the exact-pass recall delta WREG minus global is -0.004484 at each budget; the confidence intervals include zero or end at zero. WREG therefore shows no positive paired recall advantage over global or WREG-without-row.

Per-budget WREG calibration summary:

| Calibration setup | V2 status / accepted calibration / risk / threshold | V3 status / accepted calibration / risk / threshold |
|---|---|---|
| max K=5 | ok / 20 / 5.0% / 0.7648 | ok / 28 / 3.6% / 0.7595 |
| K=1 | ok / 23 / 4.3% / 0.8319 | ok / 1 / 0.0% / 0.9879 |
| K=3 | ok / 13 / 0.0% / 0.9681 | insufficient_calibration / 0 / NA / 1.0100 |
| K=5 | ok / 20 / 5.0% / 0.7648 | ok / 28 / 3.6% / 0.7595 |

The V3 max-K=5 WREG calibration accepted 28 calibration items at 3.6% risk. In contrast, K=1 calibration accepted only one item, and K=3 had zero accepted items and insufficient_calibration status. This explains the empty per-budget test acceptance at K=1/K=3.

Paired identity-cluster bootstrap deltas from the V3 kernel log (213 clusters); values are recall deltas, WREG minus comparator:

| Risk target | K | WREG - V1 recall delta (95% CI) | WREG - global recall delta (95% CI) |
|---:|---:|---:|---:|
| 0.02 | 1 | -0.156951 [-0.204545, -0.113122] | -0.004484 [-0.013514, 0.000000] |
| 0.02 | 3 | -0.174888 [-0.226087, -0.128889] | +0.004484 [-0.009050, 0.022321] |
| 0.02 | 5 | -0.179372 [-0.233184, -0.128889] | -0.004484 [-0.021930, 0.009132] |
| 0.05 | 1 | +0.000000 [-0.013575, 0.013453] | -0.004484 [-0.017857, 0.000000] |
| 0.05 | 3 | -0.031390 [-0.054545, -0.009217] | -0.004484 [-0.013699, 0.000000] |
| 0.05 | 5 | -0.049327 [-0.077273, -0.023148] | -0.004484 [-0.013699, 0.000000] |

At r=0.05, WREG recall is indistinguishable from global at K=1 and slightly lower at K=3/K=5; the confidence intervals provide no positive WREG gain. WREG recall is significantly below V1 at K=3 and K=5 in this run.

## OCR latency

Mean OCR latency per evaluated track increased as follows:

| Track / K | V2 mean_ocr_latency_ms | V3 mean_ocr_latency_ms | Change |
|---|---:|---:|---:|
| Burst / 1 | 187.6 | 297.3 | +58.5% |
| Burst / 3 | 555.2 | 880.9 | +58.7% |
| Burst / 5 | 932.7 | 1464.9 | +57.1% |
| Natural / 1 | 217.0 | 387.9 | +78.7% |

The V3 latency increase is consistent across burst budgets and is also present on natural crops. The benchmark does not isolate how much comes from larger OCR payloads versus runtime variation, so attribute it to the full V3 run configuration.

## Failure analysis

Wrong accepted WREG outputs in the r=0.05 failure lists, broken down by layout and condition:

| Track / run | K | Wrong accepted | Layout: one / two | Conditions represented |
|---|---:|---:|---:|---|
| V2 / burst | 1 | 9 | 2 / 7 | bottom_glare 1, clean 3, top_glare 4, uniform_blur 1 |
| V2 / burst | 3 | 2 | 0 / 2 | clean 1, top_glare 1 |
| V2 / burst | 5 | 0 | 0 / 0 | none |
| V3 / burst | 1 | 10 | 1 / 9 | bottom_glare 3, clean 4, top_glare 3 |
| V3 / burst | 3 | 4 | 1 / 3 | clean 2, top_glare 2 |
| V3 / burst | 5 | 1 | 0 / 1 | clean 1 |
| V2 / natural | 1 | 0 | 0 / 0 | none |
| V3 / natural | 1 | 11 | 4 / 7 | natural_car 9, natural_lowres 2 |

Burst failures are concentrated in two-line tracks and readable clean/glare conditions, rather than the synthetic both-glare bucket. At K=1 V3 had 10 wrong accepts (9 two-line); K=3 had 4 (3 two-line); K=5 had 1 (two-line). Natural V3 had 11 wrong accepts, mostly natural_car (9) and natural_lowres (2), with 7 two-line and 4 one-line. The both-glare false emissions are counted separately in the unreadable-emission metrics above. Typical text errors were substitutions and extra characters, for example 14A19068 -> 14A19008, 29A25885 -> 29A125885, and 29H38452 -> 20L138452.

## Final assessment

- Preprocessing outcome: two-line accepted exact-pass recall rose by about 5-7 points under the shared r=0.05 gate, but this run-to-run comparison is affected by changed sample caps and test composition.
- Synthetic washout outcome: WREG both-glare emissions decreased, but r=0.05 remains 4-8%; zero rates at per-budget K=1/K=3 are due to no accepted predictions.
- WREG claim: not validated by V3. WREG did not show a positive paired recall delta over global or WREG-without-row, the r=0.05 target was exceeded at K=1/K=3, the per-budget K=1/K=3 gates abstained, and natural overall risk exceeded target.
- Suggested claim adjustment: report the preprocessing and synthetic-stress improvements as preliminary; do not claim that row evidence currently improves selective risk without additional calibration and a fixed paired evaluation set.

Artifacts reviewed: metrics_burst_r02.json, metrics_burst_r05.json, ablation_burst_r05_per_budget.csv, metrics_natural_r05.json, row_gate_burst_r05*.json, manifests, cache parquet files, failure JSONL files, and the downloaded kernel log. No local source code was changed. The user-reported 23/23 pytest result was not rerun because the kernel completed successfully and no error-branch code repair was needed.