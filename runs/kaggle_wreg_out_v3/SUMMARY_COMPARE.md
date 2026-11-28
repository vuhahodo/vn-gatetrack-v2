---
permalink: computervision-workplace-safety/runs/kaggle-wreg-out-v3/summary-compare
title: SUMMARY_COMPARE
type: note
---

# Kaggle WREG results summary

- V2 directory: runs\kaggle_wreg_out_v2
- V3 directory: runs\kaggle_wreg_out_v3
- Metric tuple order: exact-pass recall / selective risk / AURC. Recall and risk are percentages; lower AURC is better.
- NA risk means the evaluator accepted no verifiable outputs in that subset.

## Manifest volume

| Run | Track counts and split breakdown |
|---|---|
| V2 | burst=600 (fit=264, calibration=142, test=194; layouts: one_line=180, two_line=420); natural=1500 (fit=685, calibration=373, test=442) |
| V3 | burst=750 (fit=323, calibration=179, test=248; layouts: one_line=225, two_line=525); natural=1000 (fit=463, calibration=237, test=300) |

## Ablation summary

| Track | r | K | Variant | V2 recall / risk / AURC | V3 recall / risk / AURC | Delta recall | Delta risk | Delta AURC |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Burst | 0.02 | 1 | v1 | 14.9% / 25.7% / 0.511 | 22.4% / 18.0% / 0.303 | +7.5 pp | -7.7 pp | -0.209 |
| Burst | 0.02 | 1 | global | 10.9% / 20.8% / 0.176 | 7.2% / 0.0% / 0.404 | -3.7 pp | -20.8 pp | +0.228 |
| Burst | 0.02 | 1 | wreg | 14.4% / 24.2% / 0.152 | 6.7% / 6.2% / 0.439 | -7.6 pp | -18.0 pp | +0.287 |
| Burst | 0.02 | 1 | wreg_no_row | 10.9% / 20.8% / 0.176 | 7.2% / 0.0% / 0.404 | -3.7 pp | -20.8 pp | +0.228 |
| Burst | 0.02 | 3 | v1 | 14.9% / 7.1% / 0.474 | 24.2% / 14.3% / 0.337 | +9.3 pp | +7.1 pp | -0.137 |
| Burst | 0.02 | 3 | global | 10.3% / 0.0% / 0.239 | 6.3% / 0.0% / 0.659 | -4.1 pp | +0.0 pp | +0.420 |
| Burst | 0.02 | 3 | wreg | 13.2% / 4.2% / 0.149 | 6.7% / 0.0% / 0.642 | -6.5 pp | -4.2 pp | +0.493 |
| Burst | 0.02 | 3 | wreg_no_row | 10.3% / 0.0% / 0.239 | 6.3% / 0.0% / 0.659 | -4.1 pp | +0.0 pp | +0.420 |
| Burst | 0.02 | 5 | v1 | 17.8% / 11.4% / 0.408 | 24.2% / 15.6% / 0.339 | +6.4 pp | +4.2 pp | -0.069 |
| Burst | 0.02 | 5 | global | 9.8% / 0.0% / 0.320 | 6.7% / 0.0% / 0.670 | -3.0 pp | +0.0 pp | +0.349 |
| Burst | 0.02 | 5 | wreg | 11.5% / 0.0% / 0.260 | 6.3% / 0.0% / 0.685 | -5.2 pp | +0.0 pp | +0.426 |
| Burst | 0.02 | 5 | wreg_no_row | 9.8% / 0.0% / 0.320 | 6.7% / 0.0% / 0.670 | -3.0 pp | +0.0 pp | +0.349 |
| Burst | 0.05 | 1 | v1 | 14.9% / 25.7% / 0.511 | 22.4% / 18.0% / 0.303 | +7.5 pp | -7.7 pp | -0.209 |
| Burst | 0.05 | 1 | global | 14.9% / 25.7% / 0.137 | 22.9% / 17.7% / 0.068 | +7.9 pp | -8.0 pp | -0.070 |
| Burst | 0.05 | 1 | wreg | 14.9% / 25.7% / 0.150 | 22.4% / 16.7% / 0.076 | +7.5 pp | -9.0 pp | -0.074 |
| Burst | 0.05 | 1 | wreg_no_row | 14.9% / 25.7% / 0.137 | 22.9% / 17.7% / 0.068 | +7.9 pp | -8.0 pp | -0.070 |
| Burst | 0.05 | 3 | v1 | 14.9% / 7.1% / 0.474 | 24.2% / 14.3% / 0.337 | +9.3 pp | +7.1 pp | -0.137 |
| Burst | 0.05 | 3 | global | 16.7% / 12.1% / 0.082 | 21.5% / 7.7% / 0.277 | +4.9 pp | -4.4 pp | +0.195 |
| Burst | 0.05 | 3 | wreg | 14.9% / 7.1% / 0.111 | 21.1% / 7.8% / 0.283 | +6.1 pp | +0.7 pp | +0.172 |
| Burst | 0.05 | 3 | wreg_no_row | 16.7% / 12.1% / 0.082 | 21.5% / 7.7% / 0.277 | +4.9 pp | -4.4 pp | +0.195 |
| Burst | 0.05 | 5 | v1 | 17.8% / 11.4% / 0.408 | 24.2% / 15.6% / 0.339 | +6.4 pp | +4.2 pp | -0.069 |
| Burst | 0.05 | 5 | global | 15.5% / 0.0% / 0.150 | 19.7% / 2.2% / 0.345 | +4.2 pp | +2.2 pp | +0.195 |
| Burst | 0.05 | 5 | wreg | 13.2% / 0.0% / 0.208 | 19.3% / 2.3% / 0.353 | +6.1 pp | +2.3 pp | +0.145 |
| Burst | 0.05 | 5 | wreg_no_row | 15.5% / 0.0% / 0.150 | 19.7% / 2.2% / 0.345 | +4.2 pp | +2.2 pp | +0.195 |
| Natural | 0.05 | 1 | v1 | 29.4% / 5.1% / 0.270 | 39.0% / 14.6% / 0.101 | +9.6 pp | +9.5 pp | -0.169 |
| Natural | 0.05 | 1 | global | 20.1% / 0.0% / 0.075 | 36.7% / 10.6% / 0.037 | +16.5 pp | +10.6 pp | -0.037 |
| Natural | 0.05 | 1 | wreg | 19.2% / 0.0% / 0.088 | 38.0% / 8.8% / 0.036 | +18.8 pp | +8.8 pp | -0.052 |
| Natural | 0.05 | 1 | wreg_no_row | 20.1% / 0.0% / 0.075 | 36.7% / 10.6% / 0.037 | +16.5 pp | +10.6 pp | -0.037 |

## Layout breakdown

### One-line and two-line

| Track | r | K | Variant | V2 | V3 |
|---|---:|---:|---|---|---|
| Burst | 0.02 | 1 | v1 | one_line: n=60; recall=14.8%; risk=20.0%; AURC=0.527; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=15.0%; risk=28.0%; AURC=0.505; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=25.7%; risk=10.0%; AURC=0.133; unreadable FE=1/8 (12.5%)<br>two_line: n=170; recall=20.9%; risk=22.0%; AURC=0.357; unreadable FE=2/17 (11.8%) |
| Burst | 0.02 | 1 | global | one_line: n=60; recall=13.0%; risk=22.2%; AURC=0.246; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=10.0%; risk=20.0%; AURC=0.181; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=1.4%; risk=0.0%; AURC=0.838; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=9.8%; risk=0.0%; AURC=0.290; unreadable FE=2/17 (11.8%) |
| Burst | 0.02 | 1 | wreg | one_line: n=60; recall=14.8%; risk=20.0%; AURC=0.227; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=14.2%; risk=26.1%; AURC=0.145; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=0.0%; risk=NA; AURC=1.000; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=9.8%; risk=6.2%; AURC=0.308; unreadable FE=0/17 (0.0%) |
| Burst | 0.02 | 1 | wreg_no_row | one_line: n=60; recall=13.0%; risk=22.2%; AURC=0.246; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=10.0%; risk=20.0%; AURC=0.181; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=1.4%; risk=0.0%; AURC=0.838; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=9.8%; risk=0.0%; AURC=0.290; unreadable FE=2/17 (11.8%) |
| Burst | 0.02 | 3 | v1 | one_line: n=60; recall=18.5%; risk=0.0%; AURC=0.435; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=13.3%; risk=11.1%; AURC=0.499; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=25.7%; risk=14.3%; AURC=0.324; unreadable FE=1/8 (12.5%)<br>two_line: n=170; recall=23.5%; risk=14.3%; AURC=0.343; unreadable FE=2/17 (11.8%) |
| Burst | 0.02 | 3 | global | one_line: n=60; recall=13.0%; risk=0.0%; AURC=0.165; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=9.2%; risk=0.0%; AURC=0.287; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=1.4%; risk=0.0%; AURC=0.916; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=8.5%; risk=0.0%; AURC=0.560; unreadable FE=1/17 (5.9%) |
| Burst | 0.02 | 3 | wreg | one_line: n=60; recall=16.7%; risk=0.0%; AURC=0.078; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=11.7%; risk=6.7%; AURC=0.196; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=0.0%; risk=NA; AURC=1.000; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=9.8%; risk=0.0%; AURC=0.516; unreadable FE=0/17 (0.0%) |
| Burst | 0.02 | 3 | wreg_no_row | one_line: n=60; recall=13.0%; risk=0.0%; AURC=0.165; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=9.2%; risk=0.0%; AURC=0.287; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=1.4%; risk=0.0%; AURC=0.916; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=8.5%; risk=0.0%; AURC=0.560; unreadable FE=1/17 (5.9%) |
| Burst | 0.02 | 5 | v1 | one_line: n=60; recall=20.4%; risk=15.4%; AURC=0.400; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=16.7%; risk=9.1%; AURC=0.414; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=28.6%; risk=9.1%; AURC=0.316; unreadable FE=1/8 (12.5%)<br>two_line: n=170; recall=22.2%; risk=19.0%; AURC=0.354; unreadable FE=1/17 (5.9%) |
| Burst | 0.02 | 5 | global | one_line: n=60; recall=13.0%; risk=0.0%; AURC=0.258; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=8.3%; risk=0.0%; AURC=0.367; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=1.4%; risk=0.0%; AURC=0.923; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=9.2%; risk=0.0%; AURC=0.570; unreadable FE=1/17 (5.9%) |
| Burst | 0.02 | 5 | wreg | one_line: n=60; recall=14.8%; risk=0.0%; AURC=0.206; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=10.0%; risk=0.0%; AURC=0.298; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=0.0%; risk=NA; AURC=1.000; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=9.2%; risk=0.0%; AURC=0.570; unreadable FE=0/17 (0.0%) |
| Burst | 0.02 | 5 | wreg_no_row | one_line: n=60; recall=13.0%; risk=0.0%; AURC=0.258; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=8.3%; risk=0.0%; AURC=0.367; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=1.4%; risk=0.0%; AURC=0.923; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=9.2%; risk=0.0%; AURC=0.570; unreadable FE=1/17 (5.9%) |
| Burst | 0.05 | 1 | v1 | one_line: n=60; recall=14.8%; risk=20.0%; AURC=0.527; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=15.0%; risk=28.0%; AURC=0.505; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=25.7%; risk=10.0%; AURC=0.133; unreadable FE=1/8 (12.5%)<br>two_line: n=170; recall=20.9%; risk=22.0%; AURC=0.357; unreadable FE=2/17 (11.8%) |
| Burst | 0.05 | 1 | global | one_line: n=60; recall=14.8%; risk=20.0%; AURC=0.241; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=15.0%; risk=28.0%; AURC=0.123; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=25.7%; risk=5.3%; AURC=0.040; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=21.6%; risk=23.3%; AURC=0.096; unreadable FE=2/17 (11.8%) |
| Burst | 0.05 | 1 | wreg | one_line: n=60; recall=14.8%; risk=20.0%; AURC=0.227; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=15.0%; risk=28.0%; AURC=0.143; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=25.7%; risk=5.3%; AURC=0.030; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=20.9%; risk=22.0%; AURC=0.105; unreadable FE=2/17 (11.8%) |
| Burst | 0.05 | 1 | wreg_no_row | one_line: n=60; recall=14.8%; risk=20.0%; AURC=0.241; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=15.0%; risk=28.0%; AURC=0.123; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=25.7%; risk=5.3%; AURC=0.040; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=21.6%; risk=23.3%; AURC=0.096; unreadable FE=2/17 (11.8%) |
| Burst | 0.05 | 3 | v1 | one_line: n=60; recall=18.5%; risk=0.0%; AURC=0.435; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=13.3%; risk=11.1%; AURC=0.499; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=25.7%; risk=14.3%; AURC=0.324; unreadable FE=1/8 (12.5%)<br>two_line: n=170; recall=23.5%; risk=14.3%; AURC=0.343; unreadable FE=2/17 (11.8%) |
| Burst | 0.05 | 3 | global | one_line: n=60; recall=16.7%; risk=0.0%; AURC=0.078; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=16.7%; risk=16.7%; AURC=0.093; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=24.3%; risk=5.6%; AURC=0.305; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=20.3%; risk=8.8%; AURC=0.272; unreadable FE=1/17 (5.9%) |
| Burst | 0.05 | 3 | wreg | one_line: n=60; recall=16.7%; risk=0.0%; AURC=0.078; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=14.2%; risk=10.5%; AURC=0.134; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=24.3%; risk=5.6%; AURC=0.295; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=19.6%; risk=9.1%; AURC=0.282; unreadable FE=1/17 (5.9%) |
| Burst | 0.05 | 3 | wreg_no_row | one_line: n=60; recall=16.7%; risk=0.0%; AURC=0.078; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=16.7%; risk=16.7%; AURC=0.093; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=24.3%; risk=5.6%; AURC=0.305; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=20.3%; risk=8.8%; AURC=0.272; unreadable FE=1/17 (5.9%) |
| Burst | 0.05 | 5 | v1 | one_line: n=60; recall=20.4%; risk=15.4%; AURC=0.400; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=16.7%; risk=9.1%; AURC=0.414; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=28.6%; risk=9.1%; AURC=0.316; unreadable FE=1/8 (12.5%)<br>two_line: n=170; recall=22.2%; risk=19.0%; AURC=0.354; unreadable FE=1/17 (5.9%) |
| Burst | 0.05 | 5 | global | one_line: n=60; recall=16.7%; risk=0.0%; AURC=0.162; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=15.0%; risk=0.0%; AURC=0.148; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=20.0%; risk=0.0%; AURC=0.398; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=19.6%; risk=3.2%; AURC=0.323; unreadable FE=1/17 (5.9%) |
| Burst | 0.05 | 5 | wreg | one_line: n=60; recall=14.8%; risk=0.0%; AURC=0.206; unreadable FE=0/6 (0.0%)<br>two_line: n=134; recall=12.5%; risk=0.0%; AURC=0.214; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=20.0%; risk=0.0%; AURC=0.398; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=19.0%; risk=3.3%; AURC=0.335; unreadable FE=1/17 (5.9%) |
| Burst | 0.05 | 5 | wreg_no_row | one_line: n=60; recall=16.7%; risk=0.0%; AURC=0.162; unreadable FE=1/6 (16.7%)<br>two_line: n=134; recall=15.0%; risk=0.0%; AURC=0.148; unreadable FE=3/14 (21.4%) | one_line: n=78; recall=20.0%; risk=0.0%; AURC=0.398; unreadable FE=0/8 (0.0%)<br>two_line: n=170; recall=19.6%; risk=3.2%; AURC=0.323; unreadable FE=1/17 (5.9%) |
| Natural | 0.05 | 1 | v1 | one_line: n=136; recall=42.6%; risk=3.3%; AURC=0.139<br>two_line: n=306; recall=23.5%; risk=6.5%; AURC=0.351 | one_line: n=97; recall=49.5%; risk=9.4%; AURC=0.043<br>two_line: n=203; recall=34.0%; risk=17.9%; AURC=0.139 |
| Natural | 0.05 | 1 | global | one_line: n=136; recall=32.4%; risk=0.0%; AURC=0.048<br>two_line: n=306; recall=14.7%; risk=0.0%; AURC=0.103 | one_line: n=97; recall=48.5%; risk=7.8%; AURC=0.012<br>two_line: n=203; recall=31.0%; risk=12.5%; AURC=0.059 |
| Natural | 0.05 | 1 | wreg | one_line: n=136; recall=29.4%; risk=0.0%; AURC=0.073<br>two_line: n=306; recall=14.7%; risk=0.0%; AURC=0.103 | one_line: n=97; recall=49.5%; risk=7.7%; AURC=0.019<br>two_line: n=203; recall=32.5%; risk=9.6%; AURC=0.049 |
| Natural | 0.05 | 1 | wreg_no_row | one_line: n=136; recall=32.4%; risk=0.0%; AURC=0.048<br>two_line: n=306; recall=14.7%; risk=0.0%; AURC=0.103 | one_line: n=97; recall=48.5%; risk=7.8%; AURC=0.012<br>two_line: n=203; recall=31.0%; risk=12.5%; AURC=0.059 |

## Condition breakdown

### All available conditions

| Track | r | K | Variant | V2 | V3 |
|---|---:|---:|---|---|---|
| Burst | 0.02 | 1 | v1 | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=15.4%; risk=14.3%; AURC=0.561<br>clean: n=38; recall=23.7%; risk=25.0%; AURC=0.375<br>top_glare: n=58; recall=3.4%; risk=66.7%; AURC=0.802<br>uniform_blur: n=39; recall=23.1%; risk=10.0%; AURC=0.377 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=3/25 (12.0%)<br>bottom_glare: n=50; recall=16.0%; risk=27.3%; AURC=0.440<br>clean: n=49; recall=40.8%; risk=20.0%; AURC=0.307<br>top_glare: n=74; recall=13.5%; risk=23.1%; AURC=0.348<br>uniform_blur: n=50; recall=24.0%; risk=0.0%; AURC=0.298 |
| Burst | 0.02 | 1 | global | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=10.3%; risk=0.0%; AURC=0.125<br>clean: n=38; recall=21.1%; risk=20.0%; AURC=0.160<br>top_glare: n=58; recall=3.4%; risk=60.0%; AURC=0.520<br>uniform_blur: n=39; recall=12.8%; risk=0.0%; AURC=0.169 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=2/25 (8.0%)<br>bottom_glare: n=50; recall=2.0%; risk=0.0%; AURC=0.767<br>clean: n=49; recall=20.4%; risk=0.0%; AURC=0.243<br>top_glare: n=74; recall=4.1%; risk=0.0%; AURC=0.489<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.580 |
| Burst | 0.02 | 1 | wreg | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=12.8%; risk=16.7%; AURC=0.052<br>clean: n=38; recall=23.7%; risk=25.0%; AURC=0.157<br>top_glare: n=58; recall=3.4%; risk=60.0%; AURC=0.620<br>uniform_blur: n=39; recall=23.1%; risk=10.0%; AURC=0.018 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=0/25 (0.0%)<br>bottom_glare: n=50; recall=2.0%; risk=50.0%; AURC=0.767<br>clean: n=49; recall=18.4%; risk=0.0%; AURC=0.283<br>top_glare: n=74; recall=4.1%; risk=0.0%; AURC=0.489<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.580 |
| Burst | 0.02 | 1 | wreg_no_row | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=10.3%; risk=0.0%; AURC=0.125<br>clean: n=38; recall=21.1%; risk=20.0%; AURC=0.160<br>top_glare: n=58; recall=3.4%; risk=60.0%; AURC=0.520<br>uniform_blur: n=39; recall=12.8%; risk=0.0%; AURC=0.169 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=2/25 (8.0%)<br>bottom_glare: n=50; recall=2.0%; risk=0.0%; AURC=0.767<br>clean: n=49; recall=20.4%; risk=0.0%; AURC=0.243<br>top_glare: n=74; recall=4.1%; risk=0.0%; AURC=0.489<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.580 |
| Burst | 0.02 | 3 | v1 | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=12.8%; risk=0.0%; AURC=0.551<br>clean: n=38; recall=23.7%; risk=0.0%; AURC=0.350<br>top_glare: n=58; recall=3.4%; risk=50.0%; AURC=0.784<br>uniform_blur: n=39; recall=25.6%; risk=0.0%; AURC=0.362 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=3/25 (12.0%)<br>bottom_glare: n=50; recall=20.0%; risk=16.7%; AURC=0.357<br>clean: n=49; recall=44.9%; risk=18.5%; AURC=0.230<br>top_glare: n=74; recall=12.2%; risk=18.2%; AURC=0.565<br>uniform_blur: n=50; recall=26.0%; risk=0.0%; AURC=0.299 |
| Burst | 0.02 | 3 | global | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=7.7%; risk=0.0%; AURC=0.335<br>clean: n=38; recall=21.1%; risk=0.0%; AURC=0.163<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.410<br>uniform_blur: n=39; recall=12.8%; risk=0.0%; AURC=0.267 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=2.0%; risk=0.0%; AURC=0.874<br>clean: n=49; recall=20.4%; risk=0.0%; AURC=0.396<br>top_glare: n=74; recall=1.4%; risk=0.0%; AURC=0.913<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.692 |
| Burst | 0.02 | 3 | wreg | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=7.7%; risk=0.0%; AURC=0.335<br>clean: n=38; recall=23.7%; risk=10.0%; AURC=0.121<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.410<br>uniform_blur: n=39; recall=23.1%; risk=0.0%; AURC=0.057 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=0/25 (0.0%)<br>bottom_glare: n=50; recall=4.0%; risk=0.0%; AURC=0.766<br>clean: n=49; recall=18.4%; risk=0.0%; AURC=0.433<br>top_glare: n=74; recall=2.7%; risk=0.0%; AURC=0.838<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.692 |
| Burst | 0.02 | 3 | wreg_no_row | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=7.7%; risk=0.0%; AURC=0.335<br>clean: n=38; recall=21.1%; risk=0.0%; AURC=0.163<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.410<br>uniform_blur: n=39; recall=12.8%; risk=0.0%; AURC=0.267 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=2.0%; risk=0.0%; AURC=0.874<br>clean: n=49; recall=20.4%; risk=0.0%; AURC=0.396<br>top_glare: n=74; recall=1.4%; risk=0.0%; AURC=0.913<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.692 |
| Burst | 0.02 | 5 | v1 | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=17.9%; risk=0.0%; AURC=0.386<br>clean: n=38; recall=26.3%; risk=9.1%; AURC=0.320<br>top_glare: n=58; recall=3.4%; risk=60.0%; AURC=0.792<br>uniform_blur: n=39; recall=30.8%; risk=0.0%; AURC=0.277 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=2/25 (8.0%)<br>bottom_glare: n=50; recall=18.0%; risk=18.2%; AURC=0.446<br>clean: n=49; recall=44.9%; risk=18.5%; AURC=0.172<br>top_glare: n=74; recall=13.5%; risk=23.1%; AURC=0.530<br>uniform_blur: n=50; recall=26.0%; risk=0.0%; AURC=0.308 |
| Burst | 0.02 | 5 | global | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=5.1%; risk=0.0%; AURC=0.555<br>clean: n=38; recall=21.1%; risk=0.0%; AURC=0.185<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.601<br>uniform_blur: n=39; recall=12.8%; risk=0.0%; AURC=0.237 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=4.0%; risk=0.0%; AURC=0.788<br>clean: n=49; recall=20.4%; risk=0.0%; AURC=0.414<br>top_glare: n=74; recall=1.4%; risk=0.0%; AURC=0.919<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.746 |
| Burst | 0.02 | 5 | wreg | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=5.1%; risk=0.0%; AURC=0.555<br>clean: n=38; recall=23.7%; risk=0.0%; AURC=0.142<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.601<br>uniform_blur: n=39; recall=17.9%; risk=0.0%; AURC=0.111 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=0/25 (0.0%)<br>bottom_glare: n=50; recall=4.0%; risk=0.0%; AURC=0.788<br>clean: n=49; recall=18.4%; risk=0.0%; AURC=0.450<br>top_glare: n=74; recall=1.4%; risk=0.0%; AURC=0.919<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.746 |
| Burst | 0.02 | 5 | wreg_no_row | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=5.1%; risk=0.0%; AURC=0.555<br>clean: n=38; recall=21.1%; risk=0.0%; AURC=0.185<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.601<br>uniform_blur: n=39; recall=12.8%; risk=0.0%; AURC=0.237 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=4.0%; risk=0.0%; AURC=0.788<br>clean: n=49; recall=20.4%; risk=0.0%; AURC=0.414<br>top_glare: n=74; recall=1.4%; risk=0.0%; AURC=0.919<br>uniform_blur: n=50; recall=4.0%; risk=0.0%; AURC=0.746 |
| Burst | 0.05 | 1 | v1 | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=15.4%; risk=14.3%; AURC=0.561<br>clean: n=38; recall=23.7%; risk=25.0%; AURC=0.375<br>top_glare: n=58; recall=3.4%; risk=66.7%; AURC=0.802<br>uniform_blur: n=39; recall=23.1%; risk=10.0%; AURC=0.377 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=3/25 (12.0%)<br>bottom_glare: n=50; recall=16.0%; risk=27.3%; AURC=0.440<br>clean: n=49; recall=40.8%; risk=20.0%; AURC=0.307<br>top_glare: n=74; recall=13.5%; risk=23.1%; AURC=0.348<br>uniform_blur: n=50; recall=24.0%; risk=0.0%; AURC=0.298 |
| Burst | 0.05 | 1 | global | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=15.4%; risk=14.3%; AURC=0.073<br>clean: n=38; recall=23.7%; risk=25.0%; AURC=0.157<br>top_glare: n=58; recall=3.4%; risk=66.7%; AURC=0.520<br>uniform_blur: n=39; recall=23.1%; risk=10.0%; AURC=0.018 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=2/25 (8.0%)<br>bottom_glare: n=50; recall=16.0%; risk=33.3%; AURC=0.246<br>clean: n=49; recall=40.8%; risk=16.7%; AURC=0.045<br>top_glare: n=74; recall=14.9%; risk=21.4%; AURC=0.111<br>uniform_blur: n=50; recall=24.0%; risk=0.0%; AURC=0.000 |
| Burst | 0.05 | 1 | wreg | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=15.4%; risk=14.3%; AURC=0.040<br>clean: n=38; recall=23.7%; risk=25.0%; AURC=0.157<br>top_glare: n=58; recall=3.4%; risk=66.7%; AURC=0.620<br>uniform_blur: n=39; recall=23.1%; risk=10.0%; AURC=0.018 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=2/25 (8.0%)<br>bottom_glare: n=50; recall=16.0%; risk=27.3%; AURC=0.255<br>clean: n=49; recall=40.8%; risk=16.7%; AURC=0.045<br>top_glare: n=74; recall=13.5%; risk=23.1%; AURC=0.085<br>uniform_blur: n=50; recall=24.0%; risk=0.0%; AURC=0.000 |
| Burst | 0.05 | 1 | wreg_no_row | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=15.4%; risk=14.3%; AURC=0.073<br>clean: n=38; recall=23.7%; risk=25.0%; AURC=0.157<br>top_glare: n=58; recall=3.4%; risk=66.7%; AURC=0.520<br>uniform_blur: n=39; recall=23.1%; risk=10.0%; AURC=0.018 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=2/25 (8.0%)<br>bottom_glare: n=50; recall=16.0%; risk=33.3%; AURC=0.246<br>clean: n=49; recall=40.8%; risk=16.7%; AURC=0.045<br>top_glare: n=74; recall=14.9%; risk=21.4%; AURC=0.111<br>uniform_blur: n=50; recall=24.0%; risk=0.0%; AURC=0.000 |
| Burst | 0.05 | 3 | v1 | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=12.8%; risk=0.0%; AURC=0.551<br>clean: n=38; recall=23.7%; risk=0.0%; AURC=0.350<br>top_glare: n=58; recall=3.4%; risk=50.0%; AURC=0.784<br>uniform_blur: n=39; recall=25.6%; risk=0.0%; AURC=0.362 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=3/25 (12.0%)<br>bottom_glare: n=50; recall=20.0%; risk=16.7%; AURC=0.357<br>clean: n=49; recall=44.9%; risk=18.5%; AURC=0.230<br>top_glare: n=74; recall=12.2%; risk=18.2%; AURC=0.565<br>uniform_blur: n=50; recall=26.0%; risk=0.0%; AURC=0.299 |
| Burst | 0.05 | 3 | global | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=17.9%; risk=0.0%; AURC=0.030<br>clean: n=38; recall=23.7%; risk=18.2%; AURC=0.121<br>top_glare: n=58; recall=3.4%; risk=50.0%; AURC=0.410<br>uniform_blur: n=39; recall=28.2%; risk=0.0%; AURC=0.013 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=16.0%; risk=0.0%; AURC=0.369<br>clean: n=49; recall=44.9%; risk=8.3%; AURC=0.120<br>top_glare: n=74; recall=9.5%; risk=22.2%; AURC=0.601<br>uniform_blur: n=50; recall=22.0%; risk=0.0%; AURC=0.110 |
| Burst | 0.05 | 3 | wreg | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=10.3%; risk=0.0%; AURC=0.217<br>clean: n=38; recall=23.7%; risk=10.0%; AURC=0.121<br>top_glare: n=58; recall=3.4%; risk=33.3%; AURC=0.410<br>uniform_blur: n=39; recall=28.2%; risk=0.0%; AURC=0.013 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=14.0%; risk=0.0%; AURC=0.418<br>clean: n=49; recall=44.9%; risk=8.3%; AURC=0.120<br>top_glare: n=74; recall=9.5%; risk=22.2%; AURC=0.590<br>uniform_blur: n=50; recall=22.0%; risk=0.0%; AURC=0.110 |
| Burst | 0.05 | 3 | wreg_no_row | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=17.9%; risk=0.0%; AURC=0.030<br>clean: n=38; recall=23.7%; risk=18.2%; AURC=0.121<br>top_glare: n=58; recall=3.4%; risk=50.0%; AURC=0.410<br>uniform_blur: n=39; recall=28.2%; risk=0.0%; AURC=0.013 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=16.0%; risk=0.0%; AURC=0.369<br>clean: n=49; recall=44.9%; risk=8.3%; AURC=0.120<br>top_glare: n=74; recall=9.5%; risk=22.2%; AURC=0.601<br>uniform_blur: n=50; recall=22.0%; risk=0.0%; AURC=0.110 |
| Burst | 0.05 | 5 | v1 | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=17.9%; risk=0.0%; AURC=0.386<br>clean: n=38; recall=26.3%; risk=9.1%; AURC=0.320<br>top_glare: n=58; recall=3.4%; risk=60.0%; AURC=0.792<br>uniform_blur: n=39; recall=30.8%; risk=0.0%; AURC=0.277 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=2/25 (8.0%)<br>bottom_glare: n=50; recall=18.0%; risk=18.2%; AURC=0.446<br>clean: n=49; recall=44.9%; risk=18.5%; AURC=0.172<br>top_glare: n=74; recall=13.5%; risk=23.1%; AURC=0.530<br>uniform_blur: n=50; recall=26.0%; risk=0.0%; AURC=0.308 |
| Burst | 0.05 | 5 | global | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=10.3%; risk=0.0%; AURC=0.294<br>clean: n=38; recall=26.3%; risk=0.0%; AURC=0.106<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.601<br>uniform_blur: n=39; recall=28.2%; risk=0.0%; AURC=0.004 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=12.0%; risk=0.0%; AURC=0.514<br>clean: n=49; recall=42.9%; risk=4.5%; AURC=0.150<br>top_glare: n=74; recall=8.1%; risk=0.0%; AURC=0.638<br>uniform_blur: n=50; recall=22.0%; risk=0.0%; AURC=0.207 |
| Burst | 0.05 | 5 | wreg | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=3/20 (15.0%)<br>bottom_glare: n=39; recall=10.3%; risk=0.0%; AURC=0.294<br>clean: n=38; recall=26.3%; risk=0.0%; AURC=0.106<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.601<br>uniform_blur: n=39; recall=17.9%; risk=0.0%; AURC=0.111 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=10.0%; risk=0.0%; AURC=0.571<br>clean: n=49; recall=42.9%; risk=4.5%; AURC=0.150<br>top_glare: n=74; recall=8.1%; risk=0.0%; AURC=0.638<br>uniform_blur: n=50; recall=22.0%; risk=0.0%; AURC=0.207 |
| Burst | 0.05 | 5 | wreg_no_row | both_glare: n=20; recall=NA; risk=NA; AURC=NA; unreadable FE=4/20 (20.0%)<br>bottom_glare: n=39; recall=10.3%; risk=0.0%; AURC=0.294<br>clean: n=38; recall=26.3%; risk=0.0%; AURC=0.106<br>top_glare: n=58; recall=3.4%; risk=0.0%; AURC=0.601<br>uniform_blur: n=39; recall=28.2%; risk=0.0%; AURC=0.004 | both_glare: n=25; recall=NA; risk=NA; AURC=NA; unreadable FE=1/25 (4.0%)<br>bottom_glare: n=50; recall=12.0%; risk=0.0%; AURC=0.514<br>clean: n=49; recall=42.9%; risk=4.5%; AURC=0.150<br>top_glare: n=74; recall=8.1%; risk=0.0%; AURC=0.638<br>uniform_blur: n=50; recall=22.0%; risk=0.0%; AURC=0.207 |
| Natural | 0.05 | 1 | v1 | natural_car: n=254; recall=27.6%; risk=6.7%; AURC=0.295<br>natural_lowres: n=110; recall=17.3%; risk=0.0%; AURC=0.447<br>natural_phm: n=78; recall=52.6%; risk=4.7%; AURC=0.083 | natural_car: n=174; recall=32.8%; risk=23.0%; AURC=0.155<br>natural_lowres: n=73; recall=30.1%; risk=12.0%; AURC=0.206<br>natural_phm: n=53; recall=71.7%; risk=0.0%; AURC=0.037 |
| Natural | 0.05 | 1 | global | natural_car: n=254; recall=19.7%; risk=0.0%; AURC=0.071<br>natural_lowres: n=110; recall=10.9%; risk=0.0%; AURC=0.082<br>natural_phm: n=78; recall=34.6%; risk=0.0%; AURC=0.082 | natural_car: n=174; recall=29.9%; risk=17.5%; AURC=0.072<br>natural_lowres: n=73; recall=28.8%; risk=8.7%; AURC=0.032<br>natural_phm: n=53; recall=69.8%; risk=0.0%; AURC=0.001 |
| Natural | 0.05 | 1 | wreg | natural_car: n=254; recall=18.5%; risk=0.0%; AURC=0.089<br>natural_lowres: n=110; recall=10.0%; risk=0.0%; AURC=0.110<br>natural_phm: n=78; recall=34.6%; risk=0.0%; AURC=0.082 | natural_car: n=174; recall=31.6%; risk=14.1%; AURC=0.067<br>natural_lowres: n=73; recall=28.8%; risk=8.7%; AURC=0.044<br>natural_phm: n=53; recall=71.7%; risk=0.0%; AURC=0.000 |
| Natural | 0.05 | 1 | wreg_no_row | natural_car: n=254; recall=19.7%; risk=0.0%; AURC=0.071<br>natural_lowres: n=110; recall=10.9%; risk=0.0%; AURC=0.082<br>natural_phm: n=78; recall=34.6%; risk=0.0%; AURC=0.082 | natural_car: n=174; recall=29.9%; risk=17.5%; AURC=0.072<br>natural_lowres: n=73; recall=28.8%; risk=8.7%; AURC=0.032<br>natural_phm: n=53; recall=69.8%; risk=0.0%; AURC=0.001 |

### both_glare unreadable false emissions

| r | K | Variant | V2 false / total (rate) | V3 false / total (rate) |
|---:|---:|---|---:|---:|
| 0.02 | 1 | v1 | 3/20 (15.0%) | 3/25 (12.0%) |
| 0.02 | 1 | global | 3/20 (15.0%) | 2/25 (8.0%) |
| 0.02 | 1 | wreg | 4/20 (20.0%) | 0/25 (0.0%) |
| 0.02 | 1 | wreg_no_row | 3/20 (15.0%) | 2/25 (8.0%) |
| 0.02 | 3 | v1 | 4/20 (20.0%) | 3/25 (12.0%) |
| 0.02 | 3 | global | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.02 | 3 | wreg | 3/20 (15.0%) | 0/25 (0.0%) |
| 0.02 | 3 | wreg_no_row | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.02 | 5 | v1 | 4/20 (20.0%) | 2/25 (8.0%) |
| 0.02 | 5 | global | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.02 | 5 | wreg | 3/20 (15.0%) | 0/25 (0.0%) |
| 0.02 | 5 | wreg_no_row | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.05 | 1 | v1 | 3/20 (15.0%) | 3/25 (12.0%) |
| 0.05 | 1 | global | 4/20 (20.0%) | 2/25 (8.0%) |
| 0.05 | 1 | wreg | 4/20 (20.0%) | 2/25 (8.0%) |
| 0.05 | 1 | wreg_no_row | 4/20 (20.0%) | 2/25 (8.0%) |
| 0.05 | 3 | v1 | 4/20 (20.0%) | 3/25 (12.0%) |
| 0.05 | 3 | global | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.05 | 3 | wreg | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.05 | 3 | wreg_no_row | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.05 | 5 | v1 | 4/20 (20.0%) | 2/25 (8.0%) |
| 0.05 | 5 | global | 4/20 (20.0%) | 1/25 (4.0%) |
| 0.05 | 5 | wreg | 3/20 (15.0%) | 1/25 (4.0%) |
| 0.05 | 5 | wreg_no_row | 4/20 (20.0%) | 1/25 (4.0%) |

## Mean OCR latency

Latency is repeated across variants in a metrics file, so each track/risk/budget is listed once.

| Track | r | K | V2 mean_ocr_latency_ms | V3 mean_ocr_latency_ms | Delta ms | Delta % |
|---|---:|---:|---:|---:|---:|---:|
| Burst | 0.02 | 1 | 187.6 | 297.3 | +109.7 | +58.5% |
| Burst | 0.02 | 3 | 555.2 | 880.9 | +325.7 | +58.7% |
| Burst | 0.02 | 5 | 932.7 | 1464.9 | +532.2 | +57.1% |
| Burst | 0.05 | 1 | 187.6 | 297.3 | +109.7 | +58.5% |
| Burst | 0.05 | 3 | 555.2 | 880.9 | +325.7 | +58.7% |
| Burst | 0.05 | 5 | 932.7 | 1464.9 | +532.2 | +57.1% |
| Natural | 0.05 | 1 | 217.0 | 387.9 | +170.8 | +78.7% |

## Per-budget r=0.05 ablation (when the CSV artifact is available)

This CSV may differ from metrics_burst_r05.json because it uses a separately calibrated gate for each K.

| K | Variant | V2 recall / risk / AURC | V3 recall / risk / AURC |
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

## Input artifact availability

- V2 missing metrics files: none.
- V3 missing metrics files: none.