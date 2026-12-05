# STEP 7 — STAGE 1 (GROUP A): RQ3 MOTOR-FREE CONTROL WITH `Distractor CR`

## 1. Deterministic `Distractor CR` Extraction & V2.5 Parity Gate

### 1.1 V2.5 Continuous Preprocessing Parity Gate (`sub-01`, `sub-08`, `sub-16`, `sub-38`)

- **Gate Verdict**: `PASSED` (criteria: `rtol=0.0001`, `atol=1e-07 V = 0.1 uV`, `max_abs_diff_uV <= 0.5 uV`).

| Subject | Edge Case | Epochs (Repro / Disk) | UID / Label / Onset Match | `allclose` | Max Abs Diff (µV) | Mean Abs Diff (µV) | `Distractor CR` Kept | `FA_Dist` (%) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `sub-01` | Canonical baseline | 539 / 539 | PASS | PASS | 0.000000 | 0.000000 | 51 | 37.04% |
| `sub-08` | Tail crop + noisy AFp2/F2 | 545 / 545 | PASS | PASS | 0.000000 | 0.000000 | 67 | 14.81% |
| `sub-16` | I2 alias + bad-ch interp | 523 / 523 | PASS | PASS | 0.000000 | 0.000000 | 75 | 3.70% |
| `sub-38` | BAD boundary splices (2) | 646 / 646 | PASS | PASS | 0.000000 | 0.000000 | 85 | 8.33% |

### 1.2 39-Subject `Distractor CR` Dataset Summary

- **Tensor**: `data/processed/distractor_rq3/X_distractor_cr.npy` — shape `(2714, 127, 251)`, dtype `float32`.
- **Total Clean `Distractor CR` Epochs**: `2,714` across `39` subjects.
- **Per-Subject Epochs Kept**: Mean `± SD = 69.59 ± 11.70` | Median [IQR] = `73.0 [66.0, 76.5]` (range `24–85`).
- **False-Alarm (`FA_Dist`) Subgroups**: `29` subjects with `FA_Dist < 10%` (low-FA / high-inhibition) vs `10` subjects with `FA_Dist >= 10%`.

---

## 2. A1: Zero-Shot Probing of `Distractor CR` via Existing 39 LOSO Checkpoints

### 2.1 Logits, Probabilities, Call Rates, and Zero-Shot Discrimination (`N=39`)

| Metric | Mean ± SD | Median [IQR] |
| :--- | :---: | :---: |
| Raw Logit — `Frequent CR` | -5.3647 ± 1.1203 | -5.2137 [-6.1711, -4.7473] |
| Raw Logit — `Distractor CR` | 0.5952 ± 2.1389 | 0.4503 [-0.9476, 2.2083] |
| Raw Logit — `Target Hit` | 4.8076 ± 1.9866 | 5.1213 [3.7595, 6.3190] |
| `P(Target | Frequent CR)` | 0.0565 ± 0.0412 | 0.0440 [0.0265, 0.0746] |
| `P(Target | Distractor CR)` | 0.5433 ± 0.1953 | 0.5499 [0.3969, 0.6970] |
| `P(Target | Target Hit)` | 0.8717 ± 0.1289 | 0.9290 [0.8379, 0.9572] |
| Call Rate (`P >= tau*`) — `FPR_Freq` | 0.0771 ± 0.0631 | 0.0577 [0.0314, 0.1024] |
| Call Rate (`P >= tau*`) — `CallRate_Distractor_CR` | 0.6278 ± 0.2080 | 0.6176 [0.4848, 0.8298] |
| Call Rate (`P >= tau*`) — `TPR_Target` | 0.9066 ± 0.1268 | 0.9595 [0.9000, 0.9865] |
| Zero-Shot `Distractor CR vs Frequent CR` ROC-AUC | 0.8885 ± 0.0742 | 0.9034 [0.8441, 0.9472] |
| Zero-Shot `Distractor CR vs Frequent CR` PR-AUC | 0.6554 ± 0.1728 | 0.6494 [0.5112, 0.8134] |
| Zero-Shot `Distractor CR vs Frequent CR` Random PR-AUC | 0.1304 ± 0.0103 | 0.1333 [0.1282, 0.1369] |
| Zero-Shot `Target Hit vs Distractor CR` ROC-AUC | 0.8051 ± 0.0702 | 0.8064 [0.7563, 0.8590] |
| Zero-Shot `Target Hit vs Distractor CR` PR-AUC | 0.8083 ± 0.0761 | 0.8110 [0.7621, 0.8652] |

#### Paired Wilcoxon Signed-Rank Tests (`N=39`) & `FA_Dist` Subgroup Check

| Comparison | Mean Diff | Median Diff | Wilcoxon `p` | Rank-Biserial `r_rb` |
| :--- | ---: | ---: | ---: | ---: |
| `P(Target | Distractor CR)` vs `P(Target | Frequent CR)` | +0.4868 | +0.4748 | 3.64e-12 | +1.0000 |
| `P(Target | Distractor CR)` vs `P(Target | Target Hit)` | -0.3284 | -0.2968 | 3.64e-12 | -1.0000 |
| `Logit(Distractor CR)` vs `Logit(Frequent CR)` | +5.9600 | +5.1513 | 3.64e-12 | +1.0000 |
| `Logit(Distractor CR)` vs `Logit(Target Hit)` | -4.2124 | -4.0706 | 3.64e-12 | -1.0000 |
| `CallRate(Distractor CR)` vs `FPR(Frequent CR)` | +0.5507 | +0.5165 | 3.64e-12 | +1.0000 |
| `CallRate(Distractor CR)` vs `TPR(Target Hit)` | -0.2788 | -0.2776 | 3.64e-12 | -1.0000 |

| Subgroup Metric (`FA_Dist < 10%` N=29 vs `>= 10%` N=10) | `FA < 10%` (Mean ± SD) | `FA >= 10%` (Mean ± SD) | Mann-Whitney `p` | Rank-Biserial `r_rb` |
| :--- | :---: | :---: | ---: | ---: |
| `P(Target | Distractor CR)` | 0.5461 ± 0.2032 | 0.5351 ± 0.1803 | 0.9359 | -0.0207 |
| `CallRate_Distractor_CR` | 0.6255 ± 0.2298 | 0.6346 ± 0.1352 | 0.9231 | -0.0241 |
| Zero-Shot `Dist vs Freq` ROC-AUC | 0.9017 ± 0.0595 | 0.8500 ± 0.1002 | 0.1188 | +0.3379 |
| Zero-Shot `Tgt vs Dist` ROC-AUC | 0.8047 ± 0.0650 | 0.8062 ± 0.0875 | 0.9359 | +0.0207 |
| Zero-Shot IG `Motor Laterality` | 0.2291 ± 0.1068 | 0.2197 ± 0.0951 | 0.9615 | +0.0138 |

### 2.2 Zero-Shot Captum IG Attribution on `Distractor CR` (`300–600 ms`, `n_steps=64`, Zero Baseline)

- **Completeness `rel_delta`**: Median = `5.7993e-05`, P95 = `3.4695e-04`, Max = `5.3789e-01`.
- **Accepted (`P >= tau*`) vs Rejected (`P < tau*`) Trial Counts**: `1697` accepted vs `1017` rejected (`39/39` subjects have both).

| ROI / Ratio (`300–600 ms`) | All `Distractor CR` (`N=39`) | Accepted (`P >= tau*`, paired `N=39`) | Rejected (`P < tau*`, paired `N=39`) | Paired Wilcoxon `p` | Rank-Biserial `r_rb` |
| :--- | :---: | :---: | :---: | ---: | ---: |
| `P3a_Frontal_ROI` (8 chs) | 0.01195 ± 0.00372 | 0.01492 ± 0.00434 | 0.00687 ± 0.00202 | 3.64e-12 | +1.0000 |
| `P300_ROI` (7 chs) | 0.01171 ± 0.00429 | 0.01464 ± 0.00463 | 0.00645 ± 0.00233 | 3.64e-12 | +1.0000 |
| `LEFT_MOTOR_ROI` (6 chs) | 0.01443 ± 0.00479 | 0.01807 ± 0.00523 | 0.00829 ± 0.00308 | 3.64e-12 | +1.0000 |
| `RIGHT_MOTOR_ROI` (6 chs) | 0.00899 ± 0.00283 | 0.01117 ± 0.00322 | 0.00547 ± 0.00197 | 3.64e-12 | +1.0000 |
| `EOG_ROI` (8 chs) | 0.00997 ± 0.00438 | 0.01230 ± 0.00494 | 0.00586 ± 0.00188 | 3.64e-12 | +1.0000 |
| `Motor Laterality (L-R)/(L+R)` | 0.2267 ± 0.1028 | 0.2330 ± 0.1033 | 0.1984 ± 0.1058 | 0.0011 | +0.5821 |
| `P300_Parietal / Left_Motor` | 0.8273 ± 0.2040 | 0.8310 ± 0.2076 | 0.8074 ± 0.2118 | 0.1206 | +0.2872 |
| `P3a_Frontal / Left_Motor` | 0.8467 ± 0.1485 | 0.8390 ± 0.1505 | 0.8767 ± 0.2009 | 0.1275 | -0.2821 |
| `P3a_Frontal / P300_Parietal` | 1.0809 ± 0.3168 | 1.0704 ± 0.3277 | 1.1306 ± 0.2998 | 0.0190 | -0.4282 |

---

## 3. A2: Full-Window Control Training (`Distractor CR vs Frequent CR`, 39-Fold LOSO) & XAI Audit

### 3.1 Classification Performance Across `N=39` LOSO Folds (`[-200, 800] ms`)

- **Dataset Balance**: `18,036` `Frequent CR` (`y=0`) vs `2,714` `Distractor CR` (`y=1`).
- **Random PR-AUC Baseline (`n_dist / (n_dist + n_freq)`)**: Mean ± SD = `0.1304 ± 0.0103` | Median [IQR] = `0.1333 [0.1282, 0.1369]`.

| Metric | `Distractor CR vs Frequent CR` (Mean ± SD) | `Distractor CR vs Frequent CR` (Median [IQR]) | Reference `Target Hit vs Frequent CR` (Mean ± SD) |
| :--- | :---: | :---: | :---: |
| ROC-AUC | 0.9310 ± 0.0558 | 0.9410 [0.9068, 0.9743] | 0.9778 ± 0.0295 |
| PR-AUC | 0.7727 ± 0.1488 | 0.7966 [0.6656, 0.9114] | 0.9167 ± 0.0887 |
| Balanced Accuracy | 0.8552 ± 0.0700 | 0.8520 [0.8187, 0.9141] | 0.9147 ± 0.0633 |
| F1-Positive (`val_bacc` thr) | 0.6418 ± 0.1294 | 0.6541 [0.5354, 0.7293] | 0.7692 ± 0.1162 |
| F1-Positive (`val_f1` thr, offline) | 0.6935 ± 0.1513 | 0.7114 [0.6082, 0.8155] | — |
| Sensitivity | 0.8357 ± 0.1274 | 0.8630 [0.7898, 0.9200] | 0.9066 ± 0.1268 |
| Specificity | 0.8746 ± 0.0821 | 0.8795 [0.8495, 0.9355] | 0.9229 ± 0.0631 |

#### Inhibited-LRP Sensitivity Analysis (`FA_Dist < 10%` N=29 vs `FA_Dist >= 10%` N=10)

| Metric | `FA_Dist < 10%` (Mean ± SD) | `FA_Dist >= 10%` (Mean ± SD) | Mann-Whitney `p` | Rank-Biserial `r_rb` |
| :--- | :---: | :---: | ---: | ---: |
| ROC-AUC | 0.9431 ± 0.0430 | 0.8957 ± 0.0744 | 0.0557 | +0.4138 |
| PR-AUC | 0.8050 ± 0.1270 | 0.6790 ± 0.1737 | 0.0479 | +0.4276 |
| Balanced Accuracy | 0.8692 ± 0.0607 | 0.8143 ± 0.0821 | 0.0743 | +0.3862 |
| F1-Distractor (`val_bacc` thr) | 0.6737 ± 0.1122 | 0.5492 ± 0.1371 | 0.0324 | +0.4621 |
| F1-Distractor (`val_f1` thr) | 0.7224 ± 0.1410 | 0.6097 ± 0.1562 | 0.0517 | +0.4207 |
| IG `Motor Laterality` (Zero base) | 0.0134 ± 0.0867 | 0.0298 ± 0.1047 | 0.6877 | -0.0897 |
| IG `Motor Laterality` (Train-Freq base) | 0.0145 ± 0.0898 | 0.0394 ± 0.1145 | 0.4892 | -0.1517 |

### 3.2 Motor-Free Captum IG Audit (`n_steps=64`, `N=39` LOSO Folds)

- **Completeness `rel_delta` (Zero baseline)**: Median = `6.5978e-05`, P95 = `2.5572e-04`, Max = `5.1973e-03`.
- **Class Sanity Check (`Distractor CR` vs `Frequent CR` in `300–600 ms`, Zero baseline)**: `0.00841 ± 0.00197` vs `0.00431 ± 0.00119` (paired Wilcoxon `p = 3.64e-12`, `r_rb = +1.0000`).

#### 3.2.A — Zero-Baseline IG Comparison (Primary Protocol)

- **Grand Average Temporal Peak Latency**: `Distractor CR vs Freq = 516.0 ms` vs `Target vs Freq = 500.0 ms`.

| Feature / ROI (`300–600 ms` unless noted) | `Distractor CR vs Freq` (Mean ± SD) | `Target vs Freq` (Mean ± SD) | Paired Wilcoxon `p` | Rank-Biserial `r_rb` |
| :--- | :---: | :---: | ---: | ---: |
| Per-Subject Peak Latency (ms) | 477.3 ± 81.3 | 488.8 ± 55.6 | 0.5617 | +0.1080 |
| P300 `[300–600]` / Baseline `[-200, 0)` Ratio | 8.79 ± 2.27 | 10.92 ± 2.74 | 2.20e-05 | -0.7333 |
| P300 `[300–600]` Energy Share (%) | 51.43 ± 3.22 | 51.48 ± 2.61 | 0.9725 | -0.0077 |
| `P3a_Frontal_ROI` Density | 0.01255 ± 0.00303 | 0.01390 ± 0.00345 | 0.0386 | -0.3795 |
| `P300_Parietal_ROI` Density | 0.01055 ± 0.00321 | 0.01493 ± 0.00446 | 1.36e-08 | -0.9128 |
| `LEFT_MOTOR_ROI` Density | 0.00727 ± 0.00185 | 0.01659 ± 0.00427 | 3.64e-12 | -1.0000 |
| `RIGHT_MOTOR_ROI` Density | 0.00706 ± 0.00196 | 0.01097 ± 0.00309 | 5.40e-09 | -0.9282 |
| `EOG_ROI` Density | 0.00988 ± 0.00341 | 0.01150 ± 0.00419 | 0.0043 | -0.5154 |
| **`Motor Laterality (L-R)/(L+R)`** | 0.0176 ± 0.0905 | 0.2041 ± 0.1057 | 2.55e-11 | -0.9897 |
| **`P300_Parietal / Left_Motor` Ratio** | 1.448 ± 0.252 | 0.914 ± 0.209 | 7.28e-12 | +0.9974 |
| **`P3a_Frontal / Left_Motor` Ratio** | 1.761 ± 0.329 | 0.851 ± 0.149 | 3.64e-12 | +1.0000 |
| **`P3a_Frontal / P300_Parietal` Ratio** | 1.247 ± 0.325 | 0.975 ± 0.271 | 2.77e-09 | +0.9385 |

**Decisive One-Sample Laterality Tests vs `0.0`:**

| Cohort / Condition | N | Mean ± SD | Median [IQR] | Wilcoxon `p` vs `0.0` | `r_rb` vs `0.0` |
| :--- | ---: | :---: | :---: | ---: | ---: |
| `Distractor CR vs Freq` (All 39 subjects) | 39 | +0.0176 ± 0.0905 | +0.0068 [-0.0379, +0.0790] | 0.3154 | +0.1872 |
| `Distractor CR vs Freq` (`FA_Dist < 10%` subgroup) | 29 | +0.0134 ± 0.0867 | +0.0068 [-0.0374, +0.0715] | 0.4812 | +0.1540 |
| `Distractor CR vs Freq` (`FA_Dist >= 10%` subgroup) | 10 | +0.0298 ± 0.1047 | +0.0278 [-0.0390, +0.1183] | 0.4922 | +0.2727 |
| `Target vs Freq` (All 39 subjects, reference) | 39 | +0.2041 ± 0.1057 | +0.2115 [+0.1271, +0.2660] | 3.64e-12 | +1.0000 |

#### 3.2.B — Train-Frequent-Baseline IG Comparison (Apples-to-Apples vs Step 6 `xai_loso_cache.npz`)

- **Grand Average Temporal Peak Latency**: `Distractor CR vs Freq = 504.0 ms` vs `Target vs Freq = 484.0 ms`.

| Feature / ROI (`300–600 ms` unless noted) | `Distractor CR vs Freq` (Mean ± SD) | `Target vs Freq` (Mean ± SD) | Paired Wilcoxon `p` | Rank-Biserial `r_rb` |
| :--- | :---: | :---: | ---: | ---: |
| Per-Subject Peak Latency (ms) | 484.4 ± 64.9 | 489.2 ± 47.8 | 0.2701 | +0.2051 |
| P300 `[300–600]` / Baseline `[-200, 0)` Ratio | 8.29 ± 2.22 | 11.13 ± 2.83 | 9.47e-07 | -0.8231 |
| P300 `[300–600]` Energy Share (%) | 50.77 ± 3.15 | 50.95 ± 2.42 | 0.7145 | -0.0692 |
| `P3a_Frontal_ROI` Density | 0.01144 ± 0.00300 | 0.01315 ± 0.00337 | 0.0161 | -0.4385 |
| `P300_Parietal_ROI` Density | 0.00937 ± 0.00306 | 0.01398 ± 0.00436 | 1.57e-08 | -0.9103 |
| `LEFT_MOTOR_ROI` Density | 0.00657 ± 0.00177 | 0.01580 ± 0.00445 | 3.64e-12 | -1.0000 |
| `RIGHT_MOTOR_ROI` Density | 0.00635 ± 0.00189 | 0.01008 ± 0.00292 | 7.40e-09 | -0.9231 |
| `EOG_ROI` Density | 0.00888 ± 0.00301 | 0.01109 ± 0.00414 | 0.0002 | -0.6487 |
| **`Motor Laterality (L-R)/(L+R)`** | 0.0209 ± 0.0958 | 0.2183 ± 0.1035 | 3.64e-11 | -0.9872 |
| **`P300_Parietal / Left_Motor` Ratio** | 1.421 ± 0.267 | 0.902 ± 0.207 | 3.64e-12 | +1.0000 |
| **`P3a_Frontal / Left_Motor` Ratio** | 1.775 ± 0.333 | 0.851 ± 0.151 | 3.64e-12 | +1.0000 |
| **`P3a_Frontal / P300_Parietal` Ratio** | 1.286 ± 0.348 | 0.986 ± 0.262 | 3.20e-10 | +0.9667 |

**Decisive One-Sample Laterality Tests vs `0.0`:**

| Cohort / Condition | N | Mean ± SD | Median [IQR] | Wilcoxon `p` vs `0.0` | `r_rb` vs `0.0` |
| :--- | ---: | :---: | :---: | ---: | ---: |
| `Distractor CR vs Freq` (All 39 subjects) | 39 | +0.0209 ± 0.0958 | +0.0053 [-0.0397, +0.0821] | 0.2706 | +0.2051 |
| `Distractor CR vs Freq` (`FA_Dist < 10%` subgroup) | 29 | +0.0145 ± 0.0898 | +0.0053 [-0.0331, +0.0607] | 0.5083 | +0.1448 |
| `Distractor CR vs Freq` (`FA_Dist >= 10%` subgroup) | 10 | +0.0394 ± 0.1145 | +0.0381 [-0.0528, +0.1317] | 0.2754 | +0.4182 |
| `Target vs Freq` (All 39 subjects, reference) | 39 | +0.2183 ± 0.1035 | +0.2180 [+0.1447, +0.2783] | 3.64e-12 | +1.0000 |

---

## 4. Honest Scientific Verdict & Limitations

1. **Exact V2.5 Extraction Parity**: `scripts/extract_distractor_cr.py` reproduced `data/processed/X_clean.npy` across all 4 edge-case subjects (`sub-01`, `sub-08`, `sub-16`, `sub-38`) with `0.000000 uV` max/mean difference and 100% matching epoch counts, UIDs, labels, and timestamps (`N=2,714` clean `Distractor CR` trials across 39 subjects; `29` with `FA_Dist < 10%`, `10` with `FA_Dist >= 10%`).
2. **A1 Zero-Shot Probing Reveals Shared P300 Generalization Plus Learned Motor Weight Carry-Over**: Target-trained LOSO checkpoints assign markedly higher target probability to motor-free `Distractor CR` (`0.5433 ± 0.1953`, call rate `62.78%`) than `Frequent CR` (`0.0565 ± 0.0412`, `FPR=7.71%`, Wilcoxon `p = 3.64e-12`, `r_rb = +1.0000`), reaching zero-shot `Dist vs Freq` ROC-AUC = `0.8885 ± 0.0742` (PR-AUC `0.6554` vs random `0.1304`). However, the Target-trained model still separates `Target Hit` from `Distractor CR` (`ROC-AUC = 0.8051 ± 0.0702`, `P(T|Target) = 0.8717`, `p = 3.64e-12`), and because those checkpoints already encode contralateral motor weights, Accepted (`P >= tau*`) Distractors show higher `Motor Laterality` (`+0.2330`) than Rejected Distractors (`+0.1984`, `p = 0.0011`, `r_rb = +0.5821`).
3. **A2 Proves High Motor-Free Oddball Classification Without Contralateral Motor Confound**: When trained strictly without button-press trials (`Distractor CR vs Frequent CR`, full `[-200, 800] ms` window, 39 LOSO folds), `P300ATCNet` achieves ROC-AUC = `0.9310 ± 0.0558` (Median `0.9410`) and PR-AUC = `0.7727 ± 0.1488` (vs random `0.1304`). Crucially, `Motor Laterality (L-R)/(L+R)` collapses from `+0.2041 ± 0.1057` (`Target vs Freq`, Zero baseline) to `+0.0176 ± 0.0905` (`p = 2.55e-11`, `r_rb = -0.9897`), which is **statistically indistinguishable from `0.0`** across all 39 subjects (`p = 0.3154`) and in the `FA_Dist < 10%` subgroup (`+0.0134 ± 0.0867`, `p = 0.4812`). The Train-Frequent baseline matches identically (`+0.2183` -> `+0.0209 ± 0.0958`, paired `p = 3.64e-11`, one-sample vs `0.0`: `p = 0.2706` all 39, `p = 0.5083` low-FA 29).
4. **Spatial Shift From Motor Cortex to Midline P3a/P3b**: Eliminating button presses causes `P300_Parietal / Left_Motor` density ratio to jump from `0.914` to `1.448` (`p = 7.28e-12`, `r_rb = +0.9974`; Train-Freq: `0.902` -> `1.421`), and `P3a_Frontal / Left_Motor` from `0.851` to `1.761`. Simultaneously, `P3a_Frontal / P300_Parietal` shifts anteriorly from `0.975` to `1.247` (`p = 2.77e-09`, `r_rb = +0.9385`; Train-Freq: `0.986` -> `1.286`), consistent with a frontal-central P3a / No-Go cognitive-control signature.
5. **Inhibited-LRP Sensitivity Check & Honest Limitations**: Contrary to any covert-motor-error artifact hypothesis, the `29` high-inhibition (`FA_Dist < 10%`) subjects outperform the `10` high-FA (`FA_Dist >= 10%`) subjects on PR-AUC (`0.8050` vs `0.6790`, Mann-Whitney `p = 0.0479`) and F1-Distractor (`0.6737` vs `0.5492`, `p = 0.0324`) while exhibiting even smaller laterality (`+0.0134`, `p = 0.4812` vs `0.0`). Limitations: (a) A2 ROC-AUC (`0.9310`) and PR-AUC (`0.7727`) remain lower than main `Target vs Freq` (`0.9778` / `0.9167`), showing that part of the main model's top-end performance reflects either motor-execution signals or stronger target P3b SNR and larger positive class count; (b) although group-mean `Motor Laterality` is statistically zero (`p = 0.3154`), individual subjects still display spread (`SD = 0.0905`, IQR `[-0.0379, +0.0790]`); and (c) `Distractor CR` elicits a stronger frontal P3a (`P3a/P300 > 1.24`), placing higher cognitive attribution near anterior frontal electrodes adjacent to `EOG_ROI` (`0.00988` vs `0.01150` in Target, `p = 0.0043`).
