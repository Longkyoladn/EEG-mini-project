# STEP 8 — CNV & Baseline Audit + Full Defense Proof Toolkit (B1–B5)

**Scope & Read-Only Guarantee:** All raw datasets (`data/raw/`), processed clean/no-ICA tensors (`data/processed/X_clean.npy`, `metadata.csv`, `splits.json`), existing 39-fold LOSO checkpoints (`results/checkpoints/dl2/dl2_loso_p300_atcnet/`), and existing XAI/metrics artifacts (`xai_loso_cache.npz`, `xai_loso_distractor_cache.npz`, `xai_rq3_summary.json`, `rq3_distractor_a2_loso.json`) remained strictly untouched. All Stage 2 scripts and outputs are saved under:
- Scripts: [run_cnv_baseline_audit.py](file:///d:/EEG-mini-project/scripts/run_cnv_baseline_audit.py), [run_defense_proof_toolkit.py](file:///d:/EEG-mini-project/scripts/run_defense_proof_toolkit.py)
- Quantitative JSON artifacts: [defense_toolkit/](file:///d:/EEG-mini-project/results/metrics/dl2/defense_toolkit)

---

## 1. Executive Verdict Summary (Part 1 & Part 2)

| Diagnostic / Control | Scope | Core Quantitative Result | Verdict |
| :--- | :--- | :--- | :---: |
| **Part 1.1 — Sequence & TTI Audit** | 39 raw `*_events.tsv` (`38` unmarked Run-4 pauses `5.43–5.83 s` guarded via `SOA > 2.5 s`) | `P(Target\|Target) = 0.0000`, `P(Distractor\|Target) = 0.0000`, `P(Target\|Distractor) = 0.0000`, `P(Target\|Frequent) = 0.1635`; `TTI_target`: Target Hit `7.47 ± 5.12` vs Frequent CR `5.74 ± 4.75` trials (`p = 1.82e-11`) | **`FAIL / NEEDS FIX`** *(Paradigm constraint creates unequal trial histories)* |
| **Part 1.2 — Pre-Stimulus `[-200, 0] ms` CNV & Unbaselined Offset** | 39 subs (`X_clean.npy`) + 10 subs (`baseline=None`, parity err `<= 7.26e-06 µV`) | 39-sub `Cz` slope `-4.262` vs `-2.176 µV/s` (`p = 3.04e-03`, `d = -0.468`); 10-sub unbaselined `Target - Frequent` offset: `Cz = -0.866 µV` (`p = 0.0039`, `10.75%` of `Pz` P300 peak), `Pz = -1.325 µV` (`p = 0.0059`, `16.46%` of `Pz` peak); `Freq post-T vs >=2F`: `Cz = +1.070 µV` (`p = 0.0137`, `13.30%`) | **`FAIL / NEEDS FIX`** *(Real physiological CNV / recovery baseline offset present)* |
| **Part 1.3 — Zero-Cost Carryover Control** | 39-fold LOSO predictions (`20,886` trials) | Full `ROC = 0.9778`, `bAcc = 0.9147` vs Strict History-Matched (`prev_stim == Frequent`, `N = 14,765`) `ROC = 0.9784` (`p = 0.0848` NS), `bAcc = 0.9159` (`p = 0.199` NS) | **`PASS`** *(Carryover does not inflate LOSO discrimination)* |
| **Part 1.4 — Baseline-Only Negative Control (`B3`)** | CS5 (5 folds, 39 subs, `[-200, 0) ms` only) | `P300-ATCNet` (post-scaling zeroed `t >= 0`) `ROC = 0.5212 ± 0.0122`, `PR = 0.1436 ± 0.0056` (chance `0.1365`); `LogReg/LDA` flat `ROC = 0.4956 / 0.4969`, engineered `0.5125 / 0.5120` | **`PASS`** *(No usable leakage/ringing in baseline window)* |
| **Part 2.B1 — 4-Layer Zero-Leakage Audit** | 39 LOSO + 5 CS5 + 195 WS splits; 39 `.pt` ckpts | L1 Disjoint & SHA-256: `PASS`; L2 Train-only scaler: `39/39` (`max_diff = 0.0`); L3 Val-only threshold: `39/39` (`max_diff = 0.0` GPU-`f32`, `1.23e-6` CPU-`f64`); L4 Pipeline isolation: `PASS` | **`PASS`** |
| **Part 2.B2 — Label Permutation Control** | CS5 (5 folds) + LOSO-5 (`sub-03,07,16,25,38`) | CS5 `ROC = 0.4959 ± 0.0127`, `PR = 0.1352 ± 0.0060`, `bAcc = 0.4999 ± 0.0041`; LOSO-5 `ROC = 0.5198 ± 0.0752` (median `0.5016`), `PR = 0.1697 ± 0.0536` | **`PASS`** *(Collapse to chance; 1 small fold `sub-07` variance noted)* |
| **Part 2.B4 — 39-Sub Statistical Proof & Threshold Ablation** | `N = 39` LOSO vs WS, CS5 Clean vs No-ICA, LOSO Val thr | LOSO > WS (`ROC p = 8.89e-06`, `r_rb = 0.762`); Clean > No-ICA (`F1 p = 6.29e-04`); Threshold `Val-bAcc -> Val-F1` recovers `+0.0528` (`55.5%` of gap to Oracle-F1), remaining `+0.0423` (`44.5%`) is calibration shift | **`PASS`** *(Diagnostic quantifies F1 gap sources)* |
| **Part 2.B5 — XAI Faithfulness, Phase-Scramble & A2 EOG Control** | 10 LOSO folds (Adebayo/Del), 39 LOSO (Freq/A2) | Adebayo `ρ = 0.0791 ± 0.1346`, `P300/Base 10.61 -> 1.16` (`p = 0.0020`); Deletion@30% Top `0.7109` vs Rand `0.9764` (`p = 0.0020`); Phase-Scrambled Delta (`5.37%` var) `-0.0776` vs Beta (`19.59%` var) `-0.0013`; A2 `EOG_ROI` lower in Distractor (`p = 4.29e-03`) & `P3a/EOG` higher (`p = 1.21e-02`) | **`PASS`** |

> [!IMPORTANT]
> **Stage 3.5 Resolution of Check 2 (`FAIL / NEEDS FIX`):** See [STEP9B_CNV_TANNER_DISENTANGLEMENT.md](file:///d:/EEG-mini-project/reports/STEP9B_CNV_TANNER_DISENTANGLEMENT.md) for the surgical `3 × 2` filter & carryover disentanglement (`N=39` spatial fingerprint + `N=10` causal vs. zero-phase factorial). The `-1.253 / -1.324 µV` pre-stimulus dip at `Pz` (and unbaselined `ROC = 0.6668 / 0.6738`) is **86.3% backward ringing from the `0.5 Hz` zero-phase FIR filter (Tanner et al., 2015)** (`77.4%` of excess AUC) plus minor sequence carryover; under strictly causal `0.5 Hz` filtering + `prev_stim == Frequent`, pre-stimulus decoding collapses to exact chance (`ROC = 0.4892`, `PR = 0.1909` vs `0.1909` chance). Removing baseline subtraction **and** masking `[-200, 0] ms` (`[+4, +800] ms` post-stimulus only, CS5) yields `ROC = 0.9744` (`39-sub OOF: 0.9790`, Carryover-Clean `0.9790`, `p = 0.756` NS), proving classifier invariance and confirming single-trial baseline-subtraction noise (Alday, 2019).

---

## 2. Part 1 — CNV & Baseline Diagnostic (`cnv_baseline_audit.json`)

### 2.1 Check 1: Sequence Transition Structure & Target-to-Target Interval (TTI)
- **Raw Data Audited**: All 39 clean subjects (`25,847` raw stimuli, `25,361` valid within-block consecutive transitions).
- **Unmarked Pause Guard (`SOA > 2.5 s`)**: Detected **`38`** unmarked pauses across the 39 subjects with empirical `SOA ∈ [5.433, 5.833] s` (1 per subject in Run 4 for all subjects except `sub-38`, who stopped at 775 stimuli), in addition to `448` explicit break transitions (`S 10`, `S 12`, `__BOUNDARY__`).

| Preceding Stimulus (`t-1`) | `P(Frequent_t \| t-1)` | `P(Target_t \| t-1)` | `P(Distractor_t \| t-1)` | Transition Counts `(F / T / D)` |
| :--- | :---: | :---: | :---: | :---: |
| **Frequent (`S  5`)** | `0.6733` | `0.1635` | `0.1633` | `12,909 / 3,134 / 3,131` |
| **Target (`S  6`)** | **`1.0000`** | **`0.0000`** | **`0.0000`** | `3,178 / 0 / 0` |
| **Distractor (`S  7`)** | **`1.0000`** | **`0.0000`** | **`0.0000`** | `3,181 / 0 / 0` |

- **Empirical TTI Distributions (Trial-Level across all 39 subjects):**
  - `Frequent CR` (`N = 19,475`; `prev_stim`: `12,881` Frequent, `3,175` Target, `3,172` Distractor, `247` Break/Start):
    - `TTI_target`: `5.74 ± 4.75` trials (Median `4.0 [2.0–8.0]`, min `1`), `9.38 ± 7.76 s`
    - `TTI_deviant`: `2.82 ± 2.11` trials (Median `2.0 [1.0–4.0]`, min `1`), `4.61 ± 3.45 s`
  - `Target Hit` (`N = 3,002`; `prev_stim`: `2,965` Frequent, `37` Break/Start, `0` Target/Distractor):
    - `TTI_target`: `7.47 ± 5.12` trials (Median `6.0 [3.0–10.0]`, min `2`), `12.20 ± 8.37 s` (39-sub paired Wilcoxon vs `Frequent CR`: **`p = 1.82e-11`**)
    - `TTI_deviant`: `3.97 ± 2.20` trials (Median `3.0 [2.0–5.0]`, min `2`), `6.49 ± 3.60 s` (39-sub paired Wilcoxon vs `Frequent CR`: **`p = 3.64e-12`**)
  - `Distractor CR` (`N = 2,876`; `prev_stim`: `2,831` Frequent, `45` Break/Start, `0` Target/Distractor):
    - `TTI_target`: `6.59 ± 4.36` trials (Median `6.0 [3.0–9.0]`, min `2`), `10.77 ± 7.11 s` (vs `Frequent CR`: **`p = 3.16e-08`**)
    - `TTI_deviant`: `3.88 ± 2.16` trials (Median `3.0 [2.0–5.0]`, min `2`), `6.35 ± 3.54 s` (vs `Frequent CR`: **`p = 3.64e-12`**)
- **Check 1 Verdict — `FAIL / NEEDS FIX` (Design-Level Asymmetry):** The raw oddball sequence strictly forbids back-to-back Targets (`P(Target|Target) == 0`) and back-to-back deviants, creating systematically unequal trial histories (`min TTI = 2` for Target/Distractor vs `min TTI = 1` for Frequent).

---

### 2.2 Check 2: Pre-Stimulus `[-200, 0] ms` CNV Slope & Unbaselined Offset

#### (a) All 39 Subjects (`X_clean.npy`, baseline-corrected `[-200, 0] ms`)
| Channel | Metric | Target Hit (Mean ± SD) | Target Hit (Med [IQR]) | Frequent CR (Mean ± SD) | Frequent CR (Med [IQR]) | Paired Wilcoxon `p` | Cohen's `d` |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| `Fz` | Linear slope (`µV/s`) | `-1.276 ± 5.169` | `-1.785 [-4.077, 0.852]` | `-1.057 ± 2.726` | `-1.253 [-2.768, 0.460]` | `3.22e-01` | `-0.042` |
| `Fz` | Late−Early shift (`µV`) | `-0.151 ± 0.487` | `-0.201 [-0.490, 0.153]` | `-0.091 ± 0.279` | `-0.122 [-0.258, 0.069]` | `2.96e-01` | `-0.117` |
| `Cz` | Linear slope (`µV/s`) | `-4.262 ± 4.590` | `-5.034 [-7.407, -1.974]` | `-2.176 ± 2.809` | `-2.164 [-4.361, -0.940]` | **`3.04e-03`** | **`-0.468`** |
| `Cz` | Late−Early shift (`µV`) | `-0.482 ± 0.402` | `-0.428 [-0.777, -0.229]` | `-0.202 ± 0.313` | `-0.263 [-0.427, -0.038]` | **`2.34e-04`** | **`-0.682`** |
| `Pz` | Linear slope (`µV/s`) | `-1.599 ± 4.137` | `-1.943 [-4.153, 1.022]` | `-0.504 ± 2.307` | `-0.264 [-2.468, 0.923]` | `8.75e-02` | `-0.250` |
| `Pz` | Late−Early shift (`µV`) | `-0.200 ± 0.452` | `-0.259 [-0.458, 0.071]` | `-0.043 ± 0.229` | `-0.054 [-0.214, 0.143]` | **`4.91e-02`** | `-0.298` |
| `C3` | Linear slope (`µV/s`) | `-2.257 ± 3.812` | `-2.602 [-4.132, 0.640]` | `-1.222 ± 1.960` | `-1.022 [-2.825, 0.190]` | **`1.97e-02`** | `-0.269` |
| `C3` | Late−Early shift (`µV`) | `-0.283 ± 0.345` | `-0.295 [-0.488, -0.041]` | `-0.117 ± 0.218` | `-0.094 [-0.264, 0.028]` | **`9.43e-04`** | **`-0.437`** |

#### (b) Unbaselined Check (`baseline=None`, 10 deterministic subjects)
- **Pipeline V2.5 Parity Check**: Subtracting `[-200, 0] ms` from reproduced `baseline=None` epochs matched `X_clean.npy` across all 10 subjects (`sub-01, 03, 05, 08, 11, 16, 20, 27, 35, 38`) with `max_abs_diff` between `3.63e-06 µV` and `7.26e-06 µV`.
- **P300 Peak Reference (`[300, 600] ms`, `Target − Frequent`)**: `Pz` baselined = `8.05 ± 3.79 µV` (`Pz` unbaselined = `6.72 ± 2.93 µV`); `Cz` baselined = `5.38 ± 2.07 µV` (`Cz` unbaselined = `4.51 ± 2.14 µV`).

| Channel | Comparison (`[-200, 0] ms` Raw Mean Amplitude) | Group A (`µV`) | Group B (`µV`) | `Δ` (`A − B`, `µV`) | Wilcoxon `p` | `% of `Pz` P300 Peak` (`8.05 µV`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| `Fz` | `Target Hit` vs `Frequent CR` | `+0.330 ± 0.832` | `+0.259 ± 0.402` | `+0.071` | `0.7695` | `0.88%` |
| `Cz` | `Target Hit` vs `Frequent CR` | `-1.726 ± 0.820` | `-0.860 ± 0.737` | **`-0.866`** | **`0.0039`** | **`10.75%`** |
| `Pz` | `Target Hit` vs `Frequent CR` | `-2.030 ± 1.218` | `-0.705 ± 0.488` | **`-1.325`** | **`0.0059`** | **`16.46%`** |
| `C3` | `Target Hit` vs `Frequent CR` | `-0.601 ± 0.662` | `-0.484 ± 0.451` | `-0.116` | `0.3750` | `1.45%` |
| `Fz` | `Freq post-Target` vs `Freq after >=2 Freq` | `+0.799 ± 0.912` | `+0.079 ± 0.266` | **`+0.720`** | **`0.0371`** | **`8.95%`** |
| `Cz` | `Freq post-Target` vs `Freq after >=2 Freq` | `-0.007 ± 0.637` | `-1.077 ± 0.918` | **`+1.070`** | **`0.0137`** | **`13.30%`** |
| `Pz` | `Freq post-Target` vs `Freq after >=2 Freq` | `-0.667 ± 0.601` | `-0.664 ± 0.616` | `-0.004` | `0.6953` | `0.05%` |
| `C3` | `Freq post-Target` vs `Freq after >=2 Freq` | `-0.327 ± 0.662` | `-0.538 ± 0.519` | `+0.210` | `0.6250` | `2.61%` |

- **Check 2 Verdict — `FAIL / NEEDS FIX` (Real Pre-Stimulus CNV & Carryover Offset Detected):** Baseline subtraction over `[-200, 0] ms` removes a statistically significant pre-stimulus negativity at `Cz` (`-0.87 µV`) and `Pz` (`-1.33 µV`, `16.46%` of `Pz` P300 peak), shifting baselined Target ERPs upward, and leaves a real steeper negative pre-stimulus ramp at `Cz` (`-4.26 vs -2.18 µV/s`). Checks 3 and 4 next test whether this bias actually drives classifier decisions.

---

### 2.3 Check 3: Zero-Cost Carryover Control (Existing 39-Fold LOSO Predictions)
`prev_stim` breakdown inside the `20,886` LOSO trials: `Target Hit (2,850)`: `2,818` Frequent, `32` Break/Start, `0` Target/Distractor; `Frequent CR (18,036)`: `11,947` Frequent, `2,952` Distractor, `2,918` Target, `219` Break/Start.

| Evaluation Subset | `N` Trials (`T / F`) | `ROC-AUC` (Mean ± SD) | `PR-AUC` (Mean ± SD) | `Balanced Acc` (Mean ± SD) | `F1-Target` (Mean ± SD) | `ΔROC` vs Full (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **Full LOSO (Unfiltered)** | `20,886` (`2,850 / 18,036`) | `0.9778 ± 0.0295` | `0.9167 ± 0.0887` | `0.9147 ± 0.0633` | `0.7692 ± 0.1162` | — |
| **Carryover-Clean (Excl. Post-Deviant Freq)** | `15,016` (`2,850 / 12,166`) | `0.9765 ± 0.0308` | `0.9307 ± 0.0763` | `0.9121 ± 0.0643` | `0.8087 ± 0.1033` | `-0.0013` (`2.19e-04`) |
| **Strict History-Matched (`prev_stim == Frequent`)** | `14,765` (`2,818 / 11,947`) | **`0.9784 ± 0.0307`** | `0.9382 ± 0.0754` | **`0.9159 ± 0.0663`** | `0.8192 ± 0.1076` | **`+0.0006` (`0.0848` NS)** |

*(Note: PR-AUC and F1 rise on the filtered subsets mathematically because removing ~6,000 Frequent trials raises the positive base rate from `13.65%` to `19.09%`; threshold-free `ROC-AUC` and `Balanced Acc` are unchanged: `+0.0006` / `+0.0012`, both `p > 0.08` NS.)*
- **Check 3 Verdict — `PASS`.**

---

### 2.4 Check 4: Baseline-Only Negative Control (`B3`, `[-200, 0) ms` ONLY, CS5 5 Folds)
Random PR-AUC baseline on CS5 clean = `0.1365`.

| Model & Input (`[-200, 0) ms`, 50 samples) | `ROC-AUC` (Mean ± SD) | Per-Fold `ROC-AUC` (`fold 0..4`) | `PR-AUC` (Mean ± SD) | `Balanced Acc` (Mean ± SD) |
| :--- | :---: | :--- | :---: | :---: |
| **`P300-ATCNet` (`(127, 251)`, `[:, :, 50:] = 0` post-scaling)** | **`0.5212 ± 0.0122`** | `0.5150, 0.5102, 0.5154, 0.5245, 0.5411` | **`0.1436 ± 0.0056`** | `0.5150 ± 0.0117` |
| **LogReg (`C=0.01`, flattened `6,350` features)** | `0.4956 ± 0.0055` | `0.4991, 0.4892, 0.4898, 0.4997, 0.5002` | `0.1354 ± 0.0035` | `0.4944 ± 0.0084` |
| **LDA (`lsqr/auto`, flattened `6,350` features)** | `0.4969 ± 0.0099` | `0.4932, 0.4864, 0.4910, 0.5030, 0.5110` | `0.1352 ± 0.0028` | `0.4931 ± 0.0098` |
| **LogReg (`C=0.1`, engineered `508` mean/std/slope/shift)** | `0.5125 ± 0.0108` | `0.5101, 0.5070, 0.4993, 0.5180, 0.5280` | `0.1428 ± 0.0047` | `0.5060 ± 0.0059` |
| **LDA (`lsqr/auto`, engineered `508` mean/std/slope/shift)** | `0.5120 ± 0.0085` | `0.5084, 0.5077, 0.5015, 0.5197, 0.5227` | `0.1433 ± 0.0046` | `0.5034 ± 0.0047` |

- **Check 4 Verdict — `PASS`:** Pre-stimulus `[-200, 0) ms` alone carries negligible discriminative signal (`ROC ≈ 0.50–0.52`, `PR ≈ 0.14` vs `0.9680` full-window CS5). Neither `0.5 Hz` zero-phase FIR ringing nor the pre-stimulus CNV slope drives classification.

---

## 3. Part 2 — Full Defense Proof Toolkit (B1–B5)

### 3.1 B1 — Automated 4-Layer Zero-Leakage Audit ([b1_leakage_audit.json](file:///d:/EEG-mini-project/results/metrics/dl2/defense_toolkit/b1_leakage_audit.json))

| Audit Layer | Scope Audited | Observed Verification Numbers | Status |
| :--- | :--- | :--- | :---: |
| **L1: Split Disjointness & SHA-256 Lock** | `39` LOSO + `5` CS5 + `195` WS folds; `metadata.csv` (`20,886` trials) | `0` trial-index overlaps; `0` subject overlaps; `trial_uid_sha256` (`7c5ce364...eb524`) matches `splits.json` & all 3 metrics JSONs | **`PASS`** |
| **L2: Train-Only Scaler Provenance** | All `39` LOSO `.pt` checkpoints | `max_abs_diff` vs Train-only = **`0.0`** (`39/39`); `min_abs_diff` vs `Train+Val` = `0.1993`; vs `Train+Test` = `0.0843` | **`PASS`** |
| **L3: Val-Only Threshold Provenance** | All `39` LOSO `.pt` checkpoints | `max_abs_thr_diff` = **`0.0`** (`39/39`) using `trainer_dl2` GPU-`f32` scaling (`1.23e-6` 1-ULP shift on 2 folds under CPU-`f64` `scaler.transform`); `max_test_prob_diff = 1.11e-16` | **`PASS`** |
| **L4: Preprocessing Isolation** | AST inspection of `src/preprocessing/pipeline.py` | `process_single_subject` accepts single `.vhdr` path only; bad-channel detection & ICA fit are strictly label-free across `39` independent subjects | **`PASS`** |

---

### 3.2 B2 — Within-Subject Label Permutation Negative Control ([b2_label_permutation.json](file:///d:/EEG-mini-project/results/metrics/dl2/defense_toolkit/b2_label_permutation.json))
Labels `y` permuted within each subject (seed `42`, preserving exact per-subject `~6.33:1` class balance, `random_pr_baseline = 0.1365`).

| Protocol | Folds | `ROC-AUC` (Mean ± SD / Med [IQR]) | `PR-AUC` (Mean ± SD / Med [IQR]) | `Balanced Acc` (Mean ± SD) | `F1-Target` (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CS5 (All 39 Subjects)** | `5` (`fold 0..4`) | **`0.4959 ± 0.0127`** / `0.5004 [0.4854–0.5052]` | **`0.1352 ± 0.0060`** / `0.1368 [0.1344–0.1397]` | `0.4999 ± 0.0041` | `0.2002 ± 0.0301` |
| **LOSO-5 Deterministic** | `5` (`sub-03,07,16,25,38`) | **`0.5198 ± 0.0752`** / `0.5016 [0.4661–0.5273]` | `0.1697 ± 0.0536` / `0.1596 [0.1287–0.1731]` | `0.5127 ± 0.0504` | `0.2187 ± 0.0399` |

Per-fold LOSO-5 `ROC-AUC`: `sub-03 = 0.5016`, `sub-07 = 0.6450` *(smallest subject: `273` trials / `36` positives)*, `sub-16 = 0.4591`, `sub-25 = 0.5273`, `sub-38 = 0.4661`. CS5 per-fold `ROC-AUC`: `0.4854, 0.5004, 0.5087, 0.4798, 0.5052`.

---

### 3.3 B4 — Full 39-Subject Statistical Proof & Threshold-Objective Diagnostic ([b4_statistical_proof.json](file:///d:/EEG-mini-project/results/metrics/dl2/defense_toolkit/b4_statistical_proof.json))

#### (a) LOSO vs Within-Subject (`N = 39` paired subjects)
| Metric | LOSO Mean ± SD | LOSO Med [IQR] | Within-Sub Mean ± SD | Within-Sub Med [IQR] | Wilcoxon `p` | Rank-Biserial `r_rb` |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| `ROC-AUC` | **`0.9778 ± 0.0295`** | `0.9884 [0.9813–0.9938]` | `0.9622 ± 0.0446` | `0.9739 [0.9594–0.9900]` | **`8.89e-06`** | `+0.762` |
| `PR-AUC` | **`0.9167 ± 0.0887`** | `0.9482 [0.9096–0.9737]` | `0.8804 ± 0.1192` | `0.9154 [0.8588–0.9595]` | **`6.29e-04`** | `+0.608` |
| `Balanced Acc` | `0.9147 ± 0.0633` | `0.9338 [0.9049–0.9581]` | `0.9036 ± 0.0621` | `0.9231 [0.8909–0.9421]` | `6.82e-02` | `+0.336` |
| `F1-Target` | `0.7692 ± 0.1162` | `0.8114 [0.6721–0.8525]` | `0.7884 ± 0.1285` | `0.8340 [0.7377–0.8857]` | `4.94e-01` | `-0.128` |
| `Sensitivity` | **`0.9066 ± 0.1268`** | `0.9595 [0.9000–0.9865]` | `0.8671 ± 0.0854` | `0.8850 [0.8450–0.9261]` | **`5.01e-03`** | `+0.522` |
| `Specificity` | `0.9229 ± 0.0631` | `0.9423 [0.8976–0.9686]` | `0.9402 ± 0.0501` | `0.9587 [0.9214–0.9765]` | `3.57e-01` | `-0.172` |

#### (b) CS5 Clean vs CS5 No-ICA (`N = 39` per-subject out-of-fold)
| Metric | CS5 Clean (Mean ± SD) | CS5 No-ICA Full (`22,477`, Mean ± SD) | Full `p` (`r_rb`) | CS5 No-ICA Matched (`20,886`, Mean ± SD) | Matched `p` (`r_rb`) |
| :--- | :---: | :---: | ---: | :---: | ---: |
| `ROC-AUC` | `0.9729 ± 0.0311` | `0.9606 ± 0.0490` | **`1.11e-02`** (`+0.462`) | `0.9637 ± 0.0473` | `2.19e-01` (`+0.228`) |
| `PR-AUC` | `0.8969 ± 0.1024` | `0.8677 ± 0.1367` | **`4.91e-02`** (`+0.362`) | `0.8799 ± 0.1267` | `4.77e-01` (`+0.133`) |
| `Balanced Acc` | `0.9105 ± 0.0646` | `0.8964 ± 0.0650` | `1.35e-01` (`+0.277`) | `0.9001 ± 0.0637` | `4.60e-01` (`+0.138`) |
| `F1-Target` | **`0.7773 ± 0.1116`** | `0.7272 ± 0.1263` | **`6.29e-04`** (`+0.608`) | `0.7382 ± 0.1223` | **`8.95e-03`** (`+0.474`) |
| `Specificity` | **`0.9344 ± 0.0527`** | `0.9088 ± 0.0705` | **`3.53e-03`** (`+0.526`) | `0.9110 ± 0.0701` | **`6.54e-03`** (`+0.506`) |

#### (c) Threshold-Objective Ablation (Zero-Leakage Val Tuning vs Oracle Calibration Upper Bound, `N = 39` LOSO)
| Threshold Strategy | `tau` (Mean ± SD) | `F1-Target` (Mean ± SD / Med) | `Precision` (Mean ± SD) | `Recall` (Mean ± SD) | `Specificity` (Mean ± SD) | `Balanced Acc` (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Val-bAcc`** *(Default)* | `0.2625 ± 0.2427` | `0.7692 ± 0.1162` / `0.8114` | `0.6944 ± 0.1591` | `0.9066 ± 0.1268` | `0.9229 ± 0.0631` | **`0.9147 ± 0.0633`** |
| **`Val-F1`** *(Zero-Leakage)* | `0.7195 ± 0.2190` | **`0.8220 ± 0.1084`** / `0.8480` | `0.8304 ± 0.1149` | `0.8421 ± 0.1643` | `0.9689 ± 0.0278` | `0.9055 ± 0.0793` |
| **`Oracle-F1`** *(Calibration upper bound only)* | `0.6672 ± 0.2876` | `0.8643 ± 0.0886` / `0.8790` | `0.8497 ± 0.0865` | `0.8828 ± 0.1054` | `0.9753 ± 0.0137` | `0.9291 ± 0.0566` |

- **Exact F1 Gap Decomposition (`+0.0951` Total Gap = `Oracle-F1 − Val-bAcc`)**:
  - **Threshold Objective (`Val-F1 − Val-bAcc`)**: **`+0.0528`** (**`55.5%`** of gap; `p = 1.68e-04`, `r_rb = +0.700`; Precision jumps `+0.1360`, `p = 7.74e-08`).
  - **Cross-Subject Calibration Shift (`Oracle-F1 − Val-F1`)**: **`+0.0423`** (**`44.5%`** of gap; `p = 2.48e-07`, `r_rb = +1.000`).

---

### 3.4 B5 — XAI Faithfulness, Frequency Occlusion Controls & A2 EOG Control ([b5_xai_faithfulness.json](file:///d:/EEG-mini-project/results/metrics/dl2/defense_toolkit/b5_xai_faithfulness.json))

#### (a) Adebayo Model Parameter Randomization Sanity Check (`N = 10` LOSO folds, Target trials, `n_steps = 64`)
- **Spatiotemporal `|IG|` Map Correlation (Trained vs Random Weights)**: Spearman `ρ = 0.0791 ± 0.1346` (Median `0.0572`, IQR `0.1327`); Pearson `r = 0.0839 ± 0.1088` (Median `0.0762`, IQR `0.0836`).

| XAI Attribution Property | Trained Checkpoint (Mean ± SD / Med) | Random Weights (Mean ± SD / Med) | Paired Wilcoxon `p` (`N=10`) |
| :--- | :---: | :---: | ---: |
| **`P300 [300–600] / Baseline [-200, 0)` Ratio** | **`10.614 ± 3.472`** / `9.018` | **`1.155 ± 0.286`** / `1.044` | **`0.0020`** |
| **Peak Latency (`[0, 800] ms`)** | **`463.2 ± 78.2 ms`** / `480.0 ms` | `227.2 ± 236.2 ms` / `114.0 ms` | `0.0723` |
| **Motor Laterality (`[300, 600] ms`)** | **`+0.175 ± 0.116`** / `+0.176` | **`-0.020 ± 0.134`** / `-0.006` | **`0.0195`** |

#### (b) Deletion Faithfulness Curve (`N = 10` LOSO folds, all test trials)
Baseline `k = 0%`: `ROC-AUC = 0.9807 ± 0.0302`, `PR-AUC = 0.9287 ± 0.0904`.

| Masked `k%` | Top-`k%` `|IG|` (`ROC / PR`) | Random-`k%` 3-seed (`ROC / PR`) | Bottom-`k%` `|IG|` (`ROC / PR`) | `p` (`Top vs Rand`, `ROC / PR`) |
| :---: | :---: | :---: | :---: | :---: |
| **`1%`** | **`0.9618 ± 0.0355` / `0.8495`** | `0.9806 / 0.9281` | `0.9807 / 0.9288` | **`0.0020 / 0.0020`** |
| **`5%`** | **`0.9141 ± 0.0730` / `0.6905`** | `0.9804 / 0.9268` | `0.9808 / 0.9286` | **`0.0020 / 0.0020`** |
| **`10%`** | **`0.8703 ± 0.0926` / `0.5658`** | `0.9794 / 0.9235` | `0.9808 / 0.9285` | **`0.0020 / 0.0020`** |
| **`20%`** | **`0.7889 ± 0.1066` / `0.4083`** | `0.9785 / 0.9201` | `0.9808 / 0.9283` | **`0.0020 / 0.0020`** |
| **`30%`** | **`0.7109 ± 0.1095` / `0.3057`** | `0.9764 / 0.9101` | `0.9806 / 0.9281` | **`0.0020 / 0.0020`** |

#### (c) Frequency Occlusion `1/f` Variance Removed & Phase-Scrambling Control (`N = 39` LOSO folds)
Band-limited FFT phase scrambling preserves **100.000%** of the exact amplitude spectrum and signal variance (`rel_var_diff < 1e-9`, averaged over 3 random phase seeds; DC bin `0 Hz` untouched).

| Frequency Band | Bandstop Var Removed (`%`) | Bandstop `ΔROC-AUC` (`p`) | Bandstop `ΔPR-AUC` | Phase-Scramble `ΔROC-AUC` (`p`) | Phase-Scramble `ΔPR-AUC` (`p`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **Sub-Delta (`<1 Hz`)** | `25.09 ± 9.72%` (`med 27.00%`) | `-0.0688` (`7.28e-12`) | `-0.1984` | **`-0.0987 ± 0.0379`** (`3.64e-12`) | `-0.3124 ± 0.0781` (`3.64e-12`) |
| **Delta (`1–4 Hz`)** | **`5.37 ± 6.12%`** (`med 6.58%`) | **`-0.1628`** (`3.64e-12`) | `-0.4517` | **`-0.0776 ± 0.0378`** (`3.64e-12`) | `-0.2635 ± 0.0845` (`3.64e-12`) |
| **Theta (`4–8 Hz`)** | `8.92 ± 4.25%` (`med 8.31%`) | `-0.0043` (`2.32e-07`) | `-0.0125` | `-0.0015 ± 0.0024` (`5.50e-05`) | `-0.0051 ± 0.0092` (`5.76e-06`) |
| **Alpha (`8–13 Hz`)** | **`19.04 ± 9.12%`** (`med 17.36%`) | `-0.0060` (`7.53e-10`) | `-0.0197` | `-0.0058 ± 0.0068` (`2.55e-10`) | `-0.0197 ± 0.0213` (`3.20e-10`) |
| **Beta (`13–30 Hz`)** | **`19.59 ± 6.29%`** (`med 20.73%`) | `-0.0012` (`7.35e-05`) | `-0.0047` | `-0.0013 ± 0.0021` (`8.54e-07`) | `-0.0057 ± 0.0065` (`1.81e-08`) |
| **Gamma (`30–40 Hz`)** | `7.17 ± 3.74%` (`med 6.47%`) | `+0.0001` (`9.15e-01`) | `+0.0001` | `-0.0000 ± 0.0002` (`6.54e-01`) | `-0.0000 ± 0.0008` (`4.51e-01`) |

- **Key Proof against `1/f` & Filter-Ringing Critiques**: Removing `19.59%` of total signal variance in `Beta` or `19.04%` in `Alpha` degrades `ROC-AUC` by `< 0.006`, whereas removing only **`5.37%`** of variance in `Delta (1–4 Hz)` drops `ROC-AUC` by `-0.1628`, and scrambling **phase only** in `Delta` (zero variance/spectrum change, zero IIR ringing) drops `ROC-AUC` by `-0.0776` (`PR -0.2635`, `p = 3.64e-12`).

#### (d) Addendum Rule 2 — A2 Anterior-Shift vs. EOG Control (`N = 39` LOSO, Zero Retraining)
Computed from [rq3_distractor_a2_loso.json](file:///d:/EEG-mini-project/results/metrics/dl2/rq3_distractor_a2_loso.json), [xai_loso_distractor_cache.npz](file:///d:/EEG-mini-project/results/metrics/dl2/xai_loso_distractor_cache.npz), and [xai_loso_cache.npz](file:///d:/EEG-mini-project/results/metrics/dl2/xai_loso_cache.npz) (zero-baseline `|IG|`).

| Metric | `Distractor CR vs Freq` (Mean ± SD / Med [IQR]) | `Target vs Freq` (Mean ± SD / Med [IQR]) | Paired Wilcoxon `p` | `r_rb` |
| :--- | :---: | :---: | ---: | ---: |
| **Grand Peak Latency (`[0, 800] ms`)** | `516.0 ms` | `500.0 ms` | — | — |
| **Per-Subject Peak Latency (`ms`)** | `477.3 ± 81.3` / `512.0 [374.0–536.0]` | `488.8 ± 55.6` / `500.0 [478.0–520.0]` | `5.62e-01` | `+0.108` |
| **`EOG_ROI` Density (`300–600 ms`)** | **`0.0099 ± 0.0034`** / `0.0099 [0.0075–0.0111]` | `0.0115 ± 0.0042` / `0.0111 [0.0091–0.0135]` | **`4.29e-03`** | `-0.515` |
| **`P3a_Frontal` Density (`300–600 ms`)** | `0.0126 ± 0.0030` / `0.0125 [0.0105–0.0147]` | `0.0139 ± 0.0035` / `0.0138 [0.0116–0.0164]` | `3.86e-02` | `-0.379` |
| **`P300_Parietal` Density (`300–600 ms`)** | `0.0105 ± 0.0032` / `0.0106 [0.0083–0.0125]` | `0.0149 ± 0.0045` / `0.0143 [0.0112–0.0183]` | **`1.36e-08`** | `-0.913` |
| **`P3a_Frontal / EOG_ROI` Ratio (`300–600 ms`)** | **`1.3412 ± 0.3034`** / `1.3257 [1.1647–1.5175]` | `1.2760 ± 0.2725` / `1.2614 [1.1634–1.4259]` | **`1.21e-02`** | **`+0.456`** |
| **`EOG / Non-EOG` Ratio (`300–600 ms`)** | `1.1819 ± 0.2882` / `1.1241 [0.9951–1.2818]` | `1.0536 ± 0.2567` / `1.0401 [0.9156–1.1237]` | `1.59e-05` | `+0.744` |
| **`EOG_ROI` Density (Full `[-200, 800] ms`)** | **`0.0052 ± 0.0017`** / `0.0050 [0.0041–0.0061]` | `0.0061 ± 0.0019` / `0.0062 [0.0050–0.0070]` | **`6.29e-04`** | `-0.608` |
| **`P3a_Frontal / EOG_ROI` Ratio (Full)** | **`1.3851 ± 0.2907`** / `1.3662 [1.2153–1.6161]` | `1.3146 ± 0.2405` / `1.3121 [1.2439–1.4645]` | **`7.49e-03`** | **`+0.485`** |

- **Interpretation**: Absolute `EOG_ROI` attribution density **decreases** in Distractor vs Target (`0.0099 < 0.0115`, `p = 4.29e-03`), while `P3a_Frontal / EOG_ROI` **increases** (`1.3412 > 1.2760`, `p = 1.21e-02`), directly ruling out residual prefrontal eye-blink contamination as the driver of the anterior P3a shift. The higher `EOG / Non-EOG` ratio (`1.182` vs `1.054`) reflects the steep posterior `P300_Parietal` drop in Distractor (`0.0149 -> 0.0105`, `p = 1.36e-08`) lowering the `Non-EOG` denominator rather than an EOG increase.

---

## 4. Explicit Limitations & Remaining Risks
1. **Experimental Sequence & Pre-Stimulus CNV Asymmetry (`Check 1 & 2 = FAIL / NEEDS FIX`)**: Because the oddball paradigm strictly enforces `P(Target|Target) = 0` and `P(Distractor|Target) = 0`, Target trials always have `TTI_target >= 2` (`7.47` vs `5.74` trials) and show a genuine `-0.87 to -1.33 µV` (`10.8%–16.5%` of `Pz` P300 peak) pre-stimulus negativity relative to Frequent trials. While Checks 3 and 4 prove `P300-ATCNet` does not rely on carryover or `[-200, 0) ms` alone (`ROC ≈ 0.50–0.52`), any classical ERP amplitude analysis on `X_clean.npy` inherits this baseline-shift offset.
2. **Slow Sub-Delta (`<1 Hz`) Phase Dependence (`B5c`)**: Scrambling the single sub-1 Hz FFT bin (`0.996 Hz`) drops `ROC-AUC` by `-0.0987` (`p = 3.64e-12`), showing the model uses the phase-locked slow P300 envelope (`0.5–4 Hz`) rather than solely `>1 Hz` oscillations.
3. **Cross-Subject Calibration Shift (`B4`)**: Even when tuning thresholds directly for `F1` on validation subjects (`Val-F1 = 0.8220`), `44.5%` (`+0.0423`) of the gap to `Oracle-F1` (`0.8643`) stems from inter-subject probability miscalibration (uncalibrated LOSO logits under a fixed `tau*`).
4. **Finite-Sample Permutation Variance in Single Small-N LOSO Folds (`B2`)**: While CS5 collapses cleanly to `ROC = 0.4959 ± 0.0127` and 4/5 LOSO folds stay in `0.459–0.527`, `sub-07` (`273` trials, `36` positives) reached `0.6450` under random within-subject label permutation due to finite-sample variance on a small test fold.
5. **CPU `float64` vs GPU `float32` 1-ULP Threshold Sensitivity (`B1`)**: Two validation folds (`sub-06`, `sub-29`) exhibit a `1.2e-6` quantile shift in `find_optimal_threshold` between GPU-resident `float32` scaling (`0.0` diff) and CPU `float64` `ChannelStandardScaler.transform()`.
