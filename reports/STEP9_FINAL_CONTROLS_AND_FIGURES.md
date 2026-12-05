# STEP 9 — Final Controls (`baseline=None` CS5 & Clean `shared_branch` CS5) + Paper Figures (`fig7`, `fig8`)

**Read-Only Verification:** All original raw files (`data/raw/`), processed clean arrays (`data/processed/X_clean.npy`, `metadata.csv`, `splits.json`), existing checkpoints (`results/checkpoints/dl2/dl2_loso_p300_atcnet/`, `dl2_cs5_p300_atcnet_clean/`), and Figures `fig1`–`fig6` remained strictly untouched.
- **Scripts:** [run_final_controls_cs5.py](file:///d:/EEG-mini-project/scripts/run_final_controls_cs5.py), [generate_figures_rq3_defense.py](file:///d:/EEG-mini-project/scripts/generate_figures_rq3_defense.py)
- **Control Tensor & JSONs:** [X_clean_no_baseline.npy](file:///d:/EEG-mini-project/data/processed/cnv_control/X_clean_no_baseline.npy), [cnv_baseline_none_cs5.json](file:///d:/EEG-mini-project/results/metrics/dl2/defense_toolkit/cnv_baseline_none_cs5.json), [ablation_cs5_clean.json](file:///d:/EEG-mini-project/results/metrics/dl2/defense_toolkit/ablation_cs5_clean.json)
- **Paper Figures (300 DPI PNG + PDF):** [fig7_rq3_distractor_control.png](file:///d:/EEG-mini-project/results/figures/paper/fig7_rq3_distractor_control.png) ([PDF](file:///d:/EEG-mini-project/results/figures/paper/fig7_rq3_distractor_control.pdf)), [fig8_defense_proof_toolkit.png](file:///d:/EEG-mini-project/results/figures/paper/fig8_defense_proof_toolkit.png) ([PDF](file:///d:/EEG-mini-project/results/figures/paper/fig8_defense_proof_toolkit.pdf))

---

## 1. Step 1 — CNV Decisive Control: `baseline=None` CS5 (`N = 39`, 5 Folds)

### 1.1 Exact Reconstruction & Parity Gate (`X_clean_no_baseline.npy`)
- **Tensor:** `data/processed/cnv_control/X_clean_no_baseline.npy` — shape `(20886, 127, 251)`, dtype `float32`, matching the exact `20,886` `trial_uid`s in `data/processed/metadata.csv` 1-to-1 via deterministic V2.5 continuous preprocessing (`FastICA random_state=42`, `baseline=None`).
- **Parity Gate (`baseline=(-0.2, 0.0)` over `51` samples `[:51]` inclusive of `t=0.0 ms`):**
  - `sub-01`: `max_abs_diff = 7.08e-06 µV` (`allclose = True`)
  - `sub-16`: `max_abs_diff = 8.92e-06 µV` (`allclose = True`)
  - `sub-38`: `max_abs_diff = 9.24e-06 µV` (`allclose = True`)
  - Cohort max across all 39 subjects: `1.21e-05 µV` (`PASS`).

### 1.2 Full-Window `baseline=None` vs Baselined CS5 & Carryover-Clean OOF

| Evaluation Condition (CS5, `P300-ATCNet` `attn_pool`, `shared=False`) | `ROC-AUC` | `PR-AUC` | `Balanced Acc` | `F1 (val_bacc)` | `F1 (val_f1)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`baseline=None` (5-Fold Mean ± SD)** | **`0.9744 ± 0.0153`** | **`0.9025 ± 0.0551`** | **`0.9214 ± 0.0274`** | `0.8021 ± 0.0664` | **`0.8171 ± 0.0696`** |
| **`baseline=(-0.2, 0.0)` Main CS5 (5-Fold Mean ± SD)** | `0.9680 ± 0.0165` | `0.8834 ± 0.0559` | `0.9121 ± 0.0256` | `0.7780 ± 0.0710` | — |
| **`baseline=None` (39-Sub OOF Mean ± SD / Med [IQR])** | `0.9794 ± 0.0230` (`0.9865 [0.9719–0.9948]`) | `0.9162 ± 0.0850` (`0.9498 [0.8777–0.9732]`) | `0.9208 ± 0.0629` (`0.9417 [0.9011–0.9629]`) | `0.8022 ± 0.0972` (`0.8075 [0.7219–0.8743]`) | `0.8121 ± 0.1146` (`0.8630 [0.7261–0.8986]`) |
| **`baseline=(-0.2, 0.0)` Main CS5 (39-Sub OOF Mean ± SD / Med)** | `0.9729 ± 0.0311` (`0.9862`) | `0.8969 ± 0.1024` (`0.9421`) | `0.9105 ± 0.0646` (`0.9309`) | `0.7773 ± 0.1116` (`0.8063`) | `0.7910 ± 0.1093` (`0.8024`) |
| **Paired Wilcoxon (`baseline=None` − Baselined, `N=39`)** | `Δ=+0.0065` (`p=2.02e-03`, `r_rb=+0.554`) | `Δ=+0.0193` (`p=2.89e-03`, `r_rb=+0.536`) | `Δ=+0.0102` (`p=5.62e-02`, `r_rb=+0.351`) | `Δ=+0.0249` (`p=1.31e-02`, `r_rb=+0.451`) | `Δ=+0.0211` (`p=2.22e-02`, `r_rb=+0.418`) |
| **`baseline=None` Carryover-Clean OOF (`prev_stim == Frequent`, `N=14,765`)** | **`0.9798 ± 0.0229`** (`p=0.443` NS vs Full) | `0.9374 ± 0.0701` | **`0.9205 ± 0.0630`** (`p=0.885` NS vs Full) | `0.8402 ± 0.0915` | `0.8378 ± 0.1110` |

- **Key Result:** Removing `baseline=(-0.2, 0.0)` subtraction does **not** degrade performance; instead, `baseline=None` slightly **improves** 39-subject OOF decoding (`+0.0065` ROC-AUC, `p = 2.02e-03`; `+0.0211` F1-`val_f1`, `p = 2.22e-02`) by avoiding noise injection from subtracting single-trial `[-200, 0] ms` means, and holds identically on the `prev_stim == Frequent` carryover-clean subset (`ROC = 0.9798`, `p = 0.443` NS).

### 1.3 Unbaselined vs Baselined `B3` Probe (`[-200, 0) ms` ONLY, CS5 5 Folds)

| Pre-Stimulus Probe (`[-200, 0) ms` ONLY, Chance `PR = 0.1365`) | `baseline=None` (`X_clean_no_baseline.npy`) `ROC / PR / bAcc` | `baseline=(-0.2, 0.0)` (`X_clean.npy`, Stage 2) `ROC / PR / bAcc` |
| :--- | :---: | :---: |
| **`P300-ATCNet` (`[:, :, 50:] = 0` post-scaling)** | `0.6738 ± 0.0186` / `0.2576 ± 0.0410` / `0.6260 ± 0.0145` | `0.5212 ± 0.0122` / `0.1436 ± 0.0056` / `0.5150 ± 0.0117` |
| **`LogReg` (`127` channel means, `C=0.1`)** | `0.6668 ± 0.0227` / `0.2453 ± 0.0287` / `0.6197 ± 0.0180` | — |
| **`LogReg` (`6,350` flattened features, `C=0.01`)** | `0.5974 ± 0.0244` / `0.1855 ± 0.0156` / `0.5700 ± 0.0179` | `0.4956 ± 0.0055` / `0.1354 ± 0.0035` / `0.4944 ± 0.0084` |

- **Scientific Contrast:** Unbaselined `[-200, 0) ms` alone carries moderate anticipatory CNV/carryover offset information (`ROC ≈ 0.674`), which `baseline=(-0.2, 0.0)` erases down to chance (`ROC = 0.521` / `0.496`). Yet full-window classification reaches `0.9744` (`baseline=None`) and `0.9680` (`baseline=(-0.2, 0.0)`), proving that `+0.30` ROC-AUC (`0.674 -> 0.974`) and `+0.64` PR-AUC (`0.258 -> 0.903`) come directly from genuine post-stimulus ERP/P300 neural activity (`0–800 ms`).

---

## 2. Step 2 — Clean, Confound-Free CS5 Ablation (`shared_branch=True` + `attn_pool`)

### 2.1 Unified CS5 Model Comparison (`39` Subjects, `20,886` Clean Trials, `epochs=80`, `seed=42`)

| Model / Variant | Source | Params | Mean Best Epoch | `ROC-AUC` (5-Fold Mean ± SD) | `PR-AUC` (5-Fold Mean ± SD) | `Balanced Acc` (5-Fold Mean ± SD) | `F1 (val_bacc)` (5-Fold Mean ± SD) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`EEGNet-v4`** | `git:8bab9f1` (`metrics_pilot_cs5_eegnet.json`) | `3,721` | `29.2` | `0.9593 ± 0.0202` | `0.8441 ± 0.0675` | `0.8947 ± 0.0294` | `0.7030 ± 0.1040` |
| **`P300-ATCNet` (`avg_pool`, `shared=False`)** | `git:8bab9f1` (`metrics_pilot_cs5_atcnet_avg.json`) | `49,650` | `26.2` | `0.9597 ± 0.0219` | `0.8636 ± 0.0550` | `0.8946 ± 0.0318` | `0.7300 ± 0.1083` |
| **`P300-ATCNet` (`last_step`, `shared=False`)** | `git:8bab9f1` (`metrics_pilot_cs5_atcnet_last.json`) | `49,650` | `29.8` | `0.9717 ± 0.0158` | `0.8933 ± 0.0591` | `0.9122 ± 0.0250` | `0.7613 ± 0.0952` |
| **`P300-ATCNet` (`attn_pool`, `shared=False`) [Pilot Ref]** | `git:8bab9f1` (`metrics_pilot_cs5_atcnet_attn.json`) | `49,716` | `16.6` | `0.9703 ± 0.0183` | `0.8896 ± 0.0600` | `0.9110 ± 0.0279` | `0.7835 ± 0.0797` |
| **`P300-ATCNet` (`attn_pool`, `shared=False`) [Main Step 5]** | `metrics_dl2_cs5_p300_atcnet_clean.json` | `49,716` | `26.8` | `0.9680 ± 0.0165` | `0.8834 ± 0.0559` | `0.9121 ± 0.0256` | `0.7780 ± 0.0710` |
| **`P300-ATCNet` (`attn_pool`, `shared=True`) [Clean Stage 3]** | `ablation_cs5_clean.json` | **`28,755`** | `27.4` | **`0.9674 ± 0.0159`** | **`0.8806 ± 0.0525`** | **`0.9030 ± 0.0210`** | **`0.7835 ± 0.0649`** |

- **Paired `N=39` OOF Comparison (`shared=True` `28,755` params vs Main Step 5 `shared=False` `49,716` params; `-42.16%` params):**
  - `ROC-AUC`: `0.9712 ± 0.0323` (`med 0.9846 [0.9642–0.9918]`) vs `0.9729 ± 0.0311` (`Δ = -0.0017`, `p = 0.241` NS, `r_rb = -0.218`)
  - `PR-AUC`: `0.8923 ± 0.0989` (`med 0.9241 [0.8499–0.9578]`) vs `0.8969 ± 0.1024` (`Δ = -0.0047`, `p = 0.064` NS, `r_rb = -0.341`)
  - `Balanced Acc`: `0.9026 ± 0.0641` (`med 0.9239`) vs `0.9105 ± 0.0646` (`Δ = -0.0079`, `p = 0.0241`, `r_rb = -0.420`)
  - `F1 (val_bacc)`: `0.7827 ± 0.0957` (`med 0.8075`) vs `0.7773 ± 0.1116` (`Δ = +0.0055`, `p = 0.913` NS, `r_rb = +0.020`)
  - `F1 (val_f1)`: `0.7863 ± 0.1268` (`med 0.8174`) vs `0.7910 ± 0.1093` (`Δ = -0.0047`, `p = 0.907` NS, `r_rb = -0.023`; 5-fold `F1-val_f1 = 0.7986 ± 0.0495`)

---

## 3. Step 3 — Paper Figures Generated (300 DPI PNG + Vector PDF)
1. **`fig7_rq3_distractor_control.{png,pdf}`** (4 panels):
   - **A:** A1 zero-shot `P(Target | Trial)` hierarchy (`Frequent CR 0.057`, `Distractor CR 0.543`, `Target Hit 0.872`, `p = 3.6e-12`, zero-shot `ROC = 0.888`, `PR = 0.655`).
   - **B:** A2 full-window LOSO decoding (`Target vs Freq` vs `Distractor CR vs Freq`) + Inhibited-LRP check (`FA < 10% PR = 0.805` vs `FA >= 10% PR = 0.679`, Mann-Whitney `p = 0.0479`).
   - **C:** 127-ch `colin27_1005` topomap shift (`300–600 ms`, normalized `|IG|`) with `P3a Frontal`, `P300 Parietal`, `Left Motor`, and `EOG ROI` markers highlighted.
   - **D:** Decisive zero-baseline XAI dissociation (`Motor Laterality +0.20 -> +0.02`, `p = 2.5e-11`, NS vs `0` `p = 0.3154`; `P300/Left Motor 0.91 -> 1.45`; `P3a/P300 0.97 -> 1.25`; `P3a/EOG 1.28 -> 1.34`).
2. **`fig8_defense_proof_toolkit.{png,pdf}`** (4 panels):
   - **A:** Negative controls & CNV sensitivity (`Main LOSO`, `Carryover Clean`, `baseline=None CS5` vs `B3 Pre-Stim ATCNet/LogReg` and `B2 Label Perm CS5`).
   - **B:** LOSO F1 gap decomposition (`Val-bAcc 0.7692 -> Val-F1 0.8220` [+55.5%] `-> Oracle-F1 0.8643` [+44.5%]).
   - **C:** Deletion faithfulness curve (`k = 0–30%`, `Top-IG` `0.981 -> 0.711` vs `Random` `0.976`, `p = 0.0020`) + Adebayo randomization callout (`ρ = 0.079`, `P300/Base 10.61 -> 1.16`).
   - **D:** Spectral control (`Bandstop` vs 100%-variance-preserving `FFT Phase Scramble`, annotated with `% Var Removed`: `Delta 5.4%` vs `Alpha 19.0%` & `Beta 19.6%`).
