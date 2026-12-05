# STEP 9B — Surgical Disentanglement of Pre-Stimulus `0.6738` (Tanner `0.5 Hz` Ringing vs. Carryover vs. CNV) + Post-Stimulus-Only `baseline=None` CS5

**Read-Only Verification:** All raw datasets (`data/raw/`), original tensors (`data/processed/X_clean.npy`, `data/processed/cnv_control/X_clean_no_baseline.npy`), `metadata.csv`, `splits.json`, existing checkpoints, `cnv_baseline_none_cs5.json`, and `fig1`–`fig8` remained strictly untouched.
- **Script:** [run_cnv_tanner_disentanglement.py](file:///d:/EEG-mini-project/scripts/run_cnv_tanner_disentanglement.py)
- **JSON Output:** [cnv_tanner_disentanglement.json](file:///d:/EEG-mini-project/results/metrics/dl2/defense_toolkit/cnv_tanner_disentanglement.json)

---

## 1. Test 1 — Carryover & Spatial Decomposition of Unbaselined `B3` (`[-200, 0) ms`, All 39 Subjects)

### 1.1 Carryover-Controlled Unbaselined `B3` Decoding (CS5, 5 Folds)
| Model & Condition (`[-200, 0) ms`, `X_clean_no_baseline.npy`) | `N` Trials (Random `PR`) | `ROC-AUC` (Mean ± SD) | `PR-AUC` (Mean ± SD) | `Balanced Acc` (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: |
| **`LogReg` (`127` ch means) — (1a) All Trials** | `20,886` (`0.1365`) | `0.6668 ± 0.0227` | `0.2453 ± 0.0287` | `0.6197 ± 0.0180` |
| **`LogReg` (`127` ch means) — (1b) Eval-Only `prev_stim == Frequent`** | `14,765` (`0.1909`) | `0.6713 ± 0.0221` | `0.3282 ± 0.0332` | `0.6231 ± 0.0167` |
| **`LogReg` (`127` ch means) — (1c) Train+Eval `prev_stim == Frequent`** | `14,765` (`0.1909`) | `0.6731 ± 0.0203` | `0.3283 ± 0.0313` | `0.6282 ± 0.0199` |
| **`P300-ATCNet` (`[:, :, 50:] = 0`) — (1c) Train+Eval `prev_stim == Frequent`** | `14,765` (`0.1909`) | **`0.6746 ± 0.0202`** | `0.3428 ± 0.0464` | `0.6246 ± 0.0163` |

- **Finding:** Removing all `32.55%` post-deviant Frequent trials (`prev_stim == Frequent`) does **not** attenuate the unbaselined `[-200, 0) ms` signal (`0.6668 -> 0.6731` LogReg; `0.6738 -> 0.6746` ATCNet), ruling out stimulus-sequence carryover as the primary driver of the `0.67` pre-stimulus AUC.

### 1.2 Spatial Fingerprint of Unbaselined `[-200, 0) ms` `Target Hit − Frequent CR` (`N = 39`)
- **Key Midline/Motor Electrodes (`All Trials` vs `prev_stim == Frequent`):**
  - `Pz`: **`-1.253 ± 0.822 µV`** (`p = 6.91e-11`) | `prev_stim == Frequent`: **`-1.315 ± 0.836 µV`** (`p = 9.09e-11`)
  - `CPz`: **`-1.191 ± 0.719 µV`** (`p = 1.82e-11`) | `prev_stim == Frequent`: **`-1.164 ± 0.666 µV`** (`p = 3.64e-12`)
  - `Cz`: `-0.713 ± 0.688 µV` (`p = 1.64e-07`) | `prev_stim == Frequent`: `-0.580 ± 0.652 µV` (`p = 9.47e-07`)
  - `C4`: `-0.533 ± 0.526 µV` (`p = 2.32e-07`) | `prev_stim == Frequent`: `-0.514 ± 0.507 µV` (`p = 2.07e-07`)
  - `Fz`: `+0.170 ± 0.685 µV` (`p = 0.167` NS) | `prev_stim == Frequent`: `+0.294 ± 0.701 µV` (`p = 0.0258`)
  - `C3`: `-0.126 ± 0.541 µV` (`p = 0.131` NS) | `prev_stim == Frequent`: `-0.090 ± 0.545 µV` (`p = 0.302` NS)
- **Top-10 Channels by `|Target − Frequent|` (`All Trials` / `prev_stim == Frequent`):**
  1. `Pz` (`-1.253` / `-1.315 µV`), 2. `CPz` (`-1.191` / `-1.164`), 3. `CPP2h` (`-1.154` / `-1.150`), 4. `CPP1h` (`-1.087` / `-1.108`), 5. `CP2` (`-1.054` / `-1.025`), 6. `CCP2h` (`-1.046`, all) / `PPO1h` (`-1.098`, `prev_freq`), 7. `P10` (`+1.026` / `+1.041`), 8. `TPP10h` (`+1.003`, all) / `P1` (`-1.067`, `prev_freq`), 9. `PPO1h` (`-1.003`, all) / `P2` (`-1.039`, `prev_freq`), 10. `P2` (`-0.997`, all) / `PPO2h` (`-1.033`, `prev_freq`).
- **Spatial Diagnosis:** The pre-stimulus `[-200, 0) ms` effect peaks strictly over **centro-parietal `Pz/CPz`** (with lateral mastoid/temporal polarity inversion at `P10/TPP10h` under Average Reference), NOT frontal `Fz` (`p = 0.167` NS) — matching the exact inverted-polarity spatial mirror of the post-stimulus parietal P3b (Tanner et al., 2015 high-pass ringing).

---

## 2. Test 2 — Tanner et al. (2015) `3 × 2` Causal vs. Zero-Phase & `0.1 Hz` Disentanglement (10 Deterministic Subjects)

- **Strict Causality Impulse Gate (`50 Hz` causal IIR notch `Q=30` + `0.5–40 Hz` 4th-order Butterworth `sosfilt`, `zi = sosfilt_zi * x[0]`):**
  - Synthetic impulse at `t = +480 ms` (`idx = 170`): `max_abs(t < +480 ms) = 0.0`, `max_abs([-200, 0) ms) = 0.0`, `max_abs(t >= +480 ms) = 0.3397`, constant-DC startup leak `= 4.16e-20` (**`PASS`**).
  - Identical `FastICA` unmixing matrix & EOG ICs applied per subject across all 3 branches; Branch A (`0.5 Hz zero`) verified against `X_clean_no_baseline.npy` (`< 1e-3 µV`).

| Filter Branch × Trial Subset (`N = 10` subjects) | `Pz` `[-200, 0)` `T − F` (`µV`, `p`) | `% of `Pz` P300 Peak` | `Cz` `[-200, 0)` `T − F` (`µV`, `p`) | `Fz` `[-200, 0)` `T − F` (`µV`, `p`) | `GroupKFold(5)` Pre-Stim `LogReg` `ROC-AUC` | `GroupKFold(5)` `PR-AUC` (`Rand`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.5 Hz zero` × All Trials (`N=5,500`)** | `-1.324 ± 0.972` (`0.0059`) | `19.7%` | `-0.864 ± 0.548` (`0.0039`) | `+0.073 ± 0.713` (`0.7695`) | **`0.6299 ± 0.0615`** | `0.2166` (`0.1363`) |
| **`0.5 Hz zero` × `prev_stim == Frequent`** | `-1.370 ± 0.983` (`0.0059`) | `20.3%` | `-0.645 ± 0.626` (`0.0273`) | `+0.267 ± 0.684` (`0.3750`) | **`0.6357 ± 0.0681`** | `0.2947` (`0.1909`) |
| **`0.1 Hz zero` × All Trials** | `-0.553 ± 0.779` (`0.0488`) | `6.7%` | `-0.672 ± 0.727` (`0.0195`) | `-0.760 ± 1.282` (`0.1309`) | `0.5404 ± 0.0239` | `0.1609` (`0.1363`) |
| **`0.1 Hz zero` × `prev_stim == Frequent`** | `-0.295 ± 0.812` (`0.2754` NS) | `3.5%` | `-0.230 ± 0.666` (`0.3223` NS) | `-0.683 ± 1.211` (`0.1309` NS) | `0.5183 ± 0.0231` | `0.2078` (`0.1909`) |
| **`0.5 Hz causal` × All Trials** | `-0.182 ± 0.400` (`0.2324` NS) | `4.4%` | `-0.147 ± 0.340` (`0.2754` NS) | `+0.093 ± 0.417` (`0.5566` NS) | `0.5294 ± 0.0082` | `0.1487` (`0.1363`) |
| **`0.5 Hz causal` × `prev_stim == Frequent`** | **`+0.097 ± 0.349` (`0.3750` NS)** | `2.4%` | **`+0.040 ± 0.327` (`0.9219` NS)** | **`-0.052 ± 0.363` (`0.8457` NS)** | **`0.4892 ± 0.0067`** | **`0.1909`** (`0.1909`) |

- **Quantitative Attribution of the Unbaselined Pre-Stimulus `0.63–0.67` Signal:**
  1. **Tanner `0.5 Hz` Zero-Phase Backward Ringing (Dominant Cause):** Replacing `0.5 Hz zero-phase` with `0.5 Hz strictly causal` collapses the `Pz` pre-stimulus negativity by **`86.3%`** (`-1.324 -> -0.182 µV`, NS `p = 0.2324`) and eliminates **`77.4%`** of the excess pre-stimulus `ROC-AUC` above `0.50` (`0.6299 -> 0.5294`, `Δ = -0.1005`), confirming that zero-phase `0.5 Hz` filtering leaked post-stimulus P3b energy backward into `[-200, 0) ms`.
  2. **Sequence Carryover (Minor Residual):** Under both `0.1 Hz zero-phase` and `0.5 Hz causal`, removing post-deviant trials (`prev_stim == Frequent`) removes the remaining `~0.02–0.04` AUC above chance (`0.5404 -> 0.5183`; `0.5294 -> 0.4892`) and brings `Cz` recovery offset from `-0.672 µV` (`p = 0.0195`) down to `-0.230 µV` (`p = 0.3223` NS).
  3. **True Physiological CNV (Negligible Decodability):** Once both Tanner backward ringing and carryover are removed (`0.5 Hz causal` × `prev_stim == Frequent`), pre-stimulus `[-200, 0) ms` yields **exact random chance** (`ROC = 0.4892 ± 0.0067`, `PR = 0.1909` vs `0.1909` base rate; `Fz/Cz/Pz/CPz` all NS `p >= 0.375`).

---

## 3. Test 3 — Decisive Clean `baseline=None` CS5 Control (`[+4, +800] ms` Post-Stimulus ONLY, All 39 Subjects)

`P300-ATCNet` trained on `X_clean_no_baseline.npy` with `X[:, :, :51] = 0.0` applied **after** Train-only `ChannelStandardScaler` (0% baseline-subtraction offset AND 0% access to `[-200, 0] ms` Tanner ringing).

| CS5 Condition (`P300-ATCNet`, `N = 39` Subjects) | `ROC-AUC` | `PR-AUC` | `Balanced Acc` | `F1 (val_bacc)` | `F1 (val_f1)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`baseline=None` `[+4, +800] ms` Post-Stim Only (5-Fold)** | **`0.9744 ± 0.0160`** | **`0.9020 ± 0.0610`** | **`0.9190 ± 0.0228`** | `0.7807 ± 0.0920` | **`0.8155 ± 0.0664`** |
| **`baseline=None` `[+4, +800] ms` Post-Stim Only (39-Sub OOF / Med [IQR])** | `0.9790 ± 0.0264` (`0.9880 [0.9767–0.9939]`) | `0.9119 ± 0.1036` (`0.9559 [0.8821–0.9736]`) | `0.9186 ± 0.0530` (`0.9302 [0.8961–0.9540]`) | `0.7832 ± 0.1154` (`0.7783 [0.7254–0.8803]`) | `0.8087 ± 0.1272` (`0.8462 [0.7367–0.9108]`) |
| **`baseline=None` `[+4, +800] ms` Carryover-Clean OOF (`prev_stim == Freq`, `14,765`)** | **`0.9790 ± 0.0278`** (`p = 0.756` NS vs Full) | `0.9354 ± 0.0857` | **`0.9191 ± 0.0541`** (`p = 0.664` NS vs Full) | `0.8269 ± 0.1015` | `0.8331 ± 0.1224` |
| **`baseline=None` Unmasked `[-200, 800] ms` (39-Sub OOF / Med)** | `0.9794 ± 0.0230` (`0.9865`) | `0.9162 ± 0.0850` (`0.9498`) | `0.9208 ± 0.0629` (`0.9417`) | `0.8022 ± 0.0972` (`0.8075`) | `0.8121 ± 0.1146` (`0.8630`) |
| **Main Baselined `(-0.2, 0.0)` CS5 (39-Sub OOF / Med)** | `0.9729 ± 0.0311` (`0.9862`) | `0.8969 ± 0.1024` (`0.9421`) | `0.9105 ± 0.0646` (`0.9309`) | `0.7773 ± 0.1116` (`0.8063`) | `0.7910 ± 0.1093` (`0.8024`) |
| **Wilcoxon (`Post-Only` − `Unmasked nobase`, `N=39`)** | `Δ=-0.0004` (`p=0.704` NS) | `Δ=-0.0043` (`p=0.994` NS) | `Δ=-0.0021` (`p=0.146` NS) | `Δ=-0.0190` (`p=0.070` NS) | `Δ=-0.0034` (`p=0.852` NS) |
| **Wilcoxon (`Post-Only` − `Main Baselined`, `N=39`)** | **`Δ=+0.0061`** (`p=1.82e-03`, `r_rb=+0.559`) | **`Δ=+0.0150`** (`p=1.82e-02`, `r_rb=+0.431`) | `Δ=+0.0081` (`p=0.293` NS) | `Δ=+0.0060` (`p=0.491` NS) | `Δ=+0.0177` (`p=0.070` NS) |

- **Conclusion:** Even after removing **both** `baseline=(-0.2, 0.0)` subtraction and **100%** of the `[-200, 0] ms` pre-stimulus window (including `t=0` and all Tanner backward ringing in `[-200, 0] ms`), `P300-ATCNet` achieves **`ROC-AUC = 0.9790`** (`0.9744` 5-fold) on full and carryover-clean OOF trials — statistically indistinguishable from unmasked `baseline=None` (`p = 0.704`) and significantly higher than the main baselined CS5 model (`p = 1.82e-03`).
