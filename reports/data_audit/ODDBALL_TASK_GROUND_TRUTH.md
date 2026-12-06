# Visual Oddball Task — Ground-Truth Audit Report

> **Audit Mode**: Strict Read-Only (no files modified, created, or deleted; no training jobs run).  
> **Repository Root**: `d:/EEG-mini-project`  
> **Raw BIDS Root**: `d:/EEG-mini-project/data/raw/oddball_data`

---

## 1. Dataset & Cohort Overview

### 1.1 Dataset Source & Identity
- **Dataset Name**: *The Nencki-Symfonia EEG/ERP dataset* ([dataset_description.json](file:///d:/EEG-mini-project/data/raw/oddball_data/dataset_description.json#L1-L24))
- **DOI / Version**: `doi:10.18112/openneuro.ds004621.v1.0.4` (`BIDSVersion: 1.0.2`, `License: CC0`; GigaDB DOI `10.5524/100990`; paper: Dzianok et al., *GigaScience* 2022, 11:giac015) ([dataset_description.json](file:///d:/EEG-mini-project/data/raw/oddball_data/dataset_description.json#L2-L23), [README](file:///d:/EEG-mini-project/data/raw/oddball_data/README#L1-L21), [CHANGES](file:///d:/EEG-mini-project/data/raw/oddball_data/CHANGES#L1-L10))
- **Local Scope**: Only `task-oddball` is stored locally (`42/42` subjects, 5 files per subject directly under `sub-XX/`: `_channels.tsv`, `_eeg.eeg`, `_eeg.vhdr`, `_eeg.vmrk`, `_events.tsv`, plus 7 BIDS root metadata files). No `_electrodes.tsv` or `_coordsystem.json` files are present locally.

### 1.2 Raw vs. Final Clean Subjects
- **Total Raw Subjects**: **`42`** (`sub-01` through `sub-42`).
- **Excluded Subjects (`3`)**: **`sub-02`**, **`sub-14`**, **`sub-17`** — hardcoded in [pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L48) (`EXCLUDE_SUBJECTS = {"sub-02", "sub-14", "sub-17"}`) and [preprocessing_config.json](file:///d:/EEG-mini-project/data/processed/preprocessing_config.json#L5-L9).
  - **Empirical Reason** (matching Dzianok et al., 2022 Table 5 & [DATA_AUDIT_REPORT.md](file:///d:/EEG-mini-project/reports/DATA_AUDIT_REPORT.md#L159-L162)): Misunderstood task instructions and pressed the response button (`S  1`) for rare **Distractor** stimuli (`S  7`) at extreme false-alarm rates:
    - `sub-02`: `FA_Dist = 98.77%` (`80/81`), `Hit = 100.00%`, `FA_Freq = 3.21%`
    - `sub-14`: `FA_Dist = 97.53%` (`79/81`), `Hit = 100.00%`, `FA_Freq = 1.61%`
    - `sub-17`: `FA_Dist = 76.54%` (`62/81`), `Hit = 100.00%`, `FA_Freq = 2.01%`
- **Final Clean Subjects (`39`)**: Confirmed in [pipeline_status.json](file:///d:/EEG-mini-project/data/processed/pipeline_status.json#L77-L78), [preprocessing_qc_summary.csv](file:///d:/EEG-mini-project/data/processed/preprocessing_qc_summary.csv#L1-L40), and `metadata.csv`:  
  `sub-01, sub-03, sub-04, sub-05, sub-06, sub-07, sub-08, sub-09, sub-10, sub-11, sub-12, sub-13, sub-15, sub-16, sub-18, sub-19, sub-20, sub-21, sub-22, sub-23, sub-24, sub-25, sub-26, sub-27, sub-28, sub-29, sub-30, sub-31, sub-32, sub-33, sub-34, sub-35, sub-36, sub-37, sub-38, sub-39, sub-40, sub-41, sub-42`.

### 1.3 Participant Metadata ([participants.tsv](file:///d:/EEG-mini-project/data/raw/oddball_data/participants.tsv#L1-L43), [participants.json](file:///d:/EEG-mini-project/data/raw/oddball_data/participants.json))
- **Shape**: `42` rows × `90` columns.
- **Handedness**: **`Not found in repo`** — verified across all 90 column headers of `participants.tsv` and all keys/descriptions in `participants.json` (`0` matches for handedness/dominance/laterality).
- **Demographics & Pre-Session Columns** (columns 1–9):

| Cohort | N | Sex (`F` / `M`) | Age (years, Mean ± SD) | Age (Min / Med / Max) | Medication Use (`=1`) | Caffeine Uptake (`=1`) |
|---|---:|---:|---:|---:|---:|---:|
| **All Raw** | 42 | 22 F / 20 M | 24.62 ± 4.12 | 20 / 24.0 / 34 | 5 (`sub-01, 08, 22, 30, 31`) | 17 |
| **Clean Cohort** | 39 | 20 F / 19 M | 24.85 ± 4.16 | 20 / 24.0 / 34 | 5 | 15 |
| **Excluded (`sub-02, 14, 17`)** | 3 | 2 F / 1 M | 21.67 ± 2.08 | 20 / 21.0 / 24 | 0 | 2 |

- **Other Behavioral / Clinical / Questionnaire Columns**:
  - `medication type` (5 non-`n/a` entries: ethinylestradiolum/drospirenonum, levothyroxinum natricum ×2, fexofenadini hydrochloridum, aciclovirum).
  - `stress` (1–5 scale; Clean 39: mean `2.72`, range `1–5`), `rest` (1–5 scale; Clean 39: mean `3.44`, range `1–5`), `menstrual cycle` (cycle day for females, `n/a` for males).
  - **UMACL/UWIST Mood Adjective Checklist**: `31` columns (28 item scores + 3 subscales `TH`, `PE`, `PN`).
  - **ARSQ (Amsterdam Resting-State Questionnaire)**: `50` columns (`ARSQ_1`–`ARSQ_50`). Note two malformed list-string cells: `sub-04:ARSQ_4 = "[3,4]"` and `sub-12:ARSQ_10 = "[1,4]"`.

---

## 2. Recording & Hardware Specifications

Sources: [task-oddball_eeg.json](file:///d:/EEG-mini-project/data/raw/oddball_data/task-oddball_eeg.json#L1-L16), all 42 `*_channels.tsv` & `*_eeg.vhdr`, [channel_names.json](file:///d:/EEG-mini-project/data/processed/channel_names.json#L1-L129), [preprocessing_config.json](file:///d:/EEG-mini-project/data/processed/preprocessing_config.json#L25-L68).

- **Amplifier & Cap**: `Brain Products GmbH actiCHamp` amplifier with `Brain Products GmbH` 128-electrode cap.
- **Sampling Rate**:
  - **Original (raw `.vhdr` & `task-oddball_eeg.json`)**: **`1000.0 Hz`** (`SamplingInterval=1000` µs) uniformly across all `42/42` subjects.
  - **Downsampled (preprocessing)**: **`250.0 Hz`** ([pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L123), [L760–L765](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L760-L765)).
- **Channel Layout**:
  - **Total channels stored per subject**: **`127`** uniformly across `42/42` subjects.
  - **Channel types**: `127/127` are `EEG` (`µV`, encoded in `Latin-1` byte `0xb5` in `*_channels.tsv`); **`0` dedicated EOG, ECG, EMG, MISC, or STIM channels**.
  - **Why 127 vs. 128**: The 128th electrode (**`FCz`**) is the online hardware reference and is not recorded as a separate channel (nor restored during offline re-referencing).
  - **Montage & Aliases**: 4 raw names (`TP9 LEFT EAR`, `TP10 RIGHT EAR`, `O9`, `O10`) are renamed to `TP9`, `TP10`, `I1`, `I2` ([pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L50-L55)) and mapped to MNE `colin27_1005` (`on_missing="raise"`, `127/127` matched).
  - **Channel-order swaps in raw `.vhdr`**: `sub-13` (2 swapped), `sub-41` (2 swapped), `sub-42` (35 swapped) — all aligned to `CANONICAL_127_CHANNELS` ([pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L58-L72), [L721](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L721)).
- **Reference & Ground**:
  - **Online Hardware Reference**: `FCz` | **Ground**: `FPz` ([task-oddball_eeg.json](file:///d:/EEG-mini-project/data/raw/oddball_data/task-oddball_eeg.json#L7-L8)).
  - **Offline Re-reference**: Common `average` reference across the 127 EEG channels (`projection=False`) after bad-channel interpolation ([pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L135), [L788](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L788)).
- **Filters**:
  - **Online Hardware**: Lowpass `280 Hz`; `SoftwareFilters: "n/a"`; `PowerLineFrequency: 50 Hz` ([task-oddball_eeg.json](file:///d:/EEG-mini-project/data/raw/oddball_data/task-oddball_eeg.json#L9-L15)).
  - **Offline Preprocessing**: Zero-phase FIR Notch at `50.0 Hz` + Zero-phase FIR Bandpass `0.5–40.0 Hz` applied at `250 Hz` ([pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L769-L785)).

---

## 3. Exact Oddball Paradigm & Timing (Computed Empirically)

### 3.1 All Unique Event / Trigger Codes
Compiled across all `42` `*_events.tsv` files (`32,035` rows total) and all `42` `*_eeg.vmrk` files:

| Code (`event_type`) | `trial_type` in TSV | Total Count (42 subs) | Subjects Present | Definition ([task-oddball_events.json](file:///d:/EEG-mini-project/data/raw/oddball_data/task-oddball_events.json#L13-L20) / Code) |
|---|---|---:|---|---|
| `S  5` | `stimulus` | 21,018 | 42/42 | Standard / Frequent stimulus (`p`) |
| `S  6` | `stimulus` | 3,422 | 42/42 | Rare Target stimulus (`þ`) — press button |
| `S  7` | `stimulus` | 3,425 | 42/42 | Rare Deviant / Distractor stimulus (`Þ`) — inhibit |
| `S  1` | `response` | 3,872 | 42/42 | Button press response (JSON: `"Response: button no. 1"`, `eeg.json`: key `'2'` right middle finger) |
| `S 10` | `n/a` | 168 | 42/42 | Short fixed Break (`4` per subject) |
| `S 12` | `n/a` | 125 | 42/42 | JSON: `"Beginning of the run"` (empirically occurs mid-task between runs; `2–4` per subject) |
| `empty` | `n/a` | 2 | 2 (`sub-37, sub-38`) | Unexpected marker at `onset = 0.001 s` |
| `R 15`, `S 14`, `S 15` | `n/a` | 1 each | 1 (`sub-13`) | Unexpected technical markers at end of `sub-13` (`1346.74–1347.03 s`) |

- **Hidden `.vmrk`-only markers** (absent from `*_events.tsv`):
  - `New Segment` (`49` total across 42 subs), `Time 0` (`47` total), `Stimulus,boundary` (`7` total), empty `Stimulus,` (`3` total: `sub-13, sub-41, sub-42` at sample 1).
  - **5 subjects with mid-recording `New Segment` / `boundary` (>10 ms)**: `sub-15` (`680.701 / 681.901 s`), `sub-23` (`1051.704 / 1061.341 s`), `sub-24` (`638.474 / 668.841 s`), `sub-37` (`962.500 / 1040.741 s`), `sub-38` (`1178.725 / 1179.901 s`).

### 3.2 Stimulus & Response Counts per Subject

| Event | All 42 Subjects: Min / Med / Mean / Max (Total) | Clean 39 Subjects: Min / Med / Mean / Max (Total) |
|---|---|---|
| **Frequent (`S  5`)** | 497 / 498.0 / 500.43 / 583 (**21,018**) | 497 / 498.0 / 500.62 / 583 (**19,524**) |
| **Target (`S  6`)** | 81 / 81.0 / 81.48 / 96 (**3,422**) | 81 / 81.0 / 81.51 / 96 (**3,179**) |
| **Distractor (`S  7`)** | 81 / 81.0 / 81.55 / 96 (**3,425**) | 81 / 81.0 / 81.59 / 96 (**3,182**) |
| **Response (`S  1`)** | 69 / 85.0 / 92.19 / 181 (**3,872**) | 69 / 85.0 / 86.41 / 107 (**3,370**) |
| **Break (`S 10`)** | 4 / 4.0 / 4.00 / 4 (**168**) | 4 / 4.0 / 4.00 / 4 (**156**) |
| **Run marker (`S 12`)** | 2 / 3.0 / 2.98 / 4 (**125**) | 2 / 3.0 / 2.97 / 4 (**116**) |

*(Non-660 stimulus subjects: `sub-23` = 692, `sub-24` = 659, `sub-37` = 659, `sub-38` = 775; all other 38 subjects = 660: `498` S5 + `81` S6 + `81` S7 = `75.45% / 12.27% / 12.27%`.)*

### 3.3 Empirical Timing Statistics
- **Stimulus Duration**: **`duration` column is 100% `n/a`** across all `32,035` rows of all 42 `*_events.tsv` files. Only [task-oddball_eeg.json](file:///d:/EEG-mini-project/data/raw/oddball_data/task-oddball_eeg.json#L3) states `"Each stimulus was presented for 200 ms with an 1200-1600 ms ISI"`.
- **Within-Block SOA (Stimulus Onset Asynchrony, excluding `S 10`, `S 12`, and `.vmrk` boundaries)**:
  - **All 42 subs** (`n = 27,527` intervals): `min = 1432.0 ms`, `p5 = 1433.0 ms`, `Q1 = 1533.0 ms`, **`median = 1633.0 ms`**, `mean = 1639.67 ms` (`SD = 202.31 ms`), `Q3 = 1734.0 ms`, `p99 = 1834.0 ms`, `max = 5833.0 ms`.
  - **Clean 39 subs** (`n = 25,571` intervals): identical quantiles (`min = 1432.0`, `Q1 = 1533.0`, `med = 1633.0`, `mean = 1639.65`, `Q3 = 1734.0`, `max = 5833.0 ms`).
  - **Distribution**: Nearly uniform across `1433–1833 ms` (`[1400,1500): 6,119`, `[1500,1600): 6,061`, `[1600,1700): 6,095`, `[1700,1800): 6,102`, `[1800,1900): 3,109`) — i.e., `200 ms stim + 1200–1600 ms ISI + ~33 ms (2 frames @ 60 Hz) overhead`.
  - **Unmarked pause in Run 4**: `41` within-block intervals fall at `5.4–5.8 s` (specifically after stimulus `#556` in 39/42 subjects, `#555` in 2 subjects), with no event marker logged.
- **Breaks & Block Structure**:
  - **`S 10` (Short Fixed Breaks)**: Exactly **`4` per subject** across all 42/42 subjects.
    - **Breaks 1, 2, 3**: **Fixed `15.016 s`** (`S 10 → next_stim`: `min = 15.016 s`, `med = 15.016 s`, `max = 15.033 s`; `0` breaks `>16 s`).
    - **Break 4**: **Fixed `19.016 s`** in `40/42` subjects (`min = 15.016 s`, `med = 19.016 s`, `max = 19.017 s`; `15.016 s` in 2 subjects).
    - Full stimulus-to-stimulus gap across `S 10` (`n = 168`): `min = 16.449 s`, `med = 16.700 s`, `mean = 17.590 s`, `max = 20.849 s`.
  - **`S 12` (Longer Inter-Run Breaks, partially self-paced)**: Occurs `3` times in `37/42` subjects (`2` times in 3 subs, `4` times in 2 subs), placed after stimuli `168`, `336`, and `504`.
    - `last_stim → S 12` (`n = 123`): fixed ~`33.7 s` (`min = 33.445 s`, `med = 33.688 s`, `max = 33.958 s`).
    - `S 12 → next_stim` (`n = 123`): **variable / self-paced** (`min = 10.034 s`, `Q1 = 10.888 s`, `med = 11.366 s`, `mean = 12.010 s`, `Q3 = 12.380 s`, `max = 18.602 s`).
    - Total gap across `S 12`: `43.598–52.315 s` (`med = 45.098 s`).
  - **Block Lengths & Class Ratios** (computed on the `37` standard 660-stimulus non-boundary subjects):
    - **4 Runs (split by `S 12`)**:
      - Runs 1, 2, 3: **`168` stimuli each** (`112 + S 10 + 56`), exact class ratio **`75.00%` Frequent / `12.50%` Target / `12.50%` Distractor** (`126 / 21 / 21`).
      - Run 4: **`156` stimuli** (`52 + ~5.7s unmarked pause + 52 + S 10 + 52`), class ratio shifts slightly to **`76.92%` Frequent / `11.54%` Target / `11.54%` Distractor** (`120 / 18 / 18`).
- **Total Recording Duration per Subject (minutes)**:
  - **Full `.vhdr` file duration**:
    - All 42: `min = 21.95` (`sub-19`), `median = 22.42`, `mean = 22.80` (`SD = 1.16`), `max = 28.25` (`sub-08`, tail after task).
    - Clean 39: `min = 21.95` (`sub-19`), `median = 22.43`, `mean = 22.84` (`SD = 1.20`), `max = 28.25` (`sub-08`).
  - **Active task span (`first_stim → last_stim`)**:
    - All 42: `min = 21.05`, `median = 21.28`, `mean = 21.41`, `max = 24.47` (`sub-38`).
    - Clean 39: `min = 21.05`, `median = 21.28`, `mean = 21.42`, `max = 24.47`.

---

## 4. Behavioral Performance & Reaction Time (RT)

### 4.1 Exact Stimulus–Response Pairing Formula
Implemented in `extract_behaviorally_clean_events()` ([pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L326-L437)) and mirrored for Distractor CR in `extract_all_behavioral_events()` ([extract_distractor_cr.py](file:///d:/EEG-mini-project/scripts/extract_distractor_cr.py#L74-L180)):
1. Merge `*_events.tsv` rows with mid-recording `.vmrk` boundaries (`__BOUNDARY__`, priority `0` alongside `S 10`, `S 12`), sorted by `(onset, priority)`.
2. For each stimulus `i` in `{'S  5', 'S  6', 'S  7'}`, scan forward up to the next stimulus `stim_idx[k + 1]`, breaking immediately upon any `{'S 10', 'S 12', '__BOUNDARY__'}`.
3. Collect all `S  1` responses with `rt_sec = round(t_j - t_stim, 6) >= 0.0`.
4. Rules (`rt_min = 0.100 s`, `rt_max = 1.500 s`):
   - **Frequent CR (`S  5`, label `0`)**: `not any(r <= 1.500 for r in resps)`.
   - **Target Hit (`S  6`, label `1`)**: `bool(resps) and (0.100 <= resps[0] <= 1.500)`; `rt_ms = round(resps[0] * 1000.0, 3)`.
   - **Distractor CR (`S  7`, label `3` in RQ3 script)**: `not any(r <= 1.500 for r in resps)`.

### 4.2 Hit, Miss, and False-Alarm Rates

| Metric | All 42 Subjects | Clean 39 Subjects |
|---|---:|---:|
| **Target (`S  6`) Hit Rate** | `3,245 / 3,422` (**94.83%**) | `3,002 / 3,179` (**94.43%**) |
| **Target (`S  6`) Miss Rate** | `177 / 3,422` (**5.17%**) | `177 / 3,179` (**5.57%**) |
| — Breakdown: No response / Late (`>1500 ms`) / Anticipation (`<100 ms`) | `177 / 0 / 0` | `177 / 0 / 0` |
| **Frequent (`S  5`) False-Alarm Rate** | `83 / 21,018` (**0.39%**) | `49 / 19,524` (**0.25%**) |
| **Distractor (`S  7`) False-Alarm Rate** | `527 / 3,425` (**15.39%**) | `306 / 3,182` (**9.62%**) |

### 4.3 Target Reaction Time (RT) Distribution

| RT Statistic (ms) | Raw Behavioral Clean 39 (`n = 3,002`) | Post-ICA Clean 39 ([metadata.csv](file:///d:/EEG-mini-project/data/processed/metadata.csv), `n = 2,850`) | Raw Behavioral All 42 (`n = 3,245`) |
|---|---:|---:|---:|
| **Min** | 310.0 | 310.0 | 208.0 |
| **Q1 (25th)** | 458.0 | 458.0 | 449.0 |
| **Median** | **525.0** | **525.0** | 518.0 |
| **Mean ± SD** | **540.55 ± 119.93** | **540.63** | 533.61 ± 120.61 |
| **Q3 (75th)** | 599.0 | 600.0 | 594.0 |
| **Max** | 1449.0 | 1449.0 | 1449.0 |
| **% inside `[300, 600] ms`** | **75.38%** (`[300, 600)`: `75.08%`) | **75.05%** (`[300, 600)`: `74.74%`) | **76.70%** |
| **% before `450 ms` (`< 450 ms`)** | **22.29%** (`<= 450 ms`: `22.75%`) | **22.49%** | **25.05%** (`<= 450 ms`: `25.49%`) |
| **% `> 550 ms` / `> 600 ms`** | 41.21% / 24.62% | — | 38.89% / 23.17% |

---

## 5. Preprocessing, Epoching & Class Counts

### 5.1 Step-by-Step Pipeline ([src/preprocessing/pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L669-L945))
1. **Load & Channel Validation** (`L682–L684`): `mne.io.read_raw_brainvision(..., preload=True)`; validate `*_channels.tsv` using `encoding="latin1"`.
2. **Boundary Normalization** (`L687`, `L283–L323`): Rename `.vmrk` `boundary` / `New Segment` (`onset > 0.01 s`) to `BAD boundary`.
3. **Task-Window Crop** (`L690–L703`): `raw.crop([first_stim - 5.0 s, last_stim + 5.0 s])` **before** filtering, bad-channel detection, or ICA (eliminates post-task saturation in `sub-08` and tail jump in `sub-35`).
4. **Channel Aliases, Montage & Canonical Order** (`L706–L721`): Rename 4 aliases (`TP9 LEFT EAR→TP9`, `TP10 RIGHT EAR→TP10`, `O9→I1`, `O10→I2`), apply `colin27_1005` (`on_missing="raise"`), reorder to `CANONICAL_127_CHANNELS`.
5. **Bad-Channel Detection & Spherical Spline Interpolation** (`L724–L735`, `L514–L558`): Per-subject on cropped 1000 Hz raw data **before** filtering/re-referencing: flat if `std < 1e-7 V` (`0.1 µV`); noisy if `0.6745 * (std - median) / MAD > 5.0`. Interpolated via `raw.interpolate_bads(reset_bads=True)`.
6. **Behavioral Event Extraction** (`L738–L757`): At `1000 Hz`; converts 1-based BIDS onset to 0-based MNE sample (`max(0, round(t_stim * 1000) - 1)`).
7. **Synchronized Resampling** (`L760–L765`): `raw.resample(250.0, events=events_1000hz)` (MNE FFT-based anti-aliasing resampling).
8. **Filtering** (`L768–L785`):
   - Notch: `raw.notch_filter(freqs=50.0, picks="eeg", method="fir", phase="zero")` (zero-phase, non-causal Hamming-windowed FIR; MNE auto filter length — not `filtfilt` IIR).
   - Bandpass: `raw.filter(l_freq=0.5, h_freq=40.0, picks="eeg", method="fir", phase="zero")` (zero-phase, non-causal Hamming-windowed FIR; MNE auto transition bandwidth/order).
9. **Re-referencing** (`L788–L789`): `raw.set_eeg_reference("average", projection=False)` across all 127 channels, then re-lock channel order.
10. **Ablation Branch (`X_no_ica_no_reject.npy`)** (`L800–L815`): Epoch before ICA with `reject=None`, `reject_by_annotation=True`.
11. **Per-Subject ICA** (`L820–L891`):
    - **Per-subject** (not pooled) `FastICA` (`n_components=min(25, rank)` → `25` for all 39 subs, `random_state=42`, `max_iter="auto"`), fit on a `1.0 Hz` high-pass copy (`raw_for_ica`) with `reject_by_annotation=True`.
    - **EOG-only rejection**: `ica.find_bads_eog(raw, ch_name=["Fp1", "Fp2"], threshold=3.0)` (1–3 ICs excluded per subject across the 39 subjects; `max_excluded_ics=4` is a warning-only check at `L872`). **No EMG/ECG ICA rejection criterion is implemented.**
    - Applied to the `0.5–40 Hz` `raw` (`ica.apply(raw)`).
12. **Epoching, Baseline & Rejection** (`L896–L914`):
    - Window: `tmin = -0.2 s`, `tmax = 0.8 s` at `250 Hz` → **`251` samples** (`1.0 s × 250 + 1`).
    - Baseline correction: **`(-0.2, 0.0) s`** (mean subtraction).
    - Artifact rejection: Peak-to-peak `reject=dict(eeg=150e-6)` (`150 µV`) + `reject_by_annotation=True`.

### 5.2 Final Post-Cleaning Trial Counts & Disk Status (39 Clean Subjects)
Verified directly on disk from `.npy` headers and `.csv` metadata:

| Artifact on Disk | Shape & Dtype | Frequent (`S  5`) | Target (`S  6`) | Distractor CR (`S  7`) | Total Epochs |
|---|---|---:|---:|---:|---:|
| [X_no_ica_no_reject.npy](file:///d:/EEG-mini-project/data/processed/X_no_ica_no_reject.npy) / [metadata_no_ica.csv](file:///d:/EEG-mini-project/data/processed/metadata_no_ica.csv) | `(22477, 127, 251)`, `float32` | 19,475 | 3,002 | 0 | **22,477** |
| [X_clean.npy](file:///d:/EEG-mini-project/data/processed/X_clean.npy) / [metadata.csv](file:///d:/EEG-mini-project/data/processed/metadata.csv) | `(20886, 127, 251)`, `float32` | **18,036** | **2,850** | 0 | **20,886** |
| [X_distractor_cr.npy](file:///d:/EEG-mini-project/data/processed/distractor_rq3/X_distractor_cr.npy) / [metadata_distractor_cr.csv](file:///d:/EEG-mini-project/data/processed/distractor_rq3/metadata_distractor_cr.csv) | `(2714, 127, 251)`, `float32` | 0 | 0 | **2,714** | **2,714** |

- **Distractor (`S  7`) Disk Status**:
  - Dropped during the main binary pipeline ([pipeline.py](file:///d:/EEG-mini-project/src/preprocessing/pipeline.py#L342)), so `X_clean.npy` and `sub-XX_clean-epo.fif` contain `0` Distractor epochs.
  - **HOWEVER, preprocessed, ICA-cleaned `Distractor_CR` epochs ARE ALREADY SAVED ON DISK** in [data/processed/distractor_rq3/](file:///d:/EEG-mini-project/data/processed/distractor_rq3/) (`X_distractor_cr.npy`, `metadata_distractor_cr.csv`, and 39 per-subject `sub-XX_dist.npz` files), extracted by [extract_distractor_cr.py](file:///d:/EEG-mini-project/scripts/extract_distractor_cr.py) on `2026-11-27 11:05:59` with a verified `0.0 µV` max-abs-diff parity gate against V2.5 `X_clean.npy` ([distractor_parity_gate.json](file:///d:/EEG-mini-project/data/processed/distractor_rq3/distractor_parity_gate.json#L1-L119)). Per-subject `Distractor_CR` counts: `min = 24`, `median = 73.0`, `mean = 69.59`, `max = 85` (`2,714` kept out of `2,876` behavioral CR; `306` Distractor FA excluded).

---

## 6. Discrepancy Check

1. **Stale Distractor-on-disk claim in `DATA_AUDIT_REPORT.md`**:
   - [DATA_AUDIT_REPORT.md](file:///d:/EEG-mini-project/reports/DATA_AUDIT_REPORT.md#L192) states that `Distractor CR` epochs *"chưa được lưu"* (not yet saved), whereas `data/processed/distractor_rq3/X_distractor_cr.npy` (`2,714` epochs) and 39 `sub-XX_dist.npz` files **are now present on disk** (timestamp `2026-11-27 11:05:59`).
2. **Response button label mismatch (`task-oddball_eeg.json` vs. `task-oddball_events.json`)**:
   - [task-oddball_eeg.json](file:///d:/EEG-mini-project/data/raw/oddball_data/task-oddball_eeg.json#L3) says participants press physical **key `'2'`** on the numeric keypad, while [task-oddball_events.json](file:///d:/EEG-mini-project/data/raw/oddball_data/task-oddball_events.json#L14) defines `"S  1"` as `"Response: button no. 1"`.
3. **Paradigm timing vs. `task-oddball_eeg.json` & `task-oddball_events.json`**:
   - `task-oddball_eeg.json` L3 claims `200 ms` stimulus + `1200–1600 ms` ISI (expected SOA `1400–1800 ms`), whereas empirical within-block SOA is **`1432–1834 ms`** (~`+33 ms` / 2-frame overhead) plus an **unmarked `5.4–5.8 s` pause** after stimulus `#556` in Run 4.
   - `duration` is `n/a` for 100% of rows in `*_events.tsv` (stimulus duration is not logged per trial).
   - `task-oddball_events.json` L19 labels `S 12` `"Beginning of the run"`, yet `S 12` never occurs before Run 1 — it occurs `3` times mid-task (between Runs 1–2, 2–3, and 3–4, after a ~`33.7 s` pre-marker gap and followed by a `10.0–18.6 s` self-paced delay).
   - Break 4 (`S 10` after stimulus `#608`) is **`19.016 s`** in `40/42` subjects rather than the `15.016 s` used in Breaks 1–3.
4. **Outdated `README.md` vs. actual V2.5 repository**:
   - [README.md](file:///d:/EEG-mini-project/README.md#L12) cites `sub-32` as an example subject that may be dropped for high impedance; in reality `sub-32` is **retained** with `0` interpolated channels and `0.35%` epoch drop (`575/577` kept).
   - [README.md](file:///d:/EEG-mini-project/README.md#L31) & [L89–L99](file:///d:/EEG-mini-project/README.md#L89-L99) reference `0.1–30 Hz` bandpass and notebooks `01_exploration.ipynb`–`05_deep_learning.ipynb`, whereas the actual pipeline uses **`0.5–40.0 Hz`** and `notebooks/` is empty (`.gitkeep` only).
5. **Minor RT `[300, 600] ms` percentage rounding difference (`75.25%` vs. `75.38%`)**:
   - [DATA_AUDIT_REPORT.md](file:///d:/EEG-mini-project/reports/DATA_AUDIT_REPORT.md#L205) reports `75.25%` (`audit_dataset.py` uses unrounded float64 `t_j - t_stim`, causing 4 trials at exact `600.0 ms` to evaluate as `600.0000000000227 > 600.0`), whereas using `pipeline.py`'s `round(t_j - t_stim, 6)` yields **`75.38%`** (`2,263 / 3,002`).
6. **`participants.tsv` vs. `participants.json` schema**:
   - `participants.json` documents `sex` levels as lowercase `m`/`f`, while `participants.tsv` stores uppercase `M`/`F`, and two ARSQ entries (`sub-04:ARSQ_4`, `sub-12:ARSQ_10`) contain non-scalar strings (`[3,4]`, `[1,4]`).
7. **Missing Information**:
   - **Handedness**: `Not found in repo`.
   - **Per-subject CapTrak electrode coordinates (`_electrodes.tsv` / `.bvct`)**: `Not found in repo`.
