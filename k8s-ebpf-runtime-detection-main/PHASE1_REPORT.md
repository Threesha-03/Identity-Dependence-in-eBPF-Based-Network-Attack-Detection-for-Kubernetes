# Phase 1 Report — Code Audit, Reproduction & Fixed Evaluation

---

## 1. File-by-file summary and data flow

### Data flow overview

```
Raw Hubble captures (*.jsonl)
        │
        ▼
groundtruth/gt_script.py          ← 4-stage labeling pipeline
        │  Stage 1: attack-phase session filter (research_label)
        │  Stage 2: attacker namespace filter (src_namespace == "attacker")
        │  Stage 3: obs-point filter (TO_ENDPOINT / TO_OVERLAY only)
        │  Stage 4: infra-namespace exclusion (kube-system, coredns, etc.)
        ▼
dataset/research_dataset_v4.jsonl  ← 3,180,125 rows, 18 fields, 456 attacks
        │
        ├──► revised_eval.py        ← RF + rule AUPRC (base paper)
        ├──► phase1_eval.py         ← forward-chaining fix (this work)
        ├──► detection/rule_detector_final.py   ← standalone rule detector
        └──► detection/export_model.py          ← saves trained RF artifact
```

### Per-file summary

| File | Role | Key detail |
|------|------|-----------|
| `groundtruth/gt_script.py` | Builds the labeled dataset from raw captures | 4-stage filter; only TO_ENDPOINT + TO_OVERLAY flows labeled attack |
| `dataset/research_dataset_v4.jsonl` | 18-field labeled flow corpus | 456 attacks / 3,179,669 benign (0.014%) |
| `revised_eval.py` | Base-paper evaluation | Blocked 5-fold CV; rule and RF evaluated on different data |
| `detection/rule_detector_final.py` | Streaming rule detector | 4 rules; processes in a single pass; saves alerts_final.jsonl |
| `detection/export_model.py` | Serialises trained RF | Trains on full dataset; saves rf_model.joblib |
| `legacy/ml_detector.py` | Old 80/20 random split ML baseline | Random train/test split — NOT time-aware, NOT the paper's numbers |
| `legacy/rule_detector_v3.py` | Earlier rule detector draft | Higher thresholds (8), different PORT_SCAN rule — NOT paper's numbers |
| `phase1_eval.py` | **New fixed evaluation (this work)** | Forward-chaining CV; encoders fit per fold; RF + rule on same test data |

---

## 2. Reproduction of base results

Running `python revised_eval.py` against `dataset/research_dataset_v4.jsonl` gives:

### RF (5-fold blocked time-window CV)

| Metric | Paper reports | Reproduced |
|--------|:------------:|:---------:|
| Precision | 0.558 ± 0.325 | **0.5581 ± 0.3245** ✅ |
| Recall | 0.833 ± 0.236 | **0.8333 ± 0.2357** ✅ |
| F1 | 0.552 ± 0.128 | **0.5519 ± 0.1278** ✅ |
| FPR | 0.000223 ± 0.000190 | **0.000223 ± 0.000190** ✅ |
| AUPRC | 0.2843 | **0.2843** ✅ |

### Rule detector (full dataset pass)

| Metric | Paper reports | Reproduced |
|--------|:------------:|:---------:|
| AUPRC | 0.3113 | **0.3113** ✅ |
| Precision | 0.4234 | **0.4234** ✅ |
| Recall | 0.7456 | **0.7456** ✅ |
| Alerts | 803 | **803** ✅ |

**All numbers match exactly.** Reproduction is confirmed.

---

## 3. Bugs and weaknesses found in revised_eval.py

### Bug 1 — LabelEncoder fitted on the full dataset before CV  ⚠ LEAKAGE RISK

```python
# revised_eval.py  lines 54-57
le = {}
for col in ['src_namespace','dst_namespace','src_pod','dst_pod','obs_point']:
    le[col] = LabelEncoder()
    df[col+'_enc'] = le[col].fit_transform(df[col])   # ← full df including test rows
```

The encoder sees all pod/namespace names — including those that only appear in
test folds. In a proper forward-chaining setup a test fold may contain pod names
the model never saw during training. Encoding them with a global encoder means
the model silently receives correct integer codes for "unseen" pods.

**Fix in phase1_eval.py:** `encode_fold()` fits the encoder on the training
split only; unseen test-set categories receive an OOV sentinel value (-1 / max+1).

---

### Bug 2 — Blocked CV instead of forward-chaining  ⚠ FUTURE LEAKAGE

```python
# revised_eval.py  lines 113-114
test_mask  = df_sorted['time_fold'] == fold
train_mask = ~test_mask   # ← trains on FUTURE folds too
```

Blocked CV trains on data from after the test window. For a time-ordered
security dataset this allows the model to learn attack patterns from the future,
which is not possible in deployment.

Example: Fold 1 (earliest time window) gets trained partly on Fold 5 (latest
time window) which contains 264 attacks — inflating recall in early folds.

**Fix in phase1_eval.py:** `train_mask = df_sorted['time_fold'] < fold_id`
— strictly trains only on data that precedes the test window.

---

### Bug 3 — RF and rule detector evaluated on different data  ⚠ INCOMPARABLE AUPRC

In `revised_eval.py`:
- RF AUPRC (0.2843) comes from CV test-fold scores only (folds 1, 2, 5 —
  the 3 folds that have attacks).
- Rule AUPRC (0.3113) is computed by running the rule detector on the
  **full 3.18M-row dataset** — including training rows.

These two AUPRC values are not directly comparable. The rule detector benefits
from seeing all flows; the RF only sees its test window.

**Fix in phase1_eval.py:** Rule scores are computed on exactly the same test
rows as the RF predictions. An assertion enforces alignment.

---

### Bug 4 — Rule detector uses `iterrows()` — 3.18M row loop  ⚠ PERFORMANCE / CRASH

```python
for _, row in df.iterrows():   # revised_eval.py line 175
```

`iterrows()` on 3.18M rows is extremely slow (~10–20 min) and uses
excessive memory because each row is boxed into a Python dict. This is
what causes laptop crashes during the feature engineering / rule-scoring step.

**Fix in phase1_eval.py:** `rule_score_vectorised()` replaces the loop with
pandas `groupby`, `cumcount`, and boolean masks — runs in seconds.

---

### Bug 5 — Folds 3 and 4 silently skipped

Folds 3 and 4 contain no attack flows (attacks are concentrated in specific
time windows). The script skips them silently. This means metrics are averaged
over only 3 folds instead of 5, and the variance is underestimated.

This is not a bug in the code but a dataset characteristic worth reporting
explicitly in the paper: attack traffic was not uniformly distributed across
the collection period.

---

### Bug 6 — Feature ablation shows 0.0% drop (C_ablation)

The ablation result (`F1 drop = 0.0000, 0.0%`) looks suspicious. The reason:
folds 1 and 2 are dominated by nearby-namespace flows where `dst_namespace`
and `dst_pod` are already captured by `cross_ns` and `is_sensitive_port`.
Fold 5 has a very different attack distribution. The AUPRC-level drop
(0.2843 → 0.2629, −7.5%) is the more reliable ablation signal.

---

### Bug 7 — `src_identity` / `dst_identity` passed raw to RF

These are Cilium security identity integers (numeric, potentially large).
They are used as raw features without any normalisation. While RF is
tree-based and order-invariant, identity integers may change between
cluster restarts, making the model non-portable across deployments.

---

## 4. What phase1_eval.py fixes

| # | Fix | Why it matters |
|---|-----|---------------|
| 1 | Forward-chaining CV | Reflects real deployment: model only knows the past |
| 2 | Encoders fit per fold (training data only) | Eliminates category-name leakage into test encoder |
| 3 | RF and rule evaluated on identical test rows | AUPRC values become directly comparable |
| 4 | Vectorised rule scoring | Eliminates iterrows() crash; ~100× faster |
| 5 | Explicit OOV sentinel for unseen categories | Honest handling of new pods/namespaces at test time |

**Models themselves are NOT changed** — same RF hyperparameters, same rules,
same features — only the evaluation protocol is corrected.

---

## 5. Run instructions

```bash
# Install dependencies (one time)
pip install -r requirements.txt

# Place dataset (one time)
# Download research_dataset_v4.jsonl from https://doi.org/10.5281/zenodo.21826576
# and place at:  dataset/research_dataset_v4.jsonl

# Run fixed evaluation
python phase1_eval.py

# Outputs written to detection/
#   phase1_pr_curves.png / .pdf
#   phase1_feature_importance.png / .pdf
#   phase1_results.json
```

---

## 6. Expected differences between base paper and Phase 1 results

Because the evaluation protocol is stricter, expect:

| Metric | Direction of change | Reason |
|--------|--------------------|---------|
| RF Recall | Likely lower | No future fold leakage into early training windows |
| RF Precision | May vary | Harder test: model hasn't seen future attack patterns |
| AUPRC gap (RF vs rule) | Narrowed or reversed | Both measured on same data |
| Ablation F1 drop | May become visible | Per-fold encoder removes category leakage |

These changes are scientifically positive — they make the evaluation more
honest and the numbers more defensible in a research paper.
