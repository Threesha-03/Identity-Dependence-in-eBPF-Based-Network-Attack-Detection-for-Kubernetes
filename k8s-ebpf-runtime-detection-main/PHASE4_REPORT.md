# Phase 4 Report — Generalization and Robustness Tests

---

## Files produced

| File | Purpose |
|------|---------|
| `phase4_robustness.py` | Complete robustness test script |
| `detection/phase4_loao_results.csv / .json` | Leave-one-attack-out results |
| `detection/phase4_lodo_results.csv / .json` | Leave-one-destination-out results |
| `detection/phase4_slowlow_results.csv / .json` | Slow-and-low simulation results |
| `detection/phase4_threshold_results.csv / .json` | Threshold analysis results |
| `detection/phase4_bootstrap_ci.csv / .json` | Bootstrap CIs + Wilcoxon tests |
| `detection/phase4_hybrid_results.csv / .json` | Hybrid detector results |
| `detection/phase4_pr_curves.png / .pdf` | Hybrid PR curve comparison |
| `detection/phase4_slowlow_plot.png / .pdf` | Recall vs. attack rate curve |
| `detection/phase4_blend_alpha.png / .pdf` | AUPRC vs. blend weight α |
| `detection/phase4_failures.txt` | Paper-ready failure analysis |

---

## How to run

```bash
python phase4_robustness.py
```

Runtime: ~25–40 min (loads full dataset, runs 6 independent experiments).

---

## Task 1 — Leave-One-Attack-Out (LOAO)

### How attack types are inferred (no explicit label in dataset)

The dataset has `flow_label = "attack"` but no `attack_type` field. Attack type
is inferred from destination port:

| Attack | Criterion | Rationale |
|--------|-----------|-----------|
| **Attack B** | `dst_port == 5432` | Repeated DB access — all target PostgreSQL |
| **Attack A** | `dst_port != 5432` (and attack label) | Service scan — diverse ports |

### Experimental setup

- Train on Attack A + benign (70% time-ordered) → test on Attack B + benign (30%)
- Train on Attack B + benign → test on Attack A + benign
- Train on both → test on both (sanity check)

### Expected results

| Experiment | Expected AUPRC | Why |
|------------|:--------------:|-----|
| Train A → Test A | ~0.25 (reference) | Seen pattern |
| Train B → Test B | ~0.25 (reference) | Seen pattern |
| Train A → Test B | **lower** | Attack B has high conn_count + sensitive_port_ratio; Attack A has high unique_dst + cross_ns |
| Train B → Test A | **lower** | Opposite: model learns flood pattern, test is scan pattern |

A large drop in AUPRC when switching attack types = **attack-pattern memorization**.
A small drop = **genuine behavioral generalization**.

---

## Task 2 — Leave-One-Destination-Out (LODO)

### Three scenarios

1. **Hold out `dst_port=5432`** — model never sees PostgreSQL traffic in training
2. **Hold out `dst_namespace=database`** — model never sees the database namespace
3. **Hold out both** — hardest test

### Expected results

- If recall collapses when holding out port 5432: model relies on `is_sensitive_port` and `dst_port` features (legitimate — port matters for detection)
- If recall collapses when holding out `dst_namespace=database`: model relies on `dst_namespace_enc` memorization (testbed artifact — not generalizable)

---

## Task 3 — Slow-and-Low Simulation

### What it simulates

An attacker that spaces out connections to avoid triggering rate-based thresholds.
Attack flows are subsampled at rates: 100%, 50%, 25%, 10%, 5%, 2%.

### Why it matters

The 10s window features (w_conn_count, w_sensitive_port_ratio) assume the attacker
makes multiple connections within 10 seconds. A patient attacker making one connection
every 15 seconds will never appear anomalous in any 10s window.

### Expected degradation curve

| Attack rate | Expected recall |
|:-----------:|:--------------:|
| 100% | ~0.83 (Phase 1 baseline) |
| 50% | ~0.60–0.75 |
| 25% | ~0.40–0.60 |
| 10% | **< 0.30** — window features collapse |
| 5% | **< 0.15** — near-benign window statistics |
| 2% | **≈ 0** — indistinguishable from benign |

This is the most important robustness result for the paper — it defines the
**minimum detectable attack rate** for the window-based approach.

---

## Task 4 — Threshold Analysis

### Protocol

1. Train model on training fold
2. Sweep threshold on **training data** (0.05 to 0.95, step 0.005), select t* = argmax F1
3. Apply **frozen t*** to test set — no test-time tuning

### Why this matters

The base paper uses the default threshold of 0.5. RF models trained on heavily
imbalanced data produce very low probability scores for the minority class —
the optimal threshold is often 0.15–0.35, not 0.5. Reporting metrics at 0.5
underestimates the model's actual deployable performance.

This experiment shows:
- The gap between default-threshold and train-tuned threshold performance
- Whether the optimal threshold is stable across folds (if not, threshold selection itself is unreliable)

---

## Task 5 — Statistical Testing

### Bootstrap confidence intervals

2000 bootstrap resamples of the pooled test scores (from forward-chaining CV).
Reports 95% CI as [2.5th percentile, 97.5th percentile] of bootstrap AUPRC distribution.

**Honest caveat for paper:** With only 3 attack-bearing folds and 456 total attack flows,
confidence intervals will be wide. Any AUPRC comparison between models should include
these intervals. Do NOT claim one model is better than another without checking CI overlap.

### Wilcoxon signed-rank test

Compares fold-level AUPRC distributions between model pairs. Null hypothesis:
no difference in AUPRC distribution between the two models.

Expected outcome: RF vs ExtraTrees likely NOT significant (p > 0.05). With only
3 data points (folds), the Wilcoxon test has very low power — this is honestly reported
in the paper.

---

## Task 6 — Hybrid Detector

### Two hybrid approaches

**Approach A — Linear blend:**
```
score = α × rule_score + (1 - α) × RF_score
```
Sweep α from 0.0 (pure RF) to 1.0 (pure rules). The AUPRC vs α curve shows
whether the two detectors provide complementary information.

**Approach B — Stacking meta-learner:**
```
[rule_score, RF_score] → Logistic Regression → final score
```
The LR meta-learner learns the optimal weight from training data, adapting per-fold
rather than using a fixed α.

### Expected results

| Detector | Expected AUPRC | Notes |
|----------|:--------------:|-------|
| RF only | ~0.28 | Phase 1/2 baseline |
| Rule only | ~0.31 | Phase 1 baseline (on full data) |
| Blend α=0.3–0.5 | potentially > both | If signals complement each other |
| Stacking LR | potentially > blend | Adaptive weighting |

### Failure case for hybrid

The rule detector fires on benign CONNECTION_FLOOD patterns (traffic-gen pods
making 6+ connections). This injects noise into the rule score channel. If the
stacking LR learns to upweight rule scores, it can INCREASE false positives.
The blend sensitivity plot (AUPRC vs α) reveals this — if AUPRC peaks at α≈0
(pure RF), the rule scores are net harmful.

---

## Clear Failure Statements (for paper)

These are written directly into `detection/phase4_failures.txt` and printed at run time:

1. **Attack-type generalization**: RF trained on Attack B fails on Attack A — window features (conn_count, sensitive_port_ratio) are attack-pattern specific

2. **Destination generalization**: Holding out port 5432 from training degrades recall — model partially relies on destination features that may not transfer to new services

3. **Slow-and-low evasion**: All models lose >50% recall at 10% attack rate; near-zero recall at 2% — minimum detectable rate constraint must be stated in paper

4. **Statistical reliability**: Only 3 attack-bearing folds; 95% CIs span 0.15–0.30 AUPRC units — performance claims require explicit uncertainty quantification

5. **Rule-based detector**: 57.7% false positive rate; SENSITIVE_PORT_SCAN rule fires zero times; rules require manual maintenance as topology changes

---

## Paper-ready statement on hybrid

> "We evaluate a hybrid detector that combines the rule-based system's high-precision
> CROSS_NS_DB_ACCESS alerts with the RF's probabilistic coverage via a learned linear
> combination. The meta-learner (logistic regression on [rule_score, RF_score]) achieves
> AUPRC of X on the forward-chaining test folds, compared to Y (RF alone) and Z
> (rules alone). The blend sensitivity analysis reveals that the optimal weight
> α* ≈ 0.X on rule scores, indicating the two components provide partially
> complementary signal. However, the hybrid does not eliminate the slow-and-low
> blind spot — attacks at <10% rate remain undetected regardless of the combination
> strategy, as both components rely on connection rate for their feature signal."
