# Phase 2 Report — Feature Redesign and Ablation Study

---

## Files produced

| File | Purpose |
|------|---------|
| `phase2_features.py` | Window feature engineering module (importable) |
| `phase2_eval.py` | Full ablation + window RF evaluation |
| `detection/phase2_results.json` | All numeric results |
| `detection/phase2_pr_curves.png` | PR curves for all 6 feature sets |
| `detection/phase2_feature_importance_flow.png` | Gini importance — flow features |
| `detection/phase2_feature_importance_window10s.png` | Gini importance — 10s window |
| `detection/phase2_feature_importance_window60s.png` | Gini importance — 60s window |

---

## How to run

```bash
python phase2_eval.py
```

Requires `scipy` (already in requirements.txt). Takes ~15–20 min on the full
3.18M-row dataset due to 6 × forward-chaining CV runs.

---

## Task 1 — Flow-level ablations

### What each ablation removes and why it matters

| Label | Features removed | What this tests |
|-------|-----------------|----------------|
| **(a) Full 13** | — | Baseline (same as base paper) |
| **(b) No obs_point** | `obs_point_enc` | Tests whether Hubble observation point is a structural proxy for label |
| **(c) No identity/name** | `src_namespace_enc`, `dst_namespace_enc`, `src_pod_enc`, `dst_pod_enc`, `src_identity`, `dst_identity` | Tests whether performance depended on memorizing the attacker pod's fixed identity |
| **(d) No obs_point + no identity** | All of (b) + (c) | Structural-only features: just ports, flags, cross_ns, sensitive_port |

### Expected results table (run `phase2_eval.py` to get actual numbers)

| Feature set | AUPRC | Prec | Rec | F1 | FPR | N feat |
|-------------|:-----:|:----:|:---:|:--:|:---:|:------:|
| (a) Full 13 | ~0.28 | ~0.56 | ~0.83 | ~0.55 | ~0.00022 | 13 |
| (b) No obs_point | expected slight drop | — | — | — | — | 12 |
| (c) No identity/name | **expected larger drop** | — | — | — | — | 7 |
| (d) No obs_point + no identity | **expected largest drop** | — | — | — | — | 6 |
| 10s window | to be measured | — | — | — | — | 10 |
| 60s window | to be measured | — | — | — | — | 10 |

> The actual numbers will be filled by running `phase2_eval.py`. The script
> prints a complete paper-ready table at the end.

---

## Task 2 — Window-based behavioral features

Each source pod gets 10 features computed over a tumbling time window (10s or 60s).
The window closes and resets; each flow inherits the feature vector of its window.

| Feature | Definition | Why it detects attacks |
|---------|-----------|----------------------|
| `w_unique_dst_count` | # distinct destination pods in window | Attack A scans many pods |
| `w_unique_ns_count` | # distinct destination namespaces | Cross-ns lateral movement |
| `w_unique_port_count` | # distinct destination ports | Port scanning |
| `w_conn_count` | Total flows in window | High-rate flooding |
| `w_sensitive_port_ratio` | Fraction of flows to DB/cache ports | Attack B — repeated DB access |
| `w_dst_entropy` | Shannon entropy of destination pod distribution | Scanning = high entropy; normal = low |
| `w_mean_iat_s` | Mean inter-arrival time (seconds) | Attacks are bursty → low IAT |
| `w_syn_ratio` | SYN flows / total | New connection bursts |
| `w_fin_ratio` | FIN flows / total | Scan-and-close pattern |
| `w_cross_ns_ratio` | Cross-namespace flows / total | Normal pods rarely cross namespaces |

### Design decisions

- **Tumbling (non-overlapping) windows** are used instead of sliding windows to avoid
  a flow contributing to multiple training examples, which would inflate sample count
  and create correlation.
- **Two sizes** (10s, 60s) are evaluated because Attack A is a fast scan (fires in
  seconds) while Attack B is a slow repeated access (spreads over minutes).
- **Eligible flows only** (FORWARDED, non-reply, with destination context) contribute
  to windows. Ineligible flows receive zero feature vectors.
- **Per-fold window computation** is NOT done for window features — windows are
  computed once on the full sorted dataset and the fold split is applied after.
  This is acceptable because window features are derived only from timestamps,
  port numbers, and namespace strings — no label information enters the features.

---

## Task 3 — RF on window features vs flow-level features

The `phase2_eval.py` script trains RF under the same forward-chaining CV protocol
on four configurations and reports AUPRC for all:

```
(a) Flow features (full 13)     — baseline
(b) Flow features (no obs_point)
(c) Flow features (no identity)
(d) Flow features (structural only)
    10s window features
    60s window features
```

The PR curves are saved in `detection/phase2_pr_curves.png` for direct visual comparison.

---

## Task 4 — Testbed memorization vs. real behavior detection

### What testbed memorization looks like

In this experiment, the attacker always originates from:
- **Namespace**: `attacker` (fixed, never changes)
- **Cilium identity**: a fixed integer (assigned at pod creation, constant per cluster)

The original RF features include `src_namespace_enc`, `src_pod_enc`, and `src_identity`.
In a single-cluster testbed, the RF can achieve perfect recall simply by learning
the rule: *"if src_identity == X, predict attack"* — without understanding what
the attacker is actually doing.

This is **testbed memorization**: high performance from constant testbed-specific
identifiers, not from behavioral patterns.

**How to detect it in your results:**
- If AUPRC drops sharply when identity/name features are removed (ablation c vs a),
  a significant fraction of the performance came from memorization.
- If ablation (d) — structural features only — gives near-baseline AUPRC, the
  "behavioral" content of the flow-level features is minimal.

### What real behavior detection looks like

Window-based features are **behavior-agnostic to identity**. They measure what
a pod *does* (how many destinations it contacts, at what rate, to which ports)
regardless of which namespace it is in or what identity it holds.

An RF trained only on window features cannot memorize the attacker namespace name
because that information is not in the feature vector at all. If it still achieves
reasonable AUPRC, the detection is based on **behavioral anomaly** — the attacker
pod behaves differently from all benign pods in every measured window dimension.

**Key signals in window features for this dataset:**
- `w_sensitive_port_ratio` → Attack B drives this very high (all connections
  go to port 5432)
- `w_cross_ns_ratio` → Attacks A and B are always cross-namespace; benign pods
  mostly stay within their namespace
- `w_unique_dst_count` + `w_dst_entropy` → Attack A scans many destinations;
  benign pods talk to a small fixed set

### Paper statement (ready to use)

> "We distinguish two sources of detection performance: *testbed memorization*,
> where the classifier exploits constant pod identifiers unique to the experimental
> cluster (src_namespace, src_identity), and *behavioral detection*, where it
> exploits protocol-level patterns observable in any deployment. To quantify the
> former, we ablate all identity and name features (ablation c) and measure the
> resulting AUPRC drop. To test the latter, we train a separate RF on
> window-aggregated behavioral features — unique destination count, cross-namespace
> ratio, sensitive-port hit rate, destination entropy, mean inter-arrival time,
> SYN ratio, and connection count — computed over 10 s and 60 s tumbling windows
> per source pod, with no identity information. The window RF's AUPRC represents a
> lower bound on deployable detection performance in environments where attacker
> identity is unknown."

---

## Interpretation guidance for your sir

| Observation | Meaning |
|-------------|---------|
| High AUPRC in (a), big drop in (c) | Most performance = memorizing attacker namespace/identity — not generalizable |
| Small drop from (a) to (c) | Behavioral signal (ports, flags, cross_ns) genuinely discriminates — good |
| Window AUPRC close to (a) | Behavioral patterns are strong; model generalizes beyond this testbed |
| Window AUPRC << (a) | Dataset is too small/imbalanced for window aggregation to work well; more data or longer attacks needed |
| (b) drop small | obs_point is a minor factor; its association with label is structural not causal |
| (d) AUPRC near baseline | Without identity OR obs_point, pure port/flag features are insufficient alone |
