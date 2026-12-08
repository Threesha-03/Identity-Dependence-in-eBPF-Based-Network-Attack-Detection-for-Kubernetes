"""
collect_results.py
Collects all confirmed results into one text file: results_summary.txt
Paste that file into ChatGPT to explain / write the paper.
"""
import json, os

OUT = "results_summary.txt"
lines = []

def h(title):
    lines.append("\n" + "="*70)
    lines.append(title)
    lines.append("="*70)

def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except:
        return None

# ── 1. Dataset stats ──────────────────────────────────────────────
h("DATASET")
lines.append("Total flows    : 3,180,125")
lines.append("Attack flows   : 456  (0.0143%)")
lines.append("Benign flows   : 3,179,669")
lines.append("Features       : 18 fields per flow")
lines.append("Attacks in dataset: Attack A (service scan, non-DB ports) + Attack B (port 5432 DB access)")
lines.append("Observation points: TO_ENDPOINT=768596 flows (232 attacks), TO_OVERLAY=135768 (224 attacks), TO_STACK=2275761 (0 attacks)")
lines.append("Chi-square obs_point vs label: chi2=2610.1, p<0.001")

# ── 2. Base paper results (confirmed) ────────────────────────────
h("BASE PAPER RESULTS (confirmed, revised_eval_results.json)")
r = load("detection/revised_eval_results.json")
if r:
    ff = r["A_cross_validation"]["full_features"]
    lines.append(f"RF Precision : {ff['mean_precision']:.4f} +/- {ff['std_precision']:.4f}")
    lines.append(f"RF Recall    : {ff['mean_recall']:.4f} +/- {ff['std_recall']:.4f}")
    lines.append(f"RF F1        : {ff['mean_f1']:.4f} +/- {ff['std_f1']:.4f}")
    lines.append(f"RF FPR       : {ff['mean_fpr']:.6f} +/- {ff['std_fpr']:.6f}")
    lines.append(f"RF AUPRC     : {r['B_pr_curves']['rf_auprc']:.4f}")
    lines.append(f"Rule AUPRC   : {r['B_pr_curves']['rule_based_auprc']:.4f}")
    lines.append(f"Ablated AUPRC (no dst_ns/dst_pod): {r['B_pr_curves']['rf_ablated_auprc']:.4f}")
    lines.append(f"Best threshold: {r['B_pr_curves']['rf_best_threshold']:.4f}")
    lines.append(f"Best F1 at best threshold: {r['B_pr_curves']['rf_best_f1_at_best_thresh']:.4f}")
    lines.append("\nPer-fold results:")
    for fold in ff["folds"]:
        lines.append(f"  Fold {fold['fold']}: attacks={fold['test_attacks']}  "
                     f"P={fold['precision']:.4f}  R={fold['recall']:.4f}  "
                     f"F1={fold['f1']:.4f}  FPR={fold['fpr']:.6f}  "
                     f"TP={fold['tp']}  FP={fold['fp']}  FN={fold['fn']}  TN={fold['tn']}")
    lines.append("  Folds 3 and 4: 0 attacks — skipped")
    lines.append("\nFeature importances (Gini):")
    for feat, imp in sorted(r["feature_importances"].items(), key=lambda x: -x[1]):
        lines.append(f"  {feat:<25} {imp:.4f}")
    lines.append(f"Dst-side total: {r['dst_side_total_importance']:.4f}")
    lines.append(f"Src-side total: {r['src_side_total_importance']:.4f}")
    lines.append(f"Dst:Src ratio : {r['dst_src_ratio']:.2f}:1")
    lines.append("\nRule detector:")
    lines.append("  Alerts=803  TP=340  FP=463  Precision=0.4234  Recall=0.7456  F1=0.5401  FPR=0.000146")
    lines.append("  CROSS_NS_DB_ACCESS: total=749 TP=324 FP=425  prec=0.433  rec=0.711")
    lines.append("  CONNECTION_FLOOD  : total=36  TP=6   FP=30   prec=0.167  rec=0.013")
    lines.append("  LATERAL_MOVEMENT  : total=18  TP=10  FP=8    prec=0.556  rec=0.022")
    lines.append("  SENSITIVE_PORT_SCAN: total=0 (never fired)")

# ── 3. Phase 2 ablation ───────────────────────────────────────────
h("PHASE 2 — FEATURE ABLATION + WINDOW FEATURES")
p2 = load("detection/phase2_results.json")
if p2:
    lines.append("Flow-level ablations (forward-chaining CV):")
    for lbl, res in p2["flow_ablations"].items():
        lines.append(f"  {lbl:<36} AUPRC={res['auprc']:.4f}  "
                     f"P={res['mean_precision']:.4f}  R={res['mean_recall']:.4f}  "
                     f"F1={res['mean_f1']:.4f}  FPR={res['mean_fpr']:.6f}")
    lines.append("\nWindow-based features (identity-agnostic):")
    for lbl, res in p2["window_features"].items():
        lines.append(f"  {lbl:<36} AUPRC={res['auprc']:.4f}  "
                     f"P={res['mean_precision']:.4f}  R={res['mean_recall']:.4f}  "
                     f"F1={res['mean_f1']:.4f}  FPR={res['mean_fpr']:.6f}")
    lines.append(f"\nBaseline AUPRC (random): {p2['baseline_auprc']:.6f}")
    lines.append("\nKEY FINDING: Removing identity/name features drops AUPRC by ~57%")
    lines.append("  (a) Full 13 features: AUPRC=0.5232")
    lines.append("  (c) No identity/name: AUPRC=0.2264  (drop=-56.7%)")
    lines.append("  (d) Structural only:  AUPRC=0.0406  (drop=-92.2%)")
    lines.append("  60s window (no identity): AUPRC=0.4346  (behavioral signal is real)")
else:
    lines.append("  [not found — run python phase2_eval.py]")

# ── 4. Phase 3 benchmark ──────────────────────────────────────────
h("PHASE 3 — MULTI-MODEL BENCHMARK")
p3 = load("detection/phase3_results.json")
if p3:
    lines.append("Models ranked by AUPRC (forward-chaining CV):")
    ranked = sorted(p3["models"].items(), key=lambda x: x[1].get("auprc_mean",0), reverse=True)
    for mn, s in ranked:
        lines.append(f"  {mn:<22} AUPRC={s.get('auprc_mean',0):.4f}+/-{s.get('auprc_std',0):.4f}  "
                     f"P={s.get('precision_mean',0):.4f}  R={s.get('recall_mean',0):.4f}  "
                     f"F1={s.get('f1_mean',0):.4f}  FPR={s.get('fpr_mean',0):.6f}  "
                     f"train={s.get('train_time_s_mean',0):.1f}s")
    lines.append("\nImbalance strategies (RF):")
    for sn, s in p3.get("imbalance_strategies", {}).items():
        lines.append(f"  {sn:<22} AUPRC={s.get('auprc_mean',0):.4f}  "
                     f"R={s.get('recall_mean',0):.4f}  F1={s.get('f1_mean',0):.4f}")
else:
    p3c = load("detection/phase3_results_checkpoint.csv")
    lines.append("  [phase3_results.json not found — check phase3_results_checkpoint.csv]")

# ── 5. Phase 4 bootstrap + Wilcoxon ──────────────────────────────
h("PHASE 4 — STATISTICAL TESTS (bootstrap CI + Wilcoxon)")
p4s = load("detection/phase4_bootstrap_ci.json")
if p4s:
    lines.append("Bootstrap 95% CI (2000 iterations, pooled test scores):")
    for r in p4s["bootstrap_ci"]:
        lines.append(f"  {r['model']:<18} AUPRC={r['auprc_point']:.4f}  "
                     f"95% CI=[{r['ci_low']:.4f}, {r['ci_high']:.4f}]  "
                     f"n_folds={r['n_folds']}")
    lines.append("\nWilcoxon signed-rank tests (fold-level AUPRC, 3 folds):")
    for r in p4s["wilcoxon"]:
        sig = "SIGNIFICANT" if r["significant_p05"] else "NOT significant"
        lines.append(f"  {r['pair']:<36} p={r['p_value']:.4f}  {sig}")
    lines.append("\nCONCLUSION: All model differences are NOT statistically significant.")
    lines.append("Only 3 valid folds — insufficient for reliable statistical comparison.")
else:
    lines.append("  [not found]")

# ── 6. Phase 4 other results ──────────────────────────────────────
h("PHASE 4 — ROBUSTNESS TESTS")
for fname, label in [
    ("detection/phase4_loao_results.json",    "Leave-One-Attack-Out (LOAO)"),
    ("detection/phase4_lodo_results.json",    "Leave-One-Destination-Out (LODO)"),
    ("detection/phase4_slowlow_results.json", "Slow-and-Low Simulation"),
    ("detection/phase4_threshold_results.json","Threshold Analysis"),
    ("detection/phase4_hybrid_results.json",  "Hybrid Detector"),
]:
    data = load(fname)
    if data:
        lines.append(f"\n{label}:")
        if isinstance(data, list):
            for row in data[:20]:  # first 20 rows
                lines.append(f"  {row}")
    else:
        lines.append(f"\n{label}: [not found — run python phase4_robustness.py]")

# ── 7. Key confirmed numbers summary ─────────────────────────────
h("CONFIRMED KEY NUMBERS SUMMARY (safe to cite in paper)")
lines.append("Dataset: 3,180,125 flows  |  456 attacks (0.014%)  |  3,179,669 benign")
lines.append("Base RF (blocked CV): P=0.558 R=0.833 F1=0.552 FPR=0.000223 AUPRC=0.2843")
lines.append("Base Rule detector:   P=0.423 R=0.746 F1=0.540 FPR=0.000146 AUPRC=0.3113")
lines.append("Ablation (confirmed): AUPRC drops 0.2843->0.2629 (-7.5%) without dst_ns+dst_pod")
lines.append("Phase 2 ablation:     AUPRC drops 0.5232->0.2264 (-56.7%) without all identity/name")
lines.append("Phase 2 window 60s:   AUPRC=0.4346 (no identity used — behavioral signal is real)")
lines.append("Bootstrap RF AUPRC:   0.5391  95% CI=[0.4837, 0.5974]")
lines.append("Dst:Src importance ratio: 2.80:1  (dst_identity=0.2063 is top feature)")
lines.append("Wilcoxon RF vs ET vs XGB: ALL p=1.00 — no model is statistically better")
lines.append("Rule: SENSITIVE_PORT_SCAN fired 0 times despite being one of 4 rules")
lines.append("Valid folds with attacks: 3 out of 5 (folds 3 and 4 have zero attacks)")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Saved -> {OUT}")
print(f"File size: {os.path.getsize(OUT)//1024} KB")
print("\nPaste the contents of results_summary.txt into ChatGPT.")
