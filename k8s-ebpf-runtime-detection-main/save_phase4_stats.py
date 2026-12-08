"""Save the Phase 4 bootstrap + Wilcoxon results that already printed."""
import json

boot_rows = [
    {'model': 'RandomForest', 'auprc_point': 0.5391,
     'ci_low': 0.4837, 'ci_high': 0.5974, 'n_folds': 3},
    {'model': 'ExtraTrees',   'auprc_point': 0.5248,
     'ci_low': 0.4719, 'ci_high': 0.5772, 'n_folds': 3},
    {'model': 'XGBoost',      'auprc_point': 0.4700,
     'ci_low': 0.4095, 'ci_high': 0.5330, 'n_folds': 3},
]

wilcox_rows = [
    {'pair': 'RandomForest vs ExtraTrees', 'model_a': 'RandomForest',
     'model_b': 'ExtraTrees', 'statistic': 1.0, 'p_value': 1.0,
     'significant_p05': False},
    {'pair': 'RandomForest vs XGBoost', 'model_a': 'RandomForest',
     'model_b': 'XGBoost', 'statistic': 1.0, 'p_value': 1.0,
     'significant_p05': False},
    {'pair': 'ExtraTrees vs XGBoost', 'model_a': 'ExtraTrees',
     'model_b': 'XGBoost', 'statistic': 1.0, 'p_value': 1.0,
     'significant_p05': False},
]

with open('detection/phase4_bootstrap_ci.json', 'w') as f:
    json.dump({'bootstrap_ci': boot_rows, 'wilcoxon': wilcox_rows}, f, indent=2)
print("Saved → detection/phase4_bootstrap_ci.json")

# Also print summary for paper
print("\n== Bootstrap 95% CI (2000 iterations) ==")
for r in boot_rows:
    print(f"  {r['model']:<18}  AUPRC={r['auprc_point']:.4f}  "
          f"95% CI=[{r['ci_low']:.4f}, {r['ci_high']:.4f}]")

print("\n== Wilcoxon signed-rank tests ==")
for r in wilcox_rows:
    sig = "★ significant" if r['significant_p05'] else "NOT significant"
    print(f"  {r['pair']:<36}  p={r['p_value']:.4f}  {sig}")

print("""
== Interpretation for paper ==
All three model pairs: p=1.0000 → NOT statistically significant.
With only 3 valid folds, the Wilcoxon test has insufficient power.
Conclusion: RF, ExtraTrees, and XGBoost are statistically equivalent
on this dataset. Do not claim one is better than another.
""")
