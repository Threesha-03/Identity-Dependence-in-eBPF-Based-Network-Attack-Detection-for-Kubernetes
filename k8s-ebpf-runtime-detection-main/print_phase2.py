import json

with open('detection/phase2_results.json') as f:
    r = json.load(f)

SEP = "=" * 85
print(SEP)
print("PHASE 2 — RESULTS TABLE (from saved JSON)")
print(SEP)

base = r['flow_ablations']['(a) Full 13 features']['auprc']

header = f"\n  {'Feature set':<36} {'AUPRC':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'FPR':>10}  N_feat"
print(header)
print("  " + "-" * 83)

print("\n  [Flow-level ablations]")
for lbl, res in r['flow_ablations'].items():
    nf   = len(res.get('features', []))
    drop = base - res['auprc']
    if '(a)' in lbl:
        marker = "  <- baseline"
    else:
        marker = f"  drop={drop:+.4f} ({100*drop/base:+.1f}%)"
    print(f"  {lbl:<36} {res['auprc']:>7.4f} {res['mean_precision']:>7.4f} "
          f"{res['mean_recall']:>7.4f} {res['mean_f1']:>7.4f} "
          f"{res['mean_fpr']:>10.6f}  {nf}{marker}")

print("\n  [Window-based features]")
for lbl, res in r['window_features'].items():
    nf   = len(res.get('features', []))
    diff = res['auprc'] - base
    print(f"  {lbl:<36} {res['auprc']:>7.4f} {res['mean_precision']:>7.4f} "
          f"{res['mean_recall']:>7.4f} {res['mean_f1']:>7.4f} "
          f"{res['mean_fpr']:>10.6f}  {nf}  diff={diff:+.4f} ({100*diff/base:+.1f}%)")

print(f"\n  Random baseline AUPRC : {r['baseline_auprc']:.6f}")
fi = r.get('flow_feature_importances') or r.get('feature_importances', {})
dst = sum(v for k,v in fi.items() if 'dst' in k)
src = sum(v for k,v in fi.items() if 'src' in k)
if dst > 0:
    print(f"  Dst-side importance   : {dst:.4f}")
    print(f"  Src-side importance   : {src:.4f}")
    print(f"  Dst:Src ratio         : {dst/src:.2f}:1")
print(SEP)
