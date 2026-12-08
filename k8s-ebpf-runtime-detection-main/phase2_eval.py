"""
phase2_eval.py  —  Phase 2: Feature redesign and ablation study
===============================================================
Builds on the fixed forward-chaining protocol from phase1_eval.py.

Tasks:
  A. Four ablations of the original 13 flow-level features:
       (a) Full 13 features                          (baseline)
       (b) Without obs_point_enc
       (c) Without all identity/name features
           (src/dst_identity, src/dst namespace_enc, src/dst pod_enc)
       (d) Without (b) + (c) combined  — structural-only features

  B. Build window-based behavioral features:
       10s and 60s tumbling windows per source pod
       Features: unique_dst, unique_ns, unique_port, conn_count,
                 sensitive_port_ratio, dst_entropy, mean_iat,
                 syn_ratio, fin_ratio, cross_ns_ratio

  C. Train RF on window features and compare AUPRC to flow-level.

  D. Explain testbed memorization vs real behavior detection.

All evaluations use the same forward-chaining CV + per-fold encoders
from Phase 1 (no leakage).

Outputs (all in detection/):
    phase2_ablation_results.json
    phase2_results.json
    phase2_pr_curves.png / .pdf
    phase2_feature_importance_flow.png / .pdf
    phase2_feature_importance_window.png / .pdf

Run:
    python phase2_eval.py
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.preprocessing import LabelEncoder
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')

# Import window feature builder from Phase 2 feature script
from phase2_features import build_window_features_fast, WINDOW_FEATURE_NAMES

# ── Config ─────────────────────────────────────────────────────────
DATASET         = 'dataset/research_dataset_v4.jsonl'
OUT_DIR         = 'detection/'
SENSITIVE_PORTS = {5432, 3306, 27017, 6379, 9200, 2379, 2380}
N_FOLDS         = 5

RF_PARAMS = dict(
    n_estimators=100, max_depth=12, min_samples_leaf=2,
    class_weight='balanced', random_state=42, n_jobs=-1
)

# ── Feature set definitions ────────────────────────────────────────
# (a) Full 13 flow-level features — baseline
FEAT_A = [
    'src_namespace_enc', 'dst_namespace_enc', 'src_pod_enc', 'dst_pod_enc',
    'dst_port', 'src_port', 'cross_ns', 'is_sensitive_port',
    'obs_point_enc', 'has_syn', 'has_fin', 'src_identity', 'dst_identity',
]

# (b) Without obs_point_enc
FEAT_B = [f for f in FEAT_A if f != 'obs_point_enc']

# (c) Without identity/name features
#     Remove: src_namespace_enc, dst_namespace_enc, src_pod_enc, dst_pod_enc,
#             src_identity, dst_identity
IDENTITY_NAME_FEATS = {
    'src_namespace_enc', 'dst_namespace_enc',
    'src_pod_enc', 'dst_pod_enc',
    'src_identity', 'dst_identity',
}
FEAT_C = [f for f in FEAT_A if f not in IDENTITY_NAME_FEATS]

# (d) Without obs_point AND without identity/name  (b ∩ c removed)
FEAT_D = [f for f in FEAT_A
          if f not in IDENTITY_NAME_FEATS and f != 'obs_point_enc']

FLOW_ABLATIONS = {
    '(a) Full 13 features':            FEAT_A,
    '(b) No obs_point':                FEAT_B,
    '(c) No identity/name features':   FEAT_C,
    '(d) No obs_point + no identity':  FEAT_D,
}

# Window feature sets
WIN_FEATURES_10s = [f + '_10s' for f in WINDOW_FEATURE_NAMES]
WIN_FEATURES_60s = [f + '_60s' for f in WINDOW_FEATURE_NAMES]

CAT_COLS = ['src_namespace', 'dst_namespace', 'src_pod', 'dst_pod', 'obs_point']

SEP = "=" * 70

# ══════════════════════════════════════════════════════════════════════
#  1. LOAD DATASET
# ══════════════════════════════════════════════════════════════════════
print(SEP)
print("PHASE 2 — FEATURE REDESIGN & ABLATION STUDY")
print(SEP)
print("\n[1/6] Loading dataset...")

USE_COLS = [
    'timestamp', 'verdict', 'obs_point',
    'src_namespace', 'dst_namespace', 'src_pod', 'dst_pod',
    'src_identity', 'dst_identity', 'dst_port', 'src_port',
    'tcp_flags', 'is_reply', 'flow_label',
]

records = []
with open(DATASET, encoding='utf-8') as fh:
    for i, line in enumerate(fh):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            records.append({c: r.get(c) for c in USE_COLS})
        except Exception:
            pass
        if (i + 1) % 500_000 == 0:
            print(f"    ... {i+1:,} lines read")

df = pd.DataFrame(records)
del records

for c in CAT_COLS:
    df[c] = df[c].fillna('').astype(str)
df['dst_port']     = pd.to_numeric(df['dst_port'],     errors='coerce').fillna(0).astype(int)
df['src_port']     = pd.to_numeric(df['src_port'],     errors='coerce').fillna(0).astype(int)
df['src_identity'] = pd.to_numeric(df['src_identity'], errors='coerce').fillna(-1)
df['dst_identity'] = pd.to_numeric(df['dst_identity'], errors='coerce').fillna(-1)
df['is_reply']     = df['is_reply'].fillna(False).astype(bool)
df['verdict']      = df['verdict'].fillna('').astype(str)
df['ts']           = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
df['ts']           = df['ts'].fillna(pd.Timestamp('2026-01-01', tz='UTC'))

n_atk = (df['flow_label'] == 'attack').sum()
n_ben = (df['flow_label'] == 'benign').sum()
print(f"    Loaded {len(df):,} records  |  Attack: {n_atk:,}  Benign: {n_ben:,}")

# ══════════════════════════════════════════════════════════════════════
#  2. FLOW-LEVEL FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════
print("\n[2/6] Engineering flow-level features...")

df['cross_ns']          = (df['src_namespace'] != df['dst_namespace']).astype(np.int8)
df['is_sensitive_port'] = df['dst_port'].isin(SENSITIVE_PORTS).astype(np.int8)
df['has_syn']           = df['tcp_flags'].apply(
    lambda x: int('SYN' in x) if isinstance(x, list) else 0).astype(np.int8)
df['has_fin']           = df['tcp_flags'].apply(
    lambda x: int('FIN' in x) if isinstance(x, list) else 0).astype(np.int8)

# Sort by time — mandatory for forward-chaining
df = df.sort_values('ts').reset_index(drop=True)
n = len(df)
df['time_fold'] = pd.cut(np.arange(n), bins=N_FOLDS, labels=False).astype(int)
y_all = (df['flow_label'] == 'attack').astype(int).values

print(f"    Fold attack distribution:")
for fid in range(N_FOLDS):
    atk = y_all[df['time_fold'].values == fid].sum()
    print(f"      Fold {fid+1}: {(df['time_fold']==fid).sum():>8,} flows  |  {atk} attacks")

# ══════════════════════════════════════════════════════════════════════
#  3. WINDOW-BASED FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════
print("\n[3/6] Building window-based behavioral features...")
print("    10-second windows ...")
df = build_window_features_fast(df, window_sec=10)
# Rename to avoid collision with 60s
df.rename(columns={c: c + '_10s' for c in WINDOW_FEATURE_NAMES}, inplace=True)

print("    60-second windows ...")
df = build_window_features_fast(df, window_sec=60)
df.rename(columns={c: c + '_60s' for c in WINDOW_FEATURE_NAMES}, inplace=True)

print(f"    Window features built. Non-zero 10s rows: "
      f"{(df['w_conn_count_10s'] > 0).sum():,}")
print(f"    Non-zero 60s rows: "
      f"{(df['w_conn_count_60s'] > 0).sum():,}")

# Attack rows should have higher feature values — quick check
att_mask = df['flow_label'] == 'attack'
print(f"\n    Mean window features (attack vs benign) — 10s:")
for col in WIN_FEATURES_10s[:5]:
    a_mean = df.loc[att_mask,  col].mean()
    b_mean = df.loc[~att_mask, col].mean()
    print(f"      {col:<35} attack={a_mean:.4f}  benign={b_mean:.6f}")

# ══════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════

def encode_fold(df_train, df_test):
    """LabelEncoder fit on training data only; OOV → sentinel."""
    tr, te = df_train.copy(), df_test.copy()
    for col in CAT_COLS:
        enc = LabelEncoder().fit(tr[col])
        tr[col + '_enc'] = enc.transform(tr[col]).astype(np.int32)
        oov = len(enc.classes_)
        te[col + '_enc'] = te[col].map(
            {v: i for i, v in enumerate(enc.classes_)}
        ).fillna(oov).astype(np.int32)
    return tr, te


def run_forward_cv(df, y_all, feature_set, label=""):
    """
    Forward-chaining CV over N_FOLDS.
    Returns (fold_metrics_list, y_true_all, y_score_all).
    """
    fold_metrics  = []
    all_y_true    = []
    all_y_score   = []

    needs_encoding = any('_enc' in f for f in feature_set)

    for fold_id in range(1, N_FOLDS):
        train_mask = (df['time_fold'] < fold_id).values
        test_mask  = (df['time_fold'] == fold_id).values

        if train_mask.sum() == 0:
            continue

        y_train = y_all[train_mask]
        y_test  = y_all[test_mask]

        if y_test.sum() == 0:
            print(f"  [{label}] Fold {fold_id+1}: no attacks — skipped")
            continue

        # Encode if needed
        if needs_encoding:
            df_tr, df_te = encode_fold(
                df[train_mask].reset_index(drop=True),
                df[test_mask].reset_index(drop=True),
            )
        else:
            df_tr = df[train_mask].reset_index(drop=True)
            df_te = df[test_mask].reset_index(drop=True)

        # Numeric coercion
        for col in feature_set:
            df_tr[col] = pd.to_numeric(df_tr[col], errors='coerce').fillna(-1)
            df_te[col] = pd.to_numeric(df_te[col], errors='coerce').fillna(-1)

        X_tr = df_tr[feature_set].values
        X_te = df_te[feature_set].values

        clf = RandomForestClassifier(**RF_PARAMS)
        clf.fit(X_tr, y_train)

        y_pred  = clf.predict(X_te)
        y_score = clf.predict_proba(X_te)[:, 1]

        tp = int(((y_pred == 1) & (y_test == 1)).sum())
        fp = int(((y_pred == 1) & (y_test == 0)).sum())
        fn = int(((y_pred == 0) & (y_test == 1)).sum())
        tn = int(((y_pred == 0) & (y_test == 0)).sum())
        prec = tp / (tp + fp)  if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn)  if (tp + fn) > 0 else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0
        fpr  = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        fold_metrics.append(dict(
            fold=fold_id+1, test_attacks=int(y_test.sum()),
            precision=prec, recall=rec, f1=f1, fpr=fpr,
            tp=tp, fp=fp, fn=fn, tn=tn
        ))
        all_y_true.extend(y_test.tolist())
        all_y_score.extend(y_score.tolist())

        print(f"  [{label}] Fold {fold_id+1}:  attacks={y_test.sum():3d} | "
              f"P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  FPR={fpr:.6f}")

    return fold_metrics, np.array(all_y_true), np.array(all_y_score)


def mean_std(fold_metrics, key):
    vals = np.array([m[key] for m in fold_metrics])
    return vals.mean(), vals.std()


def print_fold_summary(fold_metrics, label):
    print(f"\n  ── {label} ──")
    if not fold_metrics:
        print("  (no valid folds)")
        return
    print(f"  {'Metric':<12} {'Mean':>8} {'Std':>8}")
    print(f"  {'-'*30}")
    for k in ['precision', 'recall', 'f1', 'fpr']:
        m, s = mean_std(fold_metrics, k)
        print(f"  {k:<12} {m:>8.4f} {s:>8.4f}")


# ══════════════════════════════════════════════════════════════════════
#  4A. FLOW-LEVEL ABLATIONS
# ══════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("A. FLOW-LEVEL FEATURE ABLATIONS (forward-chaining CV)")
print(SEP)

ablation_results = {}

for abl_label, feat_set in FLOW_ABLATIONS.items():
    print(f"\n{'─'*60}")
    print(f"  {abl_label}  ({len(feat_set)} features)")
    print(f"  Features: {feat_set}")
    print(f"{'─'*60}")

    fm, yt, ys = run_forward_cv(df, y_all, feat_set, label=abl_label[:20])
    print_fold_summary(fm, abl_label)

    if len(yt) > 0 and yt.sum() > 0:
        auprc = float(average_precision_score(yt, ys))
    else:
        auprc = float('nan')

    p_mean, p_std = mean_std(fm, 'precision') if fm else (0, 0)
    r_mean, r_std = mean_std(fm, 'recall')    if fm else (0, 0)
    f_mean, f_std = mean_std(fm, 'f1')        if fm else (0, 0)
    fpr_mean, _   = mean_std(fm, 'fpr')       if fm else (0, 0)

    ablation_results[abl_label] = {
        'features': feat_set,
        'n_features': len(feat_set),
        'folds': fm,
        'auprc':          auprc,
        'mean_precision': p_mean, 'std_precision': p_std,
        'mean_recall':    r_mean, 'std_recall':    r_std,
        'mean_f1':        f_mean, 'std_f1':        f_std,
        'mean_fpr':       fpr_mean,
        'y_true':  yt.tolist(),
        'y_score': ys.tolist(),
    }
    print(f"\n  AUPRC = {auprc:.4f}")

# ══════════════════════════════════════════════════════════════════════
#  4B. WINDOW-BASED RF (10s and 60s)
# ══════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("B. WINDOW-BASED BEHAVIORAL FEATURES (10s and 60s)")
print(SEP)

window_results = {}

for wlabel, wfeats in [('10s window', WIN_FEATURES_10s),
                        ('60s window', WIN_FEATURES_60s)]:
    print(f"\n{'─'*60}")
    print(f"  {wlabel}  ({len(wfeats)} features)")
    print(f"  Features: {wfeats}")
    print(f"{'─'*60}")

    fm_w, yt_w, ys_w = run_forward_cv(df, y_all, wfeats, label=wlabel)
    print_fold_summary(fm_w, wlabel)

    auprc_w = float(average_precision_score(yt_w, ys_w)) \
        if len(yt_w) > 0 and yt_w.sum() > 0 else float('nan')

    p_m, p_s = mean_std(fm_w, 'precision') if fm_w else (0, 0)
    r_m, r_s = mean_std(fm_w, 'recall')    if fm_w else (0, 0)
    f_m, f_s = mean_std(fm_w, 'f1')        if fm_w else (0, 0)
    fpr_m, _ = mean_std(fm_w, 'fpr')       if fm_w else (0, 0)

    window_results[wlabel] = {
        'features': wfeats,
        'folds': fm_w,
        'auprc':          auprc_w,
        'mean_precision': p_m, 'std_precision': p_s,
        'mean_recall':    r_m, 'std_recall':    r_s,
        'mean_f1':        f_m, 'std_f1':        f_s,
        'mean_fpr':       fpr_m,
        'y_true':  yt_w.tolist(),
        'y_score': ys_w.tolist(),
    }
    print(f"\n  AUPRC = {auprc_w:.4f}")

# ══════════════════════════════════════════════════════════════════════
#  5. FEATURE IMPORTANCE PLOTS
# ══════════════════════════════════════════════════════════════════════
print(f"\n[5/6] Training final RF models for feature importance...")

def plot_feature_importance(feat_names, X, y, title, out_path):
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(X, y)
    imps = clf.feature_importances_

    fi = sorted(zip(feat_names, imps), key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(10, max(4, len(fi) * 0.45)))
    colors = []
    for f, _ in fi:
        if 'dst' in f:       colors.append('#C65D35')
        elif 'src' in f:     colors.append('#1F4E79')
        elif 'w_' in f:      colors.append('#2E8B57')
        else:                colors.append('#888888')

    bars = ax.barh([f for f, _ in fi], [v for _, v in fi],
                   color=colors, edgecolor='none', height=0.65)
    for bar, (_, val) in zip(bars, fi):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=8)
    ax.set_xlabel('Mean Gini decrease')
    ax.set_title(title)
    plt.tight_layout()
    for ext in ('pdf', 'png'):
        plt.savefig(f'{out_path}.{ext}', dpi=150, bbox_inches='tight')
    plt.close()
    return dict(zip(feat_names, imps.tolist()))

# Encode full dataset for retrain (acceptable — not an eval step)
df_enc = df.copy()
for col in CAT_COLS:
    enc = LabelEncoder().fit(df_enc[col])
    df_enc[col + '_enc'] = enc.transform(df_enc[col]).astype(np.int32)
for col in FEAT_A:
    df_enc[col] = pd.to_numeric(df_enc[col], errors='coerce').fillna(-1)

y_arr = (df_enc['flow_label'] == 'attack').astype(int).values

# Flow-level importance
print("  Flow-level features (13)...")
flow_imp = plot_feature_importance(
    FEAT_A, df_enc[FEAT_A].values, y_arr,
    'Flow-level feature importances  (orange=dst, blue=src, grey=other)',
    f'{OUT_DIR}phase2_feature_importance_flow'
)
print(f"  Saved → {OUT_DIR}phase2_feature_importance_flow.pdf / .png")

# Window 10s importance
print("  Window features (10s)...")
for col in WIN_FEATURES_10s:
    df_enc[col] = pd.to_numeric(df_enc[col], errors='coerce').fillna(0)
win10_imp = plot_feature_importance(
    WIN_FEATURES_10s, df_enc[WIN_FEATURES_10s].values, y_arr,
    'Window (10s) behavioral feature importances  (green=window features)',
    f'{OUT_DIR}phase2_feature_importance_window10s'
)
print(f"  Saved → {OUT_DIR}phase2_feature_importance_window10s.pdf / .png")

# Window 60s importance
print("  Window features (60s)...")
for col in WIN_FEATURES_60s:
    df_enc[col] = pd.to_numeric(df_enc[col], errors='coerce').fillna(0)
win60_imp = plot_feature_importance(
    WIN_FEATURES_60s, df_enc[WIN_FEATURES_60s].values, y_arr,
    'Window (60s) behavioral feature importances  (green=window features)',
    f'{OUT_DIR}phase2_feature_importance_window60s'
)
print(f"  Saved → {OUT_DIR}phase2_feature_importance_window60s.pdf / .png")

# ══════════════════════════════════════════════════════════════════════
#  5B. COMBINED PR CURVE PLOT
# ══════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 6))

COLORS = {
    '(a) Full 13 features':           '#1F4E79',
    '(b) No obs_point':               '#2E74B5',
    '(c) No identity/name features':  '#5BA3D9',
    '(d) No obs_point + no identity': '#A8C8E8',
    '10s window':                     '#2E8B57',
    '60s window':                     '#76C893',
}
STYLES = {
    '(a) Full 13 features':           '-',
    '(b) No obs_point':               '--',
    '(c) No identity/name features':  '-.',
    '(d) No obs_point + no identity': ':',
    '10s window':                     '-',
    '60s window':                     '--',
}

baseline_auprc = float(y_all.mean())
ax.axhline(baseline_auprc, color='gray', lw=1, ls=':', label=f'Baseline={baseline_auprc:.4f}')

all_plot = {**ablation_results, **window_results}
for lbl, res in all_plot.items():
    yt = np.array(res['y_true'])
    ys = np.array(res['y_score'])
    if len(yt) == 0 or yt.sum() == 0:
        continue
    prec, rec, _ = precision_recall_curve(yt, ys)
    auprc = res['auprc']
    ax.plot(rec, prec, color=COLORS.get(lbl, 'black'),
            lw=2, ls=STYLES.get(lbl, '-'),
            label=f'{lbl}  (AUPRC={auprc:.3f})')

ax.set_xlabel('Recall', fontsize=11)
ax.set_ylabel('Precision', fontsize=11)
ax.set_title('Phase 2 — PR curves: flow ablations vs window features', fontsize=12)
ax.legend(fontsize=8, loc='upper right')
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
ax.grid(True, alpha=0.3)
plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(f'{OUT_DIR}phase2_pr_curves.{ext}', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  Saved → {OUT_DIR}phase2_pr_curves.pdf / .png")

# ══════════════════════════════════════════════════════════════════════
#  6. SAVE RESULTS JSON
# ══════════════════════════════════════════════════════════════════════
print(f"\n[6/6] Saving results...")

# Strip y_true/y_score from JSON (too large)
def clean_for_json(d):
    return {k: v for k, v in d.items() if k not in ('y_true', 'y_score', 'folds')}

results = {
    'eval_protocol': 'forward-chaining CV, per-fold LabelEncoder',
    'n_folds': N_FOLDS,
    'flow_ablations': {k: clean_for_json(v) for k, v in ablation_results.items()},
    'window_features': {k: clean_for_json(v) for k, v in window_results.items()},
    'flow_feature_importances':      flow_imp,
    'window_10s_feature_importances': win10_imp,
    'window_60s_feature_importances': win60_imp,
    'baseline_auprc': baseline_auprc,
}

with open(f'{OUT_DIR}phase2_results.json', 'w') as fh:
    json.dump(results, fh, indent=2)
print(f"  Saved → {OUT_DIR}phase2_results.json")

# ══════════════════════════════════════════════════════════════════════
#  PAPER-READY SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("PAPER-READY RESULTS TABLE — Phase 2")
print(SEP)

all_rows = [
    ('Flow-level ablations', ablation_results),
    ('Window-based features', window_results),
]

header = f"{'Feature set':<36} {'AUPRC':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'FPR':>10}  N_feat"
print(f"\n{header}")
print("─" * 85)

for section_label, res_dict in all_rows:
    print(f"\n  [{section_label}]")
    for lbl, res in res_dict.items():
        auprc = res['auprc']
        p     = res['mean_precision']
        r     = res['mean_recall']
        f1    = res['mean_f1']
        fpr   = res['mean_fpr']
        nf    = res.get('n_features', len(res.get('features', [])))
        marker = ""
        if '(a)' in lbl:
            marker = "  ← baseline"
        elif lbl in ('10s window', '60s window'):
            marker = "  ← behavioral"
        print(f"  {lbl:<36} {auprc:>7.4f} {p:>7.4f} {r:>7.4f} {f1:>7.4f} {fpr:>10.6f}  {nf}{marker}")

# Compute AUPRC drops from baseline (a)
base_auprc = ablation_results['(a) Full 13 features']['auprc']
print(f"\n  AUPRC drops relative to (a) Full 13 features (AUPRC={base_auprc:.4f}):")
for lbl, res in ablation_results.items():
    if '(a)' in lbl:
        continue
    drop = base_auprc - res['auprc']
    pct  = 100 * drop / base_auprc if base_auprc > 0 else 0
    print(f"    {lbl:<36}  Δ={drop:+.4f}  ({pct:+.1f}%)")

print(f"\n  Window vs flow-level baseline (AUPRC={base_auprc:.4f}):")
for lbl, res in window_results.items():
    diff = res['auprc'] - base_auprc
    pct  = 100 * diff / base_auprc if base_auprc > 0 else 0
    print(f"    {lbl:<36}  Δ={diff:+.4f}  ({pct:+.1f}%)")

# ── Interpretation note for paper ────────────────────────────────
print(f"""
{SEP}
INTERPRETATION — Testbed memorization vs. real behavior detection
{SEP}

(a) Full 13 features include src/dst_namespace_enc, src/dst_pod_enc, and
    src/dst_identity. In a single-cluster testbed, each attacker pod always
    has the same namespace ("attacker") and the same Cilium security identity
    integer. The RF can achieve high recall simply by memorizing these
    constant identifiers — not by learning attack BEHAVIOR.

    Evidence: AUPRC drops when these features are removed (ablation c/d).
    The magnitude of the drop reveals how much performance depended on
    testbed-specific constants rather than behavioral signals.

(b) obs_point_enc is associated with label (χ²=2610, p<0.001) because
    cross-namespace attack flows naturally appear at TO_OVERLAY. Removing it
    (ablation b) tests whether the model was using this structural proxy.

(c) Window-based features (10s, 60s) capture behavioral patterns: unusually
    high unique-destination counts, cross-namespace ratios, and sensitive-port
    hit rates within a short time window. These are inherently generalizable
    — an attacker in a different namespace or pod would still show elevated
    window statistics.

    If window AUPRC ≈ flow AUPRC: the behavioral signal is real.
    If window AUPRC << flow AUPRC: most of the flow-level signal came from
    identity/name memorization.

Use these comparisons to justify your Phase 3 feature design choices in the paper.
{SEP}
ALL DONE — outputs in detection/phase2_*
{SEP}
""")
