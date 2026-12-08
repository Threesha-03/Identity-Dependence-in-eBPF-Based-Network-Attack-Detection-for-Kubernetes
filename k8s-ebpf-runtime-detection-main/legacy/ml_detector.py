import json, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score,
                             f1_score, confusion_matrix,
                             classification_report)
from collections import Counter

print("[*] Loading dataset...")
records = []
with open('dataset/research_dataset_v4.jsonl') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        try:
            r = json.loads(line)
            records.append(r)
        except: pass

print(f"[*] Loaded {len(records):,} records")
df = pd.DataFrame(records)

# ── Feature engineering ────────────────────────────────────
# Encode categorical fields numerically
ns_map = {ns: i for i, ns in
          enumerate(df['src_namespace'].unique())}
pod_map = {p: i for i, p in
           enumerate(df['src_pod'].fillna('').unique())}
obs_map = {o: i for i, o in
           enumerate(df['obs_point'].fillna('').unique())}

df['src_ns_enc']  = df['src_namespace'].map(ns_map).fillna(-1)
df['dst_ns_enc']  = df['dst_namespace'].map(ns_map).fillna(-1)
df['src_pod_enc'] = df['src_pod'].fillna('').map(pod_map).fillna(-1)
df['dst_pod_enc'] = df['dst_pod'].fillna('').map(pod_map).fillna(-1)
df['obs_enc']     = df['obs_point'].fillna('').map(obs_map).fillna(-1)
df['cross_ns']    = (df['src_namespace'] != df['dst_namespace']).astype(int)
df['is_sensitive_port'] = df['dst_port'].isin(
    {5432, 3306, 27017, 6379, 9200, 2379, 2380}).astype(int)
df['has_syn']     = df['tcp_flags'].apply(
    lambda x: int('SYN' in x) if isinstance(x, list) else 0)
df['has_fin']     = df['tcp_flags'].apply(
    lambda x: int('FIN' in x) if isinstance(x, list) else 0)

FEATURES = [
    'src_ns_enc', 'dst_ns_enc', 'src_pod_enc', 'dst_pod_enc',
    'dst_port', 'src_port', 'cross_ns', 'is_sensitive_port',
    'obs_enc', 'has_syn', 'has_fin', 'src_identity', 'dst_identity',
]

X = df[FEATURES].fillna(-1).values
y = (df['flow_label'] == 'attack').astype(int).values

print(f"[*] Class distribution — attack: {y.sum():,}  benign: {(1-y).sum():,}")
print(f"[*] Features: {FEATURES}")

# ── Train/test split (80/20, stratified) ──────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n[*] Train: {len(X_train):,}  Test: {len(X_test):,}")
print(f"    Train attacks: {y_train.sum():,}  "
      f"Test attacks: {y_test.sum():,}")

# ── Train Random Forest ────────────────────────────────────
print("\n[*] Training Random Forest (100 trees)...")
clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
)
clf.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

tp = int(((y_pred == 1) & (y_test == 1)).sum())
fp = int(((y_pred == 1) & (y_test == 0)).sum())
tn = int(((y_pred == 0) & (y_test == 0)).sum())
fn = int(((y_pred == 0) & (y_test == 1)).sum())

precision = tp/(tp+fp) if (tp+fp) > 0 else 0
recall    = tp/(tp+fn) if (tp+fn) > 0 else 0
f1        = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0
fpr       = fp/(fp+tn) if (fp+tn) > 0 else 0

print("\n=== Random Forest — evaluation ===")
print(f"  Test flows      : {len(y_test):,}")
print(f"  Attack flows    : {y_test.sum():,}")
print(f"  Benign flows    : {(1-y_test).sum():,}")
print(f"  True positives  : {tp}")
print(f"  False positives : {fp}")
print(f"  True negatives  : {tn}")
print(f"  False negatives : {fn}")
print(f"  Precision       : {precision:.4f}")
print(f"  Recall          : {recall:.4f}")
print(f"  F1-score        : {f1:.4f}")
print(f"  FPR             : {fpr:.6f}")

print("\n=== Feature importance ===")
for feat, imp in sorted(zip(FEATURES, clf.feature_importances_),
                         key=lambda x: -x[1]):
    print(f"  {feat:<22} {imp:.4f}")

# Save comparison table
results = {
    'random_forest': {
        'precision': precision, 'recall': recall,
        'f1': f1, 'fpr': fpr, 'tp': tp, 'fp': fp,
        'tn': tn, 'fn': fn,
    }
}
with open('detection/ml_results.json', 'w') as out:
    json.dump(results, out, indent=2)
print("\n[*] Results saved → detection/ml_results.json")
