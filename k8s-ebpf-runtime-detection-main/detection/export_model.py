"""
Export the trained Random Forest model and fitted label encoders.

Trains on the FULL labeled dataset with the same 13 features, hyper-parameters,
and random seed (42) as the full-data retrain in revised_eval.py — i.e. the
model behind the feature-importance analysis (Table 9). Run after placing
dataset/research_dataset_v4.jsonl.

Outputs:
  detection/rf_model.joblib        {'model': RandomForestClassifier, 'features': [...]}
  detection/label_encoders.joblib  {col: LabelEncoder}
"""
import json
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

DATASET = 'dataset/research_dataset_v4.jsonl'
SENSITIVE_PORTS = {5432, 3306, 27017, 6379, 9200, 2379, 2380}
ENCODED = ['src_namespace', 'dst_namespace', 'src_pod', 'dst_pod', 'obs_point']
FEATURES = [
    'src_namespace_enc', 'dst_namespace_enc', 'src_pod_enc', 'dst_pod_enc',
    'dst_port', 'src_port', 'cross_ns', 'is_sensitive_port',
    'obs_point_enc', 'has_syn', 'has_fin', 'src_identity', 'dst_identity',
]

print(f"[*] Loading {DATASET} ...")
records = []
with open(DATASET) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            pass
df = pd.DataFrame(records)
print(f"    {len(df):,} records")

for col in ENCODED:
    df[col] = df[col].fillna('')

le = {}
for col in ENCODED:
    le[col] = LabelEncoder()
    df[col + '_enc'] = le[col].fit_transform(df[col])

df['cross_ns'] = (df['src_namespace'] != df['dst_namespace']).astype(int)
df['is_sensitive_port'] = df['dst_port'].isin(SENSITIVE_PORTS).astype(int)
df['has_syn'] = df['tcp_flags'].apply(lambda x: int('SYN' in x) if isinstance(x, list) else 0)
df['has_fin'] = df['tcp_flags'].apply(lambda x: int('FIN' in x) if isinstance(x, list) else 0)

for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(-1)

X = df[FEATURES].values
y = (df['flow_label'] == 'attack').astype(int).values

print("[*] Training Random Forest on the full dataset (seed=42) ...")
clf = RandomForestClassifier(
    n_estimators=100, max_depth=12, min_samples_leaf=2,
    class_weight='balanced', random_state=42, n_jobs=-1,
)
clf.fit(X, y)

joblib.dump({'model': clf, 'features': FEATURES}, 'detection/rf_model.joblib')
joblib.dump(le, 'detection/label_encoders.joblib')
print("[*] Saved → detection/rf_model.joblib, detection/label_encoders.joblib")
