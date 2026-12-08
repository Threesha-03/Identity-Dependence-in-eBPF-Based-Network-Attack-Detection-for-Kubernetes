"""
phase2_features.py  —  Phase 2: Window-based behavioral feature engineering
============================================================================
Builds per-source-pod aggregated features over two tumbling time windows
(10 s and 60 s) and returns a flow-indexed DataFrame ready for RF training.

Window features computed PER (src_namespace/src_pod, window):
  1.  unique_dst_count      — distinct destination pods contacted
  2.  unique_ns_count       — distinct destination namespaces contacted
  3.  unique_port_count     — distinct destination ports used
  4.  conn_count            — total eligible flows in window
  5.  sensitive_port_ratio  — fraction of flows to sensitive ports
  6.  dst_entropy           — Shannon entropy of destination pod distribution
  7.  mean_iat_s            — mean inter-arrival time in seconds
  8.  syn_ratio             — SYN flows / total flows
  9.  fin_ratio             — FIN flows / total flows
  10. cross_ns_ratio        — cross-namespace flows / total flows

Each flow inherits the feature vector of the window it falls into.
Flows with no window context (first window of a pod with < 2 events)
receive zeros.

Usage (imported by phase2_eval.py — not run standalone):
    from phase2_features import build_window_features
    df_10s  = build_window_features(df, window_sec=10)
    df_60s  = build_window_features(df, window_sec=60)

Can also be run directly for a quick sanity check:
    python phase2_features.py
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy
import warnings
warnings.filterwarnings('ignore')

SENSITIVE_PORTS = {5432, 3306, 27017, 6379, 9200, 2379, 2380}

WINDOW_FEATURE_NAMES = [
    'w_unique_dst_count',
    'w_unique_ns_count',
    'w_unique_port_count',
    'w_conn_count',
    'w_sensitive_port_ratio',
    'w_dst_entropy',
    'w_mean_iat_s',
    'w_syn_ratio',
    'w_fin_ratio',
    'w_cross_ns_ratio',
]


def _entropy(series: pd.Series) -> float:
    """Shannon entropy (nats) of value counts in a Series."""
    vc = series.value_counts(normalize=True).values
    if len(vc) <= 1:
        return 0.0
    return float(scipy_entropy(vc))


def build_window_features(df: pd.DataFrame, window_sec: int = 10) -> pd.DataFrame:
    """
    Aggregate per-(src_key, time_window) behavioral features and join
    back to the original flow-level DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: ts (datetime64[ns, UTC]), src_namespace,
        src_pod, dst_namespace, dst_pod, dst_port, tcp_flags (list),
        is_reply (bool), verdict (str), flow_label (str).
    window_sec : int
        Tumbling window size in seconds (10 or 60).

    Returns
    -------
    pd.DataFrame
        Original df with 10 new columns (WINDOW_FEATURE_NAMES) appended.
        Flows that are replies or non-FORWARDED get zero feature vectors.
    """
    w = f'{window_sec}s'

    # Work on a lightweight subset; keep original index for join-back
    cols_needed = ['ts', 'src_namespace', 'src_pod',
                   'dst_namespace', 'dst_pod', 'dst_port',
                   'tcp_flags', 'is_reply', 'verdict', 'flow_label']
    sub = df[cols_needed].copy()

    # Only eligible flows contribute to windows
    eligible_mask = (
        (~sub['is_reply']) &
        (sub['verdict'] == 'FORWARDED') &
        (sub['dst_namespace'] != '') &
        (sub['dst_port'] != 0)
    )
    el = sub[eligible_mask].copy()

    # Derived columns for aggregation
    el['src_key']    = el['src_namespace'] + '/' + el['src_pod']
    el['is_sens']    = el['dst_port'].isin(SENSITIVE_PORTS).astype(np.int8)
    el['is_cross']   = (el['src_namespace'] != el['dst_namespace']).astype(np.int8)
    el['has_syn']    = el['tcp_flags'].apply(
        lambda x: int('SYN' in x) if isinstance(x, list) else 0).astype(np.int8)
    el['has_fin']    = el['tcp_flags'].apply(
        lambda x: int('FIN' in x) if isinstance(x, list) else 0).astype(np.int8)
    el['ts_sec']     = el['ts'].astype(np.int64) / 1e9   # unix seconds (float)

    # ── Per-window aggregation ────────────────────────────────────
    # Assign each eligible flow a window bucket
    el = el.set_index('ts').sort_index()

    records_out = []

    for src_key, grp in el.groupby('src_key'):
        # Resample within each source pod using fixed tumbling windows
        grp = grp.sort_index()

        # Build window-period index using pd.Grouper
        grp['_wbin'] = grp.index.floor(w)

        for wbin, wgrp in grp.groupby('_wbin'):
            n = len(wgrp)
            if n == 0:
                continue

            # 1. unique_dst_count
            unique_dst = wgrp['dst_pod'].nunique()
            # 2. unique_ns_count
            unique_ns  = wgrp['dst_namespace'].nunique()
            # 3. unique_port_count
            unique_port = wgrp['dst_port'].nunique()
            # 4. conn_count
            conn_count = n
            # 5. sensitive_port_ratio
            sens_ratio = wgrp['is_sens'].mean()
            # 6. dst_entropy
            dst_ent = _entropy(wgrp['dst_pod'])
            # 7. mean_iat_s
            ts_vals = wgrp['ts_sec'].values
            if len(ts_vals) >= 2:
                mean_iat = float(np.diff(ts_vals).mean())
            else:
                mean_iat = 0.0
            # 8. syn_ratio
            syn_ratio = wgrp['has_syn'].mean()
            # 9. fin_ratio
            fin_ratio = wgrp['has_fin'].mean()
            # 10. cross_ns_ratio
            cross_ratio = wgrp['is_cross'].mean()

            # Store original indices for join-back
            for orig_idx in wgrp.index:
                records_out.append({
                    '__orig_idx': orig_idx,
                    'w_unique_dst_count':     unique_dst,
                    'w_unique_ns_count':      unique_ns,
                    'w_unique_port_count':    unique_port,
                    'w_conn_count':           conn_count,
                    'w_sensitive_port_ratio': sens_ratio,
                    'w_dst_entropy':          dst_ent,
                    'w_mean_iat_s':           mean_iat,
                    'w_syn_ratio':            syn_ratio,
                    'w_fin_ratio':            fin_ratio,
                    'w_cross_ns_ratio':       cross_ratio,
                })

    if not records_out:
        # No eligible flows — return zeros
        for col in WINDOW_FEATURE_NAMES:
            df[col] = 0.0
        return df

    feat_df = pd.DataFrame(records_out).set_index('__orig_idx')
    feat_df = feat_df[~feat_df.index.duplicated(keep='first')]

    # Reset df index to integer for safe join
    df_out = df.copy().reset_index(drop=True)
    # The eligible sub had its index reset too — need to map back via position
    # Re-derive eligible positions in the reset df
    eligible_positions = df_out.index[
        (~df_out['is_reply']) &
        (df_out['verdict'] == 'FORWARDED') &
        (df_out['dst_namespace'] != '') &
        (df_out['dst_port'] != 0)
    ]

    # Build a mapping from ts-based index (used in feat_df) to positional index
    # The eligible sub used ts as index — map via position order
    el_reset = el.reset_index()  # ts becomes a column again
    el_reset.index = eligible_positions  # align positional indices

    # For each WINDOW_FEATURE_NAMES col, fill eligible rows, rest = 0
    for col in WINDOW_FEATURE_NAMES:
        df_out[col] = 0.0

    # feat_df index = ts values; map back through el_reset
    ts_to_pos = pd.Series(el_reset.index, index=el_reset['ts'])
    ts_to_pos = ts_to_pos[~ts_to_pos.index.duplicated(keep='first')]

    for col in WINDOW_FEATURE_NAMES:
        # feat_df has ts index; map to positional
        val_series = feat_df[col]
        for ts_val, feat_val in val_series.items():
            if ts_val in ts_to_pos.index:
                pos = ts_to_pos[ts_val]
                df_out.at[pos, col] = feat_val

    return df_out


def build_window_features_fast(df: pd.DataFrame, window_sec: int = 10) -> pd.DataFrame:
    """
    Faster vectorised version using pandas resample on a per-source groupby.
    Avoids the Python loop over (src_key, wbin) pairs for large datasets.

    Same output contract as build_window_features().
    """
    w = f'{window_sec}s'

    df_out = df.copy().reset_index(drop=True)
    for col in WINDOW_FEATURE_NAMES:
        df_out[col] = np.float32(0)

    eligible_mask = (
        (~df_out['is_reply']) &
        (df_out['verdict'] == 'FORWARDED') &
        (df_out['dst_namespace'].fillna('') != '') &
        (df_out['dst_port'].fillna(0) != 0)
    )

    el = df_out[eligible_mask].copy()
    el['src_key']  = el['src_namespace'] + '/' + el['src_pod']
    el['is_sens']  = el['dst_port'].isin(SENSITIVE_PORTS).astype(np.float32)
    el['is_cross'] = (el['src_namespace'] != el['dst_namespace']).astype(np.float32)
    el['has_syn']  = el['tcp_flags'].apply(
        lambda x: int('SYN' in x) if isinstance(x, list) else 0).astype(np.float32)
    el['has_fin']  = el['tcp_flags'].apply(
        lambda x: int('FIN' in x) if isinstance(x, list) else 0).astype(np.float32)
    el['ts_sec']   = el['ts'].astype(np.int64) / 1e9

    # Assign window bin label per row
    el['_wbin'] = el['ts'].dt.floor(w)

    # Group by (src_key, window_bin) — fully vectorised
    grp_keys = ['src_key', '_wbin']

    # Aggregations that are simple (sum, count, mean)
    agg_simple = el.groupby(grp_keys).agg(
        w_conn_count           =('is_sens',   'count'),
        w_sensitive_port_ratio =('is_sens',   'mean'),
        w_syn_ratio            =('has_syn',   'mean'),
        w_fin_ratio            =('has_fin',   'mean'),
        w_cross_ns_ratio       =('is_cross',  'mean'),
        w_unique_dst_count     =('dst_pod',   'nunique'),
        w_unique_ns_count      =('dst_namespace', 'nunique'),
        w_unique_port_count    =('dst_port',  'nunique'),
    ).reset_index()

    # mean_iat: needs sorted ts within group
    def _mean_iat(s):
        sv = np.sort(s.values.astype(np.float64))
        return float(np.diff(sv).mean()) if len(sv) >= 2 else 0.0

    iat = el.groupby(grp_keys)['ts_sec'].apply(_mean_iat).reset_index()
    iat.columns = ['src_key', '_wbin', 'w_mean_iat_s']

    # dst_entropy: needs value_counts within group
    def _dst_ent(s):
        vc = s.value_counts(normalize=True).values
        return float(scipy_entropy(vc)) if len(vc) > 1 else 0.0

    dent = el.groupby(grp_keys)['dst_pod'].apply(_dst_ent).reset_index()
    dent.columns = ['src_key', '_wbin', 'w_dst_entropy']

    # Merge all aggregations
    win_df = agg_simple.merge(iat,  on=grp_keys, how='left') \
                       .merge(dent, on=grp_keys, how='left')
    win_df[['w_mean_iat_s', 'w_dst_entropy']] = \
        win_df[['w_mean_iat_s', 'w_dst_entropy']].fillna(0)

    # Join back to eligible rows by (src_key, _wbin)
    el2 = el[['src_key', '_wbin']].copy()
    el2 = el2.merge(win_df, on=grp_keys, how='left')
    el2.index = el.index  # preserve original positional index

    for col in WINDOW_FEATURE_NAMES:
        df_out.loc[eligible_mask, col] = el2[col].values

    return df_out


# ── Standalone sanity-check ───────────────────────────────────────
if __name__ == '__main__':
    import sys

    DATASET  = 'dataset/research_dataset_v4.jsonl'
    SAMPLE_N = 200_000   # read only first N lines for quick check

    USE_COLS = ['timestamp', 'verdict', 'obs_point',
                'src_namespace', 'dst_namespace', 'src_pod', 'dst_pod',
                'src_identity', 'dst_identity', 'dst_port', 'src_port',
                'tcp_flags', 'is_reply', 'flow_label']

    print(f"[sanity] Loading first {SAMPLE_N:,} rows of {DATASET} ...")
    records = []
    with open(DATASET, encoding='utf-8') as fh:
        for i, line in enumerate(fh):
            if i >= SAMPLE_N:
                break
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                records.append({c: r.get(c) for c in USE_COLS})
            except Exception:
                pass

    df = pd.DataFrame(records)
    for c in ['src_namespace', 'dst_namespace', 'src_pod', 'dst_pod', 'obs_point']:
        df[c] = df[c].fillna('').astype(str)
    df['dst_port']  = pd.to_numeric(df['dst_port'],  errors='coerce').fillna(0).astype(int)
    df['src_port']  = pd.to_numeric(df['src_port'],  errors='coerce').fillna(0).astype(int)
    df['is_reply']  = df['is_reply'].fillna(False).astype(bool)
    df['verdict']   = df['verdict'].fillna('').astype(str)
    df['ts']        = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    df['ts']        = df['ts'].fillna(pd.Timestamp('2026-01-01', tz='UTC'))
    df              = df.sort_values('ts').reset_index(drop=True)

    print("[sanity] Building 10s window features ...")
    df10 = build_window_features_fast(df, window_sec=10)
    att_mask = df10['flow_label'] == 'attack'
    print(f"[sanity] Attack rows : {att_mask.sum()}")
    print("[sanity] Mean window features (attack vs benign):")
    print(df10.groupby('flow_label')[WINDOW_FEATURE_NAMES].mean().T.to_string())

    print("\n[sanity] Building 60s window features ...")
    df60 = build_window_features_fast(df, window_sec=60)
    print("[sanity] Done. Columns:", [c for c in df60.columns if c.startswith('w_')])
