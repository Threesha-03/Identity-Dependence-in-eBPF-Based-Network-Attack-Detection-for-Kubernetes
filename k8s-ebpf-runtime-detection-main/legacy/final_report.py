import json
from pathlib import Path

rule_results = {
    'precision': 0.4234, 'recall': 0.7456,
    'f1': 0.5401, 'fpr': 0.000146,
    'tp': 340, 'fp': 463,
    'rules': {
        'CROSS_NS_DB_ACCESS':  {'tp': 324, 'fp': 425, 'prec': 0.433, 'rec': 0.711},
        'LATERAL_MOVEMENT':    {'tp':  10, 'fp':   8, 'prec': 0.556, 'rec': 0.022},
        'CONNECTION_FLOOD':    {'tp':   6, 'fp':  30, 'prec': 0.167, 'rec': 0.013},
    }
}

rf_results = {
    'precision': 0.4551, 'recall': 0.8901,
    'f1': 0.6022, 'fpr': 0.000153,
    'tp': 81, 'fp': 97, 'tn': 635837, 'fn': 10,
    'feature_importance': {
        'dst_ns_enc':       0.2300,
        'dst_identity':     0.2151,
        'dst_pod_enc':      0.1783,
        'dst_port':         0.0984,
        'src_pod_enc':      0.0718,
        'src_ns_enc':       0.0672,
        'is_sensitive_port':0.0502,
        'obs_enc':          0.0366,
        'src_identity':     0.0325,
        'cross_ns':         0.0090,
        'src_port':         0.0070,
        'has_fin':          0.0036,
        'has_syn':          0.0001,
    }
}

report = {
    'dataset': {
        'version': 'v4',
        'total_flows': 3180125,
        'attack_flows': 456,
        'benign_flows': 3179669,
        'attack_types': ['lateral_movement', 'unauthorized_db_access', 'privilege_escalation'],
        'misconfigurations': ['M1_no_network_policy', 'M2_excessive_rbac', 'M3_privileged_container'],
        'collection_tool': 'Hubble (Cilium)',
        'environment': 'kind 4-node Kubernetes cluster',
    },
    'rule_based_detector': rule_results,
    'random_forest_detector': rf_results,
    'comparison': {
        'winner_precision': 'Random Forest (+0.0317)',
        'winner_recall':    'Random Forest (+0.1445)',
        'winner_f1':        'Random Forest (+0.0621)',
        'winner_fpr':       'Rule-based    (-0.000007)',
        'key_finding': (
            'Destination identity (dst_ns, dst_pod, dst_identity) '
            'is the strongest discriminating feature, outweighing '
            'source identity — suggesting that what an attacker targets '
            'is more detectable than where they originate from.'
        ),
    }
}

out = Path('detection/final_report.json')
out.write_text(json.dumps(report, indent=2))

print("=== FINAL RESEARCH RESULTS ===")
print()
print("Dataset (v4)")
print(f"  Total flows    : {report['dataset']['total_flows']:,}")
print(f"  Attack flows   : {report['dataset']['attack_flows']:,}")
print(f"  Benign flows   : {report['dataset']['benign_flows']:,}")
print()
print(f"{'Metric':<12} {'Rule-based':>12} {'Random Forest':>14}")
print(f"{'─'*12} {'─'*12} {'─'*14}")
for m in ['precision', 'recall', 'f1', 'fpr']:
    rb = rule_results[m]
    rf = rf_results[m]
    winner = '← RF' if rf > rb else '← RB'
    if m == 'fpr':
        winner = '← RB' if rb < rf else '← RF'
    print(f"{m:<12} {rb:>12.4f} {rf:>14.4f}  {winner}")
print()
print("Key finding:")
print(f"  {report['comparison']['key_finding']}")
print()
print(f"[*] Full report → {out}")
