import json, sys
from collections import defaultdict, Counter

SENSITIVE_PORTS   = {5432, 3306, 27017, 6379, 9200, 2379, 2380}
LATERAL_THRESHOLD = 8
REPEATED_THRESHOLD = 8
SCAN_PORT_THRESHOLD = 4

alerts = []
pod_unique_dst   = defaultdict(set)
pod_unique_ports = defaultdict(set)
pod_conn_count   = defaultdict(Counter)

def make_alert(rule, severity, r, detail):
    alerts.append({
        'rule': rule, 'severity': severity,
        'src_ns': r['src_namespace'], 'src_pod': r['src_pod'],
        'dst_ns': r['dst_namespace'], 'dst_pod': r['dst_pod'],
        'dst_port': r['dst_port'], 'detail': detail,
        'timestamp': r['timestamp'], 'label': r["flow_label"],
    })

def process(r):
    src_ns   = r.get('src_namespace', '')
    dst_ns   = r.get('dst_namespace', '')
    dst_port = r.get('dst_port', 0)
    src_key  = f"{src_ns}/{r.get('src_pod','')}"
    dst_key  = f"{dst_ns}/{r.get('dst_pod','')}:{dst_port}"

    if r.get('is_reply') or r.get('verdict') != 'FORWARDED':
        return
    if not src_ns and not dst_ns:
        return

    # Rule 1: cross-namespace DB access
    if src_ns and dst_ns and src_ns != dst_ns and dst_port in SENSITIVE_PORTS:
        make_alert('CROSS_NS_DB_ACCESS', 'HIGH', r,
                   f"{src_ns}→{dst_ns}:{dst_port}")

    # Rule 2: lateral movement
    if src_ns and dst_ns and src_ns != dst_ns:
        pod_unique_dst[src_key].add(f"{dst_ns}/{r.get('dst_pod','')}")
        if len(pod_unique_dst[src_key]) > LATERAL_THRESHOLD:
            make_alert('LATERAL_MOVEMENT', 'HIGH', r,
                       f"{src_key} → {len(pod_unique_dst[src_key])} unique cross-ns dsts")
            pod_unique_dst[src_key] = set()

    # Rule 3: connection flood
    pod_conn_count[src_key][dst_key] += 1
    if pod_conn_count[src_key][dst_key] == REPEATED_THRESHOLD:
        make_alert('CONNECTION_FLOOD', 'MEDIUM', r,
                   f"{src_key} → {dst_key} ({REPEATED_THRESHOLD}+ times)")

    # Rule 4: port scan
    pod_unique_ports[src_key].add(dst_port)
    if len(pod_unique_ports[src_key]) > SCAN_PORT_THRESHOLD:
        make_alert('PORT_SCAN', 'MEDIUM', r,
                   f"{src_key} probed {len(pod_unique_ports[src_key])} ports")
        pod_unique_ports[src_key] = set()

dataset = sys.argv[1] if len(sys.argv) > 1 else 'dataset/research_dataset_v1.jsonl'
print(f"[*] Loading: {dataset}")

total_attack = total_benign = processed = 0
with open(dataset) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            if r["flow_label"] == 'attack':
                total_attack += 1
            else:
                total_benign += 1
            process(r)
            processed += 1
            if processed % 500_000 == 0:
                print(f"  ... {processed:,} flows, {len(alerts):,} alerts so far")
        except Exception as e:
            pass

print(f"[*] Done. {processed:,} flows, {len(alerts):,} alerts\n")

tp = sum(1 for a in alerts if a['label'] == 'attack')
fp = sum(1 for a in alerts if a['label'] == 'benign')
precision = tp/(tp+fp) if (tp+fp) > 0 else 0
recall    = tp/total_attack if total_attack > 0 else 0
f1        = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0
fpr       = fp/total_benign if total_benign > 0 else 0

print("=== Rule-based detector v2 ===")
print(f"  Flows processed : {processed:,}")
print(f"  Alerts fired    : {len(alerts):,}")
print(f"  True positives  : {tp:,}")
print(f"  False positives : {fp:,}")
print(f"  Precision       : {precision:.4f}")
print(f"  Recall          : {recall:.4f}")
print(f"  F1-score        : {f1:.4f}")
print(f"  FPR             : {fpr:.6f}")

print("\n=== Per-rule breakdown ===")
rule_counts = Counter(a['rule'] for a in alerts)
for rule, count in rule_counts.most_common():
    tp_r = sum(1 for a in alerts if a['rule'] == rule and a['label'] == 'attack')
    fp_r = count - tp_r
    prec_r = tp_r/(tp_r+fp_r) if count > 0 else 0
    print(f"  {rule:<25} total={count:>6,}  TP={tp_r:>5,}  FP={fp_r:>5,}  prec={prec_r:.3f}")

with open('detection/alerts_rule_v2.jsonl', 'w') as out:
    for a in alerts:
        out.write(json.dumps(a) + '\n')
print(f"\n[*] Saved → detection/alerts_rule_v2.jsonl")
