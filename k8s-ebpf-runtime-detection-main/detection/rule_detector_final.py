import json, sys
from collections import defaultdict, Counter

# Tuned thresholds based on dataset analysis
SENSITIVE_PORTS      = {5432, 3306, 27017, 6379, 9200, 2379, 2380}
REPEATED_THRESHOLD   = 6    # same src→dst:port
LATERAL_THRESHOLD    = 3    # unique cross-ns destinations
# Port scan: only fire if hitting SENSITIVE ports on multiple destinations
SCAN_SENSITIVE_THRESHOLD = 2

alerts = []
pod_conn_count   = defaultdict(Counter)
pod_unique_dst   = defaultdict(set)
pod_sensitive_dst = defaultdict(set)  # for port scan: sensitive ports only

def alert(rule, severity, r, detail):
    alerts.append({
        'rule': rule, 'severity': severity,
        'src_ns': r['src_namespace'], 'src_pod': r['src_pod'],
        'dst_ns': r['dst_namespace'], 'dst_pod': r['dst_pod'],
        'dst_port': r['dst_port'], 'detail': detail,
        'timestamp': r['timestamp'], 'flow_label': r['flow_label'],
    })

def process(r):
    src_ns   = r.get('src_namespace', '')
    dst_ns   = r.get('dst_namespace', '')
    dst_port = r.get('dst_port', 0)
    dst_pod  = r.get('dst_pod', '')
    src_key  = f"{src_ns}/{r.get('src_pod','')}"
    dst_key  = f"{dst_ns}/{dst_pod}:{dst_port}"

    if r.get('is_reply') or r.get('verdict') != 'FORWARDED':
        return
    if not dst_ns and dst_port == 0:
        return

    # Rule 1: cross-namespace access to DB/sensitive port
    if (src_ns and dst_ns and src_ns != dst_ns
            and dst_port in SENSITIVE_PORTS):
        alert('CROSS_NS_DB_ACCESS', 'HIGH', r,
              f"{src_ns}→{dst_ns}:{dst_port}")

    # Rule 2: lateral movement — unique cross-ns destinations
    if src_ns and dst_ns and src_ns != dst_ns:
        self_key = f"{dst_ns}/{dst_pod}"
        pod_unique_dst[src_key].add(self_key)
        if len(pod_unique_dst[src_key]) > LATERAL_THRESHOLD:
            alert('LATERAL_MOVEMENT', 'HIGH', r,
                  f"{src_key} → {len(pod_unique_dst[src_key])} namespaces")
            pod_unique_dst[src_key] = set()

    # Rule 3: connection flood — same target repeatedly
    pod_conn_count[src_key][dst_key] += 1
    if pod_conn_count[src_key][dst_key] == REPEATED_THRESHOLD:
        alert('CONNECTION_FLOOD', 'MEDIUM', r,
              f"{src_key} → {dst_key} x{REPEATED_THRESHOLD}")

    # Rule 4: sensitive port scan — probing sensitive ports on multiple hosts
    if dst_port in SENSITIVE_PORTS:
        pod_sensitive_dst[src_key].add(f"{dst_ns}/{dst_pod}")
        if len(pod_sensitive_dst[src_key]) > SCAN_SENSITIVE_THRESHOLD:
            alert('SENSITIVE_PORT_SCAN', 'HIGH', r,
                  f"{src_key} probing port {dst_port} on "
                  f"{len(pod_sensitive_dst[src_key])} hosts")
            pod_sensitive_dst[src_key] = set()

dataset = sys.argv[1] if len(sys.argv) > 1 else 'dataset/research_dataset_v4.jsonl'
print(f"[*] Loading: {dataset}")

total_attack = total_benign = processed = 0
with open(dataset) as f:
    for line in f:
        line = line.strip()
        if not line: continue
        try:
            r = json.loads(line)
            if r['flow_label'] == 'attack': total_attack += 1
            else: total_benign += 1
            process(r)
            processed += 1
            if processed % 500_000 == 0:
                print(f"  ... {processed:,} flows, {len(alerts):,} alerts")
        except: pass

print(f"[*] Done. {processed:,} flows, {len(alerts):,} alerts\n")

tp = sum(1 for a in alerts if a['flow_label'] == 'attack')
fp = sum(1 for a in alerts if a['flow_label'] == 'benign')
precision = tp/(tp+fp) if (tp+fp) > 0 else 0
recall    = tp/total_attack if total_attack > 0 else 0
f1        = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0
fpr       = fp/total_benign if total_benign > 0 else 0

print("=== Rule-based detector — final evaluation ===")
print(f"  Total flows     : {processed:,}")
print(f"  Attack flows    : {total_attack:,}")
print(f"  Benign flows    : {total_benign:,}")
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
    tp_r = sum(1 for a in alerts if a['rule']==rule and a['flow_label']=='attack')
    fp_r = count - tp_r
    prec_r = tp_r/count if count > 0 else 0
    rec_r  = tp_r/total_attack if total_attack > 0 else 0
    print(f"  {rule:<25} total={count:>5}  TP={tp_r:>4}  FP={fp_r:>5}  "
          f"prec={prec_r:.3f}  rec={rec_r:.3f}")

with open('detection/alerts_final.jsonl', 'w') as out:
    for a in alerts:
        out.write(json.dumps(a) + '\n')
print(f"\n[*] Saved → detection/alerts_final.jsonl")
