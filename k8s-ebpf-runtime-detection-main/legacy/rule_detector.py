#!/usr/bin/env python3
"""
Rule-based attack detector v2 — behavioral rules only.
No identity-based rules (namespace name is not a behavior).
"""

import json, sys
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import Optional

SENSITIVE_PORTS      = {5432, 3306, 27017, 6379, 9200, 2379, 2380}
LATERAL_THRESHOLD    = 8    # unique dst pods from one source in window
REPEATED_THRESHOLD   = 8    # same src→dst:port connections in window
SCAN_PORT_THRESHOLD  = 4    # unique ports to different pods in window
CROSS_NS_DB_PORTS    = {5432, 3306, 27017}  # stricter: only actual DB ports

@dataclass
class Alert:
    rule: str; severity: str
    src_ns: str; src_pod: str
    dst_ns: str; dst_pod: str
    dst_port: int; detail: str
    timestamp: str; label: str

    def to_dict(self): return self.__dict__


class RuleDetectorV2:
    def __init__(self):
        self.alerts = []
        self.pod_unique_dst     = defaultdict(set)
        self.pod_unique_ports   = defaultdict(set)
        self.pod_conn_count     = defaultdict(Counter)
        self.alerted_flows      = set()  # deduplicate per flow

    def process(self, r: dict, flow_id: int):
        src_ns   = r.get('src_namespace', '')
        dst_ns   = r.get('dst_namespace', '')
        src_pod  = r.get('src_pod', '')
        dst_pod  = r.get('dst_pod', '')
        dst_port = r.get('dst_port', 0)
        is_reply = r.get('is_reply', False)
        verdict  = r.get('verdict', '')

        # Only process initiated (non-reply) forwarded flows
        if is_reply or verdict != 'FORWARDED':
            return

        # Skip flows with no meaningful namespace context
        if not src_ns and not dst_ns:
            return

        src_key = f"{src_ns}/{src_pod}"
        dst_key = f"{dst_ns}/{dst_pod}:{dst_port}"

        triggered = []

        # ── Rule 1: Cross-namespace DB port access ────────────────────────────
        # Strict: different non-empty namespaces, real DB port
        if (src_ns and dst_ns
                and src_ns != dst_ns
                and dst_port in CROSS_NS_DB_PORTS):
            triggered.append(Alert(
                rule='CROSS_NS_DB_ACCESS', severity='HIGH', r=None,
                src_ns=src_ns, src_pod=src_pod,
                dst_ns=dst_ns, dst_pod=dst_pod, dst_port=dst_port,
                detail=f"{src_ns}→{dst_ns} on port {dst_port}",
                timestamp=r['timestamp'], label=r['label']
            ))

        # ── Rule 2: Lateral movement — unique destination spread ──────────────
        if src_ns and dst_ns and src_ns != dst_ns:
            self.pod_unique_dst[src_key].add(f"{dst_ns}/{dst_pod}")
            if len(self.pod_unique_dst[src_key]) > LATERAL_THRESHOLD:
                triggered.append(Alert(
                    rule='LATERAL_MOVEMENT', severity='HIGH', r=None,
                    src_ns=src_ns, src_pod=src_pod,
                    dst_ns=dst_ns, dst_pod=dst_pod, dst_port=dst_port,
                    detail=f"{src_key} → {len(self.pod_unique_dst[src_key])} unique cross-ns destinations",
                    timestamp=r['timestamp'], label=r['label']
                ))
                self.pod_unique_dst[src_key] = set()

        # ── Rule 3: Repeated connection flood ─────────────────────────────────
        self.pod_conn_count[src_key][dst_key] += 1
        count = self.pod_conn_count[src_key][dst_key]
        if count == REPEATED_THRESHOLD:
            triggered.append(Alert(
                rule='CONNECTION_FLOOD', severity='MEDIUM', r=None,
                src_ns=src_ns, src_pod=src_pod,
                dst_ns=dst_ns, dst_pod=dst_pod, dst_port=dst_port,
                detail=f"{src_key} made {count}+ connections to {dst_key}",
                timestamp=r['timestamp'], label=r['label']
            ))

        # ── Rule 4: Port scan — multiple ports to multiple pods ───────────────
        self.pod_unique_ports[src_key].add(dst_port)
        if len(self.pod_unique_ports[src_key]) > SCAN_PORT_THRESHOLD:
            triggered.append(Alert(
                rule='PORT_SCAN', severity='MEDIUM', r=None,
                src_ns=src_ns, src_pod=src_pod,
                dst_ns=dst_ns, dst_pod=dst_pod, dst_port=dst_port,
                detail=f"{src_key} probed {len(self.pod_unique_ports[src_key])} unique ports",
                timestamp=r['timestamp'], label=r['label']
            ))
            self.pod_unique_ports[src_key] = set()

        self.alerts.extend(triggered)


def evaluate(alerts, total, total_attack, total_benign):
    tp = sum(1 for a in alerts if a.label == 'attack')
    fp = sum(1 for a in alerts if a.label == 'benign')
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / total_attack if total_attack > 0 else 0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0
    fpr       = fp / total_benign if total_benign > 0 else 0

    print("=== Rule-based detector v2 evaluation ===")
    print(f"  Total flows processed : {total:,}")
    print(f"  Total alerts fired    : {len(alerts):,}")
    print(f"  True positives        : {tp:,}")
    print(f"  False positives       : {fp:,}")
    print(f"  Precision             : {precision:.4f}")
    print(f"  Recall                : {recall:.4f}")
    print(f"  F1-score              : {f1:.4f}")
    print(f"  False positive rate   : {fpr:.6f}")

    print("\n=== Alerts by rule ===")
    rule_counts = Counter(a.rule for a in alerts)
    for rule, count in rule_counts.most_common():
        tp_r = sum(1 for a in alerts if a.rule == rule and a.label == 'attack')
        fp_r = sum(1 for a in alerts if a.rule == rule and a.label == 'benign')
        prec_r = tp_r/(tp_r+fp_r) if (tp_r+fp_r) > 0 else 0
        print(f"  {rule:<25} total={count:>7,}  TP={tp_r:>6,}  FP={fp_r:>6,}  prec={prec_r:.3f}")

    return {'precision': precision, 'recall': recall,
            'f1': f1, 'fpr': fpr, 'tp': tp, 'fp': fp}


if __name__ == '__main__':
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'dataset/research_dataset_v1.jsonl'
    print(f"[*] Loading: {dataset}")

    detector = RuleDetectorV2()
    total_attack = total_benign = processed = 0

    with open(dataset) as f:
        for flow_id, line in enumerate(f):
            line = line.strip()
            if not line: continue
            try:
                r = json.loads(line)
                if r['label'] == 'attack': total_attack += 1
                else: total_benign += 1
                detector.process(r, flow_id)
                processed += 1
                if processed % 500_000 == 0:
                    print(f"  ... {processed:,} flows")
            except: pass

    print(f"[*] Done. {processed:,} flows, {len(detector.alerts):,} alerts\n")
    evaluate(detector.alerts, processed, total_attack, total_benign)

    with open('detection/alerts_rule_v2.jsonl', 'w') as out:
        for a in detector.alerts:
            out.write(json.dumps(a.to_dict()) + '\n')
    print("\n[*] Alerts → detection/alerts_rule_v2.jsonl")
