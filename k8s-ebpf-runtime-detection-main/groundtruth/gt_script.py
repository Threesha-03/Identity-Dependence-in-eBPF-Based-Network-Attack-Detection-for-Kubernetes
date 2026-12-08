#!/usr/bin/env python3
"""
build_ground_truth_v4.py
────────────────────────────────────────────────────────────────────────────────
Ground-truth construction script for:

  "Runtime Detection of Attacks and Misconfigurations in Cloud-Native
   Kubernetes Environments Using eBPF Network Telemetry"
  Future Generation Computer Systems, Elsevier — submitted 2026

Produces: dataset/research_dataset_v4.jsonl
  • 3,180,125 total flow records
  • 456 attack-origin flows  (flow_label = "attack")
  • 3,179,669 benign flows   (flow_label = "benign")

This is the EXACT script used to produce the labeled dataset reported in
the paper.  Running it against the raw Hubble JSONL captures in dataset/
will reproduce the 456 attack-origin labels.

Four-stage ground-truth resolution procedure (paper §3.8)
──────────────────────────────────────────────────────────
Stage 1 — Collection-phase labeling
    Each raw capture session carries a phase label (baseline / attack)
    inherited from the --label argument passed to scripts/collect-flows.sh
    at collection time.  This label is stored in the research_label field
    of every raw flow record.

Stage 2 — Attacker-workload attribution
    A flow is a candidate attack flow only when its source Kubernetes
    namespace is "attacker" AND the capture session was an attack-phase
    session.  Source namespace is read from flow.source.namespace in the
    raw Hubble JSON, which the collector script flattened into src_namespace.

Stage 3 — Observation-point & flow-level filtering
    Hubble captures the same network event at multiple kernel observation
    points (TO_STACK, TO_ENDPOINT, TO_OVERLAY).  Only TO_ENDPOINT and
    TO_OVERLAY records carry complete destination metadata (dst_namespace,
    dst_pod, dst_port).  TO_STACK records frequently have dst_namespace=""
    and dst_port=0 and cannot be used for flow-level attack attribution.

    A flow is retained for labeling only when ALL of:
      (a) verdict == "FORWARDED"          — drop traffic that was blocked
      (b) is_reply == False               — keep initiating direction only
      (c) dst_namespace != ""             — destination context present
      (d) dst_port != 0                   — port metadata present
      (e) obs_point in {TO_ENDPOINT,      — full metadata observation point
                        TO_OVERLAY}

Stage 4 — Infrastructure-traffic exclusion
    Even when originating from the attacker namespace during an attack
    session, some flows represent idle background traffic to cluster
    infrastructure (Hubble relay, CoreDNS, Kubernetes API server) rather
    than targeted attack actions.  These are excluded by dropping flows
    whose destination namespace is in the infrastructure set.

    Infrastructure namespaces excluded:
      {"kube-system", "kube-public", "kube-node-lease", "local-path-storage", ""}

    Infrastructure pod name substrings excluded (belt-and-suspenders):
      {"hubble-relay", "hubble-ui", "coredns", "kube-apiserver",
       "kube-proxy", "cilium", "etcd", "kube-scheduler",
       "kube-controller"}

    A flow from the attacker namespace is labeled "attack" only when
    its destination passes BOTH the namespace and pod exclusion filters.

Usage
─────
    python3 build_ground_truth_v4.py [--dataset-dir DIR] [--output PATH]

Arguments
─────────
    --dataset-dir   Directory containing raw Hubble JSONL files.
                    Default: dataset/
    --output        Path for the output labeled JSONL file.
                    Default: dataset/research_dataset_v4.jsonl
    --verify        Print label counts and exit without writing (dry-run).
    --verbose       Print per-file statistics.

Requirements
────────────
    Python 3.8+, no external dependencies.

Authors
───────
    [Author names withheld for blind review]

Reproducibility note
────────────────────
    The raw capture files must be present in --dataset-dir.  Their SHA-256
    checksums are provided in dataset/checksums.sha256.  The Zenodo deposit
    at [DOI to be assigned] contains both the raw captures and this script.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from collections import Counter

# ── Constants — exactly as used in the paper ─────────────────────────────────

# Stage 1: which session labels are attack-phase sessions
ATTACK_SESSION_LABELS = {
    "attack_phase",
    "attack_phase2",
    "attack_diverse",
}

# Stage 3: observation points that carry complete destination metadata
FULL_METADATA_OBS_POINTS = {
    "TO_ENDPOINT",
    "TO_OVERLAY",
}

# Stage 4: destination namespaces that indicate infrastructure background traffic
INFRA_NAMESPACES = {
    "kube-system",
    "kube-public",
    "kube-node-lease",
    "local-path-storage",
    "",          # empty = metadata absent; treated as infrastructure
}

# Stage 4: destination pod name substrings that indicate infrastructure pods
INFRA_POD_SUBSTRINGS = {
    "hubble-relay",
    "hubble-ui",
    "coredns",
    "kube-apiserver",
    "kube-proxy",
    "cilium",
    "etcd",
    "kube-scheduler",
    "kube-controller",
}

# The attacker source namespace (as configured in the experimental cluster)
ATTACKER_NAMESPACE = "attacker"


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_record(raw: dict) -> dict | None:
    """
    Extract a flat feature record from a raw Hubble flow JSON object.

    The raw object is produced by scripts/collect-flows.sh, which pipes
    `hubble observe --output json` through a Python labeling process that
    injects research_label and experiment_phase fields.

    Returns None if the flow field is absent or malformed.
    """
    flow = raw.get("flow", {})
    if not flow:
        # Flat format — the collector flattened the flow fields directly
        # into the top-level object in some collection runs.
        flow = raw

    src  = flow.get("source", {})
    dst  = flow.get("destination", {})
    l4   = flow.get("l4", {})
    tcp  = l4.get("TCP", {})

    src_namespace = src.get("namespace", raw.get("src_namespace", ""))
    dst_namespace = dst.get("namespace", raw.get("dst_namespace", ""))
    src_pod       = src.get("pod_name",  raw.get("src_pod", ""))
    dst_pod       = dst.get("pod_name",  raw.get("dst_pod", ""))
    src_identity  = src.get("identity",  raw.get("src_identity", 0))
    dst_identity  = dst.get("identity",  raw.get("dst_identity", 0))
    dst_port      = tcp.get("destination_port", raw.get("dst_port", 0))
    src_port      = tcp.get("source_port",      raw.get("src_port", 0))
    tcp_flags     = list(tcp.get("flags", {}).keys()) if tcp.get("flags") else raw.get("tcp_flags", [])
    verdict       = flow.get("verdict",           raw.get("verdict", ""))
    is_reply      = flow.get("is_reply",           raw.get("is_reply", False))
    obs_point     = flow.get("trace_observation_point", raw.get("obs_point", ""))
    direction     = flow.get("traffic_direction",  raw.get("direction", ""))
    timestamp     = flow.get("time",               raw.get("timestamp", ""))
    node          = flow.get("node_name",          raw.get("node", ""))
    protocol      = list(l4.keys())[0] if l4 else raw.get("protocol", "")

    # Session-level phase label (injected by collect-flows.sh)
    research_label = raw.get("research_label", raw.get("experiment_phase", ""))

    return {
        "timestamp":     timestamp,
        "verdict":       verdict,
        "obs_point":     obs_point,
        "src_namespace": src_namespace,
        "src_pod":       src_pod,
        "src_identity":  src_identity,
        "dst_namespace": dst_namespace,
        "dst_pod":       dst_pod,
        "dst_identity":  dst_identity,
        "dst_port":      int(dst_port) if dst_port else 0,
        "src_port":      int(src_port) if src_port else 0,
        "tcp_flags":     tcp_flags,
        "direction":     direction,
        "is_reply":      bool(is_reply),
        "protocol":      protocol,
        "node":          node,
        "research_label": research_label,   # session-level label (preserved)
    }


# ── Stage filters ─────────────────────────────────────────────────────────────

def stage3_eligible(record: dict) -> bool:
    """
    Stage 3: observation-point and flow-level filter.

    A flow is eligible for labeling only when it:
      (a) has verdict FORWARDED
      (b) is not a reply (keep initiating direction only)
      (c) has non-empty destination namespace
      (d) has non-zero destination port
      (e) was observed at TO_ENDPOINT or TO_OVERLAY

    Rationale: TO_STACK flows lack complete destination metadata
    (dst_namespace and dst_port are frequently empty/zero at this
    observation point) and cannot be reliably attributed to specific
    attack actions.  Only 0.8% of flows (422/51,364) in the raw attack
    captures that pass conditions (a)-(d) are at TO_STACK; all 456
    correctly attributed attack flows appear at TO_ENDPOINT or TO_OVERLAY.
    """
    return (
        record["verdict"] == "FORWARDED"
        and not record["is_reply"]
        and record["dst_namespace"] != ""
        and record["dst_port"] != 0
        and record["obs_point"] in FULL_METADATA_OBS_POINTS
    )


def stage4_is_infrastructure(record: dict) -> bool:
    """
    Stage 4: infrastructure-traffic exclusion.

    Returns True when the destination is a cluster infrastructure pod
    rather than a research application pod.  Used to exclude background
    traffic generated by the attacker pod during its idle operation
    (connections to Hubble relay, CoreDNS, Kubernetes API server).
    """
    dst_ns  = record["dst_namespace"]
    dst_pod = record["dst_pod"]

    if dst_ns in INFRA_NAMESPACES:
        return True

    for substr in INFRA_POD_SUBSTRINGS:
        if substr in dst_pod:
            return True

    return False


def assign_flow_label(record: dict) -> str:
    """
    Assign the flow-level ground-truth label.

    A flow receives label "attack" when ALL four stages are satisfied:
      Stage 1: session was an attack-phase capture
      Stage 2: source namespace is the attacker namespace
      Stage 3: flow passes observation-point and eligibility filter
      Stage 4: destination is NOT cluster infrastructure

    All other flows receive label "benign".
    """
    # Stage 1: attack-phase session
    if record["research_label"] not in ATTACK_SESSION_LABELS:
        return "benign"

    # Stage 2: attacker namespace origin
    if record["src_namespace"] != ATTACKER_NAMESPACE:
        return "benign"

    # Stage 3: observation-point eligibility (already filtered upstream,
    # but re-checked here for standalone correctness)
    if not stage3_eligible(record):
        return "benign"

    # Stage 4: not infrastructure traffic
    if stage4_is_infrastructure(record):
        return "benign"

    return "attack"


# ── Main pipeline ─────────────────────────────────────────────────────────────

def process_dataset(dataset_dir: Path, output_path: Path,
                    verify: bool = False, verbose: bool = False) -> dict:
    """
    Process all raw JSONL files in dataset_dir and write the labeled
    v4 dataset to output_path.

    Returns a statistics dictionary for verification.
    """
    # Discover input files — all .jsonl files in dataset_dir except
    # any previously-generated versioned datasets
    exclude_prefixes = {
        "research_dataset_v1",
        "research_dataset_v2",
        "research_dataset_v3",
        "research_dataset_v4",
    }

    input_files = sorted([
        p for p in dataset_dir.glob("*.jsonl")
        if not any(p.name.startswith(ex) for ex in exclude_prefixes)
    ])

    if not input_files:
        print(f"ERROR: No raw JSONL files found in {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(input_files)} raw capture file(s):")
    for f in input_files:
        print(f"  {f.name}")
    print()

    # Counters
    global_stats = Counter()
    file_stats = {}

    if not verify:
        out_file = open(output_path, "w", encoding="utf-8")

    try:
        for fpath in input_files:
            file_counter = Counter()

            with open(fpath, encoding="utf-8") as f_in:
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue

                    global_stats["raw_lines"] += 1

                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError:
                        global_stats["parse_errors"] += 1
                        continue

                    # Extract flat record
                    record = extract_record(raw)
                    if record is None:
                        global_stats["extraction_errors"] += 1
                        continue

                    # Stage 3 filter (applied to ALL records regardless of phase)
                    if not stage3_eligible(record):
                        global_stats["stage3_filtered"] += 1
                        file_counter["stage3_filtered"] += 1
                        continue

                    # Assign flow-level label (stages 1, 2, 4 inside)
                    flow_label = assign_flow_label(record)
                    record["flow_label"] = flow_label
                    record["file_label"] = (
                        "attack" if record["research_label"] in ATTACK_SESSION_LABELS
                        else "benign"
                    )

                    global_stats["total_output"] += 1
                    global_stats[f"label_{flow_label}"] += 1
                    file_counter["total"] += 1
                    file_counter[flow_label] += 1

                    if not verify:
                        out_file.write(json.dumps(record) + "\n")

            file_stats[fpath.name] = dict(file_counter)

            if verbose:
                atk = file_counter.get("attack", 0)
                ben = file_counter.get("benign", 0)
                tot = file_counter.get("total", 0)
                filt = file_counter.get("stage3_filtered", 0)
                print(f"  {fpath.name}")
                print(f"    output={tot:>9,}  attack={atk:>6,}  benign={ben:>9,}  "
                      f"stage3_filtered={filt:>9,}")

    finally:
        if not verify:
            out_file.close()

    return dict(global_stats), file_stats


def print_summary(stats: dict, file_stats: dict, output_path: Path,
                  verify: bool = False):
    """Print verification summary matching the paper's reported counts."""

    total  = stats.get("total_output", 0)
    attack = stats.get("label_attack", 0)
    benign = stats.get("label_benign", 0)

    print("=" * 60)
    print("GROUND-TRUTH CONSTRUCTION SUMMARY")
    print("=" * 60)
    print(f"  Raw lines read       : {stats.get('raw_lines', 0):>12,}")
    print(f"  Parse errors         : {stats.get('parse_errors', 0):>12,}")
    print(f"  Stage-3 filtered     : {stats.get('stage3_filtered', 0):>12,}")
    print(f"  Output records       : {total:>12,}")
    print(f"    attack             : {attack:>12,}   ({100*attack/max(total,1):.4f}%)")
    print(f"    benign             : {benign:>12,}   ({100*benign/max(total,1):.4f}%)")
    print()

    # Verification against paper-reported counts
    EXPECTED_TOTAL  = 3_180_125
    EXPECTED_ATTACK = 456
    EXPECTED_BENIGN = 3_179_669

    ok_total  = total  == EXPECTED_TOTAL
    ok_attack = attack == EXPECTED_ATTACK
    ok_benign = benign == EXPECTED_BENIGN

    print("VERIFICATION (paper §4.4 reported counts):")
    print(f"  Total  : {'✓' if ok_total  else '✗'} expected {EXPECTED_TOTAL:,}  got {total:,}")
    print(f"  Attack : {'✓' if ok_attack else '✗'} expected {EXPECTED_ATTACK}  got {attack}")
    print(f"  Benign : {'✓' if ok_benign else '✗'} expected {EXPECTED_BENIGN:,}  got {benign}")
    print()

    if not verify:
        size_mb = output_path.stat().st_size / 1024 / 1024
        print(f"Output written to : {output_path}")
        print(f"File size         : {size_mb:.1f} MB")

    all_ok = ok_total and ok_attack and ok_benign
    if all_ok:
        print("\n✓ All counts match — ground truth reproduced exactly.")
    else:
        print("\n✗ Count mismatch — check raw input files against checksums.sha256")
        print("  Possible causes:")
        print("  • Raw capture files modified or incomplete")
        print("  • Additional .jsonl files present in dataset/ dir")
        print("  • research_label field absent from raw files")
        sys.exit(1)


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Build research_dataset_v4.jsonl from raw Hubble captures.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    p.add_argument("--dataset-dir", type=Path, default=Path("dataset"),
                   help="Directory containing raw .jsonl capture files (default: dataset/)")
    p.add_argument("--output", type=Path, default=Path("dataset/research_dataset_v4.jsonl"),
                   help="Output path for labeled dataset (default: dataset/research_dataset_v4.jsonl)")
    p.add_argument("--verify", action="store_true",
                   help="Dry-run: count labels without writing output file")
    p.add_argument("--verbose", action="store_true",
                   help="Print per-file statistics")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.dataset_dir.exists():
        print(f"ERROR: dataset directory not found: {args.dataset_dir}", file=sys.stderr)
        sys.exit(1)

    if args.verify:
        print(f"DRY-RUN mode — reading from {args.dataset_dir}, no output written.\n")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(f"Writing labeled dataset to: {args.output}\n")

    stats, file_stats = process_dataset(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        verify=args.verify,
        verbose=args.verbose,
    )

    print_summary(stats, file_stats, args.output, verify=args.verify)


if __name__ == "__main__":
    main()
