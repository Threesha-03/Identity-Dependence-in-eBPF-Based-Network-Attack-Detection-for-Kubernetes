#!/bin/bash
# Attack A — Cross-namespace internal-service scanning (paper §3.6, enabled by M1).
# Nmap TCP connect scan across the Kubernetes service-address range on the
# targeted ports 80, 443, 8080, and 5432.
set -euo pipefail

echo "[Attack A] Nmap TCP connect scan from attacker namespace ..."
kubectl exec -n attacker deploy/attacker -- \
  nmap -sT -Pn -p 80,443,8080,5432 10.96.0.0/16
