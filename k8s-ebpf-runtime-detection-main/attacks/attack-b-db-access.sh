#!/bin/bash
# Attack B — Repeated unauthorized database access (paper §3.6, enabled by M1).
# 50 sequential TCP connection attempts to PostgreSQL at sub-second intervals.
set -euo pipefail

echo "[Attack B] 50 sequential TCP connections to postgres.database.svc.cluster.local:5432 ..."
kubectl exec -n attacker deploy/attacker -- sh -c '
  for i in $(seq 1 50); do
    if nc -z -w1 postgres.database.svc.cluster.local 5432; then
      echo "  connection $i: OK"
    else
      echo "  connection $i: FAILED"
    fi
    sleep 0.2
  done
'
