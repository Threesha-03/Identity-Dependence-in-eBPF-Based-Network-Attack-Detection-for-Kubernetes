#!/bin/bash
# Keeps the Hubble port-forward alive with auto-restart
while true; do
    echo "[*] Starting Hubble port-forward..."
    kubectl port-forward svc/hubble-relay -n kube-system 4245:80
    echo "[!] Port-forward died, restarting in 2s..."
    sleep 2
done
