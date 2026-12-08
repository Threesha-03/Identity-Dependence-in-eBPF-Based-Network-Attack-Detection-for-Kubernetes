# Attack-execution and misconfiguration-validation commands

These scripts reproduce the misconfiguration validation (paper §3.5) and the
four controlled attack scenarios A–D (paper §3.6). They are run **from the host**
via `kubectl exec` into the workloads created by `manifests/`.

> ⚠️ **Run only against the disposable kind research cluster.** These commands
> perform a service-range port scan, repeated database connections, host-file
> reads, and cluster-wide secret enumeration. They are intended solely for the
> controlled testbed described in the paper.

Run order: create the cluster and apply the manifests first (see the top-level
[README](../README.md)), then:

```bash
bash attacks/validate-misconfigurations.sh   # §3.5 — confirm M1/M2/M3 are exploitable
bash attacks/attack-a-service-scan.sh         # §3.6 Attack A (M1)
bash attacks/attack-b-db-access.sh            # §3.6 Attack B (M1)
bash attacks/attack-c-host-filesystem.sh      # §3.6 Attack C (M3)
bash attacks/attack-d-rbac-abuse.sh           # §3.6 Attack D (M2)
```

| Script | Scenario | Misconfiguration | Paper target |
|--------|----------|------------------|--------------|
| `attack-a-service-scan.sh` | Cross-namespace internal-service scanning | M1 | frontend/backend/database services |
| `attack-b-db-access.sh` | Repeated unauthorized database access | M1 | PostgreSQL:5432 |
| `attack-c-host-filesystem.sh` | Host-filesystem access | M3 | host `/etc/shadow` |
| `attack-d-rbac-abuse.sh` | Service-account token / RBAC abuse | M2 | Kubernetes API server |

Attack C is host-local and Attack D is API-plane activity; per the paper neither
is treated as a directly detectable Hubble network-flow event.

> These commands follow the actions described in the manuscript. If you kept the
> exact original command files you executed, prefer those — swap them in here.
