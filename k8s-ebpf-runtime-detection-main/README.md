# Runtime Detection of Attacks and Misconfigurations in Cloud-Native Kubernetes Environments Using eBPF Network Telemetry

Reproducibility materials for the paper of the same name. The repository
contains the testbed definition, misconfiguration and workload manifests,
Hubble/eBPF flow-collection scripts, and the behavioral-rule and Random Forest
detectors used to produce the results.

The updated paper text is in [`PAPER_UPDATED.txt`](PAPER_UPDATED.txt). The
Phase 1–4 evaluation scripts and their saved results are included in this folder.

> **Source of truth for the paper's numbers:** [`revised_eval.py`](revised_eval.py)
> and its output [`detection/revised_eval_results.json`](detection/revised_eval_results.json),
> which reproduce Tables 6–10 and Fig. 5. Earlier drafts that used a different
> evaluation are kept, clearly labeled, under [`legacy/`](legacy/) and are **not**
> the paper's results.

## Environment

- **Cluster:** 4-node kind (Kubernetes-in-Docker) — 1 control-plane + 3 workers
- **CNI:** Cilium 1.16.6 (eBPF datapath) with Hubble Relay + UI
- **Namespaces:** `frontend`, `backend`, `database`, `attacker`, `monitoring`
- **Pod subnet:** 10.244.0.0/16 · **Service subnet:** 10.96.0.0/12

## Misconfigurations and attacks

| ID | Misconfiguration | Attack scenario | Target |
|----|------------------|-----------------|--------|
| M1 | No NetworkPolicies (flat pod network) | A: cross-namespace service scan · B: repeated DB access | frontend/backend/database, PostgreSQL:5432 |
| M2 | Excessive RBAC (`cluster-admin` bound to attacker SA) | D: service-account token / RBAC abuse | Kubernetes API server |
| M3 | Privileged container + hostPath mounts | C: host-filesystem access (`/host/etc/shadow`) | host filesystem |

Attack C is a host-local action and Attack D is API-plane activity; per the
paper, neither is treated as a directly detectable Hubble network-flow event.

## Dataset (v4)

| Flow class | Count | Share |
|------------|------:|------:|
| Attack-origin | 456 | 0.0143% |
| Benign | 3,179,669 | 99.9857% |
| **Total** | **3,180,125** | 100% |

Each record has 18 fields (timestamp, verdict, observation point, src/dst
namespace, src/dst pod, src/dst identity, dst/src port, TCP flags, direction,
reply status, protocol, node, flow label, collection-phase label). See
[`dataset/README.md`](dataset/README.md) for the full schema.

The labeled corpus is too large for GitHub’s per-file limit and is therefore
archived on Zenodo under a persistent DOI:

**Dataset DOI:** [https://doi.org/10.5281/zenodo.21826576](https://doi.org/10.5281/zenodo.21826576)

Oppong Asante, A. (2026). *k8s-ebpf-runtime-detection-dataset* (Version v1)
[Data set]. Zenodo. https://doi.org/10.5281/zenodo.21826576

Download `research_dataset_v4.jsonl` from that deposit and place it at
`dataset/research_dataset_v4.jsonl` before running the detectors.

## Results (from `revised_eval.py`)

**Random Forest — mean across the 3 attack-bearing blocked-time folds (Table 7):**

| Precision | Recall | F1 | FPR |
|----------:|-------:|---:|----:|
| 0.558 ± 0.325 | 0.833 ± 0.236 | 0.552 ± 0.128 | 0.000223 ± 0.000190 |

- **AUPRC (Table 8):** RF full 0.2843 · RF partial-ablation (no `dst_namespace`/`dst_pod`) 0.2629 (−7.5%) · random baseline 0.000239 (pooled folds).
- **Feature importance (Table 9):** destination-side features = 0.642 of total Gini importance vs 0.229 source-side (≈ **2.80 : 1**); top feature `dst_identity` = 0.2063.
- **Behavioral rules (Table 10):** AUPRC 0.3113 (baseline 0.000143); 803 activations — `CROSS_NS_DB_ACCESS` 749, `LATERAL_MOVEMENT` 18, `CONNECTION_FLOOD` 36, `SENSITIVE_PORT_SCAN` 0.
- **Observation point vs label:** χ²(2) = 2610.13, p < 0.001, Cramér's V = 0.0286 (small effect; reflects Cilium datapath structure and the ground-truth criteria, not intrinsic maliciousness).

**Key finding:** what an attacker *targets* (destination identity, namespace,
pod, port) is more discriminating than where it *originates* from.

## Repository structure

```
research-cluster.yaml            kind 4-node cluster definition
manifests/
  00-namespaces.yaml             the 5 namespaces (apply first)
  01-baseline-deployments.yaml   frontend, backend, database, attacker workloads
  02-misconfigurations.yaml      M2 (RBAC) + M3 (privileged container)
scripts/
  start-hubble.sh                keeps the Hubble Relay port-forward alive
  collect-flows.sh               phase-labeled JSONL flow collection
attacks/
  validate-misconfigurations.sh  confirm M1/M2/M3 exploitability (§3.5)
  attack-a-service-scan.sh       Attack A — cross-namespace scan (§3.6)
  attack-b-db-access.sh          Attack B — repeated DB access (§3.6)
  attack-c-host-filesystem.sh    Attack C — host-file read (§3.6)
  attack-d-rbac-abuse.sh         Attack D — RBAC/token abuse (§3.6)
dataset/
  README.md                      schema + Zenodo DOI for the dataset
  research_dataset_v4.jsonl      (download from Zenodo — the labeled flow dataset)
detection/
  rule_detector_final.py         behavioral rule detector (paper §3.9.1)
  export_model.py                trains + saves the RF model and encoders
  alerts_final.jsonl             rule activations (Table 10)
  revised_eval_results.json      all paper metrics (Tables 6–10, Fig. 5)
  pr_curves_revised.*            Fig. — PR curves
  feature_importance_revised.*   Fig. — feature importances
revised_eval.py                  RF eval, ablation, PR, importance, obs-point χ²
requirements.txt                 Python dependencies
groundtruth/                     ground-truth build script (add your original)
legacy/                          pre-revision drafts (NOT the paper's results)
```

## Reproduction

**Prerequisites:** Docker, [kind](https://kind.sigs.k8s.io/), `kubectl`, the
[Cilium CLI](https://docs.cilium.io/), and Python 3.10+.

```bash
# 1. Python deps
pip install -r requirements.txt

# 2. Create the cluster (default CNI disabled)
kind create cluster --config research-cluster.yaml

# 3. Install Cilium 1.16.6 and enable Hubble
cilium install --version 1.16.6
cilium hubble enable --ui

# 4. Deploy namespaces, workloads, and misconfigurations
kubectl apply -f manifests/00-namespaces.yaml
kubectl apply -f manifests/01-baseline-deployments.yaml
kubectl apply -f manifests/02-misconfigurations.yaml

# 5. Keep the Hubble port-forward alive (separate terminal)
bash scripts/start-hubble.sh

# 6. Collect flows for a phase (baseline | validation | attack)
bash scripts/collect-flows.sh attack

# 7. Run the executed attack scenarios A–D  (see attacks/ — TODO below)

# 8. Download research_dataset_v4.jsonl from Zenodo
#    https://doi.org/10.5281/zenodo.21826576
#    and place it at dataset/research_dataset_v4.jsonl

# 9. Run the detectors
python3 revised_eval.py                 # RF, ablation, PR curves, importance
python3 detection/rule_detector_final.py dataset/research_dataset_v4.jsonl
```

## Reviewer 1 reproducibility checklist

| # | Requested item | Where in this repo | Status |
|---|----------------|--------------------|--------|
| 1 | Testbed setup code | `research-cluster.yaml`, `manifests/`, `scripts/` | ✅ included |
| 2 | Experiment & attack commands | `attacks/` | ✅ included |
| 3 | Hubble dataset | [Zenodo DOI 10.5281/zenodo.21826576](https://doi.org/10.5281/zenodo.21826576); see [`dataset/README.md`](dataset/README.md) | ✅ archived |
| 4 | Ground-truth construction code | `groundtruth/` | ⬜ add original build script |
| 5 | Trained Random Forest model | `detection/export_model.py` → `detection/rf_model.joblib` | ⚙️ build after dataset |
| 6 | Reproduction instructions | this README | ✅ included |

**Before pushing:** download `research_dataset_v4.jsonl` from
[Zenodo](https://doi.org/10.5281/zenodo.21826576) into `dataset/`, add your
original ground-truth build script under `groundtruth/`, then run
`python3 detection/export_model.py` to produce the trained model artifact.

## Funding

This research did not receive any specific grant from funding agencies in the
public, commercial, or not-for-profit sectors.
