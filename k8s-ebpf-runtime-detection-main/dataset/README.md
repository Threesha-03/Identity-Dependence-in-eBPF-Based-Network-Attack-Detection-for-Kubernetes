# Dataset

Labeled Hubble/eBPF network-flow corpus used in the accompanying paper. Owing
to its size (approximately 1.5 GB for the primary release file; full deposit
≈ 9.3 GB), the corpus is distributed via Zenodo rather than this GitHub
repository.

## Access and citation

**Persistent identifier:** [https://doi.org/10.5281/zenodo.21826576](https://doi.org/10.5281/zenodo.21826576)

Oppong Asante, A. (2026). *k8s-ebpf-runtime-detection-dataset* (Version v1)
[Data set]. Zenodo. https://doi.org/10.5281/zenodo.21826576

License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Primary file for this repository

- **File:** `research_dataset_v4.jsonl` (JSON Lines; one flow record per line)
- **Records:** 3,180,125 total — 456 attack-origin, 3,179,669 benign
- **Archive:** Zenodo record [10.5281/zenodo.21826576](https://doi.org/10.5281/zenodo.21826576)

Download `research_dataset_v4.jsonl` from the Zenodo deposit and place it at
`dataset/research_dataset_v4.jsonl` before running the detectors. The deposit
also includes earlier collection snapshots (`research_dataset_v1.jsonl` and
phase-labeled attack flow dumps) for completeness; evaluation and
reproduction in this repository use **v4** only.

## Record schema (18 fields, paper §3.8)

| Field | Description |
|-------|-------------|
| `timestamp` | flow timestamp (RFC 3339) |
| `verdict` | Cilium forwarding verdict (e.g. `FORWARDED`) |
| `obs_point` | observation point (`TO_STACK` / `TO_ENDPOINT` / `TO_OVERLAY`) |
| `src_namespace` / `dst_namespace` | source / destination namespace |
| `src_pod` / `dst_pod` | source / destination pod |
| `src_identity` / `dst_identity` | Cilium security identities |
| `dst_port` / `src_port` | destination / source ports |
| `tcp_flags` | list of TCP flags (e.g. `["SYN"]`) |
| `direction` | traffic direction |
| `is_reply` | reply-status boolean |
| `protocol` | transport protocol |
| `node` | observing node |
| `flow_label` | ground-truth label: `attack` or `benign` |
| `research_label` / `experiment_phase` | collection-phase / file label |

The detectors ([`../revised_eval.py`](../revised_eval.py),
[`../detection/rule_detector_final.py`](../detection/rule_detector_final.py))
read `flow_label` as the ground-truth class.
