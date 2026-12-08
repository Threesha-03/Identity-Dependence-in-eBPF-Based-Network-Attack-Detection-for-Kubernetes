# Ground-truth construction

**Add your original build script here** — the implementation that applies the
four-stage ground-truth resolution procedure (paper §3.8) to the raw
phase-labeled Hubble captures and produces `dataset/research_dataset_v4.jsonl`
(3,180,125 records; 456 attack-origin).

The four stages (paper §3.8), for reference:

1. **Collection-phase labeling** — inherit the baseline/validation/attack phase
   label appended at capture time.
2. **Attacker-workload attribution** — examine source namespace / source pod.
3. **Observation-point & flow-level filtering** — restrict candidates using
   source context, attack-phase, reply status, forwarding verdict, and
   observation-point metadata completeness (`TO_ENDPOINT` / `TO_OVERLAY` retain
   destination context; `TO_STACK` often does not).
4. **Infrastructure-traffic exclusion** — drop attacker↔infrastructure traffic
   not part of the executed attacks.

> This script must be the exact one used for the paper so the 456 attack-origin
> labels reproduce. It was not in the working folder — commit your original copy.
