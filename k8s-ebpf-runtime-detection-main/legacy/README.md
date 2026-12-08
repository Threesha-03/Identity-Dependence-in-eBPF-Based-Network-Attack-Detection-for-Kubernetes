# Legacy / pre-revision scripts (NOT the paper's results)

These files are **earlier drafts kept for provenance only**. They do **not**
produce the numbers reported in the paper and should not be cited or run as
if they did. They are superseded by the revised evaluation at the repository
root ([`../revised_eval.py`](../revised_eval.py)) and the final rule detector
([`../detection/rule_detector_final.py`](../detection/rule_detector_final.py)).

## Why they were superseded

| File | What it is | Why it is not the paper's result |
|------|------------|----------------------------------|
| `ml_detector.py` / `ml_results.json` | Random Forest on a single **80/20 stratified split** | The paper uses **blocked time-window (5-fold) evaluation** to respect the temporal concentration of attack flows. The 80/20 split leaks temporally related flows across train/test. |
| `final_report.py` / `final_report.json` | Summary table built from the 80/20 run | Reports pre-revision numbers (RF P=0.4551, R=0.8901, F1=0.6022) that are **not** in the paper. |
| `rule_detector.py`, `rule_detector_v2.py`, `rule_detector_v3.py` | Iterations of the behavioral rule detector | Use different thresholds and an extra `PORT_SCAN` rule not described in §3.9.1, expect a `research_dataset_v1.jsonl` that no longer exists, and read the old `label` field instead of `flow_label`. |
| `alerts_rule_v2.jsonl` | Output of the v2/v3 rule iterations | Regenerable artifact from the superseded detectors. |

## The canonical, paper-matching code lives outside this folder

- **Random Forest, ablation, PR curves, feature importance, observation-point χ²:**
  [`../revised_eval.py`](../revised_eval.py) → produces
  [`../detection/revised_eval_results.json`](../detection/revised_eval_results.json)
  (matches Tables 6–10 and Fig. 5).
- **Behavioral rule detector (§3.9.1):**
  [`../detection/rule_detector_final.py`](../detection/rule_detector_final.py) → produces
  `../detection/alerts_final.jsonl` (Table 10 activations).
