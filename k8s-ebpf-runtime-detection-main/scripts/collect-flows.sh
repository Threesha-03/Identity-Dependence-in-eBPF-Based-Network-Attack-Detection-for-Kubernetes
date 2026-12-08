#!/bin/bash
LABEL=${1:-"baseline"}
OUTPUT=${2:-"dataset/flows_${LABEL}_$(date +%Y%m%d_%H%M%S).jsonl"}
mkdir -p dataset
echo "[*] Collecting flows — label: $LABEL → $OUTPUT"
echo "[*] Press Ctrl+C to stop"

hubble observe --follow --output json 2>/dev/null \
  | python3 -c "
import sys, json
label = '$LABEL'
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        flow = json.loads(line)
        flow['research_label'] = label
        flow['experiment_phase'] = label
        sys.stdout.write(json.dumps(flow) + '\n')
        sys.stdout.flush()
    except:
        pass
" >> "$OUTPUT"
