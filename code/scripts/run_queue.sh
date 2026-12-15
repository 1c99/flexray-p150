#!/usr/bin/env bash
# Run stage_pcc jobs one after another in one simulator slot; skip a job whose result JSON exists (rerunnable).
# Usage (inside the VM, from code/): bash scripts/run_queue.sh "<sample> <member> <profile> [control]" ...
set -uo pipefail
for job in "$@"; do
  read -r sample member profile control <<< "$job"
  tag="${sample}__${member}__${profile}${control:+__$control}"
  if [ -f "../eval/stage_pcc/$tag.json" ]; then echo "skip $tag"; continue; fi
  echo "=== $tag $(date +%T)"
  python scripts/stage_pcc.py --sample "$sample" --member "$member" --profile "$profile" ${control:+--control "$control"} \
    || echo "FAILED $tag"
done
