#!/bin/bash
# Pull eigsuff_* results from clusters into runs/ and redraw the figures.
#
#   scripts/sync_eigsuff.sh                          # rorqual, eigsuff_d4rl_mbpo_nd
#   CLUSTERS="rorqual rocky" scripts/sync_eigsuff.sh eigsuff_d4rl_mbpo_nd eigsuff_classic
#
# Copies only config.json, tfevents files and COMPLETE markers (no checkpoints). The
# remote root is each cluster's $SCRATCH/model-uncertainty-exploration/runs, read on
# the cluster itself. Needs a live ssh connection to each cluster (cluv login).
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTERS=${CLUSTERS:-rorqual}
EXPS=("$@")
[ ${#EXPS[@]} -gt 0 ] || EXPS=(eigsuff_d4rl_mbpo_nd)
WORKERS=${WORKERS:-8}

for cluster in $CLUSTERS; do
  scratch=$(ssh "$cluster" 'bash -lc "echo \$SCRATCH"')
  [ -n "$scratch" ] || { echo "$cluster: \$SCRATCH unset" >&2; exit 1; }
  for exp in "${EXPS[@]}"; do
    src="$scratch/model-uncertainty-exploration/runs/$exp/"
    ssh "$cluster" "test -d '$src'" || { echo "$cluster: no $exp"; continue; }
    echo "== $cluster:$exp"
    rsync -a --prune-empty-dirs \
      --exclude 'checkpoint*/' --include '*/' \
      --include 'config.json' --include 'events.out.tfevents.*' --include 'COMPLETE' \
      --exclude '*' \
      "$cluster:$src" "runs/$exp/"
    echo "   $(ls -d runs/"$exp"/task_* 2>/dev/null | wc -l) tasks," \
      "$(ls runs/"$exp"/task_*/COMPLETE 2>/dev/null | wc -l) complete"
  done
done

cd scripts
# ../.venv/bin/python plot_eigsuff.py --runs ../runs --out ../runs/eigsuff_plots --workers "$WORKERS"
../.venv/bin/python plot_eigsuff_grid.py --runs ../runs --out ../runs/eigsuff_plots --workers "$WORKERS"
echo "figures: $(cd .. && pwd)/runs/eigsuff_plots/grid.png"
