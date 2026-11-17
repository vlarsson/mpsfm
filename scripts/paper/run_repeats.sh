#!/bin/bash
# Run the MP-SfM depth-refinement comparison (scale only / dense / low-rank basis, MoGe-2 depth) on all ETH3D and
# SMERF test sets, three runs each (base config, -rep1, -rep2 use separate output directories).
# Finished sets are skipped, so the script can be restarted after a crash. Run it detached, e.g.
#   setsid nohup scripts/paper/run_repeats.sh > repeats.log 2>&1 < /dev/null &
# P: number of parallel runs. SMERF high needs 10-16 GB RAM per run; Dense also uses the GPU.
set -u
P=${P:-10}
cd "$(dirname "$0")/../.."
export KMP_BLOCKTIME=0 OMP_NUM_THREADS=2  # avoids MKL/OpenMP spin-waiting when oversubscribed
run() {
  python scripts/benchmark.py -d "$1" -m "$2" -c "paper/$3" > "logs/$1_$2_$3.log" 2>&1 || echo "FAIL $*"
  echo "DONE $* $(date)"
}
export -f run
mkdir -p logs
{
  for m in minimal leq5 leq10 leq30 all; do echo "eth3d $m"; done
  for m in minimal low medium high; do echo "smerf $m"; done
} | while read -r d m; do
  for c in repr-sp-lg_moge2-noint repr-sp-lg_moge2 repr-sp-lg_moge2-basis-ridge-freeoff; do
    for r in "" -rep1 -rep2; do echo "$d $m $c$r"; done
  done
done | xargs -P "$P" -L 1 bash -c 'run "$@"' _
