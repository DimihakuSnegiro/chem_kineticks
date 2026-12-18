#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")/.."
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
for p in 8 1; do
  printf 'n,p,b,q,repeat,total_s,scatter_s,local_s,network_s,gather_s,correct\n' > "data/confirmation_p${p}.csv"
  mpirun --bind-to none --oversubscribe -np "$p" build/benchmark 22 22 3 >> "data/confirmation_p${p}.csv"
done
