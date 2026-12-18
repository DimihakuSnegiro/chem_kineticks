#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")/.."
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
mpic++ -O2 -std=c++11 src/batcher_original.cpp -o build/batcher_original
mpic++ -O2 -std=c++11 src/benchmark.cpp -o build/benchmark
mpic++ -O2 -std=c++11 src/test_core.cpp -o build/test_core
{
 date --iso-8601=seconds
 uname -a
 head -n 3 /etc/os-release
 mpirun --version | head -n 2
 mpic++ --showme:version
 g++ --version | head -n 1
 lscpu | head -n 18
 free -h
} > data/environment.txt
printf '9 -3 7 1 8 2 2 -1 6 0 5 4 3 -2 10 1\n' > data/example_input.txt
for p in 1 2 3 4 5 6 7 8; do
 mpirun --bind-to none --oversubscribe -np "$p" build/test_core
done | tee data/correctness.txt
mpirun --bind-to none --oversubscribe -np 4 build/batcher_original data/example_input.txt > data/example_output.txt
for p in 1 2 3 4 6 8; do
 echo "Benchmark p=$p" >&2
 printf 'n,p,b,q,repeat,total_s,scatter_s,local_s,network_s,gather_s,correct\n' > "data/timing_p${p}.csv"
 mpirun --bind-to none --oversubscribe -np "$p" build/benchmark 10 22 7 >> "data/timing_p${p}.csv"
done
echo DONE
