#!/bin/bash
# run_case <case.tar.gz|case_dir> [poolGB]
# Runs simpleFoam on GPU 0. The case must already have a GPU-ready fvSolution
# (twoStage(Sym)GaussSeidel smoothers). Writes <case>_result.tar.gz next to the input.
. /etc/profile.d/spuma.sh  # before set -e: OpenFOAM's bashrc has non-zero internal steps
set -e
src=${1:?usage: run_case case.tar.gz [poolGB]}
if [ -f "$src" ]; then
  d=/work/$(basename "$src" .tar.gz); mkdir -p "$d"; tar -xzf "$src" -C "$d" --strip-components=1
else d=$(readlink -f "$src"); fi
pool=$2
if [ -z "$pool" ]; then  # 85 % of free GPU memory
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
  pool=$(( free * 85 / 100 / 1024 ))
fi
cd "$d"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee log.gpu
t0=$(date +%s)
simpleFoam -pool fixedSizeMemoryPool -poolSize $pool > log.simpleFoam 2>&1
echo "wall_s $(( $(date +%s) - t0 )) pool_GB $pool" | tee -a log.gpu
tail -n 3 log.simpleFoam
tar -czf "${d}_result.tar.gz" -C "$(dirname "$d")" "$(basename "$d")/postProcessing" "$(basename "$d")"/log.*
echo "result: ${d}_result.tar.gz"
