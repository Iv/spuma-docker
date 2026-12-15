#!/bin/bash
# run_case <case.tar.gz|case_dir> [poolGB]
# Runs simpleFoam on GPU 0 (NVIDIA or AMD). The case must already have a GPU-ready fvSolution
# (twoStage(Sym)GaussSeidel smoothers). An archive is unpacked next to itself
# (so in the mounted folder); writes <case>_result.tar.gz there too.
# If the case has an Allpost script, it runs after the solver (before packing).
#
# Chain mode (continuation in angle of attack on one GPU): the top folder has
#   chain.txt            step folders in run order, e.g. "aoa_4 aoa_5 ... aoa_15"
#   mesh/constant/polyMesh   shared mesh (linked into every step)
#   aoa_X/{0,constant,system}[,Allpost]   ordinary cases without polyMesh
# The first step starts from its own 0/. Every next step starts from the
# previous step's last written fields, with only the free stream of U
# (farfield freestreamValue/value) taken from its own 0/U.
. /etc/profile.d/spuma.sh  # before set -e: OpenFOAM's bashrc has non-zero internal steps
set -e
src=${1:?usage: run_case case.tar.gz [poolGB]}
if [ -f "$src" ]; then
  d=$(dirname "$(readlink -f "$src")")/$(basename "$src" .tar.gz); mkdir -p "$d"; tar -xzf "$src" -C "$d" --strip-components=1
else d=$(readlink -f "$src"); fi
pool=$2
gpu_info() {  # one line: name, driver, memory
  if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader -i 0
  else echo "$(rocm-smi --showproductname 2>/dev/null | grep -m1 -oP 'Card (Series|SKU):\s*\K.*'), $(rocm-smi --showdriverversion 2>/dev/null | grep -m1 -oP 'Driver version:\s*\K.*'), $(( $(gpu_mem total) / 1024 )) GiB"; fi
}
gpu_mem() {  # MiB of GPU 0: "free" or "total"
  if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=memory.$1 --format=csv,noheader,nounits -i 0
  else local t u; t=$(rocm-smi -d 0 --showmeminfo vram 2>/dev/null | grep -m1 -oP 'Total Memory \(B\):\s*\K[0-9]+')
       u=$(rocm-smi -d 0 --showmeminfo vram 2>/dev/null | grep -m1 -oP 'Total Used Memory \(B\):\s*\K[0-9]+')
       [ "$1" = total ] && echo $(( ${t:-0} / 1048576 )) || echo $(( (${t:-0} - ${u:-0}) / 1048576 )); fi
}
if [ -z "$pool" ]; then  # 85 % of free GPU memory
  pool=$(( $(gpu_mem free) * 85 / 100 / 1024 ))
  [ "$pool" -gt 0 ] || { echo "cannot read free GPU memory; give poolGB as the 2nd argument"; exit 1; }
fi
# SPUMA apps need a memory pool even for -postProcess: wrap the solvers/postProcess
# so that plain calls in Allpost (e.g. "simpleFoam -postProcess ...") get -pool too
wrap=$(mktemp -d)
for app in simpleFoam pimpleFoam potentialFoam postProcess; do
  real=$(command -v $app) || continue
  printf '#!/bin/bash\ncase " $* " in *" -pool "*) exec %s "$@";; esac\nexec %s "$@" -pool fixedSizeMemoryPool -poolSize %s\n' \
    "$real" "$real" "$pool" > "$wrap/$app" && chmod +x "$wrap/$app"
done
run_one() {  # $1 = case dir
  ( cd "$1"
    gpu_info > log.gpu
    t0=$(date +%s)
    simpleFoam -pool fixedSizeMemoryPool -poolSize $pool > log.simpleFoam 2>&1 || { echo "simpleFoam failed in $1"; tail -n 20 log.simpleFoam; exit 1; }
    echo "wall_s $(( $(date +%s) - t0 )) pool_GB $pool" >> log.gpu
    # optional case hook, e.g. surface sampling of the final fields:
    #   simpleFoam -postProcess -latestTime -dict system/sampleWingRaw
    if [ -f Allpost ]; then PATH=$wrap:$PATH bash ./Allpost > log.Allpost 2>&1 || echo "Allpost failed (see $1/log.Allpost)"; fi
    echo "$(basename "$1"): $(cat log.gpu | tail -1)"; tail -n 2 log.simpleFoam )
}
cd "$d"
if [ -f chain.txt ]; then
  prev=""; : > log.chain
  for s in $(cat chain.txt); do
    rm -rf "$s/constant/polyMesh" "$s"/[1-9]*; ln -s ../../mesh/constant/polyMesh "$s/constant/polyMesh"
    last=""; [ -n "$prev" ] && last=$(ls -d "$prev"/[1-9]* 2>/dev/null | sort -t/ -k2 -n | tail -1)
    # this step's own free stream (foamDictionary reads ascii and binary fields alike)
    val=$(cd "$s" && foamDictionary 0/U -entry boundaryField/farfield/freestreamValue -value 2>/dev/null | grep -o '([^)]*)' | head -1)
    [ -n "$val" ] || val=$(grep -a -oP 'freestreamValue\s+uniform\s+\K\([^)]*\)' "$s/0/U" | head -1)
    if [ -n "$prev" ] && [ -n "$last" ] && [ -n "$val" ]; then
      for f in "$s"/0/*; do b=$(basename "$f"); [ -f "$last/$b" ] && cp "$last/$b" "$f"; done  # only fields the case has (no phi)
      (cd "$s" && foamDictionary 0/U -entry boundaryField/farfield/freestreamValue -set "uniform $val" > log.foamDictionary 2>&1 &&
        { foamDictionary 0/U -entry boundaryField/farfield/value -set "uniform $val" >> log.foamDictionary 2>&1 || true; })
      echo "$s: start from $last, U_inf $val" | tee -a log.chain
    elif [ -n "$prev" ]; then
      echo "$s: WARNING no previous result ('$last') or free stream ('$val'): starts from its own 0/" | tee -a log.chain
    fi
    ln -sfn "$s/log.simpleFoam" log.simpleFoam   # the running step's log, for the queue's progress check
    run_one "$d/$s" | tee -a log.chain
    prev=$s
  done
  rm -f log.simpleFoam
else
  run_one "$d"
fi
(cd "$(dirname "$d")" && b=$(basename "$d") && tar -czf "${b}_result.tar.gz" --ignore-failed-read \
   $(ls -d "$b"/postProcessing "$b"/log.* "$b"/*/postProcessing "$b"/*/log.* 2>/dev/null))
echo "result: ${d}_result.tar.gz"
