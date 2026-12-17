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
# A chain of rising angles (steps aoa_<angle>) stops after two stalled steps in a row: a step is stalled
# when its Cl (mean of the last 10 rows of coefficient.dat) is below the highest Cl of the earlier steps
# (user, 2026-12-17: «если предыдущие два угла сорвалось, цепочку можно не продолжать»). Steps with other
# names, falling angles or an unreadable Cl are not judged. STALL_STOP=0 turns it off.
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
# Early stop when the forces are steady (on by default; CONV=0 turns it off).
# Every 20 s the newest postProcessing/*/*/coefficient.dat is read; once the step has run CONV_MIN iterations
# and over the last CONV_WIN iterations max-min of Cl is within CONV_TOL_CL and of Cd within CONV_TOL_CD
# of their mean, controlDict gets stopAt writeNow: the solver writes the fields and ends.
# Defaults from 235 past 2000-iteration runs: stops ~60 % of them at ~760 iterations (median),
# error against the 2000-iteration value at most 0.4 % in Cl and 0.6 % in Cd; runs near stall do not stop.
CONV=${CONV:-1}; CONV_MIN=${CONV_MIN:-400}; CONV_WIN=${CONV_WIN:-400}
CONV_TOL_CL=${CONV_TOL_CL:-0.002}; CONV_TOL_CD=${CONV_TOL_CD:-0.003}
forces_steady() {  # $1 = coefficient.dat; exit 0 when steady, prints a summary
  awk -v MIN="$CONV_MIN" -v W="$CONV_WIN" -v TL="$CONV_TOL_CL" -v TD="$CONV_TOL_CD" '
    /^# *Time/ { for (i = 2; i <= NF; i++) { if ($i == "Cl") cl = i - 1; if ($i == "Cd") cd = i - 1 }; next }
    /^#/ || NF < 3 { next }
    { n++; t[n] = $1; L[n] = $cl; D[n] = $cd }
    END {
      if (!cl || !cd || n < 3) exit 1
      dt = t[2] - t[1]; it = t[n] - t[1] + dt
      if (it < MIN) exit 1
      lmin = lmax = L[n]; dmin = dmax = D[n]; sl = sd = m = 0
      for (i = n; i >= 1 && t[i] > t[n] - W; i--) {
        if (L[i] < lmin) lmin = L[i]; if (L[i] > lmax) lmax = L[i]
        if (D[i] < dmin) dmin = D[i]; if (D[i] > dmax) dmax = D[i]
        sl += L[i]; sd += D[i]; m++ }
      if (t[n] - t[i + 1] + dt < W) exit 1
      sl /= m; sd /= m
      if (lmax - lmin <= TL * (sl < 0 ? -sl : sl) && dmax - dmin <= TD * (sd < 0 ? -sd : sd)) {
        printf "forces steady after %d iterations: Cl %.5f (range %.2g %%) Cd %.5f (range %.2g %%) over the last %d\n", \
          it, sl, 100 * (lmax - lmin) / (sl < 0 ? -sl : sl), sd, 100 * (dmax - dmin) / sd, W
        exit 0 }
      exit 1 }' "$1"
}
conv_watch() {  # $1 = solver pid; runs in the case dir
  [ "$CONV" = 0 ] && return 0
  while kill -0 "$1" 2>/dev/null; do
    sleep 20
    f=$(ls -t postProcessing/*/*/coefficient.dat 2>/dev/null | head -1)
    [ -n "$f" ] || continue
    if msg=$(forces_steady "$f"); then
      foamDictionary system/controlDict -entry stopAt -set writeNow > /dev/null 2>&1 && echo "$msg" > log.conv
      return 0
    fi
  done
}
run_one() {  # $1 = case dir
  ( cd "$1"
    gpu_info > log.gpu
    t0=$(date +%s)
    simpleFoam -pool fixedSizeMemoryPool -poolSize $pool > log.simpleFoam 2>&1 &
    sp=$!; conv_watch $sp & cw=$!
    wait $sp || { kill $cw 2>/dev/null; echo "simpleFoam failed in $1"; tail -n 20 log.simpleFoam; exit 1; }
    kill $cw 2>/dev/null; wait $cw 2>/dev/null || true
    [ -f log.conv ] && cat log.conv >> log.gpu
    echo "wall_s $(( $(date +%s) - t0 )) pool_GB $pool" >> log.gpu
    # optional case hook, e.g. surface sampling of the final fields:
    #   simpleFoam -postProcess -latestTime -dict system/sampleWingRaw
    if [ -f Allpost ]; then PATH=$wrap:$PATH bash ./Allpost > log.Allpost 2>&1 || echo "Allpost failed (see $1/log.Allpost)"; fi
    echo "$(basename "$1"): $(cat log.gpu | tail -1)"; tail -n 2 log.simpleFoam )
}
step_cl() {  # $1 = step dir: mean Cl of the last 10 rows of its newest coefficient.dat, or nothing
  local f; f=$(ls -t "$1"/postProcessing/*/*/coefficient.dat 2>/dev/null | head -1); [ -n "$f" ] || return 0
  awk '/^# *Time/ { for (i = 2; i <= NF; i++) if ($i == "Cl") c = i - 1; next }
       /^#/ || NF < 3 { next } { v[++n] = $c }
       END { if (!c || !n) exit; k = n < 10 ? n : 10; for (i = n - k + 1; i <= n; i++) s += v[i]; printf "%.6f\n", s / k }' "$f"
}
cd "$d"
if [ -f chain.txt ]; then
  prev=""; : > log.chain
  best=""; pa=""; nstall=0; stalled=""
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
    if [ "${STALL_STOP:-1}" != 0 ]; then
      a=$(echo "$s" | grep -oP '^aoa_\K[0-9]+(\.[0-9]+)?$' || true); cl=$(step_cl "$s")
      if [ -n "$a" ] && [ -n "$cl" ] && { [ -z "$pa" ] || awk -v a="$a" -v p="$pa" 'BEGIN { exit !(a > p) }'; }; then
        if [ -n "$best" ] && awk -v c="$cl" -v b="$best" 'BEGIN { exit !(c < b) }'; then
          nstall=$((nstall + 1)); stalled="$stalled $s"
        else
          nstall=0; stalled=""
        fi
        if [ -z "$best" ] || awk -v c="$cl" -v b="$best" 'BEGIN { exit !(c > b) }'; then best=$cl; fi
        pa=$a
        if [ "$nstall" -ge 2 ]; then
          echo "stall at$(echo $stalled | sed 's/ /,/g; s/^/ /'): Cl below the chain's best $best, chain stopped" | tee -a log.chain
          break
        fi
      elif [ -n "$a" ] && [ -z "$cl" ]; then :   # Cl unreadable: go on, judge nothing
      else nstall=0; stalled=""; pa=${a:-$pa}; fi
    fi
  done
  rm -f log.simpleFoam
else
  run_one "$d"
fi
(cd "$(dirname "$d")" && b=$(basename "$d") && tar -czf "${b}_result.tar.gz" --ignore-failed-read \
   $(ls -d "$b"/postProcessing "$b"/log.* "$b"/*/postProcessing "$b"/*/log.* 2>/dev/null))
echo "result: ${d}_result.tar.gz"
