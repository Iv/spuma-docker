#!/bin/bash
# run_case_cpu <case.tar.gz|case_dir> NP
# CPU counterpart of run_case (same archive format: single case or chain.txt chain) for plain
# OpenFOAM on NP MPI ranks. Writes <case>_result.tar.gz next to the archive, like run_case.
#   FOAM_BASHRC  OpenFOAM bashrc to source (default: the newest /usr/lib/openfoam/openfoam*/etc/bashrc)
#   MPIRUN       MPI launcher prefix (default "mpirun -np NP"; on mbz Slurm "mpirun --use-hwthread-cpus -np NP")
# GPU cases carry SPUMA smoothers; system/fvSolution.cpu is used when present, otherwise the GPU
# fvSolution is converted (twoStage(Sym)GaussSeidel -> (sym)GaussSeidel, aDIC -> DIC, no useLowerCSR).
src=${1:?usage: run_case_cpu case.tar.gz NP}; NP=${2:?NP}
B=${FOAM_BASHRC:-$(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc 2>/dev/null | sort -V | tail -1)}
. "$B" > /dev/null 2>&1   # before set -e: OpenFOAM's bashrc has non-zero internal steps
set -e
MPIRUN=${MPIRUN:-mpirun -np $NP}
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
if [ -f "$src" ]; then
  d=$(dirname "$(readlink -f "$src")")/$(basename "$src" .tar.gz); mkdir -p "$d"; tar -xzf "$src" -C "$d" --strip-components=1
else d=$(readlink -f "$src"); fi

cpu_setup() {  # $1 = case dir: CPU fvSolution and a decomposeParDict for NP ranks
  ( cd "$1"
    if [ -f system/fvSolution.cpu ]; then cp system/fvSolution.cpu system/fvSolution
    else sed -i -E 's/twoStageSymGaussSeidel/symGaussSeidel/; s/twoStageGaussSeidel/GaussSeidel/;
                    s/\baDIC\b/DIC/; /^\s*useLowerCSR\s/d' system/fvSolution; fi
    cat > system/decomposeParDict <<EOD
FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }
numberOfSubdomains $NP;
method scotch;
EOD
  )
}
run_one() {  # $1 = case dir
  ( cd "$1"
    t0=$(date +%s)
    rm -rf processor*
    decomposePar -force > log.decomposePar 2>&1
    $MPIRUN simpleFoam -parallel > log.simpleFoam 2>&1 || { echo "simpleFoam failed in $1"; tail -n 20 log.simpleFoam; exit 1; }
    reconstructPar -latestTime > log.reconstructPar 2>&1
    rm -rf processor*
    echo "cpu NP=$NP wall_s $(( $(date +%s) - t0 ))" > log.cpu
    if [ -f Allpost ]; then bash ./Allpost > log.Allpost 2>&1 || echo "Allpost failed (see $1/log.Allpost)"; fi
    echo "$(basename "$1"): $(cat log.cpu)"; tail -n 2 log.simpleFoam )
}
cd "$d"
if [ -f chain.txt ]; then
  prev=""; : > log.chain
  for s in $(cat chain.txt); do
    rm -rf "$s/constant/polyMesh" "$s"/[1-9]*; cp -r mesh/constant/polyMesh "$s/constant/"   # a real copy: decomposePar
    cpu_setup "$s"
    last=""; [ -n "$prev" ] && last=$(ls -d "$prev"/[1-9]* 2>/dev/null | sort -t/ -k2 -n | tail -1)
    val=$(cd "$s" && foamDictionary 0/U -entry boundaryField/farfield/freestreamValue -value 2>/dev/null | grep -o '([^)]*)' | head -1)
    [ -n "$val" ] || val=$(grep -a -oP 'freestreamValue\s+uniform\s+\K\([^)]*\)' "$s/0/U" | head -1)
    if [ -n "$prev" ] && [ -n "$last" ] && [ -n "$val" ]; then
      for f in "$s"/0/*; do b=$(basename "$f"); [ -f "$last/$b" ] && cp "$last/$b" "$f"; done
      (cd "$s" && foamDictionary 0/U -entry boundaryField/farfield/freestreamValue -set "uniform $val" > log.foamDictionary 2>&1 &&
        { foamDictionary 0/U -entry boundaryField/farfield/value -set "uniform $val" >> log.foamDictionary 2>&1 || true; })
      echo "$s: start from $last, U_inf $val" | tee -a log.chain
    elif [ -n "$prev" ]; then
      echo "$s: WARNING no previous result ('$last') or free stream ('$val'): starts from its own 0/" | tee -a log.chain
    fi
    run_one "$d/$s" | tee -a log.chain
    rm -rf "$s/constant/polyMesh"
    prev=$s
  done
else
  cpu_setup "$d"
  run_one "$d"
fi
(cd "$(dirname "$d")" && b=$(basename "$d") && tar -czf "${b}_result.tar.gz" --ignore-failed-read \
   $(ls -d "$b"/postProcessing "$b"/log.* "$b"/*/postProcessing "$b"/*/log.* 2>/dev/null))
echo "result: ${d}_result.tar.gz"
