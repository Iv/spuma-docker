#!/bin/bash
# read-only snapshot of the CFD/FEM queues, for the cfdq watcher
cd /scratch/users/iv/gpu; Q=cfdq
echo "now $(date "+%F %H:%M")"
echo "--- cfdq process: $(pgrep -f "^python3 -I spuma-docker/tools/cfdq/cfdq.py run cfdq" | head -1 || true)  (empty = NOT running)"
echo "--- cfdq.log tail"; tail -12 $Q/cfdq.log | cut -c1-200
echo "--- waiting: $(ls $Q/*.tar.gz 2>/dev/null | wc -l)  running: $(ls $Q/running/*.tar.gz 2>/dev/null | wc -l)  failed: $(ls $Q/failed 2>/dev/null | wc -l)"
ls -t $Q/failed 2>/dev/null | head -3
echo "--- state.json"; cut -c1-700 $Q/state.json
echo "--- ciai squeue"; timeout 40 ssh -n -o BatchMode=yes ciai.mbzuai.ac.ae "squeue -h -u \$USER -o \"%i|%j|%T|%M|%N|%r\"" 2>&1 | head -8
echo "--- fiz squeue"; timeout 40 ssh -n -o BatchMode=yes fiz "squeue -h -p aurora -o \"%u|%j|%T|%M\"" 2>&1 | head -10
echo "--- FEM / sweep processes"; pgrep -af "hpc_fem.py|fiz_direct.py|aero_sweep.py" | grep -v pgrep | grep -v "^[0-9]* python3 /scratch" | cut -c1-150
echo "--- brk2 log tail"; tail -3 ~/asa/python/wings/build/aero/tayran8_brk2/log 2>/dev/null | cut -c1-170
echo "--- disk /: $(df -h / | tail -1 | awk "{print \$5}")"
