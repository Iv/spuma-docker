#!/bin/bash
# start femq (FEM queue, dir /scratch/users/iv/gpu/femq) if it is not running
cd /scratch/users/iv/gpu
pgrep -f "^python3 -I spuma-docker/tools/femq/femq.py" >/dev/null && { echo "femq already running"; exit 0; }
(setsid nohup python3 -I spuma-docker/tools/femq/femq.py femq >> femq/nohup.out 2>&1 < /dev/null &)
sleep 3; tail -2 femq/femq.log
