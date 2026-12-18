#!/bin/bash
# start cfdq with the standard flags if it is not running
cd /scratch/users/iv/gpu
pgrep -f "^python3 -I spuma-docker/tools/cfdq/cfdq.py run cfdq" >/dev/null && { echo "cfdq already running"; exit 0; }
(setsid nohup python3 -I spuma-docker/tools/cfdq/cfdq.py run cfdq --ciai-gpu 2 --fiz 2 --mbz-ada 1 --mbz-cpu 0 --ciai-cpu 0 --vast 0 >> cfdq/nohup.out 2>&1 < /dev/null &)
sleep 5; tail -2 cfdq/cfdq.log
