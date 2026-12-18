#!/bin/bash
# scontrol release for one of our own ciai jobs that is held after a failed launch
[[ "$1" =~ ^[0-9]+$ ]] || { echo "usage: release.sh JOBID"; exit 1; }
timeout 60 ssh -n -o BatchMode=yes ciai.mbzuai.ac.ae "squeue -h -u \$USER -j $1 -o %r | grep -qi launch && scontrol release $1 && echo released $1 || echo \"$1 not a held-after-launch-failure job of ours\""
