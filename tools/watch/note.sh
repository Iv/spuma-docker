#!/bin/bash
# note.sh LEVEL "text": LEVEL info -> WATCH.log, alert -> WATCH.log and ALERTS.txt (read by the NeoFOAM session)
echo "$(date "+%F %H:%M") $1 $2" >> /scratch/users/iv/gpu/watch/WATCH.log
[ "$1" = alert ] && echo "$(date "+%F %H:%M") $2" >> /scratch/users/iv/gpu/watch/ALERTS.txt
true
