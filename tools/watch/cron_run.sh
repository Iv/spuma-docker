#!/bin/bash
# every 5 min from cron. Tokens only when something NEW is wrong: the routine repairs (restart cfdq, release a held ciai job)
# are plain bash; claude -p is called once per new anomaly set, with the snapshot, and acts within the helper scripts only.
export PATH=$HOME/.local/bin:/usr/bin:/bin
# subscription token (claude setup-token), if the user put one there; without it the stored login is used
[ -r $HOME/.config/claude_oauth_token ] && export CLAUDE_CODE_OAUTH_TOKEN=$(cat $HOME/.config/claude_oauth_token)
W=/scratch/users/iv/gpu/watch; cd /scratch/users/iv/gpu
exec 9>$W/.lock; flock -n 9 || exit 0
R=$(python3 -I $W/check.py)
echo "$R" > $W/last_check.json
for a in $(python3 -I -c 'import json,sys; [print(x.replace(" ", ":")) for x in json.loads(sys.argv[1])["actions"]]' "$R"); do
  case $a in
    restart_cfdq) $W/restart_cfdq.sh >/dev/null; $W/note.sh info "cfdq was down with cases waiting: restarted" ;;
    restart_femq) $W/restart_femq.sh >/dev/null; $W/note.sh info "femq was down: restarted" ;;
    release:*) $W/release.sh "${a#release:}" >/dev/null; $W/note.sh info "released held ciai job ${a#release:}" ;;
  esac
done
AN=$(python3 -I -c 'import json,sys; print("\n".join(json.loads(sys.argv[1])["anomalies"]))' "$R")
H=$(echo "$AN" | md5sum | cut -c1-12)
if [ -n "$AN" ] && [ "$H" != "$(cat $W/last_anomaly 2>/dev/null)" ]; then
  echo "$H" > $W/last_anomaly
  S=$($W/status.sh 2>&1)
  P="Ты наблюдатель очереди CFD на mbz (правила в CLAUDE.md). Рутину (рестарт cfdq, снятие hold) скрипт уже сделал. Новые отклонения:
$AN
Выясни по снимку, что это: если нужна помощь человека или другой сессии, вызови /scratch/users/iv/gpu/watch/note.sh alert \"одна строка: что и где\"; если это не проблема, /scratch/users/iv/gpu/watch/note.sh info \"почему не проблема\". Можно /scratch/users/iv/gpu/watch/restart_cfdq.sh и /scratch/users/iv/gpu/watch/release.sh JOBID. Больше ничего не запускай и не удаляй, чужие задачи не трогай. Не больше трёх вызовов. Снимок:
$S"
  timeout 240 claude -p "$P" --model sonnet --allowedTools "Bash(/scratch/users/iv/gpu//scratch/users/iv/gpu/watch/restart_cfdq.sh:*)" "Bash(/scratch/users/iv/gpu//scratch/users/iv/gpu/watch/release.sh:*)" "Bash(/scratch/users/iv/gpu//scratch/users/iv/gpu/watch/note.sh:*)" >> $W/cron.out 2>&1
  echo "--- $(date '+%F %H:%M') claude called for: $(echo "$AN" | head -1)" >> $W/cron.out
fi
[ -z "$AN" ] && rm -f $W/last_anomaly
