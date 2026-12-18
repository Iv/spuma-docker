#!/usr/bin/env python3
"""Cheap deterministic pass of the cfdq watcher: no tokens. Prints JSON: actions (done by cron_run.sh in bash) and anomalies."""
import json, os, subprocess, time, glob, shutil
G = "/scratch/users/iv/gpu"; Q = G + "/cfdq"; W = G + "/watch"


def sh(c, t=45):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t).stdout
    except Exception as e:
        return "ERR " + str(e)


now = time.time(); act, an = [], []
alive = bool(sh('pgrep -f "^python3 -I spuma-docker/tools/cfdq/cfdq.py run cfdq"').strip())
wait = len(glob.glob(Q + "/*.tar.gz")); run = len(glob.glob(Q + "/running/*.tar.gz"))
if not alive and (wait or run):
    act.append("restart_cfdq")
if not sh('pgrep -f "^python3 -I spuma-docker/tools/femq/femq.py"').strip():
    act.append("restart_femq")
try:
    st = json.load(open(Q + "/state.json"))
except Exception:
    st = {}
for n, s in st.items():
    late = now - s["eta"]
    if late > max(1800, s["eta"] - s["start"]):
        an.append("%s on %s is %d min past its ETA" % (n, s["backend"], late / 60))
try:
    last = json.load(open(W + "/last.json"))
except Exception:
    last = {}
nf = len(os.listdir(Q + "/failed")) if os.path.isdir(Q + "/failed") else 0
if nf > last.get("failed", nf):
    an.append("cfdq/failed grew: %s -> %d" % (last.get("failed"), nf))
out = sh('timeout 40 ssh -n -o BatchMode=yes ciai.mbzuai.ac.ae "squeue -h -u \\$USER -o %i\\|%j\\|%T\\|%r"')
if out.startswith("ERR") or "ssh:" in out:
    an.append("ciai squeue failed: " + out.strip()[:80])
for l in out.splitlines():
    p = l.split("|")
    if len(p) > 3 and p[2] == "PENDING" and "launch" in p[3].lower() and "held" in p[3].lower() and p[1].startswith(("cfdq-", "femgpu-")):
        act.append("release " + p[0])
du = shutil.disk_usage("/")
if du.used / du.total > 0.9:
    an.append("disk / above 90 %")
if not sh('pgrep -f "^[^ ]*python -u scripts/tayran8/aero_sweep.py build/aero/tayran8_brk2"').strip() and not os.path.exists(W + "/brk2_done"):
    an.append("brk2 driver is not running (touch watch/brk2_done once the sweep is finished)")
json.dump({"failed": nf}, open(W + "/last.json", "w"))
print(json.dumps({"actions": act, "anomalies": an}))
