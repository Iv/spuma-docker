#!/usr/bin/env python3
"""femq: a queue for FEM runs (membrane_dr / fem_cu on a GPU), next to cfdq. Runs on mbz (2026-12-18, user: «В очередь бы не плохо
еще ставить FEM задачи»).

A FEM job is a spec file  <femq dir>/NAME.json  (write it as .part, then mv):
  {"model": "basic3_b30f_kA",            # folder under ~/asa/python/wings/build/fem (needs model.npz, loads.npz, start.npz ...)
   "tag": "wr20",                        # result: build/fem/<model>/dr_<tag>/result.npz, log fire_<tag>.log
   "args": ["--iters", "1500000", ...],  # membrane_dr options WITHOUT --engine and --tag
   "prefer": ["ada", "ciai", "fiz"],     # optional: backends in order
   "priority": 1,                        # optional: higher first
   "converge": {"growth_mm_per_M": 0.3, "cap_iters": 25000000}}   # optional: go on in chunks of "--iters" from the own result
                                        # while max move still grows by more than 0.3 mm over the last 1 M iterations (cap 25 M);
                                        # each chunk reports its max move in femq.log (user 2026-12-18: starts from the design
                                        # shape need 10-20 M, not a fixed 6 M); the final result is dr_<tag>/result.npz
femq starts it on the first free backend and watches it:
  ada  the mbz RTX 6000 Ada through Slurm (gres/shard:12, as cfdq's CFD; Ilya's Jupyter holds shards too), only when 12 shards are
       free and no other job waits for the card (FEM first: cfdq's CFD yields)
  ciai an A100 through hpc_fem.py, only while we have fewer than 2 jobs on ciai (running + pending, cfdq's included)
  fiz  an RTX 3090 through fiz_direct.py, only while we have fewer than 3 jobs on fiz and one card of five stays free
The launchers resume by themselves (rs_TAG/*job.txt), so a restarted femq re-attaches. Done: spec moves to done/, failed twice:
failed/ and a line in watch/ALERTS.txt. Log: <femq dir>/femq.log.
"""
import json, os, re, shutil, subprocess, sys, time, glob

G = "/scratch/users/iv/gpu"; Q = sys.argv[1] if len(sys.argv) > 1 else G + "/femq"
W = os.path.expanduser("~/asa/python/wings"); PY = W + "/.pixi/envs/default/bin/python"
POLL = 60; ORDER = ["ada", "ciai", "fiz"]
for d in ("", "/done", "/failed", "/running"):
    os.makedirs(Q + d, exist_ok=True)


def log(m):
    open(Q + "/femq.log", "a").write(time.strftime("%F %T ") + m + "\n")


def sh(c, t=60):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t).stdout
    except Exception as e:
        return "ERR " + str(e)


def alive(s):
    """is the job around? Ada: the Slurm job; the others detach and wrappers exit, so look at the command lines, not a pid"""
    sp = s["spec"]
    if s["backend"] == "ada":
        return bool(sh(f"squeue -h -j {s['pid']} -o %i").strip())
    key = f"build/fem/{sp['model']} --engine gpu --tag {sp['tag']}"
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            c = open(p, "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if key in c and "femq.py" not in c and "pgrep" not in c:
            return True
    return False


def ada_free():
    out = sh("scontrol show node mbz-yulia")
    try:
        tot = int(re.search(r"CfgTRES=.*?gres/shard=(\d+)", out).group(1))
        m = re.search(r"AllocTRES=.*?gres/shard=(\d+)", out)
        free = tot - (int(m.group(1)) if m else 0)
    except Exception:
        return False
    return free >= 12 and not sh("squeue -h -t PD -o '%b' | grep -E 'gpu|shard'").strip()


def ciai_jobs():
    o = sh("timeout 40 ssh -n -o BatchMode=yes ciai.mbzuai.ac.ae 'squeue -h -u $USER -o %i'")
    return None if o.startswith("ERR") or "ssh:" in o else len(o.split())


def fiz_state():
    o = sh("timeout 40 ssh -n -o BatchMode=yes fiz \"squeue -h -p aurora -o '%u %j %T'; sinfo -h -p aurora -o %G\"")
    if o.startswith("ERR") or "ssh:" in o:
        return None
    ours = sum(1 for l in o.splitlines() if l.startswith("lab2 ") and re.search(r" (fem|cfdq|iv)-", l))
    used = sum(1 for l in o.splitlines() if l.count(" ") == 2 and " RUNNING" in l)
    m = re.search(r"gpu\S*?[:=](\d+)", o)
    return ours, used, int(m.group(1)) if m else 5


def can(b, left):
    if b == "ada":
        return not left.get("ada") and ada_free()
    if b == "ciai":
        n = ciai_jobs()
        return n is not None and n + left["ciai"] < 2
    s = fiz_state()
    return s is not None and s[0] + left["fiz"] < 3 and s[1] + left["fiz"] + 1 <= s[2] - 1


def launch(name, sp, b):
    m = "build/fem/" + sp["model"]; tag = sp["tag"]; args = [str(a) for a in sp.get("args", [])]
    q = " ".join(__import__("shlex").quote(a) for a in args)
    log_ = f"{m}/fire_{tag}.log"
    if b == "ada":
        wrap = (f"FEM_CU=/home/iv/fem_gpu/fem_cu {PY} -u /scratch/users/iv/fem_gpu_test/membrane_dr.py {m} --engine gpu --tag {tag} {q}")
        cmd = (f"sbatch --parsable -J femq-{name} --gres=shard:12 -c 2 --mem=24G -t 1-00:00:00 -D {W} -o {W}/{log_} "
               f"--wrap {__import__('shlex').quote(wrap)}")
        return int(subprocess.run(["bash", "-c", cmd], cwd=W, capture_output=True, text=True).stdout.strip().split(";")[0])
    script = "hpc_fem.py" if b == "ciai" else "fiz_direct.py"
    env = dict(os.environ, **({"FEM_CU_HPC": "/home/iv/fem_gpu/fem_cu_cuda12.8"} if b == "ciai" else {}))
    cmd = f"exec {PY} -u /scratch/users/iv/fem_gpu_test/{script} {m} --engine gpu --tag {tag} {q} >> {log_} 2>&1"
    return subprocess.Popen(["bash", "-c", cmd], cwd=W, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True).pid     # detached; the pipe is not held


def alert(msg):
    log("ALERT " + msg)
    open(G + "/watch/ALERTS.txt", "a").write(time.strftime("%F %H:%M ") + "femq: " + msg + "\n")


def result_of(sp):
    return f"{W}/build/fem/{sp['model']}/dr_{sp['tag']}/result.npz"


def moves(sp):
    rows = []
    try:
        for l in open(f"{W}/build/fem/{sp['model']}/fire_{sp['tag']}.log"):
            m = re.match(r"\s+iter\s+(\d+):.*max move ([\d.]+) mm", l)
            if m:
                rows.append((int(m.group(1)), float(m.group(2))))
    except OSError:
        pass
    return rows


def go_on(name, sp):
    """a chunk of a "converge" job is done: queue the next chunk (own result as start) while max move still grows; True if queued"""
    c = sp["converge"]; rows = moves(sp); a = sp["args"]
    chunk = int(a[a.index("--iters") + 1]); done = sp.get("done_iters", 0) + chunk
    final = sp.get("final_tag", sp["tag"]); d = f"{W}/build/fem/{sp['model']}"
    if sp["tag"] != final:      # the final name always holds the latest result
        os.makedirs(f"{d}/dr_{final}", exist_ok=True); shutil.copy(result_of(sp), f"{d}/dr_{final}/result.npz")
    base = [m for i, m in rows if rows and i <= rows[-1][0] - 1000000]
    if not rows or not base:
        log(f"{name}: {done / 1e6:g} M iterations, no max move history in the log, stop"); return False
    growth = rows[-1][1] - base[-1]
    log(f"{name}: {done / 1e6:g} M iterations, max move {rows[-1][1]:g} mm, growth {growth:+.2f} mm over the last 1 M")
    if growth <= c.get("growth_mm_per_M", 0.3) or done + chunk > c.get("cap_iters", 25000000):
        log(f"{name}: {'max move stopped growing' if growth <= c.get('growth_mm_per_M', 0.3) else 'cap reached'} at {done / 1e6:g} M"); return False
    k = sp.get("part", 0) + 1; tag = f"{final}c{k}"
    args = list(a); i = args.index("--start"); args[i + 1] = f"build/fem/{sp['model']}/dr_{sp['tag']}/result.npz"
    sp2 = dict(sp, tag=tag, final_tag=final, part=k, done_iters=done, args=args)
    json.dump(sp2, open(f"{Q}/{name}.json.part", "w")); os.replace(f"{Q}/{name}.json.part", f"{Q}/{name}.json")
    log(f"{name}: queued the next {chunk / 1e6:g} M chunk (tag {tag}) from its own result"); return True


state = json.load(open(Q + "/state.json")) if os.path.exists(Q + "/state.json") else {}
save = lambda: json.dump(state, open(Q + "/state.json", "w"), indent=1)
log(f"start; {len(state)} running")
while True:
    for name, s in list(state.items()):
        sp = s["spec"]; r = result_of(sp)
        if os.path.exists(r) and os.path.getmtime(r) > s["start"]:
            log(f"{name}: done on {s['backend']} in {(time.time() - s['start']) / 60:.0f} min")
            nxt = False
            if sp.get("converge"):
                try:
                    nxt = go_on(name, sp)
                except Exception as e:
                    log(f"{name}: converge check failed ({e}), stop"); nxt = False
            if nxt:     # the spec stays in running/ while the next chunk waits in the queue: a watcher that looks at running/ sees no gap
                shutil.copy(f"{Q}/running/{name}.json", f"{Q}/done/{name}.part{sp.get('part', 0)}.json")
            else:
                os.replace(f"{Q}/running/{name}.json", f"{Q}/done/{name}.json")
            del state[name]; save(); continue
        if time.time() - s["start"] < 90 or alive(s):
            s.pop("gone", None); continue
        if time.time() - s.setdefault("gone", time.time()) < 150:     # the result may land a moment after the process ends
            continue
        s.pop("gone", None)
        s["tries"] += 1
        if s["tries"] >= 3:
            alert(f"{name} failed three times on {s['backend']}, see {W}/build/fem/{sp['model']}/fire_{sp['tag']}.log")
            os.replace(f"{Q}/running/{name}.json", f"{Q}/failed/{name}.json"); del state[name]; save(); continue
        s["pid"] = launch(name, sp, s["backend"]); s["start"] = time.time()
        log(f"{name}: process ended without a result, started again ({s['tries']}) on {s['backend']}"); save()
    left = {"ciai": 0, "fiz": 0}
    specs = []
    for f in glob.glob(Q + "/*.json"):
        if os.path.basename(f) != "state.json":
            try:
                specs.append((os.path.basename(f)[:-5], json.load(open(f))))
            except Exception as e:
                log(f"{f}: unreadable ({e}), skipped")
    for name, sp in sorted(specs, key=lambda x: -x[1].get("priority", 0)):
        for b in sp.get("prefer", ORDER):
            if can(b, left):
                try:
                    os.replace(f"{Q}/{name}.json", f"{Q}/running/{name}.json")
                    pid = launch(name, sp, b)
                except Exception as e:
                    log(f"{name}: launch on {b} failed: {e}"); os.replace(f"{Q}/running/{name}.json", f"{Q}/{name}.json"); continue
                state[name] = {"backend": b, "pid": pid, "start": time.time(), "tries": 0, "spec": sp}; save()
                log(f"{name}: -> {b} (pid {pid})"); left[b] = left.get(b, 0) + 1
                break
    if len(sys.argv) > 2 and sys.argv[2] == "--once":
        break
    time.sleep(POLL)
