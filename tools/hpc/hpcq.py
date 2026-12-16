#!/usr/bin/env python3
"""hpcq: run a folder of SPUMA cases (*.tar.gz, run_case format) on a Slurm GPU cluster
with pyxis/enroot, fetch every result back and leave nothing behind on the cluster.

    QUEUE/*.tar.gz      cases waiting          QUEUE/running/   submitted
    QUEUE/done/         finished cases          QUEUE/failed/    no result
    QUEUE/results/      <name>_result.tar.gz (postProcessing + logs)
    QUEUE/runs.csv      job, node, GPU-hours, CL, CD   QUEUE/hpcq.log

Per case: scp the archive to REMOTE/jobs/, sbatch one job (1 GPU) that runs
`run_case` in the container image (a .sqsh kept in REMOTE), poll squeue, scp the
result back, then delete the case folder, archive, result and job log on the cluster.
The job itself removes its enroot scratch in node /tmp.

    ./hpcq.py --import-image cuda12.8      # once: Docker Hub tag -> REMOTE/spuma-gpu_<tag>.sqsh (a job)
    ./hpcq.py QUEUE --image cuda12.8 --max-jobs 4
    ./hpcq.py QUEUE --dry-run              # what would be submitted, GPU-hours used so far
"""
import argparse, csv, fcntl, json, re, subprocess, sys, tarfile, time
from pathlib import Path

JOB = r"""#!/bin/bash
#SBATCH -J {job}
#SBATCH -p {partition}
#SBATCH -q {qos}
#SBATCH --gres=gpu:1
#SBATCH -c {cpus}
#SBATCH --mem={mem}
#SBATCH -t {time}
#SBATCH -o {remote}/jobs/{name}.log
P=$HOME/.local/share/enroot/pyxis_${{SLURM_JOB_ID}}.0; rm -rf $P   # leftover after a Slurm requeue (same job id)
rm -rf {remote}/jobs/{name}
E=/tmp/$USER/enroot.$SLURM_JOB_ID; mkdir -p $E/run $E/cache $E/data $E/tmp
trap 'rm -rf $E $P' EXIT
export ENROOT_RUNTIME_PATH=$E/run ENROOT_CACHE_PATH=$E/cache ENROOT_DATA_PATH=$E/data ENROOT_TEMP_PATH=$E/tmp XDG_RUNTIME_DIR=$E/run
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
{body}
"""
RUN = ("srun --container-image={image} --container-mounts={remote}/jobs:/work/q --no-container-mount-home "
       "run_case /work/q/{name}.tar.gz {pool}")
IMPORT = "enroot import -o {image}.part docker://quai1rol/spuma-gpu:{tag} && mv {image}.part {image}"

a = None
LOG = None


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def sshopts():
    return ["-i", str(Path(a.identity).expanduser()), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30"]


def rsh(cmd, inp=None, timeout=300):
    r = subprocess.run(["ssh"] + sshopts() + [a.host, cmd], input=inp, capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"ssh {cmd[:60]}: {r.stderr.strip()[-300:]}")
    return r.stdout


def scp(src, dst, timeout=3600):
    r = subprocess.run(["scp", "-q"] + sshopts() + [src, dst], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"scp {src} -> {dst}: {r.stderr.strip()[-300:]}")


def image_path():
    return f"{a.remote}/spuma-gpu_{a.image}.sqsh"


def jobscript(name, body):
    return JOB.format(job=f"spuma-{name}"[:40], partition=a.partition, qos=a.qos, cpus=a.cpus, mem=a.mem,
                      time=a.time, remote=a.remote, name=name, body=body)


def coeffs(result_tgz):
    """CL, CD of the last step (natural order: aoa_15 after aoa_9) from forceCoeffs in the result."""
    try:
        with tarfile.open(result_tgz) as t:
            ms = [m for m in t.getmembers() if re.search(r"forceCoeffs/[^/]+/coefficient\.dat$", m.name)]
            if not ms:
                return "", ""
            ms.sort(key=lambda m: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", m.name)])
            txt = t.extractfile(ms[-1]).read().decode()
        head = [l for l in txt.splitlines() if l.startswith("#") and "Cd" in l][-1].lstrip("#").split()
        last = [l for l in txt.splitlines() if l.strip() and not l.startswith("#")][-1].split()
        return last[head.index("Cl")], last[head.index("Cd")]
    except Exception:
        return "", ""


def gpu_hours_used(Q):
    f = Q / "runs.csv"
    if not f.exists():
        return 0.0
    total = 0.0
    for r in csv.DictReader(open(f)):    # tolerate foreign/odd rows
        try:
            total += float(r.get("gpu_h") or 0)
        except (TypeError, ValueError):
            pass
    return total


def submit(Q, case):
    name = case.name[:-len(".tar.gz")]
    rsh(f"mkdir -p {a.remote}/jobs && rm -rf {a.remote}/jobs/{name} {a.remote}/jobs/{name}_result.tar.gz")
    scp(str(case), f"{a.host}:{a.remote}/jobs/{name}.tar.gz")
    body = RUN.format(image=image_path(), remote=a.remote, name=name, pool=a.pool)
    jid = rsh(f"cat > {a.remote}/jobs/{name}.sbatch && sbatch --parsable {a.remote}/jobs/{name}.sbatch",
              inp=jobscript(name, body)).strip().split(";")[0]
    case.rename(Q / "running" / case.name)
    log(f"{name}: submitted job {jid}")
    return jid


RUNINFO = {}   # job id -> [first time seen RUNNING, node]


def finish(Q, name, jid):
    """Fetch the result, record it, clean the cluster."""
    acct = rsh(f"sacct -nP -X -j {jid} -o State,ElapsedRaw,NodeList 2>/dev/null | head -1 || true").strip()
    state, elapsed, node = (acct.split("|") + ["", "", ""])[:3] if acct else ("", "", "")
    if not elapsed or not elapsed.isdigit() or int(elapsed) == 0:     # no accounting: squeue observation
        t0, n = RUNINFO.get(jid, [None, "?"])
        elapsed, node = str(int(time.time() - t0) if t0 else 0), node or n
    state = state or "ENDED"
    res = Q / "results" / f"{name}_result.tar.gz"
    ok = True
    try:
        scp(f"{a.host}:{a.remote}/jobs/{name}_result.tar.gz", str(res))
    except Exception as e:
        ok = False
        log(f"{name}: no result ({state}); job log kept as failed/{name}.log ({e})")
        try:
            scp(f"{a.host}:{a.remote}/jobs/{name}.log", str(Q / "failed" / f"{name}.log"))
        except Exception:
            pass
    try:   # the job log goes into results next to the archive
        if ok:
            scp(f"{a.host}:{a.remote}/jobs/{name}.log", str(Q / "results" / f"{name}.slurm.log"))
    except Exception:
        pass
    rsh(f"cd {a.remote}/jobs && rm -rf {name} {name}.tar.gz {name}_result.tar.gz {name}.sbatch {name}.log")
    src = Q / "running" / f"{name}.tar.gz"
    if src.exists():
        src.rename(Q / ("done" if ok else "failed") / src.name)
    gpu_h = int(elapsed or 0) / 3600
    cl, cd = coeffs(res) if ok else ("", "")
    new = not (Q / "runs.csv").exists()
    with open(Q / "runs.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["case", "job", "state", "node", "gpu_h", "CL", "CD"])
        w.writerow([name, jid, state, node, f"{gpu_h:.3f}", cl, cd])
    log(f"{name}: {state} on {node}, {gpu_h * 60:.1f} GPU-min, CL {cl} CD {cd}; cluster cleaned"
        f" (GPU-h used in this queue: {gpu_hours_used(Q):.2f})")


def import_image():
    jobn = f"import-{a.image}"
    body = IMPORT.format(image=image_path(), tag=a.image if a.image != "latest" else "latest")
    rsh(f"mkdir -p {a.remote}/jobs")
    jid = rsh(f"cat > {a.remote}/jobs/{jobn}.sbatch && sbatch --parsable {a.remote}/jobs/{jobn}.sbatch",
              inp=jobscript(jobn, body)).strip().split(";")[0]
    log(f"image import job {jid}: docker://quai1rol/spuma-gpu:{a.image} -> {image_path()}")
    while rsh(f"squeue -h -j {jid} 2>/dev/null || true").strip():
        time.sleep(30)
    out = rsh(f"ls -la {image_path()} 2>&1; tail -5 {a.remote}/jobs/{jobn}.log; "
              f"rm -f {a.remote}/jobs/{jobn}.sbatch {a.remote}/jobs/{jobn}.log")
    log(out.strip())


def main():
    global a, LOG
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("queue", nargs="?")
    p.add_argument("--host", default="ivan.kravchenko@ciai.mbzuai.ac.ae")
    p.add_argument("--identity", default="~/.ssh/vast")
    p.add_argument("--remote", default="/nfs-stor/ivan.kravchenko/spuma")
    p.add_argument("--image", default="cuda12.8", help="Docker Hub tag of quai1rol/spuma-gpu; kept on the cluster as .sqsh (not deleted)")
    p.add_argument("--import-image", action="store_true", help="import --image into REMOTE as .sqsh and exit")
    p.add_argument("--partition", default="cscc-gpu-p")
    p.add_argument("--qos", default="cscc-gpu-qos")
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--mem", default="32G")
    p.add_argument("--time", default="04:00:00", help="Slurm time limit per case")
    p.add_argument("--pool", type=int, default=30, help="GPU memory pool GB (A100-40GB: 30)")
    p.add_argument("--max-jobs", type=int, default=4, help="cases in Slurm at once")
    p.add_argument("--budget-hours", type=float, default=0, help="stop submitting past this many GPU-hours (0 = no limit)")
    p.add_argument("--poll", type=int, default=60)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.import_image:
        import_image()
        return
    if not a.queue:
        p.error("QUEUE is required")
    Q = Path(a.queue).resolve()
    for d in ("running", "done", "failed", "results"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    LOG = Q / "hpcq.log"
    lockf = open(Q / ".hpcq.lock", "w")     # one hpcq per queue
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"{Q} is already run by another hpcq: nothing to do here")
        return
    have_image = bool(rsh(f"test -f {image_path()} && echo ok || true").strip())
    JF = Q / "jobs.json"     # name -> Slurm job id, so a restarted hpcq collects jobs still in Slurm
    jobs = json.loads(JF.read_text()) if JF.exists() else {}
    save = lambda: JF.write_text(json.dumps(jobs))
    for f in (Q / "running").glob("*.tar.gz"):   # submitted but not tracked: requeue
        n = f.name[:-len(".tar.gz")]
        if n not in jobs and not (Q / "running" / f"{n}.local.log").exists():   # .local.log: a local worker has it
            f.rename(Q / f.name)
    pending = lambda: sorted(Q.glob("*.tar.gz"), key=lambda p: ("chain" not in p.name, p.name))
    if a.dry_run:
        print(f"would submit {len(pending())} cases, {a.max_jobs} at a time, image {image_path()}")
        for c in pending():
            print("  ", c.name)
        print(f"GPU-hours used in this queue so far: {gpu_hours_used(Q):.2f}; tracked jobs: {jobs}")
        print(f"image {image_path()}: {'present' if have_image else 'MISSING (run --import-image)'}")
        return
    if not have_image:
        sys.exit(f"{image_path()} is missing on the cluster: run hpcq.py --import-image --image {a.image} first")
    log(f"start: {len(pending())} cases, max {a.max_jobs} jobs, image {a.image}")
    try:
        while pending() or jobs:
            while pending() and len(jobs) < a.max_jobs:
                if a.budget_hours and gpu_hours_used(Q) >= a.budget_hours:
                    log(f"GPU-hour budget {a.budget_hours} reached: no more submissions")
                    break
                c = pending()[0]
                try:
                    jobs[c.name[:-len('.tar.gz')]] = submit(Q, c)
                    save()
                except Exception as e:
                    log(f"{c.name}: submit failed: {e}")
                    break
            if a.budget_hours and gpu_hours_used(Q) >= a.budget_hours and not jobs:
                break
            time.sleep(a.poll)
            try:
                rows = [l.split() for l in rsh(f"squeue -h -u $USER -o '%i %T %N %r'").splitlines() if l.strip()]
                live = {r[0] for r in rows}
                for r in rows:   # a node failed to launch the job: Slurm requeues it held; release our own
                    if r[0] in jobs.values() and r[1] == "PENDING" and "held" in r[-1].lower():
                        log(f"job {r[0]}: {r[-1]}, releasing")
                        rsh(f"scontrol release {r[0]} || true")
                for r in rows:
                    if len(r) >= 2 and r[1] == "RUNNING" and r[0] not in RUNINFO:
                        RUNINFO[r[0]] = [time.time(), r[2] if len(r) > 2 else "?"]
            except Exception as e:
                log(f"squeue: {e}")
                continue
            for name, jid in list(jobs.items()):
                if jid not in live:
                    try:
                        finish(Q, name, jid)
                        del jobs[name]
                        save()
                    except Exception as e:
                        log(f"{name}: fetch/cleanup failed, will retry: {e}")
    except KeyboardInterrupt:
        log("interrupted: jobs stay in Slurm; rerun hpcq.py to collect them" if jobs else "interrupted")
        for name, jid in jobs.items():
            log(f"  {name}: job {jid}  (scancel {jid} to stop it)")
        sys.exit(1)
    log(f"finished: {len(list((Q / 'done').glob('*.tar.gz')))} done, "
        f"{len(list((Q / 'failed').glob('*.tar.gz')))} failed, GPU-h used {gpu_hours_used(Q):.2f}")


if __name__ == "__main__":
    main()
