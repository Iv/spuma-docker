#!/usr/bin/env python3
"""cfdq: one queue of CFD cases over all compute backends.

Sessions drop case archives (run_case format: a single case or a chain.txt chain) into
QUEUE/. cfdq places every case on the backend where it is expected to finish first,
brings the result back to QUEUE/results/ and cleans the remote side.

    QUEUE/*.tar.gz            waiting cases
    QUEUE/NAME.json           optional: {"priority": 0, "deadline": "2026-12-16T09:00",
                                         "backends": ["ciai_gpu", ...], "avoid": ["vast"]}
    QUEUE/running/ done/ failed/ results/
    QUEUE/state.json          running cases (resumable)       QUEUE/ledger.csv  every finished case
    QUEUE/cfdq.log

Backends (enable/disable and slots on the command line):
  ciai_gpu  university A100s via Slurm + pyxis/enroot (QoS allows 2 running jobs), free, 96 GPU-h/month
  ciai_cpu  university CPU nodes (cscc-cpu-p), 64 ranks per case, plain OpenFOAM in a .sif, free
  mbz_ada   the RTX 6000 Ada in mbz, one case at a time, only if enough GPU memory is free
  mbz_cpu   mbz Slurm, 32 ranks per case, nice 5000 (the cluster limit holds the rest back)
  fiz       the fiz lab cluster RTX 3090s (2 cards, one case each; lab2's FEM jobs count), ssh fiz from mbz; free
  vast      rented RTX 4090s through vastq.py; paid, only with --vast-budget > 0

Placement: for each waiting case (priority, then deadline, chains first) the expected finish
time on every eligible backend is now/next-free-slot + run time (cells x iterations x s/it
model). The case is submitted only if the best backend has a free slot now; otherwise it
waits for it. A paid backend is used only when no free backend meets the case's deadline.

    cfdq.py run QUEUE [--ciai-gpu 2 --ciai-cpu 0 --mbz-ada 1 --mbz-cpu 0 --vast 0 --vast-budget 0]
    cfdq.py status QUEUE          what runs where, ETA, GPU-h / $ used
    cfdq.py plan QUEUE            where each waiting case would go now (dry run, no changes)
Run `run` on mbz (it needs docker, Slurm and ssh to ciai), under nohup.
"""
import argparse, csv, datetime as dt, fcntl, json, os, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CIAI = "ivan.kravchenko@ciai.mbzuai.ac.ae"
CIAI_KEY = "~/.ssh/vast"
CIAI_DIR = "/nfs-stor/ivan.kravchenko/spuma"
CIAI_GPU_IMAGE = f"{CIAI_DIR}/spuma-gpu_cuda12.8.sqsh"
CIAI_CPU_SIF = f"{CIAI_DIR}/openfoam-2412.sif"
CIAI_CPU_BASHRC = "/usr/lib/openfoam/openfoam2412/etc/bashrc"
ADA_IMAGE = "spuma-gpu:slim-cuda12.8"
MBZ_CPU_DIR = "/scratch/users/iv/cfd/cfdq"
MBZ_BASHRC = "/usr/lib/openfoam/openfoam2606/etc/bashrc"
# run_case from this repository is put over the image's on every backend (copied at start, mounted read-only),
# so a fix in docker/run_case.sh needs no new image (e.g. the steady-forces early stop, 2026-12-17)
RUN_CASE = Path(__file__).resolve().parents[2] / "docker" / "run_case.sh"
FIZ_DIR = "/mnt/storage/lab2/iv_spuma_trial"   # rootfs/ (quai1rol/spuma-gpu:cuda12.8 unpacked), spuma.sh, q/
FIZ_SSH = ["-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/cm-fiz-cfdq", "-o", "ControlPersist=15m",
           "-o", "ServerAliveInterval=30"]
FIZ_MAX_GPU = 4                                  # our GPU jobs on fiz at most, FEM included (user, 2026-12-17)
FIZ_KEEP_FREE = 1                                # cards left free for the others by cases that do not yield (chains)
FIZ_FETCH_S = 6 * 3600                           # one background copy of a result from fiz at most
FIZ_YIELD_S = 180                                # another's job waits this long -> our newest single case yields

# s/it = a + b * Mcells (measured 2026-12-15 with sparse function objects; CPU from fit1_a6)
SPEED = {
    "ciai_gpu": (0.24, 0.044),   # A100-40GB: 3.2 M 0.38, 5.5 M 0.48
    "mbz_ada": (0.18, 0.050),    # RTX 6000 Ada: 3.2 M 0.33-0.35
    "vast": (0.17, 0.049),       # RTX 4090: 3.2 M 0.33, 5.25 M 0.43
    "mbz_cpu": (0.0, 0.90),      # 32 ranks: 3.2 M 2.86
    "ciai_cpu": (0.0, 0.50),     # 64 ranks (estimate)
    "fiz": (0.27, 0.075),        # RTX 3090 (fiz): fit1_a6 944 s vs 628 s on the Ada, so ~1.5x the Ada
}
GPU_MEM_GB = lambda mc: 1.6 * mc + 1.5          # pool needed per case on one GPU
COST_H = {"vast": 0.40}
EARLY = 0.7                                      # chains/warm starts often stop before endTime

a = None
Q = None


# ---------------------------------------------------------------- helpers
def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(Q / "cfdq.log", "a") as f:
        f.write(line + "\n")


def sh(cmd, timeout=600, check=True, inp=None):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout, input=inp)
    if check and r.returncode:
        raise RuntimeError(f"{cmd if isinstance(cmd, str) else ' '.join(cmd)[:80]}: {r.stderr.strip()[-300:]}")
    return r.stdout


def sshopts():
    return ["-i", os.path.expanduser(CIAI_KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30"]


def ciai(cmd, inp=None, timeout=300):
    return sh(["ssh"] + sshopts() + [CIAI, cmd], timeout=timeout, inp=inp)


def fizsh(cmd, inp=None, timeout=90):
    return sh(["ssh"] + FIZ_SSH + ["fiz", cmd], timeout=timeout, inp=inp)


def scp(src, dst, timeout=3600):
    sh(["scp", "-q"] + sshopts() + [src, dst], timeout=timeout)


INSPECT = {}


def inspect(case):
    """cells (M), steps, iterations from the archive (cached by name/size/mtime)."""
    st = case.stat(); key = f"{case.name}:{st.st_size}:{int(st.st_mtime)}"
    cf = Q / ".inspect.json"
    if not INSPECT and cf.exists():
        INSPECT.update(json.loads(cf.read_text()))
    if key in INSPECT:
        return INSPECT[key]
    cells, steps, end = None, 1, 2000
    with tarfile.open(case) as t:
        for m in t:
            if m.name.endswith("polyMesh/owner") and cells is None:
                head = t.extractfile(m).read(4096).decode("latin1")
                g = re.search(r"nCells:?\s*(\d+)", head)
                cells = int(g.group(1)) / 1e6 if g else None
            elif m.name.endswith("/chain.txt"):
                steps = len(t.extractfile(m).read().decode().split())
            elif m.name.endswith("system/controlDict") and m.name.count("/") <= 3:
                g = re.search(r"^endTime\s+(\d+)", t.extractfile(m).read().decode("latin1"), re.M)
                end = int(g.group(1)) if g else end
    INSPECT[key] = {"cells": cells or 3.0, "steps": steps, "iters": steps * end}
    cf.write_text(json.dumps(INSPECT))
    return INSPECT[key]


def meta(case):
    j = case.with_suffix("").with_suffix(".json")
    return json.loads(j.read_text()) if j.exists() else {}


def coeffs(result):
    try:
        with tarfile.open(result) as t:
            ms = [m for m in t.getmembers() if re.search(r"forceCoeffs/[^/]+/coefficient\.dat$", m.name)]
            ms.sort(key=lambda m: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", m.name)])
            txt = t.extractfile(ms[-1]).read().decode()
        head = [l for l in txt.splitlines() if l.startswith("#") and "Cd" in l][-1].lstrip("#").split()
        last = [l for l in txt.splitlines() if l.strip() and not l.startswith("#")][-1].split()
        return last[head.index("Cl")], last[head.index("Cd")]
    except Exception:
        return "", ""


class FetchPending(Exception):
    """A result is still being copied in the background; ask again later."""


# ---------------------------------------------------------------- backends
class Backend:
    name = ""; slots = 0; paid = False; gpu = True

    def __init__(self, slots):
        self.slots = slots

    def runtime_h(self, info):
        a_, b_ = SPEED[self.name]
        return (a_ + b_ * info["cells"]) * info["iters"] * EARLY / 3600

    def can_take(self, info):
        return True

    # submit -> handle (str); alive(handle) -> bool; collect(name, handle) -> result path or None
    def submit(self, case, name): raise NotImplementedError
    def alive(self, handle): raise NotImplementedError
    def collect(self, name, handle): raise NotImplementedError


class CiaiSlurm(Backend):
    partition = qos = ""

    def job(self, name, body, res):
        return (f"#!/bin/bash\n#SBATCH -J cfdq-{name}"[:60] + f"\n#SBATCH -p {self.partition}\n#SBATCH -q {self.qos}\n"
                f"{res}\n#SBATCH -t {a.time}\n#SBATCH -o {CIAI_DIR}/jobs/{name}.log\n"
                # pyxis keeps its container in ~/.local/share/enroot/pyxis_<JOBID>.0 whatever ENROOT_DATA_PATH says; when
                # Slurm requeues a job after a node failure the id is the same and the second start dies on «File already
                # exists». Remove a leftover one (and the half-unpacked case) before srun, and ours on exit.
                "P=$HOME/.local/share/enroot/pyxis_${SLURM_JOB_ID}.0; rm -rf $P\n"
                f"rm -rf {CIAI_DIR}/jobs/{name}\n"
                "E=/tmp/$USER/enroot.$SLURM_JOB_ID; mkdir -p $E/run $E/cache $E/data $E/tmp; trap 'rm -rf $E $P' EXIT\n"
                "export ENROOT_RUNTIME_PATH=$E/run ENROOT_CACHE_PATH=$E/cache ENROOT_DATA_PATH=$E/data "
                "ENROOT_TEMP_PATH=$E/tmp XDG_RUNTIME_DIR=$E/run\n" + body + "\n")

    def submit(self, case, name):
        ciai(f"mkdir -p {CIAI_DIR}/jobs && rm -rf {CIAI_DIR}/jobs/{name} {CIAI_DIR}/jobs/{name}_result.tar.gz")
        scp(str(case), f"{CIAI}:{CIAI_DIR}/jobs/{name}.tar.gz")
        self.upload_extra(name)
        out = ciai(f"cat > {CIAI_DIR}/jobs/{name}.sbatch && sbatch --parsable {CIAI_DIR}/jobs/{name}.sbatch",
                   inp=self.script(name))
        return out.strip().split(";")[0]

    def upload_extra(self, name):
        pass

    def alive(self, handle):
        return handle in LIVE_CIAI

    def give_back(self, name, handle):
        """The job is stuck (held after a failed launch, again and again): cancel it, clean up, return the case."""
        ciai(f"scancel {handle}; rm -rf {CIAI_DIR}/jobs/{name} {CIAI_DIR}/jobs/{name}.tar.gz {CIAI_DIR}/jobs/{name}.sbatch "
             f"{CIAI_DIR}/jobs/{name}.run_case.sh {CIAI_DIR}/jobs/{name}.log {CIAI_DIR}/jobs/{name}_result.tar.gz")
        for ext in (".tar.gz", ".json"):
            f = Q / "running" / f"{name}{ext}"
            if f.exists():
                f.rename(Q / f.name)

    def collect(self, name, handle):
        res = Q / "results" / f"{name}_result.tar.gz"
        ok = True
        try:
            scp(f"{CIAI}:{CIAI_DIR}/jobs/{name}_result.tar.gz", str(res))
            scp(f"{CIAI}:{CIAI_DIR}/jobs/{name}.log", str(Q / "results" / f"{name}.slurm.log"))
        except Exception:
            ok = False
            try:
                scp(f"{CIAI}:{CIAI_DIR}/jobs/{name}.log", str(Q / "failed" / f"{name}.slurm.log"))
            except Exception:
                pass
        ciai(f"cd {CIAI_DIR}/jobs && rm -rf {name} {name}.tar.gz {name}_result.tar.gz {name}.sbatch {name}.log {name}.run_case_cpu.sh {name}.run_case.sh")
        return res if ok else None


class CiaiGpu(CiaiSlurm):
    name, partition, qos = "ciai_gpu", "cscc-gpu-p", "cscc-gpu-qos"

    def script(self, name):
        # bash reads a script as it goes: a job runs its own copy, so a new run_case.sh cannot break it
        # (2026-12-17: a chain died at packing with «Stale file handle» after the shared file was replaced)
        return self.job(name, f"cp {CIAI_DIR}/run_case.sh {CIAI_DIR}/jobs/{name}.run_case.sh\n"
                              f"srun --container-image={CIAI_GPU_IMAGE} "
                              f"--container-mounts={CIAI_DIR}/jobs:/work/q,{CIAI_DIR}/jobs/{name}.run_case.sh:/usr/local/bin/run_case:ro "
                              f"--no-container-mount-home run_case /work/q/{name}.tar.gz {a.ciai_pool}",
                        "#SBATCH --gres=gpu:1\n#SBATCH -c 8\n#SBATCH --mem=32G")


class CiaiCpu(CiaiSlurm):
    name, partition, qos, gpu = "ciai_cpu", "cscc-cpu-p", "cscc-cpu-qos", False

    def upload_extra(self, name):
        scp(str(REPO / "docker" / "run_case_cpu.sh"), f"{CIAI}:{CIAI_DIR}/jobs/{name}.run_case_cpu.sh")

    def script(self, name):
        n = a.ciai_cpu_np
        return self.job(name, f"singularity exec --bind {CIAI_DIR}/jobs:/work/q {CIAI_CPU_SIF} env "
                              f"FOAM_BASHRC={CIAI_CPU_BASHRC} MPIRUN='mpirun -np {n} --bind-to core' "
                              f"bash /work/q/{name}.run_case_cpu.sh /work/q/{name}.tar.gz {n}",
                        f"#SBATCH -N 1\n#SBATCH -n {n}\n#SBATCH --mem=128G")


class MbzAda(Backend):
    """The mbz RTX 6000 Ada through mbz Slurm, one CFD case at a time with 12 GB of the card (gres/shard:12; user,
    2026-12-17: «Илья освободил видеокарту. Можно ставить задачки через SLURM, лучше по одной. Просить 12 Гб памяти»).
    Others keep their shards (Ilya's jupyter holds most of them; he left us 12 GB): a case is sent when 12 shards
    are free and no other process computes on the card (two runs on one card slow each other several times over).
    When another user starts computing on the card, our case yields: cancelled and put back in the queue
    (user, 2026-12-17: «Если начнет активно считать, правильно все еще уступать»)."""
    name = "mbz_ada"
    SHARDS = 12

    @staticmethod
    def other_users():
        """Who computes on the card besides this queue's own Slurm cases."""
        me = os.environ.get("USER") or str(os.getuid())
        pids = sh("nvidia-smi --query-compute-apps=pid --format=csv,noheader", check=False).split()
        mine = set(sh("for c in $(docker ps -q --filter name=^cfdq-); do docker top $c -eo pid | tail -n +2; done",
                      check=False).split())
        us = set()
        for p in pids:
            if p in mine:
                continue
            u = sh(["ps", "-o", "user=,comm=", "-p", p], check=False).split()
            if u:
                us.add(u[0] if u[0] != me else f"{me}'s {u[1] if len(u) > 1 else p}")
        return us

    @staticmethod
    def active_others():
        """Other users who really compute on the card now: a process with SM load. An idle Jupyter kernel (Ilya's, 20 h old)
        holds memory but not the card, and its memory is already counted in the Slurm shards (2026-12-18: such a kernel
        kept cfdq from ever starting a case on the Ada; user: «Если начнет активно считать, правильно все еще уступать»)."""
        me = os.environ.get("USER") or str(os.getuid()); us = set()
        for l in sh("nvidia-smi pmon -c 1 -s u", check=False).splitlines():
            f = l.split()
            if len(f) < 4 or l.startswith("#") or not f[3].isdigit() or int(f[3]) < 5:
                continue
            u = sh(["ps", "-o", "user=", "-p", f[1]], check=False).strip()
            if u and u != me and not u.startswith(me[:7]):
                us.add(u)
        return us

    def can_take(self, info):
        if GPU_MEM_GB(info["cells"]) > self.SHARDS - 1:
            return False
        try:
            out = sh("scontrol show node mbz-yulia")
            tot = int(re.search(r"CfgTRES=.*?gres/shard=(\d+)", out).group(1))
            m = re.search(r"AllocTRES=.*?gres/shard=(\d+)", out)
            free = tot - (int(m.group(1)) if m else 0)
        except Exception:
            return False
        return free >= self.SHARDS and not self.active_others() and not self.waiting_for_card()

    @staticmethod
    def waiting_for_card():
        """Jobs other than ours that wait in Slurm for the card (shards), e.g. a FEM: the Ada is worth far more
        to FEM (user, 2026-12-17: «FEM … на ADA в 20 раз быстрее чем на CPU. CFD тоже быстрее, но всего в 5 раз»)."""
        rows = sh("squeue -h -t PD -o '%j %b'", check=False).splitlines()
        return [r.split()[0] for r in rows if len(r.split()) > 1 and ("shard" in r or "gpu" in r)
                and not r.startswith("cfdq-")]

    def give_back(self, name, handle):
        """Another user computes on the card: cancel our job and return the case to the queue."""
        if handle.isdigit():
            sh(["scancel", handle], check=False)
            for _ in range(30):
                if not self.alive(handle):
                    break
                time.sleep(2)
        sh(["docker", "rm", "-f", f"cfdq-{name}"], check=False)
        w = Q / "work" / "ada"
        shutil.rmtree(w / name, ignore_errors=True)
        for f in (w / f"{name}.tar.gz", w / f"{name}_result.tar.gz", w / f"{name}.run_case", w / f"{name}.slurm.log"):
            f.unlink(missing_ok=True)
        for ext in (".tar.gz", ".json"):
            f = Q / "running" / f"{name}{ext}"
            if f.exists():
                f.rename(Q / f.name)

    def submit(self, case, name):
        w = Q / "work" / "ada"; w.mkdir(parents=True, exist_ok=True)
        shutil.copy(case, w / case.name)
        shutil.copy(RUN_CASE, w / f"{name}.run_case"); os.chmod(w / f"{name}.run_case", 0o755)
        c = f"cfdq-{name}"
        script = (f"#!/bin/bash\n#SBATCH -J cfdq-ada-{name}\n#SBATCH --gres=shard:{self.SHARDS}\n#SBATCH -c 4\n"
                  f"#SBATCH --mem=16G\n#SBATCH -t 12:00:00\n#SBATCH -o {w}/{name}.slurm.log\n"
                  f"trap 'docker rm -f {c} >/dev/null 2>&1' EXIT; trap 'exit 143' TERM INT\n"
                  f"docker rm -f {c} >/dev/null 2>&1\n"
                  f"docker run --rm --name {c} --gpus all -u {os.getuid()}:{os.getgid()} -e HOME=/tmp -v {w}:/work/q "
                  f"-v {w}/{name}.run_case:/usr/local/bin/run_case:ro {ADA_IMAGE} "
                  f"run_case /work/q/{case.name} {min(self.SHARDS - 1, int(GPU_MEM_GB(inspect(case)["cells"]) + 1))} & wait $!\n")
        return sh(["sbatch", "--parsable"], inp=script).strip().split(";")[0]

    def alive(self, handle):
        if not handle.isdigit():      # a case started by a plain docker run before the Slurm switch
            return sh(["docker", "inspect", "-f", "{{.State.Running}}", handle], check=False).strip() == "true"
        return bool(sh(["squeue", "-h", "-j", handle, "-o", "%i"], check=False).strip())

    def collect(self, name, handle):
        w = Q / "work" / "ada"
        if not handle.isdigit():
            (Q / "results" / f"{name}.ada.log").write_text(sh(["docker", "logs", handle], check=False))
            sh(["docker", "rm", "-f", handle], check=False)
        r = w / f"{name}_result.tar.gz"
        out = None
        if r.exists():
            out = Q / "results" / r.name; r.rename(out)
        lg = w / f"{name}.slurm.log"
        if lg.exists():
            lg.rename(Q / ("results" if out else "failed") / f"{name}.ada.log")
        shutil.rmtree(w / name, ignore_errors=True)
        for f in (w / f"{name}.tar.gz", w / f"{name}.run_case"):
            f.unlink(missing_ok=True)
        return out


class MbzCpu(Backend):
    name, gpu = "mbz_cpu", False

    def can_take(self, info):
        """FEM has priority on mbz CPUs (user, 2026-12-15): while FEM jobs wait in Slurm, CFD goes to GPUs.
        FEM = any job of the user that is not CFD (names cfdq-*, of-*)."""
        try:
            rows = sh("squeue -h -u $USER -t PD -o '%j'", check=False).split()
        except Exception:
            return False
        fem = [j for j in rows if not j.startswith(("cfdq-", "of-"))]
        return not fem

    def submit(self, case, name):
        w = Path(MBZ_CPU_DIR); w.mkdir(parents=True, exist_ok=True)
        shutil.copy(case, w / case.name)
        n = a.mbz_cpu_np
        out = sh(["sbatch", "--parsable", "--nice=5000", "-n", str(n), "-J", f"cfdq-{name}", "-o", f"{w}/{name}.log",
                  "--wrap", f"FOAM_BASHRC={MBZ_BASHRC} MPIRUN='mpirun --use-hwthread-cpus -np {n}' "
                            f"bash {REPO}/docker/run_case_cpu.sh {w}/{case.name} {n}"])
        return out.strip().split(";")[0]

    def alive(self, handle):
        return bool(sh(f"squeue -h -j {handle} 2>/dev/null", check=False).strip())

    def collect(self, name, handle):
        w = Path(MBZ_CPU_DIR)
        r = w / f"{name}_result.tar.gz"
        out = None
        if r.exists():
            out = Q / "results" / r.name; shutil.move(str(r), out)
        if (w / f"{name}.log").exists():
            shutil.move(str(w / f"{name}.log"), Q / ("results" if out else "failed") / f"{name}.slurm.log")
        shutil.rmtree(w / name, ignore_errors=True)
        (w / f"{name}.tar.gz").unlink(missing_ok=True)
        return out


class Fiz(Backend):
    """fiz lab cluster, 2x RTX 3090 (partition aurora), straight from mbz (ssh fiz: lab2@10.0.0.16 via ProxyJump cuda, key
    ~/.ssh/fiz). The image is unpacked on fiz (no docker/enroot there): FIZ_DIR/rootfs, run with bwrap by FIZ_DIR/spuma.sh,
    which hides the image's CUDA forward-compat libcuda (GeForce cannot use it) so the node's driver 550 runs the CUDA 12.8 build.
    User 2026-12-16: «Есть еще fiz. И там две 3090»; «Две карты. По одной задаче на каждую» (FEM jobs of lab2 count too);
    «Мусор после себя забирай … lab2 общая папка»: every file of a job is removed after the fetch."""
    name = "fiz"

    @staticmethod
    def cards():
        """(total cards, cards in use, our jobs, others' jobs waiting for a card)"""
        num = lambda g: int((re.search(r"gpu[^,( ]*?[:=](\d+)", g) or [0, 1])[1])   # gres/gpu:1, gpu:ampere:5(S:0-1)
        tot = num(fizsh("sinfo -h -p aurora -o %G").split()[0])
        used = ours = others = 0
        for l in fizsh("squeue -h -p aurora -o '%u %j %T %b'").splitlines():
            u, j, st, g = l.split(None, 3)
            mine = j.startswith(("fem-", "cfdq-", "iv-")); ours += mine
            if "gpu" not in g:
                continue
            used += num(g) if st == "RUNNING" or mine else 0
            others += st == "PENDING" and not mine
        return tot, used, ours, others

    def can_take(self, info):
        """Up to FIZ_MAX_GPU of our jobs (FEM fem-*, CFD cfdq-*/iv-*) and nobody else waiting for a card
        (user, 2026-12-17: «На fiz можно задействовать больше видеокарт, ставить меньше приоритет. Если появятся
        чужие задачи, уступить», «До четырех в сумме»). The last free card only for a single case, which yields
        (see yield_one); a chain does not yield and leaves one card free. Same counting as wings fiz_direct.py."""
        try:
            tot, used, ours, others = self.cards()
        except Exception:
            return False
        keep = FIZ_KEEP_FREE if info.get("steps", 1) > 1 else 0
        return (ours < FIZ_MAX_GPU and not others and used + 1 <= tot - keep
                and GPU_MEM_GB(info["cells"]) + 1 <= 22)

    def give_back(self, name, handle):
        fizsh(f"scancel {handle} || true")
        for _ in range(30):
            if not self.alive(handle):
                break
            time.sleep(2)
        fizsh(f"rm -rf {FIZ_DIR}/q/{name} {FIZ_DIR}/q/{name}.tar.gz {FIZ_DIR}/q/{name}_result.tar.gz "
              f"{FIZ_DIR}/q/{name}.log {FIZ_DIR}/q/{name}.sbatch")
        for ext in (".tar.gz", ".json"):
            f = Q / "running" / f"{name}{ext}"
            if f.exists():
                f.rename(Q / f.name)


    def submit(self, case, name):
        pool = int(GPU_MEM_GB(inspect(case)["cells"]) + 2)
        with open(case, "rb") as f:
            r = subprocess.run(["ssh"] + FIZ_SSH + ["fiz", f"mkdir -p {FIZ_DIR}/q && cat > {FIZ_DIR}/q/{name}.tar.gz.part && "
                                                   f"mv {FIZ_DIR}/q/{name}.tar.gz.part {FIZ_DIR}/q/{name}.tar.gz"],
                               stdin=f, capture_output=True, timeout=3600)
        if r.returncode:
            raise RuntimeError(f"upload to fiz: {r.stderr.decode()[-300:]}")
        job = (f"#!/bin/bash\n#SBATCH -J cfdq-{name}\n#SBATCH -p aurora\n#SBATCH --gres=gpu:1\n#SBATCH -c 8\n"
               f"#SBATCH --mem=32G\n#SBATCH -t {a.time}\n#SBATCH --chdir={FIZ_DIR}\n#SBATCH -o {FIZ_DIR}/q/{name}.log\n"
               f"{FIZ_DIR}/spuma.sh {name}.tar.gz {pool}\n")
        jid = fizsh(f"cat > {FIZ_DIR}/q/{name}.sbatch && sbatch --parsable {FIZ_DIR}/q/{name}.sbatch", inp=job).strip()
        return jid.split(";")[0]

    def alive(self, handle):
        return bool(fizsh(f"squeue -h -j {handle} 2>/dev/null || true").strip())

    def collect(self, name, handle):
        """The fiz link can be very slow (2026-12-17: 5-11 KB/s, a 111 MB result over two hours), so the result
        comes in a background copy (timeout FIZ_FETCH_S) and the queue goes on meanwhile: FetchPending until done."""
        res = Q / "results" / f"{name}_result.tar.gz"
        part = Path(str(res) + ".part")
        pidf = Q / "work" / f"fiz-{name}.fetch"
        if pidf.exists():
            pid = int(pidf.read_text().split()[0])
            try:
                os.kill(pid, 0)
                raise FetchPending()
            except ProcessLookupError:
                pidf.unlink()
        size = fizsh(f"stat -c %s {FIZ_DIR}/q/{name}_result.tar.gz 2>/dev/null || true").strip()
        if size and part.exists() and part.stat().st_size == int(size):
            part.rename(res)
        elif size:
            Q.joinpath("work").mkdir(exist_ok=True)
            have = part.stat().st_size if part.exists() and part.stat().st_size < int(size) else 0
            if not have:
                part.unlink(missing_ok=True)
            # resumes an interrupted copy: only the bytes not yet here
            # its own connection, not the shared ControlMaster: a slow copy must not hold up the queue's commands
            pr = subprocess.Popen(["bash", "-c", f"timeout {FIZ_FETCH_S} ssh -o BatchMode=yes -o ControlPath=none "
                                   "-o ServerAliveInterval=30" +
                                   f" fiz 'tail -c +{have + 1} {FIZ_DIR}/q/{name}_result.tar.gz' >> '{part}'"],
                                  start_new_session=True, stdin=subprocess.DEVNULL)
            pidf.write_text(f"{pr.pid} {time.time():.0f}")
            log(f"{name}: result {int(size) / 1e6:.0f} MB, copying from fiz in the background"
                + (f" from {have / 1e6:.0f} MB on" if have else ""))
            raise FetchPending()
        out = res if res.exists() else None
        (Q / "results" / f"{name}.fiz.log").write_text(fizsh(f"cat {FIZ_DIR}/q/{name}.log 2>/dev/null || true"))
        fizsh(f"rm -rf {FIZ_DIR}/q/{name} {FIZ_DIR}/q/{name}.tar.gz {FIZ_DIR}/q/{name}_result.tar.gz "
              f"{FIZ_DIR}/q/{name}.log {FIZ_DIR}/q/{name}.sbatch")
        return out


class Vast(Backend):
    """Delegates to vastq.py on QUEUE/vast/ (one machine per case, ≤ $0.5/h)."""
    name, paid = "vast", True

    def submit(self, case, name):
        v = Q / "vast"; v.mkdir(exist_ok=True)
        shutil.copy(case, v / case.name)
        if not sh(f"pgrep -f '[v]astq.py {v} ' || true").strip():
            spent = sum(float(r.get("usd") or 0) for r in ledger())
            left = a.vast_budget - spent
            subprocess.Popen(f"setsid nohup python3 -I {REPO}/tools/vast/vastq.py {v} --max-dph 0.5 "
                             f"--max-instances {self.slots} --budget {left:.2f} --case-timeout 600 "
                             f"--est-min 60 > {v}/cfdq-vast.out 2>&1 < /dev/null &", shell=True)
        return name

    def alive(self, handle):
        v = Q / "vast"
        return not ((v / "results" / f"{handle}_result.tar.gz").exists() or (v / "failed" / f"{handle}.tar.gz").exists())

    def collect(self, name, handle):
        v = Q / "vast"; r = v / "results" / f"{name}_result.tar.gz"
        for d in ("done", "failed"):
            (v / d / f"{name}.tar.gz").unlink(missing_ok=True)
        if r.exists():
            out = Q / "results" / r.name; r.rename(out); return out
        return None


LIVE_CIAI = set()
HELD_RELEASES = {}      # ciai job id -> how many times we released it after a failed launch
CIAI_OTHER = {}      # partition -> jobs of this user on ciai that cfdq did not submit (e.g. hpcq)
RUNSEEN = {}


def ledger():
    f = Q / "ledger.csv"
    return list(csv.DictReader(open(f))) if f.exists() else []


def month_hours(backend):
    m = time.strftime("%Y-%m")
    return sum(float(r["hours"] or 0) for r in ledger() if r["backend"] == backend and r["end"].startswith(m))


# ---------------------------------------------------------------- scheduling
def backends():
    B = []
    for cls, n in ((CiaiGpu, a.ciai_gpu), (CiaiCpu, a.ciai_cpu), (MbzAda, a.mbz_ada), (MbzCpu, a.mbz_cpu), (Fiz, a.fiz),
                   (Vast, a.vast)):
        if n > 0 and not (cls is Vast and a.vast_budget <= 0):
            B.append(cls(n))
    return B


def pending():
    def key(p):
        m = meta(p)
        dl = m.get("deadline") or "9999"
        return (-int(m.get("priority", 0)), dl, "chain" not in p.name, p.name)
    return sorted(Q.glob("*.tar.gz"), key=key)


def eligible(b, case):
    m = meta(case)
    if m.get("backends") and b.name not in m["backends"]:
        return False
    if b.name in m.get("avoid", []):
        return False
    a100_out = bool(a.ciai_gpu_hours) and month_hours("ciai_gpu") >= a.ciai_gpu_hours
    if b.name == "ciai_gpu" and a100_out:
        return False
    # chains go to the A100s (user, 2026-12-17: «цепочки на A100»): a chain is many hours, and on fiz
    # (3090, half the speed) or the Ada (stopped when another user comes) it may cost far more; a chain still
    # goes there when its .json names that backend, or when the A100s are off or their monthly hours used up
    if (b.name in ("fiz", "mbz_ada") and inspect(case)["steps"] > 1 and a.ciai_gpu and not a100_out
            and b.name not in m.get("backends", [])):
        return False
    return True


def plan(state, B, now):
    """[(case, backend or None, finish, info)] for the waiting cases, greedy in queue order."""
    free_at = {b.name: sorted([now] * b.slots) for b in B}
    for n, s in state.items():   # running cases occupy slots until their ETA
        if s["backend"] in free_at:
            lst = free_at[s["backend"]]
            lst[0] = max(lst[0], s["eta"]); lst.sort()
    out = []
    for case in pending():
        info = inspect(case)
        m = meta(case)
        dl = dt.datetime.fromisoformat(m["deadline"]).timestamp() if m.get("deadline") else None
        opts = [(b, free_at[b.name][0] + b.runtime_h(info) * 3600) for b in B if eligible(b, case)]
        free = min((o for o in opts if not o[0].paid), key=lambda o: o[1], default=None)
        paid = min((o for o in opts if o[0].paid), key=lambda o: o[1], default=None)
        best = free
        # a paid backend only for a deadline that no free backend meets
        if paid and dl and (free is None or free[1] > dl) and paid[1] < (free[1] if free else 1e30):
            best = paid
        if best:
            free_at[best[0].name][0] = best[1]; free_at[best[0].name].sort()
        out.append((case, best[0] if best else None, best[1] if best else None, info))
    return out


def load_state():
    f = Q / "state.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_state(st):
    (Q / "state.json").write_text(json.dumps(st, indent=1))


def finish_case(name, s, B, res):
    end = time.time()
    hours = (end - (RUNSEEN.get(s["handle"]) or s["start"])) / 3600
    usd = hours * COST_H.get(s["backend"], 0) if s["backend"] != "vast" else ""
    cl, cd = coeffs(res) if res else ("", "")
    src = Q / "running" / f"{name}.tar.gz"
    if src.exists():
        src.rename(Q / ("done" if res else "failed") / src.name)
    new = not (Q / "ledger.csv").exists()
    with open(Q / "ledger.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["case", "backend", "handle", "start", "end", "hours", "usd", "ok", "CL", "CD"])
        w.writerow([name, s["backend"], s["handle"], dt.datetime.fromtimestamp(s["start"]).isoformat(timespec="minutes"),
                    dt.datetime.fromtimestamp(end).isoformat(timespec="minutes"), f"{hours:.3f}", usd,
                    bool(res), cl, cd])
    log(f"{name}: {'done' if res else 'FAILED'} on {s['backend']} in {hours * 60:.0f} min, CL {cl} CD {cd}")


FIZ_WAIT_SEEN = [None]


def fiz_yield(state, BB):
    """Others wait for a card on fiz for FIZ_YIELD_S: our newest single case there is cancelled and goes back to the
    queue (wings fiz_direct.py first takes off its yielding FEM fem-y-*; chains never yield, their angles would be lost)."""
    b = BB.get("fiz")
    mine = [(s["start"], n, s) for n, s in state.items() if s["backend"] == "fiz"]
    if not b or not mine:
        FIZ_WAIT_SEEN[0] = None; return
    try:
        others = b.cards()[3]
    except Exception:
        return
    if not others:
        FIZ_WAIT_SEEN[0] = None; return
    FIZ_WAIT_SEEN[0] = FIZ_WAIT_SEEN[0] or time.time()
    if time.time() - FIZ_WAIT_SEEN[0] < FIZ_YIELD_S:
        return
    singles = [m for m in mine if inspect(Q / "running" / f"{m[1]}.tar.gz")["steps"] == 1
               if (Q / "running" / f"{m[1]}.tar.gz").exists()]
    if not singles:
        return
    _, name, s = max(singles)
    b.give_back(name, s["handle"])
    log(f"{name}: others wait for a card on fiz, case cancelled and put back in the queue")
    del state[name]; save_state(state)
    FIZ_WAIT_SEEN[0] = time.time()          # give the freed card a moment before the next one


def sync_run_case(B):
    """Put this repository's run_case on the clusters (see RUN_CASE), only when it changed. ciai jobs run a copy
    of it; on fiz the file in rootfs is used by running jobs, so it is replaced only while no cfdq job runs there."""
    import hashlib
    want = hashlib.md5(RUN_CASE.read_bytes()).hexdigest()
    names = {b.name for b in B}
    done = []
    if "ciai_gpu" in names:
        try:
            if ciai(f"md5sum {CIAI_DIR}/run_case.sh 2>/dev/null || true").split()[:1] != [want]:
                ciai(f"cat > {CIAI_DIR}/run_case.sh.part && chmod 755 {CIAI_DIR}/run_case.sh.part && "
                     f"mv {CIAI_DIR}/run_case.sh.part {CIAI_DIR}/run_case.sh", inp=RUN_CASE.read_text())
                done.append("ciai")
        except Exception as e:
            sys.exit(f"cannot put run_case on ciai: {e}")
    if "fiz" in names:
        f = f"{FIZ_DIR}/rootfs/usr/local/bin/run_case"
        try:
            if fizsh(f"md5sum {f}").split()[:1] != [want]:
                if any(j.startswith("cfdq-") for j in fizsh("squeue -h -u lab2 -o %j").split()):
                    log("fiz: run_case differs but cfdq jobs run there; left the old one until the next start")
                else:
                    fizsh(f"cat > {f}.part && chmod 755 {f}.part && mv {f}.part {f}", inp=RUN_CASE.read_text())
                    done.append("fiz")
        except Exception as e:
            sys.exit(f"cannot put run_case on fiz: {e}")
    log(f"run_case {want[:12]}: {'put on ' + ', '.join(done) if done else 'clusters up to date'}; Ada mounts it")


def cmd_run():
    lock = open(Q / ".cfdq.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"{Q} is already run by another cfdq")
    B = backends(); BB = {b.name: b for b in B}
    state = load_state()
    sync_run_case(B)
    log(f"start: backends {', '.join(f'{b.name}x{b.slots}' for b in B)}; {len(pending())} waiting, {len(state)} running")
    while True:
        if any(isinstance(b, CiaiSlurm) for b in B) or any(s["backend"].startswith("ciai") for s in state.values()):
            try:
                rows = [l.split("|") for l in ciai("squeue -h -u $USER -o '%i|%T|%P|%r'").splitlines() if l.strip()]
                # a job its owner holds (scontrol hold: JobHeldUser) does not take a slot
                rows = [r for r in rows if not (len(r) > 3 and r[1] == "PENDING" and r[3].startswith("JobHeld"))]
                # Slurm holds a job whose launch failed on a node («launch failed requeued held») and nobody releases
                # it: 2026-12-17 an A100 case sat 11 h that way. Ours: release it (up to 3 times), then give the case back.
                ours = {s_["handle"]: n_ for n_, s_ in state.items() if s_["backend"].startswith("ciai")}
                for r in rows:
                    if len(r) > 3 and r[1] in ("PENDING", "REQUEUE_HOLD") and "launch" in r[3].lower() and "held" in r[3].lower() and r[0] in ours:
                        n_ = ours[r[0]]; k = HELD_RELEASES.get(r[0], 0)
                        if "limit exceeded" in r[3].lower():     # state REQUEUE_HOLD: Slurm gave up, a release never starts it
                            k = 3
                        if k < 3:
                            HELD_RELEASES[r[0]] = k + 1
                            ciai(f"scontrol release {r[0]}")
                            log(f"{n_}: job {r[0]} held after a failed launch, released ({k + 1}/3)")
                        else:
                            b_ = state[n_]["backend"]
                            BB[b_].give_back(n_, r[0])
                            try:      # ciai failed to launch it: the next try goes elsewhere instead of failing the same way
                                mj = Q / f"{n_}.json"; m_ = json.loads(mj.read_text()) if mj.exists() else {}
                                if b_ not in m_.setdefault("avoid", []):
                                    m_["avoid"].append(b_)
                                mj.write_text(json.dumps(m_))
                            except Exception as e:
                                log(f"{n_}: could not mark {b_} to avoid ({e})")
                            log(f"{n_}: job {r[0]} held after a failed launch three times, cancelled and put back in the queue, {b_} avoided for it")
                            del state[n_]; save_state(state)
                rows = [r for r in rows if not (len(r) > 3 and r[1] in ("PENDING", "REQUEUE_HOLD") and "launch" in r[3].lower()
                                                and "held" in r[3].lower() and r[0] not in ours)]
                LIVE_CIAI.clear(); LIVE_CIAI.update(r[0] for r in rows)
                mine = {s["handle"] for s in state.values()}
                CIAI_OTHER.clear()
                for r in rows:
                    if r[0] not in mine and len(r) > 2:
                        CIAI_OTHER[r[2]] = CIAI_OTHER.get(r[2], 0) + 1
                for r in rows:
                    if r[1] == "RUNNING":
                        RUNSEEN.setdefault(r[0], time.time())
            except Exception as e:
                log(f"ciai squeue: {e}"); time.sleep(a.poll); continue
        fiz_yield(state, BB)
        for name, s in list(state.items()):
            b = BB.get(s["backend"]) or {"ciai_gpu": CiaiGpu, "ciai_cpu": CiaiCpu, "mbz_ada": MbzAda,
                                         "mbz_cpu": MbzCpu, "fiz": Fiz, "vast": Vast}[s["backend"]](0)
            try:
                if isinstance(b, MbzAda) and b.alive(s["handle"]):
                    others = set(b.active_others())      # other users that compute now; an idle kernel holding memory is no reason
                    others |= {f"waiting job {j}" for j in b.waiting_for_card()}  # e.g. a FEM: it gains more there
                    if others:
                        b.give_back(name, s["handle"])
                        log(f"{name}: {', '.join(sorted(others))} needs the Ada, case cancelled and put back in the queue")
                        del state[name]; save_state(state); continue
                if b.alive(s["handle"]):
                    continue
                res = b.collect(name, s["handle"])
            except FetchPending:
                continue
            except Exception as e:
                log(f"{name}: collect on {s['backend']} failed, will retry: {e}"); continue
            finish_case(name, s, B, res)
            del state[name]; save_state(state)
        now = time.time()
        busy = {b.name: sum(1 for s in state.values() if s["backend"] == b.name) for b in B}
        for b in B:      # the per-user QoS limit counts our other jobs (hpcq) too
            if isinstance(b, CiaiSlurm):
                busy[b.name] += CIAI_OTHER.get(b.partition, 0)
        for case, b, fin, info in plan(state, B, now):
            if b is None or busy[b.name] >= b.slots:
                continue
            if not b.can_take(info):
                # the best backend is blocked from outside (someone else on the card, no shards, a limit): do not wait for it,
                # take the fastest other free GPU now (user 2026-12-18: «если задача уперлась, … перекидывать на другую свободную видеокарту»)
                alt = sorted((x for x in B if x is not b and x.gpu and not x.paid and eligible(x, case) and busy[x.name] < x.slots
                              and x.can_take(info)), key=lambda x: x.runtime_h(info))
                if not alt:
                    continue
                log(f"{case.name[:-len('.tar.gz')]}: {b.name} is not available now, goes to {alt[0].name} instead")
                b = alt[0]; fin = now + b.runtime_h(info) * 3600
            if fin - b.runtime_h(info) * 3600 > now + 60:      # its best slot is not free yet: wait for it
                continue
            name = case.name[:-len(".tar.gz")]
            try:
                handle = b.submit(case, name)
            except Exception as e:
                log(f"{name}: submit to {b.name} failed: {e}"); continue
            case.rename(Q / "running" / case.name)
            m = case.with_suffix("").with_suffix(".json")
            if m.exists():
                m.rename(Q / "running" / m.name)
            state[name] = {"backend": b.name, "handle": handle, "start": now, "eta": fin,
                           "cells": info["cells"], "iters": info["iters"]}
            save_state(state); busy[b.name] += 1
            log(f"{name}: -> {b.name} ({handle}), {info['cells']:.1f} M cells x {info['iters']} it, "
                f"ETA {time.strftime('%H:%M', time.localtime(fin))}")
        if not state and not pending():
            log("queue empty"); break
        time.sleep(a.poll)


def cmd_status():
    state = load_state(); now = time.time()
    print(f"queue {Q}")
    for n, s in sorted(state.items(), key=lambda x: x[1]["eta"]):
        print(f"  RUN  {n:38s} {s['backend']:9s} {s['handle']:>12s}  since {time.strftime('%d %H:%M', time.localtime(s['start']))}"
              f"  ETA {time.strftime('%d %H:%M', time.localtime(s['eta']))}")
    for c in pending():
        print(f"  WAIT {c.name}")
    L = ledger()
    print(f"  done {sum(1 for r in L if r['ok'] == 'True')}, failed {sum(1 for r in L if r['ok'] != 'True')}")
    for b in ("ciai_gpu", "ciai_cpu", "mbz_ada", "mbz_cpu", "vast"):
        h = sum(float(r["hours"] or 0) for r in L if r["backend"] == b)
        if h:
            print(f"  {b:9s} {h:7.2f} h total, {month_hours(b):7.2f} h this month")
    usd = sum(float(r["usd"] or 0) for r in L)
    if usd:
        print(f"  paid: ${usd:.2f}")


def cmd_plan():
    B = backends()
    print(f"backends: {', '.join(f'{b.name}x{b.slots}' for b in B)}")
    for case, b, fin, info in plan(load_state(), B, time.time()):
        where = f"{b.name}, finish ~{time.strftime('%d %H:%M', time.localtime(fin))}" if b else "no eligible backend"
        print(f"  {case.name:40s} {info['cells']:4.1f} M x {info['iters']:6d} it -> {where}")


def main():
    global a, Q
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "status", "plan"])
    p.add_argument("queue")
    p.add_argument("--ciai-gpu", type=int, default=2, help="slots (QoS: 2 running jobs)")
    p.add_argument("--ciai-gpu-hours", type=float, default=90, help="stop using ciai GPUs past this many GPU-h this month")
    p.add_argument("--ciai-pool", type=int, default=30)
    p.add_argument("--ciai-cpu", type=int, default=0, help="slots; needs openfoam-2412.sif in the ciai folder")
    p.add_argument("--ciai-cpu-np", type=int, default=64)
    p.add_argument("--mbz-ada", type=int, default=1)
    p.add_argument("--mbz-cpu", type=int, default=0)
    p.add_argument("--mbz-cpu-np", type=int, default=32)
    p.add_argument("--fiz", type=int, default=0, help="slots on the fiz RTX 3090s (max 2, our FEM there counts too)")
    p.add_argument("--vast", type=int, default=0, help="machines")
    p.add_argument("--vast-budget", type=float, default=0, help="$ for this queue; 0 = never rent")
    p.add_argument("--time", default="12:00:00", help="Slurm time limit per case on ciai")
    p.add_argument("--poll", type=int, default=60)
    a = p.parse_args()
    Q = Path(a.queue).resolve()
    for d in ("running", "done", "failed", "results"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    {"run": cmd_run, "status": cmd_status, "plan": cmd_plan}[a.cmd]()


if __name__ == "__main__":
    main()
