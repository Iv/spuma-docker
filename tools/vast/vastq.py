#!/usr/bin/env python3
"""vastq - run a folder of SPUMA cases on rented vast.ai GPUs.

Each case is a <name>.tar.gz holding one directory with 0/, constant/ (mesh
included) and system/, with a GPU-ready fvSolution (see the README). vastq
rents instances within your price and budget limits and runs one case per GPU
with the quai1rol/spuma-gpu image. It copies each result back and destroys
every instance when the queue is empty, the budget is spent, or it is stopped.

    vastq.py QUEUE --dry-run                      # show offers and cost estimate
    vastq.py QUEUE --max-dph 0.45 --max-instances 2 --budget 5
    vastq.py QUEUE --cleanup                      # destroy instances left by a crash

QUEUE layout (created on first run):
    QUEUE/*.tar.gz          cases waiting
    QUEUE/running/          cases being computed
    QUEUE/done/             finished input archives
    QUEUE/failed/           cases that failed twice
    QUEUE/results/          <name>_result.tar.gz (postProcessing + logs)
    QUEUE/runs.csv          one line per finished case: host, $/h, s/it, CL, CD, cost
    QUEUE/vastq.log         log
    QUEUE/instances.json    instances currently rented (for --cleanup)

The API key is read from $VAST_API_KEY or ~/.config/vastai/vast_api_key.
Add your SSH public key to the vast.ai account before running.
Uses only the Python standard library.
"""
import argparse, csv, io, json, math, os, re, shutil, signal, subprocess, sys
import tarfile, threading, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

API = "https://console.vast.ai/api/v0"
SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
            "-o", "LogLevel=ERROR"]
IDENT = []
lock = threading.RLock()
stop_all = threading.Event()


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with lock, open(Q / "vastq.log", "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- vast.ai API
def api_key():
    k = os.environ.get("VAST_API_KEY")
    if not k:
        p = Path.home() / ".config/vastai/vast_api_key"
        if not p.exists():
            sys.exit("no API key: set VAST_API_KEY or write it to ~/.config/vastai/vast_api_key")
        k = p.read_text().strip()
    return k


def api(method, path, body=None, tries=5):
    url = path if path.startswith("http") else API + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": "Bearer " + KEY, "Content-Type": "application/json",
        "Accept": "application/json"})
    last = "rate limited"
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            txt = e.read().decode(errors="replace")[:300]
            if e.code == 429 or e.code >= 500:
                time.sleep(float(e.headers.get("Retry-After") or 3 * (i + 1)))
                continue
            raise RuntimeError(f"{method} {path}: HTTP {e.code} {txt}")
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"{method} {path}: gave up ({last})")


def search_offers(a, exclude=()):
    q = {"verified": {"eq": True}, "rentable": {"eq": True}, "rented": {"eq": False},
         "external": {"eq": False},
         "gpu_name": {"eq": a.gpu},
         "num_gpus": {"gte": a.min_gpus, "lte": a.max_gpus},
         "cuda_max_good": {"gte": a.min_cuda},
         "reliability": {"gt": a.min_rel},
         "inet_down": {"gt": a.min_inet},
         "disk_space": {"gte": a.disk},
         "direct_port_count": {"gte": 1},
         "order": [["dph_total", "asc"]],
         "type": "bid" if a.interruptible else "on-demand",
         "limit": 200}
    offers = api("POST", "/bundles/", q).get("offers", [])
    out = []
    for o in offers:
        if o.get("machine_id") in exclude:
            continue
        price = bid_price(a, o) if a.interruptible else o["dph_total"]
        if price is None or price > a.max_dph:
            continue
        if (o.get("cpu_cores_effective") or 0) < a.min_cpu_per_gpu * o["num_gpus"]:
            continue
        o["_price"] = price
        o["_per_gpu"] = price / o["num_gpus"]
        out.append(o)
    out.sort(key=lambda o: o["_per_gpu"])
    return out


def bid_price(a, o):
    b = o.get("min_bid")
    if not b:
        return None
    return round(min(b * 1.15 + 0.005, a.max_dph), 4)


def create_instance(a, o):
    body = {"image": a.image, "disk": a.disk, "runtype": "ssh_direct", "label": "vastq",
            "onstart": "touch /root/.no_auto_tmux; mkdir -p /work/q"}
    if a.interruptible:
        body["price"] = o["_price"]
    r = api("PUT", f"/asks/{o['id']}/", body)
    if not r.get("success") or "new_contract" not in r:
        raise RuntimeError(f"create failed: {r}")
    return int(r["new_contract"])


def show_instance(iid):
    r = api("GET", f"/instances/{iid}/")
    inst = r.get("instances")
    return inst[0] if isinstance(inst, list) else (inst or {})


def destroy_instance(iid):
    for i in range(5):
        try:
            api("DELETE", f"/instances/{iid}/")
            return True
        except Exception as e:
            log(f"destroy {iid}: {e}")
            time.sleep(5)
    log(f"!!! could not destroy instance {iid} - destroy it in the vast.ai console")
    return False


# ---------------------------------------------------------------- ssh helpers
def ssh(inst, cmd, timeout=120):
    r = subprocess.run(["ssh", "-p", str(inst.port), *SSH_OPTS, *IDENT, f"root@{inst.host}", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout


def scp(inst, src, dst, timeout=1800):
    r = subprocess.run(["scp", "-q", "-P", str(inst.port), *SSH_OPTS, *IDENT, src, dst],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"scp {src} -> {dst}: {r.stderr.strip()[:200]}")


# ---------------------------------------------------------------- queue
def take_case():
    with lock:
        # chains (longest) first, then single cases by name
        for p in sorted(Q.glob("*.tar.gz"), key=lambda p: ("chain" not in p.name, p.name)):
            dst = Q / "running" / p.name
            p.rename(dst)
            return dst
    return None


def pending_count():
    return len(list(Q.glob("*.tar.gz")))


def requeue(p, why, count=True):
    """Put a case back in the queue; a case failing twice (not counting host faults) goes to failed/."""
    with lock:
        n = ATTEMPTS.get(p.name, 0) + (1 if count else 0)
        ATTEMPTS[p.name] = n
        if n >= 2:
            p.rename(Q / "failed" / p.name)
            log(f"{p.name}: FAILED twice ({why})")
        else:
            p.rename(Q / p.name)
            log(f"{p.name}: requeued ({why})")


def coeffs(result_tgz):
    """Last CL, CD from postProcessing/forceCoeffs/*/coefficient.dat in the result archive."""
    try:
        with tarfile.open(result_tgz) as t:
            ms = [m for m in t.getmembers() if re.search(r"forceCoeffs/[^/]+/coefficient\.dat$", m.name)]
            if not ms:
                return "", ""
            # natural order, so that in a chain aoa_15 comes after aoa_9 (the last step is reported)
            ms.sort(key=lambda m: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", m.name)])
            txt = t.extractfile(ms[-1]).read().decode()
        head = [l for l in txt.splitlines() if l.startswith("#") and "Cd" in l][-1].lstrip("#").split()
        last = [l for l in txt.splitlines() if l.strip() and not l.startswith("#")][-1].split()
        return last[head.index("Cl")], last[head.index("Cd")]
    except Exception:
        return "", ""


# ---------------------------------------------------------------- instances
class Instance:
    def __init__(self, a, offer):
        self.a, self.offer = a, offer
        self.price = offer["_price"]
        self.gpus = offer["num_gpus"]
        self.machine = offer.get("machine_id")
        self.where = f"{offer.get('geolocation', '?')} {offer.get('cpu_name', '?')}"
        self.id = None
        self.t0 = None
        self.t1 = None
        self.host = self.port = None
        self.bad = threading.Event()
        self.busy = 0

    def cost(self):
        if not self.t0:
            return 0.0
        return self.price * ((self.t1 or time.time()) - self.t0) / 3600

    def adopt(self, iid, info, cases):
        """Take over a running instance from an earlier vastq process, with the cases running on it."""
        self.id, self.t0, self._cases = iid, time.time(), cases
        ports = info.get("ports") if isinstance(info.get("ports"), dict) else {}
        direct = (ports.get("22/tcp") or [{}])[0].get("HostPort")
        self.host, self.port = (info["public_ipaddr"], int(direct)) if direct else (info["ssh_host"], int(info["ssh_port"]))
        log(f"[{self.id}] adopted ({self.where}, ${self.price:.3f}/h), running: {', '.join(c.name for c in cases) or '-'}")
        threading.Thread(target=self.run_adopted, args=(cases,), daemon=True).start()

    def run_adopted(self, cases):
        try:
            def follow(case, gpu):
                try:
                    self.wait_case(case, gpu)
                except Exception as e:
                    if re.search(r"timed out|Connection|unreachable", str(e)):
                        self.bad.set()
                    requeue(case, f"[{self.id}] {e}", count=not self.bad.is_set())
                    return
                self.slot(gpu)            # then keep feeding this GPU from the queue
            th = [threading.Thread(target=follow, args=(c, g), daemon=True) for g, c in enumerate(cases)]
            th += [threading.Thread(target=self.slot, args=(g,), daemon=True)
                   for g in range(len(cases), self.gpus * self.a.per_gpu)]
            for t in th:
                t.start()
            for t in th:
                t.join()
        except Exception as e:
            log(f"[{self.id}] {e}")
        finally:
            self.stop()

    def start(self):
        self.id = create_instance(self.a, self.offer)
        self.t0 = time.time()
        save_instances()
        log(f"[{self.id}] rented {self.gpus}x {self.offer['gpu_name']} ${self.price:.3f}/h "
            f"({self.where}, machine {self.machine})")
        threading.Thread(target=self.run, daemon=True).start()

    def wait_ready(self):
        t_end = time.time() + self.a.boot_timeout * 60
        while time.time() < t_end and not stop_all.is_set():
            try:
                i = show_instance(self.id)
            except Exception as e:
                log(f"[{self.id}] status: {e}")
                time.sleep(20)
                continue
            st = i.get("actual_status")
            if st in ("exited", "unknown", "offline"):
                raise RuntimeError(f"status {st}: {i.get('status_msg')}")
            msg = i.get("status_msg") or ""
            if "Error response from daemon" in msg and time.time() - self.t0 > 120:
                raise RuntimeError(f"host docker error: {msg.strip()[:120]}")   # broken host, never comes up
            ports = i.get("ports") if isinstance(i.get("ports"), dict) else {}
            direct = (ports.get("22/tcp") or [{}])[0].get("HostPort")
            if st == "running" and (direct and i.get("public_ipaddr") or i.get("ssh_host")):
                if direct and i.get("public_ipaddr"):          # ssh_direct: faster than the proxy
                    self.host, self.port = i["public_ipaddr"], int(direct)
                else:
                    self.host, self.port = i["ssh_host"], int(i["ssh_port"])
                rc, out = ssh(self, "mkdir -p /work/q && touch /root/.no_auto_tmux && "
                                    "which run_case && nvidia-smi --query-gpu=name,driver_version "
                                    "--format=csv,noheader | head -1", timeout=60)
                if rc == 0 and "run_case" in out:
                    log(f"[{self.id}] ready in {(time.time() - self.t0) / 60:.1f} min: "
                        f"{out.strip().splitlines()[-1]}")
                    self.check_upload()
                    return
            time.sleep(20)
        if stop_all.is_set():
            raise RuntimeError("stopped while booting")
        raise RuntimeError(f"not ready after {self.a.boot_timeout} min (ssh {self.host}:{self.port})")

    def run(self):
        try:
            self.wait_ready()
            slots = [threading.Thread(target=self.slot, args=(g,), daemon=True)
                     for g in range(self.gpus) for _ in range(self.a.per_gpu)]
            for s in slots:
                s.start()
            for s in slots:
                s.join()
        except Exception as e:
            log(f"[{self.id}] {e}")
            BLACKLIST.add(self.machine)
        finally:
            self.stop()

    def stop(self):
        with lock:
            if self.t1:
                return
            self.t1 = time.time()
        destroy_instance(self.id)
        log(f"[{self.id}] destroyed, cost ${self.cost():.3f}")
        with lock:
            ACTIVE.remove(self)
            DONE_COST.append(self.cost())
        save_instances()

    def check_upload(self):
        """Upload 20 MB first: a host with a slow link would take half an hour per case archive."""
        if self.a.min_upload <= 0:
            return
        probe = Q / ".upload_probe"
        if not probe.exists() or probe.stat().st_size != 20 << 20:
            with open(probe, "wb") as f:
                f.write(os.urandom(20 << 20))
        t = time.time()
        try:
            scp(self, str(probe), f"root@{self.host}:/work/q/.probe", timeout=120)
            mbs = 20 / max(time.time() - t, 0.1)
        except Exception:
            mbs = 0.0
        ssh(self, "rm -f /work/q/.probe")
        log(f"[{self.id}] upload {mbs:.1f} MB/s")
        if mbs < self.a.min_upload:
            raise RuntimeError(f"upload {mbs:.1f} MB/s < {self.a.min_upload}")

    def slot(self, gpu):
        while not stop_all.is_set() and not self.bad.is_set():
            case = take_case()
            if case is None:
                return
            try:
                self.run_case(case, gpu)
            except Exception as e:
                # lost connection (scp/ssh) = the machine, not the case: drop the machine
                if re.search(r"Connection (refused|reset|closed|timed out)|timed out|No route|lost connection|"
                             r"Could not resolve|returned non-zero exit status 255", str(e)):
                    self.bad.set()
                host_fault = self.bad.is_set() or stop_all.is_set()
                requeue(case, f"[{self.id}] {e}", count=not host_fault)
                if host_fault:
                    return

    def run_case(self, case, gpu):
        name = case.name[:-len(".tar.gz")]
        r = f"/work/q/{name}"
        log(f"[{self.id}] gpu{gpu} {name}: upload")
        scp(self, str(case), f"root@{self.host}:{r}.tar.gz")
        # the whole background job must let go of ssh's stdin/stdout, or ssh waits for the solver
        rc, _ = ssh(self, f"cd /work/q && rm -rf {name} {name}_result.tar.gz && "
                          f"(CUDA_VISIBLE_DEVICES={gpu} setsid nohup run_case {r}.tar.gz {self.a.pool} "
                          f"> {name}.out 2>&1 < /dev/null &) ; echo ok")
        if rc:
            raise RuntimeError("could not start run_case")
        self.wait_case(case, gpu)

    def wait_case(self, case, gpu):
        """Follow a started run_case to its result (also used for cases on adopted machines)."""
        name = case.name[:-len(".tar.gz")]
        r = f"/work/q/{name}"
        t_start, last, checked = time.time(), None, False
        t_ok = t_start
        while True:
            time.sleep(30)
            if stop_all.is_set():
                raise RuntimeError("stopped")
            try:
                rc, out = ssh(self, f"cd /work/q; grep -c '^Time =' {name}/log.simpleFoam 2>/dev/null; "
                                    f"grep ExecutionTime {name}/log.simpleFoam 2>/dev/null | tail -1; "
                                    f"echo ==; tail -3 {name}.out; echo ==; "
                                    f"pgrep -f '[r]un_case {r}.tar.gz' >/dev/null && echo ALIVE")  # [r]: not this shell
            except subprocess.TimeoutExpired:
                rc, out = 255, ""
            if rc == 255:
                if time.time() - t_ok > 600:
                    self.bad.set()
                    BLACKLIST.add(self.machine)
                    raise RuntimeError("host unreachable for 10 min")
                continue
            t_ok = time.time()
            parts = out.split("==")
            head = parts[0].split()
            it = int(head[0]) if head and head[0].isdigit() else 0
            m = re.search(r"ExecutionTime = ([\d.]+)", parts[0])
            et = float(m.group(1)) if m else 0.0
            tail = parts[1] if len(parts) > 1 else ""
            alive = "ALIVE" in out
            if "result:" in tail:
                break
            if not alive:
                raise RuntimeError(f"run_case ended without result: {tail.strip()[-200:]}")
            if last is None and it >= 20:
                last = (it, et, time.time())
            elif last and not checked and it - last[0] >= 40:
                sit = (et - last[1]) / (it - last[0])
                checked = True
                log(f"[{self.id}] gpu{gpu} {name}: {sit:.2f} s/it")
                SPEED[name] = sit
                lim = self.a.max_sit * self.a.per_gpu      # cases sharing a GPU each run slower
                if sit > lim:
                    self.bad.set()
                    BLACKLIST.add(self.machine)
                    # run_case was started with setsid: kill its whole process group, not other cases
                    ssh(self, f"p=$(pgrep -o -f '[r]un_case {r}.tar.gz') && kill -- -$p")
                    raise RuntimeError(f"too slow: {sit:.2f} s/it > {lim}")
            if time.time() - t_start > self.a.case_timeout * 60:
                raise RuntimeError(f"timeout {self.a.case_timeout} min")
        res = Q / "results" / f"{name}_result.tar.gz"
        scp(self, f"root@{self.host}:{r}_result.tar.gz", str(res))
        ssh(self, f"rm -rf {r} {r}.tar.gz {r}_result.tar.gz")
        wall = time.time() - t_start
        cl, cd = coeffs(res)
        cost = self.price / self.gpus / self.a.per_gpu * wall / 3600
        with lock:
            case.rename(Q / "done" / case.name)
            new = not (Q / "runs.csv").exists()
            with open(Q / "runs.csv", "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["case", "instance", "gpu", "where", "usd_per_h", "s_per_it",
                                "wall_s", "CL", "CD", "usd"])
                w.writerow([name, self.id, gpu, self.where, f"{self.price:.3f}",
                            f"{SPEED.get(name, 0):.3f}", int(wall), cl, cd, f"{cost:.3f}"])
        log(f"[{self.id}] gpu{gpu} {name}: done in {wall / 60:.1f} min, CL {cl} CD {cd}, ~${cost:.3f}")


def save_instances():
    with lock:
        ids = [i.id for i in ACTIVE if i.id and not i.t1]
        (Q / "instances.json").write_text(json.dumps(ids))


SPENT_BEFORE = 0.0


def total_cost():
    with lock:
        return SPENT_BEFORE + sum(DONE_COST) + sum(i.cost() for i in ACTIVE)


def burn_rate():
    with lock:
        return sum(i.price for i in ACTIVE)


def shutdown(*_):
    if stop_all.is_set():
        return
    stop_all.set()
    log("stopping: destroying all instances")
    for i in list(ACTIVE):
        if i.id:
            threading.Thread(target=i.stop, daemon=True).start()


# ---------------------------------------------------------------- main
def main():
    global Q, KEY, ACTIVE, DONE_COST, BLACKLIST, ATTEMPTS, SPEED, IDENT, SPENT_BEFORE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("queue")
    p.add_argument("--image", default="quai1rol/spuma-gpu:latest")
    p.add_argument("--gpu", default="RTX 4090", help='vast.ai gpu_name, e.g. "RTX 3090", "A100 SXM4"')
    p.add_argument("--min-gpus", type=int, default=1)
    p.add_argument("--max-gpus", type=int, default=8)
    p.add_argument("--per-gpu", type=int, default=1, help="cases run at once on one GPU")
    p.add_argument("--pool", type=int, default=10, help="SPUMA memory pool per case, GB")
    p.add_argument("--max-dph", type=float, required=False, default=0.0,
                   help="max price of one instance, $/h (all its GPUs)")
    p.add_argument("--max-instances", type=int, default=1)
    p.add_argument("--budget", type=float, default=0.0, help="hard limit on total spend, $")
    p.add_argument("--interruptible", action="store_true", help="bid instances (cheaper, may be preempted)")
    p.add_argument("--min-cuda", type=float, default=12.9)
    p.add_argument("--min-rel", type=float, default=0.98)
    p.add_argument("--min-inet", type=float, default=500)
    p.add_argument("--min-cpu-per-gpu", type=float, default=4)
    p.add_argument("--adopt", action="store_true", help="take over the instances in QUEUE/instances.json")
    p.add_argument("--spent-before", type=float, default=0.0, help="$ already spent from --budget (e.g. by an earlier process)")
    p.add_argument("--min-upload", type=float, default=5, help="MB/s from here to the host, tested with 20 MB (0 = no test)")
    p.add_argument("--disk", type=float, default=40, help="GB")
    p.add_argument("--max-sit", type=float, default=0.6,
                   help="drop a host slower than this, s/iteration (one case on one GPU)")
    p.add_argument("--boot-timeout", type=float, default=12, help="min to wait for an instance")
    p.add_argument("--case-timeout", type=float, default=90, help="min per case")
    p.add_argument("--est-min", type=float, default=12, help="minutes per case, for --dry-run estimate")
    p.add_argument("--identity", default="~/.ssh/vast",
                   help="SSH private key registered on vast.ai (used if the file exists)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--cleanup", action="store_true")
    a = p.parse_args()
    SPENT_BEFORE = a.spent_before

    ident = Path(a.identity).expanduser()
    if ident.exists():
        IDENT = ["-i", str(ident), "-o", "IdentitiesOnly=yes"]
    Q = Path(a.queue).resolve()
    for d in ("running", "done", "failed", "results"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    KEY = api_key()
    ACTIVE, DONE_COST, BLACKLIST, ATTEMPTS, SPEED = [], [], set(), {}, {}

    if a.cleanup:
        f = Q / "instances.json"
        ids = json.loads(f.read_text()) if f.exists() else []
        for iid in ids:
            log(f"cleanup: destroying {iid}")
            destroy_instance(iid)
        f.write_text("[]")
        for p_ in (Q / "running").glob("*.tar.gz"):
            p_.rename(Q / p_.name)
        return

    if not a.adopt:   # with --adopt the cases in running/ belong to the adopted machines (see below)
        for p_ in (Q / "running").glob("*.tar.gz"):     # left over from an interrupted run
            p_.rename(Q / p_.name)
    n = pending_count()
    if a.max_dph <= 0:
        a.max_dph = 99.0 if a.dry_run else sys.exit("--max-dph is required")
    offers = search_offers(a)
    print(f"{n} cases waiting; {len(offers)} offers match "
          f"({'interruptible' if a.interruptible else 'on-demand'}, {a.gpu}, <= ${a.max_dph}/h)")
    for o in offers[:12]:
        print(f"  {o['num_gpus']}x ${o['_price']:.3f}/h (${o['_per_gpu']:.3f}/GPU/h)  "
              f"cuda {o.get('cuda_max_good')}  rel {o.get('reliability', 0):.3f}  "
              f"net {o.get('inet_down', 0):.0f}  cpu {o.get('cpu_cores_effective', 0):.0f}c "
              f"{o.get('cpu_ghz') or ''}GHz {o.get('cpu_name', '')}  {o.get('geolocation', '')}")
    if offers:
        g = offers[0]["_per_gpu"]
        print(f"estimate at the cheapest offer: {n} x {a.est_min} min x ${g:.3f}/GPU/h / {a.per_gpu} "
              f"= ${n * a.est_min / 60 * g / a.per_gpu:.2f} + startup")
    if a.dry_run:
        return
    if a.budget <= 0:
        sys.exit("--budget is required")

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    log(f"start: {n} cases, max {a.max_instances} instances <= ${a.max_dph}/h, budget ${a.budget}"
        + (f" (${a.spent_before:.2f} spent before)" if a.spent_before else ""))
    if a.adopt:
        ids = json.loads((Q / "instances.json").read_text()) if (Q / "instances.json").exists() else []
        for iid in ids:
            try:
                info = show_instance(iid)
            except Exception as e:
                log(f"[{iid}] cannot adopt: {e}"); continue
            if info.get("actual_status") != "running":
                log(f"[{iid}] not running ({info.get('actual_status')}): destroying"); destroy_instance(iid); continue
            offer = {"_price": info.get("dph_total") or 0.4, "num_gpus": info.get("num_gpus") or 1,
                     "machine_id": info.get("machine_id"), "geolocation": info.get("geolocation"),
                     "cpu_name": info.get("cpu_name"), "gpu_name": info.get("gpu_name")}
            inst = Instance(a, offer)
            ports = info.get("ports") if isinstance(info.get("ports"), dict) else {}
            direct = (ports.get("22/tcp") or [{}])[0].get("HostPort")
            inst.host, inst.port = (info["public_ipaddr"], int(direct)) if direct else (info["ssh_host"], int(info["ssh_port"]))
            rc, out = ssh(inst, "cd /work/q && ls *.tar.gz 2>/dev/null | grep -v _result.tar.gz")
            cases = [Q / "running" / f for f in out.split() if (Q / "running" / f).exists()]
            with lock:
                ACTIVE.append(inst)
            inst.adopt(iid, info, cases)
        adopted = {c.name for i in ACTIVE for c in getattr(i, "_cases", [])}
        for p_ in (Q / "running").glob("*.tar.gz"):     # in running/ but on no adopted machine: requeue
            if p_.name not in adopted:
                p_.rename(Q / p_.name)
        save_instances()
    try:
        while not stop_all.is_set():
            ctl = Q / "max_instances"           # change the machine count without a restart
            if ctl.exists():
                try:
                    a.max_instances = int(ctl.read_text().strip())
                except ValueError:
                    pass
            spent = total_cost()
            if spent >= a.budget:
                log(f"budget reached (${spent:.2f})")
                break
            with lock:
                n_act = len(ACTIVE)
                free_slots_coming = sum(i.gpus * a.per_gpu for i in ACTIVE if i.host is None)
            waiting = pending_count()
            if waiting == 0 and n_act == 0:
                log("queue empty")
                break
            # rent another instance if work is waiting that the booting ones will not absorb,
            # and the spend at the current burn rate for one more case still fits the budget
            if (waiting > free_slots_coming and n_act < a.max_instances
                    and spent + (burn_rate() + a.max_dph) * a.est_min / 60 * 2 < a.budget):
                try:
                    offs = search_offers(a, exclude=BLACKLIST | {i.machine for i in ACTIVE})
                    if offs:
                        o = offs[0]
                        inst = Instance(a, o)
                        with lock:
                            ACTIVE.append(inst)
                        try:
                            inst.start()
                        except Exception as e:
                            with lock:
                                ACTIVE.remove(inst)
                            BLACKLIST.add(o.get("machine_id"))
                            log(f"rent offer {o['id']} failed: {e}")
                    else:
                        log("no matching offer now, retrying in 2 min")
                        time.sleep(90)
                except Exception as e:
                    log(f"search failed: {e}")
            time.sleep(30)
    finally:
        shutdown()
        t_end = time.time() + 120
        while ACTIVE and time.time() < t_end:
            time.sleep(2)
        if ACTIVE:
            log(f"!!! still listed as rented: {[i.id for i in ACTIVE]} - run with --cleanup")
        n_done = len(list((Q / 'done').glob('*.tar.gz')))
        log(f"finished: {n_done} done, {pending_count()} waiting, "
            f"{len(list((Q / 'failed').glob('*.tar.gz')))} failed, total ~${total_cost():.2f}")


if __name__ == "__main__":
    main()
