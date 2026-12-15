# Running SPUMA on vast.ai (vastq)

The queue script is [tools/vast/vastq.py](tools/vast/vastq.py); run it as `tools/vast/vastq.py QUEUE …`.

`vastq.py` takes a folder of cases (`*.tar.gz`) and runs them on rented vast.ai GPUs. Each GPU computes one case at a time, using the `quai1rol/spuma-gpu` image.

What it does:
- **Renting.** It rents the cheapest matching instances. They stay within a $/h limit, an instance-count limit and a total budget.
- **Slow hosts.** Each case's speed is measured early in the run. Hosts slower than `--max-sit` s/iteration are dropped and blacklisted, and their cases go back to the queue.
- **Retries.** A case that fails twice on its own goes to `failed/`. Host faults do not count as failures.
- **Results.** Each result archive is copied back to `results/`. `runs.csv` logs the host, $/h, s/it, CL, CD and cost of every case.
- **Shutdown.** Every instance is destroyed when the queue is empty, when the budget is spent, or on Ctrl-C or SIGTERM. Destroyed instances cost nothing; stopped ones would still bill for storage.
- **Dependencies.** Only the Python standard library, `ssh` and `scp`.

## Setup (once)

1. Create an API key at https://cloud.vast.ai/manage-keys/ and store it on the machine that runs the queue:

   ```bash
   mkdir -p ~/.config/vastai && (umask 077; cat > ~/.config/vastai/vast_api_key)   # paste, Enter, Ctrl-D
   ```

2. Create a passphrase-less key for the queue, `ssh-keygen -t ed25519 -N "" -f ~/.ssh/vast`, and add `~/.ssh/vast.pub` to the vast.ai account on the same page. vastq uses it by default (`--identity`). Keys added later do not reach running instances.

## Use

```bash
tools/vast/vastq.py QUEUE --dry-run                         # matching offers and a cost estimate
tools/vast/vastq.py QUEUE --max-dph 0.45 --max-instances 2 --budget 5
tools/vast/vastq.py QUEUE --gpu "RTX 4090" --min-gpus 4 --max-dph 2.0 --budget 20   # multi-GPU hosts
tools/vast/vastq.py QUEUE --interruptible --max-dph 0.3 --budget 5                  # bid instances
tools/vast/vastq.py QUEUE --cleanup                         # destroy instances left by a crash
```

Run it under `nohup` or `tmux`. If the queue process dies, `--cleanup` destroys the instances listed in `QUEUE/instances.json`, so nothing keeps billing.

## Tips

- **Host CPU.** SPUMA's host thread can be the bottleneck. `--min-cpu-per-gpu` and the speed check filter out weak host CPUs.
- **Function objects.** Run them sparsely in the cases (see [README.md](README.md)). Otherwise the GPU waits on the host and every case costs about twice as much.
- **Two cases per card.** `--per-gpu 2` runs two cases on each card. It only pays off when one case leaves the GPU partly idle. With sparse function objects one case already keeps a 4090 at ~99 %: two 5 M-cell cases on one 4090 ran at 1.21 and 1.65 s/it, about 20 % less total throughput than one at a time.
- **Interruptible instances.** These are roughly half price. A preempted host stops answering SSH, and after 10 minutes its cases are requeued.
- **Unverified API details.** The vast.ai API fields used here are taken from its docs. `inet_down` units and some filter names are not fully pinned down there, so check `--dry-run` output before the first real run.

## Case format

`run_case` (in the image) takes either a single case or a chain.

- **Single case:** one top folder with `0/`, `constant/` (with `polyMesh`), `system/` and an optional `Allpost` script (run after the solver, e.g. `simpleFoam -postProcess -latestTime -dict system/sampleWingRaw`).
- **Chain** (angle-of-attack continuation on one GPU): one top folder with
  - `chain.txt`: step folders in run order, e.g. `aoa_9 aoa_10 aoa_11 aoa_12`;
  - `mesh/constant/polyMesh`: the mesh, stored once and linked into every step;
  - `aoa_X/{0,constant,system}[,Allpost]`: ordinary cases without `polyMesh`.

  The first step starts from its own `0/`. Each next step copies the previous step's last-time fields (only those its `0/` has) and resets U `farfield` `freestreamValue`/`value` from its own `0/U`.

For every case: a GPU `fvSolution` (twoStage(Sym)GaussSeidel smoothers), sparse function objects, `writeInterval` = `endTime`, no `processor*` folders. Write archives as `NAME.tar.gz.part` and `mv` them when complete. Chains are started before single cases.

## Measured (2026-12-15, RTX 4090, image `latest` = slim 0.7 GB)

| Case | Cells | s/it | Time | Cost |
|---|---|---|---|---|
| test cell fit1_a6, 1930 it | 3.2 M | 0.33 | 11 min | $0.07 |
| Turbo v2f chain 9→15 (7 angles) | 2.9 M | 0.28 | 55 min | $0.28 |
| Turbo v2f single 4° | 2.9 M | 0.28 | 9 min | $0.05 |
| Basic 3 chain 9→12 | 5.25 M | 0.43 | | |

4090s cost $0.31–0.40/h. Converged-start chain steps often stop early by `residualControl` (2.5–3.7 min instead of 9.5).

## Lessons

- **Image size decides start-up.** The 15 GB SDK-based image took 10–20 min to pull and unpack, and two hosts never came up within 20 min. The slim image (0.7 GB compressed) is ready in 1–5 min. Keep `latest` slim.
- **Boot timeout.** 12 min is enough for the slim image. Hosts whose Docker fails at once ("Error response from daemon") are dropped after 2 min.
- **CPU target.** nvc++ defaults to `-tp=native`. A build on an AVX-512 machine crashes with "Illegal instruction" on most hosts, so the image is built with `-tp=haswell`.
- **sshd.** vast.ai SSH launch mode replaces the entrypoint and needs `openssh-server` in the image. Direct SSH (`runtype ssh_direct`) is faster than the proxy.
- **Background start over SSH** needs `(setsid nohup cmd > log 2>&1 < /dev/null &)`, or ssh waits for the solver to end.
- **Host faults.** A host can lose its network in the middle of the queue. A lost connection marks the machine bad and requeues its cases without counting them as failures.
- **Slow links.** One host took 30 min to receive a 0.5 GB case archive. vastq now uploads 20 MB right after boot and drops hosts below `--min-upload` (5 MB/s).
- **Machines are reused.** A machine that works takes the next case from the queue until the queue is empty; replacements are rented only for dropped machines.
- **One machine, one case at a time** is the cheapest per result. Every failed start costs $0.05–0.15 and 5–20 min.
- **CUDA version vs driver.** The `.cu` kernels must be built with the pinned CUDA. The SDK's `compilers/bin/nvcc` wrapper picks the newest CUDA in the SDK (13.x), whose cubins need driver 580+; it worked on vast.ai (drivers 580–620) and failed on a cluster with driver 570 ("device kernel image is invalid"). The Dockerfile puts `cuda/${CUDA}/bin` first and checks the toolkit release.
