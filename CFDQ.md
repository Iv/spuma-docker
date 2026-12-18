# cfdq: one queue of CFD cases over all backends

`tools/cfdq/cfdq.py` takes one folder of case archives and sends each case to the backend where it is expected to finish first. It brings every result back to `QUEUE/results/` and cleans up the remote side.

Run it on mbz: it needs docker, Slurm and ssh to ciai. Start it under nohup:

```bash
python3 -I tools/cfdq/cfdq.py plan   QUEUE                  # where each waiting case would go now (no changes)
python3 -I tools/cfdq/cfdq.py run    QUEUE [backend options] # the scheduler loop; exits when the queue is empty
python3 -I tools/cfdq/cfdq.py status QUEUE                  # what runs where, ETA, hours and $ used
```

## Queue

The queue folder holds:

| Path | What |
|---|---|
| `*.tar.gz` | Waiting cases, in `run_case` format: a single case, or a chain with `chain.txt` + `mesh/` + `aoa_X/` (see VAST_AI.md). Write as `.part`, then `mv`. |
| `NAME.json` | Optional per-case settings, e.g. `{"priority": 1, "deadline": "2026-12-16T09:00", "backends": ["ciai_gpu"], "avoid": ["mbz_cpu"]}`. |
| `running/`, `done/`, `failed/` | Archives by state. |
| `results/` | `<name>_result.tar.gz` (postProcessing + logs) plus the job log. |
| `state.json` | Running cases, so a restarted cfdq picks them up again. |
| `ledger.csv` | Every finished case: backend, start, end, hours, $, CL/CD of the last step. |
| `cfdq.log` | The log. |

A lock file stops two cfdq instances from running on the same queue.

## Backends

| Name | What | Slots (option) | Cost |
|---|---|---|---|
| `ciai_gpu` | University A100-40GB, Slurm `cscc-gpu-p` + pyxis, image `spuma-gpu_cuda12.8.sqsh` | `--ciai-gpu 2`. The QoS allows 2 running jobs per user, other jobs (hpcq) included. | Free, 96 GPU-h a month (`--ciai-gpu-hours 90`) |
| `ciai_cpu` | University CPU nodes, `cscc-cpu-p`, 64 ranks, plain OpenFOAM 2412 in `openfoam-2412.sif` | `--ciai-cpu 0` (off). Copy the .sif from mbz `/scratch/users/iv/openfoam/` into the ciai folder first. | Free |
| `mbz_ada` | mbz RTX 6000 Ada, one case at a time; only if enough GPU memory is free | `--mbz-ada 1` | Free |
| `mbz_cpu` | mbz Slurm, 32 ranks, nice 5000. No new CFD while any FEM job waits in Slurm (FEM first; CFD goes to the GPUs) | `--mbz-cpu 0` (off) | Free; shares the cluster with FEM |
| `fiz` | Lab cluster fiz, 2× RTX 3090 (aurora), `ssh fiz` from mbz; image unpacked in `/mnt/storage/lab2/iv_spuma_trial` (bwrap `spuma.sh`); counts lab2 FEM jobs, cleans up | `--fiz 0` (off) | Free |
| `vast` | Rented RTX 4090s through `vastq.py` (≤ $0.5/h each) | `--vast 0 --vast-budget 0` (off) | Paid |

- **CPU backends** run `docker/run_case_cpu.sh`: same archive format, decomposePar/reconstructPar. They use `system/fvSolution.cpu` if the case has one. Otherwise they convert the GPU fvSolution: twoStage(Sym)GaussSeidel → (sym)GaussSeidel, aDIC → DIC, `useLowerCSR` dropped.
- **Cleanup on ciai.** The admins asked us not to leave data there. Case, archive, result, job script and log are deleted after every case; only the container images stay. Jobs also remove their enroot scratch in node `/tmp`.

## Placement

Cases are taken by priority, then deadline, chains first.

1. **Run time.** For each eligible backend: cells × iterations × s/it × 0.7. The s/it come from the model below. The 0.7 is because chains and warm starts often converge before `endTime`.
2. **Finish time.** Run time plus the time the backend's next slot frees up.
3. **Choice.** The case goes to the earliest free finish. It is submitted only when that backend has a free slot now; otherwise it waits for that slot.
4. **Paid backend.** `vast` is used only when the case has a deadline that no free backend meets.

s/it = a + b × million cells, measured 2026-12-15 with sparse function objects:

| Backend | a | b | Measured |
|---|---|---|---|
| A100 | 0.24 | 0.044 | 3.2 M: 0.38; 5.5 M: 0.48 |
| RTX 4090 | 0.17 | 0.049 | 3.2 M: 0.33; 5.25 M: 0.43 |
| RTX 6000 Ada | 0.18 | 0.050 | 3.2 M: 0.33–0.35 |
| mbz, 32 ranks | — | 0.90 | 3.2 M: 2.86 |
| ciai, 64 ranks | — | 0.50 | estimate |

Correct the table (`SPEED` in cfdq.py) as new measurements come in.

## Lessons behind the defaults

- **One case per GPU.** Two cases on one card were 20 % (4090) to 2.5× (Ada) slower in total than one at a time.
- **CUDA version.** The CUDA 12.9 and 12.8 images run equally fast (Ada: 628 s vs 630 s on the same case). The 12.8 image runs on drivers ≥ 570.
- **Held jobs on ciai.** Slurm holds a job whose launch failed on a node («launch failed requeued held») and never starts it again by itself: on 2026-12-17 an A100 case sat 11 h that way while cfdq thought it was running. cfdq now sees such a job of its own, runs `scontrol release` (up to 3 times), and then cancels it and puts the case back in the queue. Held jobs of other sessions (FEM) are left alone and do not count as running.
- **No `sacct` on ciai.** GPU time is taken from squeue, from the first time a job is seen RUNNING.

## femq: FEM runs in a queue too (2026-12-18)

`tools/femq/femq.py` (running on mbz, dir `/scratch/users/iv/gpu/femq/`) queues FEM runs (membrane_dr on a GPU) like cfdq does CFD. Drop a spec, `.part` then `mv`:

```json
{"model": "basic3_b30f_kA", "tag": "wr20", "priority": 1, "prefer": ["ada", "ciai", "fiz"],
 "args": ["--iters", "1500000", "--log-every", "25000", "--tol-n", "0.001", "--method", "fire", "--dt-max", "0.5",
          "--kc", "0.20", "--rod-factor", "1.0", "--rod-tip", "0.05", "0.5", "--rod-taper", "0.05",
          "--Et", "40000", "--Gt", "1600", "--Gt-rib", "5000", "--start", "build/fem/basic3_b30f_kA/start.npz"]}
```

`model` is a folder under `~/asa/python/wings/build/fem` (model.npz, loads.npz, ...), `args` are the membrane_dr options without `--engine` and `--tag`. The result lands where it always does: `build/fem/<model>/dr_<tag>/result.npz`, log `fire_<tag>.log`. femq takes the first free backend: **ada** (Slurm gres/shard:12, only when 12 shards are free and nobody waits for the card), **ciai** (A100 through hpc_fem.py, fewer than 2 jobs of ours there), **fiz** (RTX 3090 through fiz_direct.py, fewer than 3 jobs of ours and one card of five free). A run that ends without a result is started again twice, then the spec goes to `failed/` and a line to `watch/ALERTS.txt`. Done specs are in `done/`, the log in `femq.log`. The cron watcher keeps femq alive. Quick one-off runs by hand through Slurm stay fine («Оперативные подгоны все равно будем делать так»).

### femq: a run that must go on until the shape stops moving ("converge")

A start from the design shape needs 10-20 M iterations, not a fixed 6 M (user 2026-12-18: «считать до остановки формы»). Add
`"converge": {"growth_mm_per_M": 0.3, "cap_iters": 25000000}` to the spec: when a chunk (`--iters`) is done, femq reads `max move` from
`fire_<tag>.log`; if it grew by more than 0.3 mm over the last 1 M iterations (and the cap is not reached) it queues the next chunk from
the own result (`dr_<tag>/result.npz` → tag `<tag>c1`, `c2`, ...; launchers resume by tag, so a chunk needs a new tag) and copies every
chunk result to `dr_<final tag>/result.npz`. Each chunk's max move and growth go to `femq.log`; old logs stay as `fire_<tag>*.log`.
