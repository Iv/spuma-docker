# vastq: a SPUMA case queue on vast.ai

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
./vastq.py QUEUE --dry-run                         # matching offers and a cost estimate
./vastq.py QUEUE --max-dph 0.45 --max-instances 2 --budget 5
./vastq.py QUEUE --gpu "RTX 4090" --min-gpus 4 --max-dph 2.0 --budget 20   # multi-GPU hosts
./vastq.py QUEUE --interruptible --max-dph 0.3 --budget 5                  # bid instances
./vastq.py QUEUE --cleanup                         # destroy instances left by a crash
```

Run it under `nohup` or `tmux`. If the queue process dies, `--cleanup` destroys the instances listed in `QUEUE/instances.json`, so nothing keeps billing.

## Tips

- **Host CPU.** SPUMA's host thread can be the bottleneck. `--min-cpu-per-gpu` and the speed check filter out weak host CPUs.
- **Function objects.** Run them sparsely in the cases (see the main README). Otherwise the GPU waits on the host and every case costs about twice as much.
- **Two cases per card.** `--per-gpu 2` runs two cases on each card. It only pays off when one case leaves the GPU partly idle.
- **Interruptible instances.** These are roughly half price. A preempted host stops answering SSH, and after 10 minutes its cases are requeued.
- **Unverified API details.** The vast.ai API fields used here are taken from its docs. `inet_down` units and some filter names are not fully pinned down there, so check `--dry-run` output before the first real run.
