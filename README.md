# spuma-docker

A Docker image of [SPUMA](https://gitlab.hpc.cineca.it/exafoam/spuma), CINECA's GPU port of OpenFOAM v2512. It is built for consumer NVIDIA cards and for renting them on services like vast.ai.

- **GPUs:** A100 (sm_80), RTX 3090 (sm_86) and RTX 4090 / RTX 6000 Ada (sm_89) are supported by default. To build for other targets, set `--build-arg GPU_ARCHS="..."`; for example `"90"` targets H100.
- **CUDA 12.9** (NVIDIA HPC SDK 26.9). The image runs on hosts with driver 575 or newer, and on older 12.x drivers through minor-version compatibility. Native code is shipped for every target, so no JIT compilation is needed.
- **Applications:** every SPUMA library, plus `simpleFoam`, `pimpleFoam`, `potentialFoam`, `decomposePar`, `reconstructPar`, `renumberMesh`, `checkMesh`, `postProcess` and `foamDictionary`.
- **SPUMA version:** pinned to commit `1ff2d45c` (2026-10-01). The image applies one small build fix, `patches/0001-nvcc-compiler-options.patch`, needed by recent nvcc.

## Get the image

```bash
docker pull quai1rol/spuma-gpu:latest      # = slim-sm80-86-89-cuda12.9 (0.7 GB; full SDK image: sm80-86-89-cuda12.9, 4.9 GB)
```

On vast.ai, use `quai1rol/spuma-gpu:latest` as the image in a template with SSH launch mode.

On an HPC cluster without Docker, use Apptainer or Singularity:

```bash
apptainer pull spuma.sif docker://quai1rol/spuma-gpu:latest
apptainer exec --nv spuma.sif run_case case.tar.gz
```

One queue over all backends (ciai A100 and CPU, mbz Ada and CPU, vast.ai): [CFDQ.md](CFDQ.md).
To run a folder of cases on a Slurm cluster with pyxis/enroot (fetch results, clean up), see [tools/hpc/hpcq.py](tools/hpc/hpcq.py).
To run a folder of cases on rented vast.ai GPUs automatically, see [VAST_AI.md](VAST_AI.md): setup, case and chain format, measured runs and lessons learned.

## Build

```bash
docker build -t spuma-gpu .
```

A full build takes 2–3 hours on 16 cores and needs about 25 GB of base images from nvcr.io. The resulting runtime image is about 5–6 GB.

## Run

```bash
docker run --gpus all -it -v $PWD:/work/cases quai1rol/spuma-gpu
cd /work/cases
run_case my_case.tar.gz          # or: run_case my_case_dir [poolGB]
```

`run_case` runs `simpleFoam` on GPU 0. By default it gives the memory pool 85 % of the free GPU memory. When the run finishes it packs `postProcessing/` and the logs into `<case>_result.tar.gz`. If the case contains an `Allpost` script, `run_case` runs it after the solver and before packing. Use it, for example, to sample surfaces from the final fields.

You can also start the solver yourself:

```bash
simpleFoam -pool fixedSizeMemoryPool -poolSize 20   # GB
```

### Case requirements

Only part of OpenFOAM runs on the GPU in SPUMA (see the SPUMA wiki). For a steady RANS case:

- **Smoothers:** the CPU-only `GaussSeidel`, `symGaussSeidel`, `DIC` and `DILU` smoothers must be replaced with `twoStageGaussSeidel`, `twoStageSymGaussSeidel` or `aDIC`. For example:

  ```
  p { solver GAMG; smoother twoStageGaussSeidel; tolerance 1e-7; relTol 0.05;
      coarsestLevelCorr { solver PCG; preconditioner aDIC; tolerance 1e-7; relTol 0.05; maxIter 15; } }
  "(U|k|omega)" { solver smoothSolver; smoother twoStageSymGaussSeidel; useLowerCSR true;
                  tolerance 1e-8; relTol 0.1; nSweeps 1; }
  ```
- **Supported features:** `kOmegaSST`, the usual wall functions, `freestream*`, `inletOutlet`, `symmetry`, `cyclic`, linearUpwind and limited/corrected schemes all run on the GPU.
- **Function objects:** `forceCoeffs`, `forces`, `yPlus`, `wallShearStress` and `surfaces` run on the CPU side and work.

### Run function objects sparsely

Function objects run on the host. SPUMA keeps fields in unified memory, so a function object that runs on every SIMPLE iteration pulls data from the device every time. On a 3 M-cell case with `forceCoeffs`, `forces`, `yPlus` and `wallShearStress` all running every iteration, the GPU sat at 0–18 % load. The host thread was at 100 %, and a run took 1.3–1.9 s/it.

Run them less often instead:

```
forceCoeffs { ... executeControl timeStep; executeInterval 20; writeControl timeStep; writeInterval 20; }
yPlus       { ... executeControl writeTime; writeControl writeTime; }
```

Note that `writeControl writeTime` alone still executes the function object on every step. With this change the GPU stays near 99 % load. Two cases on one card then run at about 1.5 s/it each.

`-poolSize` needs headroom over the case size. For example, 3 GB failed on 3 M cells with "No large enough block in memory in pool", and 6 GB was enough.

## Measured

The test case was a steady incompressible RANS run (`kOmegaSST`, `simpleFoam`) of a paraglider wing cell: 3.2 M cells, converged by `residualControl`.

| | CPU, OpenFOAM v2606, 32 cores | GPU, SPUMA, RTX 6000 Ada (AD102) |
|---|---|---|
| Iterations | 1980 | 1930 |
| Wall time | 5511 s | 1479 s |
| CL / CD | 0.394792 / 0.0167672 | 0.394794 / 0.0167672 |
| GPU memory | | 4.3 GB peak (≈1.35 GB per million cells) |

The GPU run in the table had `forceCoeffs` and `forces` running on every iteration. The same case from this image, with function objects run sparsely as described above, took **671 s for 1930 iterations (0.35 s/it)**. That is 8.2× faster than the 32-core CPU run, with the same CL/CD to 4–5 digits. The difference comes from the last forceCoeffs sample being taken at iteration 1920.

- **RTX 4090:** uses the same AD102 chip with similar memory bandwidth, so it should run at about the same speed.
- **RTX 3090:** has about half the FP64 throughput, so expect it to be somewhat slower.
- **24 GB cards:** these fit cases of roughly 15 M cells.

The 3090 and 4090 figures are estimates, not measurements.

The image was checked on the RTX 6000 Ada. At iteration 100 of the same case, all force coefficients matched the native SPUMA build bit for bit.

## License

GPL-3.0, the same as SPUMA and OpenFOAM. OpenFOAM® is a registered trademark of OpenCFD Ltd. This project is not affiliated with OpenCFD, CINECA or NVIDIA.
