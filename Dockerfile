# SPUMA (GPU port of OpenFOAM v2512, CINECA) for consumer GPUs:
# A100 (sm_80), RTX 3090 (sm_86) and RTX 4090 / RTX 6000 Ada (sm_89) by default.
#
# Built against CUDA 12.9, so it runs on hosts with NVIDIA driver >= 575
# (and on older 12.x drivers through CUDA minor-version compatibility;
# no PTX JIT is needed because native SASS is shipped for every target).
#
#   docker build -t spuma-gpu .
#   docker build --build-arg GPU_ARCHS="89" -t spuma-gpu .   # one arch, faster build
ARG NVHPC=26.9
ARG CUDA=12.9
# 26.x ships devel images only as cuda_multi; older SDKs pin one CUDA, e.g.
#   --build-arg NVHPC=25.3 --build-arg CUDA=12.8 --build-arg DEVEL=cuda12.8
# (CUDA 12.8 runs natively on driver 570, e.g. clusters with A100 and no newer driver)
ARG DEVEL=cuda_multi

FROM nvcr.io/nvidia/nvhpc:${NVHPC}-devel-${DEVEL}-ubuntu24.04 AS build
ARG NVHPC
ARG CUDA
ARG JOBS=16
ARG GPU_ARCHS="80 86 89"
# Host CPU target for nvc/nvc++. Their default is the build machine's CPU, so a
# build on an AVX-512 host crashes with "Illegal instruction" on AVX2-only hosts.
ARG CPU_TARGET=haswell
ARG SPUMA_REPO=https://gitlab.hpc.cineca.it/exafoam/spuma.git
ARG SPUMA_COMMIT=1ff2d45c002b7afb599b9dd8c4c6874666242349

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git ca-certificates patch flex libfl-dev bison m4 make zlib1g-dev libopenmpi-dev openmpi-bin \
 && rm -rf /var/lib/apt/lists/*

ENV N=/opt/nvidia/hpc_sdk/Linux_x86_64/${NVHPC}
# Use Ubuntu's OpenMPI (SYSTEMOPENMPI), not the HPC-X bundled with the SDK
# cuda/${CUDA}/bin FIRST: compilers/bin also has an nvcc wrapper, and it picks the
# newest CUDA in the SDK (13.x), whose cubins need driver >= 580
ENV PATH=${N}/cuda/${CUDA}/bin:${N}/compilers/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    CUDA_HOME=${N}/cuda/${CUDA} \
    LD_LIBRARY_PATH=${N}/compilers/lib:${N}/cuda/${CUDA}/lib64 \
    LIBRARY_PATH=${N}/cuda/${CUDA}/lib64 \
    have_cuda=true FOAM_SIGFPE=false

RUN git init -q /opt/spuma && cd /opt/spuma \
 && git remote add origin ${SPUMA_REPO} \
 && git fetch -q --depth 1 origin ${SPUMA_COMMIT} && git checkout -q FETCH_HEAD \
 && rm -rf .git

COPY patches /tmp/patches
SHELL ["/bin/bash", "-c"]
# Fat binaries for every arch in GPU_ARCHS, for both nvcc (.cu) and nvc++ (-cuda)
RUN nvcc --version | grep "release ${CUDA}," \
 && cd /opt/spuma && for p in /tmp/patches/*.patch; do patch -p1 < $p; done \
 && gen=$(for a in ${GPU_ARCHS}; do printf -- '-gencode=arch=compute_%s,code=sm_%s ' $a $a; done) \
 && cc=$(for a in ${GPU_ARCHS}; do printf 'cc%s,' $a; done) \
 && sed -i "s/-arch=sm_\$(NVARCH)/${gen}/" wmake/rules/General/cuda \
 && sed -i "s/-gpu=cc\$(NVARCH)/-gpu=${cc}cuda${CUDA}/" wmake/rules/General/Nvidia/c++ \
 && sed -i "s/^\(c++ARCH *:= -m64\)\$/\1 -tp=${CPU_TARGET}/" wmake/rules/linux64Nvidia/c++ \
 && sed -i "s/^\(cARCH *:= -m64\)\$/\1 -tp=${CPU_TARGET}/" wmake/rules/linux64Nvidia/c \
 && grep -n "tp=" wmake/rules/linux64Nvidia/c++ wmake/rules/linux64Nvidia/c \
 && grep -n gencode wmake/rules/General/cuda && grep -n "gpu=cc" wmake/rules/General/Nvidia/c++

# Libraries, then only the applications a steady RANS run needs
RUN cd /opt/spuma && source etc/bashrc WM_COMPILER=Nvidia WM_MPLIB=SYSTEMOPENMPI \
 && export WM_NCOMPPROCS=${JOBS} \
 && wmake/src/Allmake \
 && { src/Allwmake -j ${JOBS} -s -l || true; } \
 && for l in OpenFOAM finiteVolume meshTools sampling fvOptions forces \
             turbulenceModels incompressibleTurbulenceModels incompressibleTransportModels; do \
        test -f platforms/linux64NvidiaDPInt32Opt/lib/lib$l.so \
          || { echo "MISSING lib$l"; grep -B3 -A3 -iE "error" log.* | head -80; exit 1; }; done \
 && for a in solvers/incompressible/simpleFoam solvers/incompressible/pimpleFoam \
             solvers/basic/potentialFoam \
             utilities/parallelProcessing/decomposePar utilities/parallelProcessing/reconstructPar \
             utilities/mesh/manipulation/renumberMesh utilities/mesh/manipulation/checkMesh \
             utilities/postProcessing/postProcess utilities/miscellaneous/foamDictionary; do \
        wmake -j ${JOBS} -s applications/$a > /tmp/wmake.log 2>&1 \
          || { tail -40 /tmp/wmake.log; exit 1; }; done \
 && ls platforms/linux64NvidiaDPInt32Opt/bin \
 && { ! strings -a platforms/linux64NvidiaDPInt32Opt/lib/libOpenFOAM.so | grep "Cuda compilation tools" | grep -v "release ${CUDA},"; } \
 && rm -rf build src applications tutorials doc

FROM nvcr.io/nvidia/nvhpc:${NVHPC}-runtime-cuda${CUDA}-ubuntu24.04
ARG NVHPC
ARG CUDA
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      openmpi-bin libopenmpi3t64 zlib1g openssh-client openssh-server rsync ca-certificates less vim-tiny pigz \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /run/sshd /root/.ssh && chmod 700 /root/.ssh   # vast.ai SSH launch mode needs a working sshd
COPY --from=build /opt/spuma /opt/spuma
COPY docker/spuma_env.sh /etc/profile.d/spuma.sh
COPY docker/run_case.sh /usr/local/bin/run_case
RUN chmod +x /usr/local/bin/run_case \
 && echo '. /etc/profile.d/spuma.sh' >> /etc/bash.bashrc \
 && bash -c '. /etc/profile.d/spuma.sh && which simpleFoam && ! ldd $(which simpleFoam) | grep "not found"'
RUN mkdir -p /work && chmod 1777 /work
WORKDIR /work
CMD ["bash"]
