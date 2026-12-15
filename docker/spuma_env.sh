# SPUMA environment (sourced by login and interactive shells)
for N in /opt/nvidia/hpc_sdk/Linux_x86_64/*; do :; done
for C in $N/cuda/1*; do :; done
# Ubuntu OpenMPI is used: keep the SDK's HPC-X libs off the path
export LD_LIBRARY_PATH=$N/compilers/lib:$C/lib64:$N/math_libs/$(basename $C)/lib64
export PATH=$(echo "$PATH" | tr : '\n' | grep -v hpc_sdk | paste -sd:)
export FOAM_SIGFPE=false have_cuda=true
. /opt/spuma/etc/bashrc WM_COMPILER=Nvidia WM_MPLIB=SYSTEMOPENMPI 2>/dev/null
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
# etc/bashrc may add the SDK's HPC-X MPI; Pstream is built against Ubuntu OpenMPI
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr : '\n' | grep -v hpcx | paste -sd:)
