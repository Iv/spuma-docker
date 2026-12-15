# SPUMA environment, slim image (NVHPC runtime libraries in /opt/nvrt/lib)
export LD_LIBRARY_PATH=/opt/nvrt/lib
# Host driver older than CUDA 12.9 needs (575)? Use the forward-compat libcuda
# (works on data-center GPUs such as A100/H100, not on GeForce).
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0 2>/dev/null | cut -d. -f1)
if [ -n "$drv" ] && [ "$drv" -lt 575 ] 2>/dev/null; then export LD_LIBRARY_PATH=/opt/nvrt/compat:$LD_LIBRARY_PATH; fi
export FOAM_SIGFPE=false have_cuda=true
. /opt/spuma/etc/bashrc WM_COMPILER=Nvidia WM_MPLIB=SYSTEMOPENMPI 2>/dev/null
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
