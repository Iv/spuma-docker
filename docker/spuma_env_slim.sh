# SPUMA environment, slim image (NVHPC runtime libraries in /opt/nvrt/lib)
export LD_LIBRARY_PATH=/opt/nvrt/lib
# Host driver older than the toolkit needs (/opt/nvrt/min_driver)? Use the forward-compat libcuda
# (works on data-center GPUs such as A100/H100, not on GeForce).
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0 2>/dev/null | cut -d. -f1)
need=$(cat /opt/nvrt/min_driver 2>/dev/null || echo 575)
if [ -n "$drv" ] && [ "$drv" -lt "$need" ] 2>/dev/null && ls /opt/nvrt/compat/libcuda.so.1 >/dev/null 2>&1; then
  export LD_LIBRARY_PATH=/opt/nvrt/compat:$LD_LIBRARY_PATH; fi
export FOAM_SIGFPE=false have_cuda=true
. /opt/spuma/etc/bashrc WM_COMPILER=Nvidia WM_MPLIB=SYSTEMOPENMPI 2>/dev/null
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
