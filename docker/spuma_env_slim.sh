# SPUMA environment, slim image (NVHPC runtime libraries in /opt/nvrt/lib)
export LD_LIBRARY_PATH=/opt/nvrt/lib
export FOAM_SIGFPE=false have_cuda=true
. /opt/spuma/etc/bashrc WM_COMPILER=Nvidia WM_MPLIB=SYSTEMOPENMPI 2>/dev/null
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
