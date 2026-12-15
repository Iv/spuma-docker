# SPUMA environment, AMD ROCm build (sourced by login shells and run_case)
export PATH=/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export FOAM_SIGFPE=false have_hip=true
export HSA_XNACK=${HSA_XNACK:-1}   # SPUMA uses unified (managed) memory
. /opt/spuma/etc/bashrc WM_COMPILER=Amdclang WM_MPLIB=SYSTEMOPENMPI 2>/dev/null
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
