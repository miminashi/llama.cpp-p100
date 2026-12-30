#!/bin/bash
# w14.sh: growth of the host memory: final build, without MTP, without the flat allreduce, without CUDA graphs, and upstream
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w14; export WAITN=900 PRE="taskset -c 0-9,11-19"; N="-sm tensor -c 131072"
g(){ ./g2srv.sh w14 "$@" leak.py x 2>&1 | grep -v "CPU clock"; }
g new f16warm "$E0" "$A0 -ub 1344 -b 2688 --lazy-mode off"
g up base "X=0" "$A0 --lazy-mode off"
g new-nomtp f16warm "$E0" "$N -ub 1344 -b 2688 --lazy-mode off"
g new-nccl f16warm "${E0/GGML_CUDA_ALLREDUCE=flat/X=0}" "$A0 -ub 1344 -b 2688 --lazy-mode off"
g new-nograph f16warm "${E0/GGML_CUDA_GRAPHS_PRE_VOLTA=1/X=0}" "$A0 -ub 1344 -b 2688 --lazy-mode off"
echo "ALL DONE"
