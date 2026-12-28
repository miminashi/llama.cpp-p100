#!/bin/bash
# usage: build.sh <dir>
cd ~/p100-opt/$1 || exit 1
export PATH=$HOME/.local/bin:/usr/local/cuda-12.9/bin:$PATH
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
 -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DGGML_CUDA_NCCL=ON -DNCCL_ROOT=$HOME/nccl \
 -DCMAKE_BUILD_RPATH=$HOME/nccl/lib -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF > ../logs/cmake-$1.log 2>&1 || { tail -20 ../logs/cmake-$1.log; exit 1; }
nice ninja -C build -j 38 llama-bench llama-server llama-perplexity test-backend-ops > ../logs/build-$1.log 2>&1
rc=$?; echo "build $1 rc=$rc"; tail -3 ../logs/build-$1.log; exit $rc
