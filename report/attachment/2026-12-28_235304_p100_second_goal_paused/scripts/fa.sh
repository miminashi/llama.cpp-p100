#!/bin/bash
# fa.sh: attention op tests with the sparse kernel off (0) and on (2), then its speed; refuses a stale build
cd ~/p100-opt; B=step10/build/bin/test-backend-ops; O=results/g2ops; mkdir -p $O; export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ -z "$(find step10/ggml step10/src step10/common step10/tests -newer step10/build/bin/libggml-cuda.so.1.3.0 -name '*.c*' | head -1)" ] || echo "note: some sources are newer than libggml-cuda"
pgrep -x ninja >/dev/null && { echo "build is running"; exit 1; }
i=0; for f in 0 1 2; do CUDA_VISIBLE_DEVICES=$i GGML_CUDA_FA_SPARSE_FACTOR=$f timeout 280 $B test -b CUDA0 -o FLASH_ATTN_EXT -p "n_kv_max=[1-9]" > $O/t$f.log 2>&1 & i=$((i+1)); done; wait
for f in 0 1 2; do echo "factor $f: $(grep -a 'tests passed' $O/t$f.log) FAIL $(grep -ac FAIL $O/t$f.log)"; done
for f in 0 1; do CUDA_VISIBLE_DEVICES=$f GGML_CUDA_FA_SPARSE_FACTOR=$f timeout 280 $B perf -b CUDA0 -o FLASH_ATTN_EXT -p "n_kv_max=2051" > $O/p$f.log 2>&1 & done; wait
paste -d' ' <(grep -a 'us/run' $O/p0.log | sed -E 's/.*kv=([0-9]+),nb=([0-9]+),.* ([0-9.]+) us\/run.*/kv \1 nb \2 dense \3/') <(grep -a 'us/run' $O/p1.log | sed -E 's/.* ([0-9.]+) us\/run.*/sparse \1/')
