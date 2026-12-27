#!/bin/bash
# GPU 2,3 only (GPU 0,1 throttle with the current fan setting)
cd ~/p100-opt; S="--spec-type draft-mtp --spec-draft-n-max"
./bench.sh q4d32b L2-base base 2,3 "" -sm layer -p 512 -n 128 -r 2 -d 32768
./mtp.sh mtpb L2-base-K0 base 2,3 "" -sm layer
./mtp.sh mtpb L2-base-K1 base 2,3 "" -sm layer $S 1
./mtp.sh mtpb L2-base-K2 base 2,3 "" -sm layer $S 2
./mtp.sh mtpb L2-m10-K2 m10 2,3 "" -sm layer $S 2
./bench.sh q4ub L2-ub1024 base 2,3 "" -sm layer -p 4096 -n 0 -ub 1024 -r 2
./bench.sh q4ub L2-ub2048 base 2,3 "" -sm layer -p 4096 -n 0 -ub 2048 -r 2
echo M4DONE
