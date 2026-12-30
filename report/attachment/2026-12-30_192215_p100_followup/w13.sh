#!/bin/bash
# w13.sh: about 1 hour of long prompts with the recommended command (35B)
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w13; export WAITN=900 PRE="taskset -c 0-9,11-19"
./g2srv.sh w13 soak f16warm "$E0" "$A0 -ub 1344 -b 2688 --lazy-mode off" soak.py 60 2>&1
nvidia-smi -q | grep -iE "Xid|Double Bit|Retired|Pending" | sort | uniq -c | head; echo "ALL DONE"
