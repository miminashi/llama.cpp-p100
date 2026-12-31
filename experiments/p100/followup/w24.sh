#!/bin/bash
# w24.sh: where the wait of a short turn goes: server log with trace level and time stamps, no checkpoint limit and checkpoints off
cd ~/p100-opt; . ./g2env.sh; while pgrep -xf "/bin/bash ./w23.sh" >/dev/null; do sleep 3; done; export WAITN=900 PRE="taskset -c 0-9,11-19"
for x in "on:" "off:--ctx-checkpoints 0"; do ./g2srv.sh w24 ${x%%:*} cktail "$E0" "$A0 --lazy-mode off -ub 1344 -b 2688 -lv 5 ${x#*:}" ck1.py 2>&1; done; echo "ALL DONE"
