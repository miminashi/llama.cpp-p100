#!/bin/bash
# waitlog.sh <log on the server>: returns when the log has "ALL DONE" or no script runs any more, survives connection losses
while :; do o=$(ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 t120h-p100 "cat p100-opt/logs/$1 2>/dev/null | grep -c 'ALL DONE'; pgrep -fc '^/bin/bash ./w[0-9]'; true" 2>/dev/null) && { set -- $1 $o; [ "$2" -ge 1 ] || [ "$3" = 0 ] && break; }; sleep 15; done
for i in 1 2 3 4 5; do ssh -o ConnectTimeout=10 t120h-p100 "cat p100-opt/logs/$1" && break; sleep 10; done
