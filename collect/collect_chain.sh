#!/bin/bash
# Resumable collection chain: sessions run one after another, each after a 20-minute cold start, and only while the
# clocks are locked. After a reboot, re-lock the clocks by hand and relaunch: finished sessions are skipped.
#   usage: collect/collect_chain.sh "<collect.py args for every session>" "<session> [extra args]" ...
#   e.g.   collect/collect_chain.sh "--table main_render --reps 4" "t9 --no-probe" s11 "t10 --no-probe" s12
#   run detached: nohup setsid collect/collect_chain.sh ... > logs/chain.log 2>&1 < /dev/null &
# Prints CHAINDONE when every listed session has finished; exits 1 otherwise.
# Expected locks (MHz): LOCK_SM=1800 LOCK_MEM=10501 (override for another GPU); COLD=1200 s.
set -u
cd "$(dirname "$0")/.."; mkdir -p logs   # run from the repository root; data/ and logs/ are created there
LOCK_SM=${LOCK_SM:-1800}; LOCK_MEM=${LOCK_MEM:-10501}; COLD=${COLD:-1200}
COMMON=$1; shift; SPECS=("$@")
locked(){ [ "$(nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader,nounits | tr -d ' ')" = "$LOCK_SM,$LOCK_MEM" ]; }
finished(){ python3 -c "import json,sys;m=json.load(open('data/$1/session_meta.json'));sys.exit(0 if 'finished' in m else 1)" 2>/dev/null; }
for spec in "${SPECS[@]}"; do
  set -- $spec; s=$1; shift
  if finished "$s"; then echo "$(date +%T) $s already finished, skip"; continue; fi
  until locked; do sleep 60; done
  echo "$(date +%T) cold start before $s ($COLD s idle)"; sleep "$COLD"
  until locked; do sleep 60; done
  echo "$(date +%T) start $s: $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader) | args: $COMMON $*"
  python collect/collect.py --session "$s" $COMMON "$@" >> "logs/$s.log" 2>&1
  echo "$(date +%T) end $s: $(tail -1 "logs/$s.log") | Xid last 60 min: $(journalctl -k --since '-60 min' --no-pager 2>/dev/null | grep -c Xid)"
done
for spec in "${SPECS[@]}"; do s=${spec%% *}; finished "$s" || { echo "$(date +%T) $s not finished"; exit 1; }; done
echo "$(date +%T) collection complete"; echo CHAINDONE
