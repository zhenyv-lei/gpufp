#!/bin/bash
# Resumable parallel job runner (analysis queues).
#   usage: experiments/run_jobs.sh <jobs.txt> [parallel, default 6]
# <jobs.txt> holds one shell command per line, run from the repository root (write it with an experiments/*_jobs.py generator).
# Jobs are numbered by line. <jobs>.done records "<exit code> <number>" for every finished job; a rerun skips every
# job that already exited 0, so the script is safe to relaunch after a reboot. Output of job n: logs/q/<jobs>/<n>.log.
set -u
cd "$(dirname "$0")/.."
J=$1; P=${2:-6}; name=$(basename "$J" .txt); DONE=${J%.txt}.done; TODO=${J%.txt}.todo
mkdir -p "logs/q/$name"; touch "$DONE"
nl -ba -w1 -s' ' "$J" | python3 -c '
import sys
ok = {l.split()[1] for l in open(sys.argv[1]) if len(l.split()) == 2 and l.split()[0] == "0"}
sys.stdout.writelines(l for l in sys.stdin if l.split()[0] not in ok)' "$DONE" > "$TODO"
echo "$(date +%T) $name: $(wc -l < "$TODO") of $(wc -l < "$J") jobs to run, $P parallel"
xargs -r -P "$P" -L 1 bash -c 'n=$1; shift; "$@" > "logs/q/'"$name"'/$n.log" 2>&1; echo "$? $n" >> "'"$DONE"'"' _ < "$TODO"
ok=$(awk '$1==0 {print $2}' "$DONE" | sort -u | wc -l); bad=$(( $(wc -l < "$J") - ok ))
echo "$(date +%T) $name: $ok ok, $bad not ok (see logs/q/$name/)"
[ "$bad" -eq 0 ] && echo JOBSDONE
