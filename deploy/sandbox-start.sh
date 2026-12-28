#!/bin/sh
# start SECONDS SCRIPT [ARGS]. Copies the read-only inputs into scratch space, then runs one script.
set -e
limit=$1 script=$2
shift 2
cp -r /input/. /job/
cp -r /app/mpl /tmp/mpl
cd /job
if [ "$script" = probe ]; then target=/job/probe.py; else target=/app/worker/$script; fi
exec timeout --signal=KILL "$limit" python "$target" "$@"
