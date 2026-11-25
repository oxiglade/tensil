#!/bin/bash
set -euo pipefail

if (( $# != 5 )); then
    echo 'usage: time_metal.sh SNAPSHOT REQUEST.json CAP forward|reverse ATTEMPT.log' >&2
    exit 2
fi
snapshot=$1 request=$2 cap=$3 order=$4 log=$5
set -o noclobber
GUARD_TASK_BYTES=6500000000 python3 -I "${TURN:?}" python3 -I "${GUARD:?}" /bin/bash -c '
    # The shared 55 s deadline can truncate 21 pairs at cap 32. Keep its quiet checks.
    quiet=$(sed "s/remaining<55 ? remaining : 55/remaining<120 ? remaining : 120/" "$1") || exit
    eval "$quiet" || exit
    shift
    run "$@"
' -- "${QUIET:?}" "qwen25-metal-cap${cap}-${order}" /usr/bin/time -l \
    target/release/qwen25-dense "${QWEN_BACKEND:-metal}" "$snapshot" "$request" "$cap" "$order" > "$log" 2>&1
