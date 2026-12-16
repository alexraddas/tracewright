#!/usr/bin/env bash
# Headless dump -> route -> apply pipeline that stops at the first failing step and never hides
# its error messages (do not redirect stderr to /dev/null: that is where the errors go).
#
#   tools/route_board.sh board.kicad_pcb routed.kicad_pcb [tracewright-cli route options...]
#
# Environment: KICAD_PYTHON (KiCad's bundled Python, default python3), TRACEWRIGHT_CLI
# (default: target/release/tracewright-cli, else tracewright-cli on PATH), KEEP_WORK=1 keeps the
# intermediate JSON files. Net classes come from the board's .kicad_pro automatically.
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "usage: $0 board.kicad_pcb routed.kicad_pcb [route options...]" >&2
    exit 2
fi
pcb=$1
out=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
py=${KICAD_PYTHON:-python3}
cli=${TRACEWRIGHT_CLI:-}
if [ -z "$cli" ]; then
    if [ -x "$here/../target/release/tracewright-cli" ]; then cli="$here/../target/release/tracewright-cli"; else cli=tracewright-cli; fi
fi
[ -f "$pcb" ] || { echo "$0: error: $pcb: no such file" >&2; exit 1; }
work=$(mktemp -d)
if [ "${KEEP_WORK:-}" = 1 ]; then echo "work files: $work" >&2; else trap 'rm -rf "$work"' EXIT; fi

step() { echo "== $1" >&2; }
step "dump $pcb"
"$py" "$here/kicad_dump.py" "$pcb" "$work/board.json" --strip
step "route"
"$cli" route "$work/board.json" --out "$work/result.json" "$@"
step "apply -> $out"
"$py" "$here/kicad_apply.py" "$pcb" "$work/board.json" "$work/result.json" "$out" --strip
step "done"
