#!/usr/bin/env bash
# Headless dump -> route -> apply pipeline that stops at the first failing step and never hides
# its error messages (do not redirect stderr to /dev/null: that is where the errors go).
#
#   tools/route_board.sh [--strip] [--strip-locked] board.kicad_pcb routed.kicad_pcb [route options...]
#
# Existing tracks and vias are kept (as fixed copper) unless --strip is given; --strip removes
# the unlocked ones before routing (locked hand routing stays), --strip-locked removes those too.
# Never strip when some nets are skipped (skip_nets / --settings): they would lose their copper.
# Route options go to `tracewright-cli route`; `--out FILE` keeps the route result in FILE
# (default: a temporary file). With `--strict` the script fails when nets stay unconnected.
#
# Environment: KICAD_PYTHON (KiCad's bundled Python, default python3), TRACEWRIGHT_CLI
# (default: target/release/tracewright-cli, else tracewright-cli on PATH), KEEP_WORK=1 keeps the
# intermediate files. Net classes come from the board's .kicad_pro automatically.
set -euo pipefail

usage() {
    echo "usage: $0 [--strip] [--strip-locked] board.kicad_pcb routed.kicad_pcb [route options...]" >&2
    exit 2
}
strip=()
while [ $# -gt 0 ]; do
    case "$1" in
        --strip) strip=(--strip); shift ;;
        --strip-locked) strip=(--strip --strip-locked); shift ;;
        -h|--help) usage ;;
        *) break ;;
    esac
done
[ $# -ge 2 ] || usage
pcb=$1
out=$2
shift 2

# Route options: take --out out of them (the script needs to know where the result goes).
route_args=()
result=""
while [ $# -gt 0 ]; do
    case "$1" in
        --out) [ $# -ge 2 ] || { echo "$0: error: --out needs a file name" >&2; exit 2; }; result=$2; shift 2 ;;
        --out=*) result=${1#--out=}; shift ;;
        --strip|--strip-locked) echo "$0: error: $1 goes before the board file names" >&2; exit 2 ;;
        *) route_args+=("$1"); shift ;;
    esac
done

here=$(cd "$(dirname "$0")" && pwd)
py=${KICAD_PYTHON:-python3}
cli=${TRACEWRIGHT_CLI:-}
if [ -z "$cli" ]; then
    if [ -x "$here/../target/release/tracewright-cli" ]; then cli="$here/../target/release/tracewright-cli"; else cli=tracewright-cli; fi
fi
[ -f "$pcb" ] || { echo "$0: error: $pcb: no such file" >&2; exit 1; }
work=$(mktemp -d)
if [ "${KEEP_WORK:-}" = 1 ]; then echo "work files: $work" >&2; else trap 'rm -rf "$work"' EXIT; fi
[ -n "$result" ] || result="$work/result.json"

step() { echo "== $1" >&2; }
step "dump $pcb${strip:+ (${strip[*]})}"
"$py" "$here/kicad_dump.py" "$pcb" "$work/board.json" ${strip[@]+"${strip[@]}"}
step "route -> $result"
"$cli" route "$work/board.json" --out "$result" ${route_args[@]+"${route_args[@]}"}
step "apply -> $out"
"$py" "$here/kicad_apply.py" "$pcb" "$work/board.json" "$result" "$out" ${strip[@]+"${strip[@]}"}
step "done"
