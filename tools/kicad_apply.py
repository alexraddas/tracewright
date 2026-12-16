"""Dev/test tool: write a Tracewright route result into a copy of a .kicad_pcb.

    "C:\\Program Files\\KiCad\\10.0\\bin\\python.exe" tools/kicad_apply.py board.kicad_pcb board.json result.json out.kicad_pcb [--strip]

`board.json` is the dump the route was made from (for net codes and layer order).
--strip removes existing unlocked tracks/vias first (use when the dump was made with --strip);
locked ones stay, as kicad_dump.py --strip keeps them. --strip-locked removes those too.
Without it, existing items listed in the result's `removed_ids` (force re-route, unused escape
vias) are removed.

The inputs are checked before anything is written. On any failure it prints
"kicad_apply.py: error: ..." to stderr, writes no output board and exits non-zero
(1 = error, 2 = bad arguments).
"""
import argparse
import json
import os
import sys
import traceback

pcbnew = None  # imported in main(), so a missing module gives a clear error
PROG = "kicad_apply.py"


def fail(msg, code=1):
    sys.stderr.write("%s: error: %s\n" % (PROG, msg))
    sys.exit(code)


def load_pcbnew():
    global pcbnew
    try:
        import pcbnew as m
    except ImportError as e:
        fail("cannot import KiCad's pcbnew module (%s). Run this script with KiCad's bundled Python" % e)
    pcbnew = m
    return m


def load_json(path, what):
    if not os.path.isfile(path):
        fail("%s %s: no such file" % (what, path))
    try:
        with open(path) as f:
            return json.load(f)
    except ValueError as e:
        fail("%s %s is not valid JSON: %s" % (what, path, e))
    except OSError as e:
        fail("cannot read %s %s: %s" % (what, path, e))


def check_inputs(info, res):
    """Validate the board dump and route result against each other. Returns the net codes."""
    for key in ("nets", "layers"):
        if not isinstance(info.get(key), list):
            fail("board JSON has no '%s' list (was it written by kicad_dump.py?)" % key)
    for key in ("segs", "vias"):
        if not isinstance(res.get(key), list):
            fail("result JSON has no '%s' list (was it written by tracewright-cli route?)" % key)
    nl, nn = len(info["layers"]), len(info["nets"])
    for i, s in enumerate(res["segs"]):
        if not (0 <= s.get("layer", -1) < nl):
            fail("result segment %d is on layer %r, but the board has %d copper layers" % (i, s.get("layer"), nl))
        if not (0 <= s.get("net", -1) < nn):
            fail("result segment %d has net %r, but the board has %d nets: result and board JSON do not belong together" % (i, s.get("net"), nn))
        if not (s.get("width", 0) > 0):
            fail("result segment %d has no positive width" % i)
    for i, v in enumerate(res["vias"]):
        if not (0 <= v.get("from_layer", -1) <= v.get("to_layer", -1) < nl):
            fail("result via %d spans layers %r..%r, but the board has %d copper layers" % (i, v.get("from_layer"), v.get("to_layer"), nl))
        if not (0 <= v.get("net", -1) < nn):
            fail("result via %d has net %r, but the board has %d nets" % (i, v.get("net"), nn))
        if not (0 < v.get("drill", 0) < v.get("diameter", 0)):
            fail("result via %d has drill %r and diameter %r" % (i, v.get("drill"), v.get("diameter")))
    return [n["code"] for n in info["nets"]]


def parse_args(argv):
    ap = argparse.ArgumentParser(prog=PROG, description="Write a Tracewright route result into a copy of a .kicad_pcb.")
    ap.add_argument("board", help="input .kicad_pcb")
    ap.add_argument("board_json", help="board JSON the route was made from")
    ap.add_argument("result_json", help="tracewright-cli route result JSON")
    ap.add_argument("out", help="output .kicad_pcb (must differ from the input)")
    ap.add_argument("--strip", action="store_true", help="remove existing unlocked tracks and vias first")
    ap.add_argument("--strip-locked", action="store_true", help="with --strip, remove locked tracks and vias too")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    src, board_json, result_json, dst, strip = args.board, args.board_json, args.result_json, args.out, args.strip
    if not os.path.isfile(src):
        fail("%s: no such file" % src)
    if os.path.abspath(src) == os.path.abspath(dst):
        fail("the output must not overwrite the input board %s" % src)
    info = load_json(board_json, "board JSON")
    res = load_json(result_json, "result JSON")
    codes = check_inputs(info, res)
    load_pcbnew()
    try:
        b = pcbnew.LoadBoard(src)
    except Exception as e:
        fail("KiCad could not load %s: %s" % (src, e))
    if b is None:
        fail("KiCad could not load %s" % src)
    cu = list(b.GetEnabledLayers().CuStack())
    names = [b.GetLayerName(l) for l in cu]
    if names != info["layers"]:
        fail("copper layers of %s (%s) differ from the board JSON's (%s): was the JSON dumped from another board?"
             % (src, ", ".join(names), ", ".join(info["layers"])))
    if strip:
        gone = [t for t in b.GetTracks() if args.strip_locked or not t.IsLocked()]
        for t in gone:
            b.Remove(t)
        kept = len(b.GetTracks())
        print("--strip removed %d track(s)/via(s)%s" % (len(gone), ", kept %d locked" % kept if kept else ""))
        # Ids the result asks to delete (unused escape vias) among the locked ones that stayed.
        gone_ids = set(res.get("removed_ids", []))
        for t in [t for t in b.GetTracks() if t.m_Uuid.AsString() in gone_ids]:
            b.Remove(t)
    else:
        # Force re-route: drop the old copper of re-routed nets before adding the new routes.
        gone = set(res.get("removed_ids", []))
        if gone:
            dead = [t for t in b.GetTracks() if t.m_Uuid.AsString() in gone]
            for t in dead:
                b.Remove(t)
            found = set(t.m_Uuid.AsString() for t in dead)
            missing = sorted(gone - found)
            if missing:
                sys.stderr.write("%s: warning: %d id(s) to remove are not on the board (already deleted?): %s\n"
                                 % (PROG, len(missing), ", ".join(missing[:5])))
            print("removed %d existing tracks/vias (re-routed nets: %d)" % (len(dead), len(res.get("rerouted_nets", []))))
    mm = lambda v: int(round(v * 1e6))
    vec = lambda p: pcbnew.VECTOR2I(mm(p["x"]), mm(p["y"]))
    for s in res["segs"]:
        t = pcbnew.PCB_TRACK(b)
        t.SetStart(vec(s["a"]))
        t.SetEnd(vec(s["b"]))
        t.SetWidth(mm(s["width"]))
        t.SetLayer(cu[s["layer"]])
        t.SetNetCode(codes[s["net"]])
        b.Add(t)
    for v in res["vias"]:
        via = pcbnew.PCB_VIA(b)
        via.SetPosition(vec(v["pos"]))
        via.SetViaType(pcbnew.VIATYPE_THROUGH)
        via.SetLayerPair(cu[v["from_layer"]], cu[v["to_layer"]])
        via.SetDrill(mm(v["drill"]))
        try:
            via.SetWidth(mm(v["diameter"]))
        except TypeError:
            via.SetWidth(pcbnew.F_Cu, mm(v["diameter"]))
        via.SetNetCode(codes[v["net"]])
        b.Add(via)
    # Zone fills in the file predate the new copper: run DRC with `kicad-cli pcb drc --refill-zones`.
    tmp = dst + ".tmp.kicad_pcb"
    try:
        pcbnew.SaveBoard(tmp, b)
        os.replace(tmp, dst)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        fail("cannot write %s: %s" % (dst, e))
    print("wrote %s: %d tracks, %d vias" % (dst, len(res["segs"]), len(res["vias"])))
    if res.get("incomplete_nets"):
        sys.stderr.write("%s: warning: the result leaves %d net(s) incomplete: %s\n"
                         % (PROG, len(res["incomplete_nets"]), ", ".join(res["incomplete_nets"][:10])))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        fail("interrupted", 130)
    except SystemExit:
        raise
    except Exception as e:
        traceback.print_exc()
        fail("%s: %s" % (type(e).__name__, e))
