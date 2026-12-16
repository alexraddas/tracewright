"""Dev/test tool: dump a .kicad_pcb into Tracewright's board JSON using KiCad's own geometry.

Runs with KiCad's bundled Python (it needs the SWIG `pcbnew` module):

    "C:\\Program Files\\KiCad\\10.0\\bin\\python.exe" tools/kicad_dump.py board.kicad_pcb out.json [--strip]

--strip drops existing tracks and vias so the whole board is routed from scratch, except locked
ones (hand routing you fixed in place), which stay as existing copper; --strip-locked drops those
too. Nets you skip when routing keep no copper once stripped: strip only when every net is routed.
The plugin itself reads boards live over KiCad's IPC API; this tool exists so the router can
be tested headlessly against real boards and checked with `kicad-cli pcb drc`.

On any failure it prints "kicad_dump.py: error: ..." to stderr, writes no output file and exits
with a non-zero status (1 = error, 2 = bad arguments), so scripts can stop on it.
"""
import argparse
import json
import os
import sys
import traceback

pcbnew = None  # imported in main(), so a missing module gives a clear error

NM = 1e-6
PROG = "kicad_dump.py"


def fail(msg, code=1):
    sys.stderr.write("%s: error: %s\n" % (PROG, msg))
    sys.exit(code)


def load_pcbnew():
    global pcbnew
    try:
        import pcbnew as m
    except ImportError as e:
        fail("cannot import KiCad's pcbnew module (%s). Run this script with KiCad's bundled Python, "
             "e.g. \"C:\\Program Files\\KiCad\\10.0\\bin\\python.exe\" on Windows or "
             "/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 on macOS" % e)
    pcbnew = m
    return m


def write_json_atomic(path, data):
    """Write JSON to `path` via a temporary file, so a failure never leaves a partial file."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except OSError as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        fail("cannot write %s: %s" % (path, e))


def pt(v):
    return {"x": v.x * NM, "y": v.y * NM}


def chain(c):
    return [pt(c.CPoint(i)) for i in range(c.PointCount())]


def polys(ps):
    out = []
    for i in range(ps.OutlineCount()):
        out.append({"outline": chain(ps.Outline(i)), "holes": [chain(ps.Hole(i, h)) for h in range(ps.HoleCount(i))]})
    return out


def parse_args(argv):
    ap = argparse.ArgumentParser(prog=PROG, description="Dump a .kicad_pcb into Tracewright's board JSON.")
    ap.add_argument("board", help="input .kicad_pcb")
    ap.add_argument("out", help="output board JSON")
    ap.add_argument("--strip", action="store_true", help="drop existing unlocked tracks and vias")
    ap.add_argument("--strip-locked", action="store_true", help="with --strip, drop locked tracks and vias too")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    src, dst, strip, strip_locked = args.board, args.out, args.strip, args.strip_locked
    if not os.path.isfile(src):
        fail("%s: no such file" % src)
    if not src.endswith(".kicad_pcb"):
        fail("%s: expected a .kicad_pcb file" % src)
    out_dir = os.path.dirname(os.path.abspath(dst))
    if not os.path.isdir(out_dir):
        fail("output directory %s does not exist" % out_dir)
    load_pcbnew()
    try:
        b = pcbnew.LoadBoard(src)
    except Exception as e:
        fail("KiCad could not load %s: %s" % (src, e))
    if b is None:
        fail("KiCad could not load %s" % src)
    cu = list(b.GetEnabledLayers().CuStack())
    if not cu:
        fail("%s has no copper layers" % src)
    lidx = {l: i for i, l in enumerate(cu)}
    ds = b.GetDesignSettings()
    ns = ds.m_NetSettings

    # Net classes.
    by_code = b.GetNetsByNetcode()
    class_names = ["Default"]
    for code in sorted(by_code.keys()):
        n = by_code[code].GetNetClassName() or "Default"
        for part in n.split(","):
            part = part.strip()
            if part and part not in class_names:
                class_names.append(part)
    netclasses = []
    for name in class_names:
        nc = ns.GetNetClassByName(name) if name != "Default" else ns.GetDefaultNetclass()
        netclasses.append({
            "name": name,
            "clearance": nc.GetClearance() * NM,
            "track_width": nc.GetTrackWidth() * NM,
            "via_diameter": nc.GetViaDiameter() * NM,
            "via_drill": nc.GetViaDrill() * NM,
        })

    codes = sorted(by_code.keys())
    net_index = {c: i for i, c in enumerate(codes)}
    nets = []
    for c in codes:
        cls = (by_code[c].GetNetClassName() or "Default").split(",")[0].strip() or "Default"
        nets.append({"name": by_code[c].GetNetname(), "code": c, "netclass": class_names.index(cls) if cls in class_names else 0})

    outline = pcbnew.SHAPE_POLY_SET()
    b.GetBoardPolygonOutlines(outline, True)

    pads = []
    for fp in b.GetFootprints():
        for pad in fp.Pads():
            attr = pad.GetAttribute()
            kind = "npth" if attr == pcbnew.PAD_ATTRIB_NPTH else ("pth" if attr == pcbnew.PAD_ATTRIB_PTH else "smd")
            shapes = []
            for l in cu:
                if not pad.IsOnLayer(l):
                    continue
                if hasattr(pad, "FlashLayer") and not pad.FlashLayer(l):
                    continue
                ps = pcbnew.SHAPE_POLY_SET()
                pad.TransformShapeToPolygon(ps, l, 0, 2000, pcbnew.ERROR_OUTSIDE)
                for p in polys(ps):
                    shapes.append({"layer": lidx[l], "poly": p})
            drill = None
            if attr in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH):
                d = pad.GetDrillSize()
                drill = max(d.x, d.y) * NM
            lc = pad.GetLocalClearance()
            pads.append({
                "id": pad.m_Uuid.AsString(),
                "name": "%s.%s" % (fp.GetReference(), pad.GetNumber()),
                "net": net_index.get(pad.GetNetCode(), 0),
                "kind": kind,
                "pos": pt(pad.GetPosition()),
                "shapes": shapes,
                "drill": drill,
                "clearance": (lc * NM) if isinstance(lc, int) and lc > 0 else None,
            })

    tracks, vias = [], []
    kept_locked = 0
    for t in b.GetTracks():
        if strip:
            if strip_locked or not t.IsLocked():
                continue
            kept_locked += 1
        if t.Type() == pcbnew.PCB_VIA_T:
            top, bot = lidx.get(t.TopLayer(), 0), lidx.get(t.BottomLayer(), len(cu) - 1)
            vias.append({"id": t.m_Uuid.AsString(), "net": net_index.get(t.GetNetCode(), 0), "pos": pt(t.GetPosition()),
                         "diameter": t.GetWidth(pcbnew.F_Cu) * NM, "drill": t.GetDrillValue() * NM,
                         "from_layer": min(top, bot), "to_layer": max(top, bot)})
        elif t.Type() in (pcbnew.PCB_TRACE_T, pcbnew.PCB_ARC_T) and t.GetLayer() in lidx:
            tracks.append({"id": t.m_Uuid.AsString(), "net": net_index.get(t.GetNetCode(), 0), "layer": lidx[t.GetLayer()],
                           "a": pt(t.GetStart()), "b": pt(t.GetEnd()), "width": t.GetWidth() * NM})

    keepouts, zones = [], []
    # Fill first so plane zones are exported as the copper that actually exists
    # (no-pour rule areas, clearances and islands removed), not their outline.
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    all_zones = list(b.Zones()) + [z for f in b.GetFootprints() for z in f.Zones()]   # footprint keepouts too
    for z in all_zones:
        layers = [lidx[l] for l in z.GetLayerSet().CuStack() if l in lidx]
        if z.GetIsRuleArea():
            if z.GetDoNotAllowTracks() or z.GetDoNotAllowVias():
                for p in polys(z.Outline()):
                    keepouts.append({"layers": layers, "poly": p, "no_tracks": bool(z.GetDoNotAllowTracks()), "no_vias": bool(z.GetDoNotAllowVias())})
        elif z.GetNetCode() > 0:
            for l in z.GetLayerSet().CuStack():
                if l not in lidx: continue
                for p in polys(z.GetFilledPolysList(l)):
                    zones.append({"net": net_index.get(z.GetNetCode(), 0), "layers": [lidx[l]], "poly": p, "name": z.GetZoneName()})

    # Copper text and graphics (board-level and inside footprints) as polygons.
    obstacles = []

    def add_obstacle(item):
        l = item.GetLayer()
        if l not in lidx:
            return
        ps = pcbnew.SHAPE_POLY_SET()
        try:
            item.TransformShapeToPolygon(ps, l, 0, 2000, pcbnew.ERROR_OUTSIDE)
        except Exception:
            return
        net = net_index.get(item.GetNetCode(), 0) if hasattr(item, "GetNetCode") else 0
        for p in polys(ps):
            obstacles.append({"layer": lidx[l], "net": net, "shape": {"kind": "polygon", "poly": p}})

    for d in b.GetDrawings():
        add_obstacle(d)
    for fp in b.GetFootprints():
        for d in fp.GraphicalItems():
            add_obstacle(d)
        for t in (fp.Reference(), fp.Value()):
            if t.IsVisible():
                add_obstacle(t)

    board = {
        "name": src,
        "layers": [b.GetLayerName(l) for l in cu],
        "outline": polys(outline),
        "nets": nets,
        "netclasses": netclasses,
        "pads": pads,
        "tracks": tracks,
        "vias": vias,
        "keepouts": keepouts,
        "zones": zones,
        "obstacles": obstacles,
        "rules": {
            "min_clearance": ds.m_MinClearance * NM,
            "edge_clearance": ds.m_CopperEdgeClearance * NM,
            "hole_clearance": ds.m_HoleClearance * NM,
            "hole_to_hole": ds.m_HoleToHoleMin * NM,
            "min_track_width": ds.m_TrackMinWidth * NM,
            "min_via_diameter": ds.m_ViasMinSize * NM,
            "min_via_drill": ds.m_MinThroughDrill * NM,
            "min_via_annular": ds.m_ViasMinAnnularWidth * NM,
        },
    }
    if not pads:
        sys.stderr.write("%s: warning: %s has no pads\n" % (PROG, src))
    if kept_locked:
        print("--strip kept %d locked track(s)/via(s)" % kept_locked)
    write_json_atomic(dst, board)
    print("%s: %d layers, %d nets, %d pads, %d tracks, %d vias, %d keepouts, %d zones, %d copper graphics"
          % (dst, len(cu), len(nets), len(pads), len(tracks), len(vias), len(keepouts), len(zones), len(obstacles)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        fail("interrupted", 130)
    except SystemExit:
        raise
    except Exception as e:  # anything KiCad throws: show it, and fail loudly
        traceback.print_exc()
        fail("%s: %s" % (type(e).__name__, e))
