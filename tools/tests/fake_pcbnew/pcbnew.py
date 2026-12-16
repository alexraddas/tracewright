"""Minimal stand-in for KiCad's pcbnew module, enough for kicad_apply.py tests.

FAKE_PCBNEW_MODE: "ok" (default), "none" (LoadBoard returns None), "raise" (LoadBoard raises),
"layers" (the board has different copper layer names), "save_fails".
The saved "board" is a JSON summary of the items added.
"""
import json
import os

F_Cu, B_Cu = 0, 31
VIATYPE_THROUGH = 3
MODE = os.environ.get("FAKE_PCBNEW_MODE", "ok")


class VECTOR2I:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _Uuid:
    def __init__(self, s):
        self.s = s

    def AsString(self):
        return self.s


class _LayerSet:
    def CuStack(self):
        return [F_Cu, B_Cu]


class _Item:
    def __init__(self, board, kind, uid=""):
        self.kind, self.m_Uuid, self.d = kind, _Uuid(uid), {}

    def IsLocked(self):
        return self.m_Uuid.AsString().startswith("locked")

    def __getattr__(self, name):
        if name.startswith("Set"):
            return lambda *a: self.d.__setitem__(name[3:], [getattr(x, "__dict__", x) for x in a])
        raise AttributeError(name)


def PCB_TRACK(board):
    return _Item(board, "track")


def PCB_VIA(board):
    return _Item(board, "via")


class _Board:
    def __init__(self, path):
        self.path = path
        self.items = [_Item(self, "track", "old-1"), _Item(self, "via", "old-2"), _Item(self, "track", "locked-3")]

    def GetEnabledLayers(self):
        return _LayerSet()

    def GetLayerName(self, l):
        if MODE == "layers":
            return {F_Cu: "Top", B_Cu: "Bottom"}[l]
        return {F_Cu: "F.Cu", B_Cu: "B.Cu"}[l]

    def GetTracks(self):
        return list(self.items)

    def Remove(self, t):
        self.items.remove(t)

    def Add(self, t):
        self.items.append(t)


def LoadBoard(path):
    if MODE == "none":
        return None
    if MODE == "raise":
        raise IOError("corrupt board file")
    return _Board(path)


def SaveBoard(path, board):
    if MODE == "save_fails":
        raise IOError("disk full")
    with open(path, "w") as f:
        json.dump({"items": [{"kind": i.kind, "id": i.m_Uuid.AsString(), "set": i.d} for i in board.items]}, f)
