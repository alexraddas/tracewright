"""Tests for the KiCad helper scripts' error handling: every failure must exit non-zero with a
clear "error:" message on stderr and leave no output file behind.

    python3 -m unittest discover -s tools/tests -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
FAKE = os.path.join(HERE, "fake_pcbnew")


def run(script, args, fake=False, mode="ok"):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if fake:
        env["PYTHONPATH"] = FAKE
        env["FAKE_PCBNEW_MODE"] = mode
    p = subprocess.run([sys.executable, os.path.join(TOOLS, script)] + args, capture_output=True, text=True, env=env)
    return p.returncode, p.stdout, p.stderr


BOARD_JSON = {"name": "x.kicad_pcb", "layers": ["F.Cu", "B.Cu"], "nets": [{"name": "", "code": 0, "netclass": 0}, {"name": "A", "code": 5, "netclass": 0}]}
RESULT = {
    "segs": [{"net": 1, "layer": 0, "a": {"x": 1, "y": 1}, "b": {"x": 2, "y": 1}, "width": 0.25}],
    "vias": [{"net": 1, "pos": {"x": 2, "y": 1}, "diameter": 0.6, "drill": 0.3, "from_layer": 0, "to_layer": 1}],
    "removed_ids": ["old-2", "gone-already"],
    "incomplete_nets": [],
}


class Tmp(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.pcb = self.path("in.kicad_pcb", "(kicad_pcb)")
        self.bj = self.path("board.json", json.dumps(BOARD_JSON))
        self.rj = self.path("result.json", json.dumps(RESULT))
        self.out = os.path.join(self.d, "out.kicad_pcb")

    def path(self, name, text):
        p = os.path.join(self.d, name)
        with open(p, "w") as f:
            f.write(text)
        return p

    def assertError(self, code, err, *needles):
        self.assertNotEqual(code, 0, err)
        self.assertIn("error:", err)
        for n in needles:
            self.assertIn(n, err)


class DumpTests(Tmp):
    def test_missing_arguments_is_a_usage_error(self):
        code, _, err = run("kicad_dump.py", [])
        self.assertEqual(code, 2)
        self.assertIn("usage:", err)

    def test_missing_board(self):
        code, out, err = run("kicad_dump.py", [os.path.join(self.d, "nope.kicad_pcb"), os.path.join(self.d, "o.json")])
        self.assertError(code, err, "no such file")
        self.assertEqual(out, "")

    def test_wrong_extension(self):
        code, _, err = run("kicad_dump.py", [self.bj, os.path.join(self.d, "o.json")])
        self.assertError(code, err, "expected a .kicad_pcb")

    def test_without_pcbnew_says_how_to_run_it(self):
        code, _, err = run("kicad_dump.py", [self.pcb, os.path.join(self.d, "o.json")])
        self.assertError(code, err, "pcbnew", "KiCad's bundled Python")
        self.assertFalse(os.path.exists(os.path.join(self.d, "o.json")))

    def test_board_kicad_cannot_load(self):
        for mode, needle in (("none", "could not load"), ("raise", "corrupt board file")):
            code, _, err = run("kicad_dump.py", [self.pcb, os.path.join(self.d, "o.json")], fake=True, mode=mode)
            self.assertError(code, err, needle)
            self.assertFalse(os.path.exists(os.path.join(self.d, "o.json")))

    def test_missing_output_directory(self):
        code, _, err = run("kicad_dump.py", [self.pcb, os.path.join(self.d, "no", "o.json")])
        self.assertError(code, err, "does not exist")


class ApplyTests(Tmp):
    def args(self, **kw):
        return [kw.get("pcb", self.pcb), kw.get("bj", self.bj), kw.get("rj", self.rj), kw.get("out", self.out)]

    def test_applies_and_removes(self):
        code, out, err = run("kicad_apply.py", self.args(), fake=True)
        self.assertEqual(code, 0, err)
        with open(self.out) as f:
            saved = json.load(f)
        kinds = [i["kind"] for i in saved["items"]]
        self.assertEqual(kinds, ["track", "track", "via"], "old via removed, one track and one via added")
        self.assertEqual(saved["items"][1]["set"]["NetCode"], [5], "net index mapped to the KiCad net code")
        self.assertIn("warning: 1 id(s) to remove are not on the board", err)
        self.assertIn("wrote", out)

    def test_usage_error(self):
        code, _, err = run("kicad_apply.py", [self.pcb])
        self.assertEqual(code, 2)
        self.assertIn("usage:", err)

    def test_refuses_to_overwrite_the_input(self):
        code, _, err = run("kicad_apply.py", self.args(out=self.pcb), fake=True)
        self.assertError(code, err, "must not overwrite")

    def test_bad_json(self):
        bad = self.path("bad.json", "{not json")
        code, _, err = run("kicad_apply.py", self.args(rj=bad), fake=True)
        self.assertError(code, err, "result JSON", "not valid JSON")
        self.assertFalse(os.path.exists(self.out))

    def test_result_from_another_board(self):
        res = dict(RESULT, segs=[dict(RESULT["segs"][0], net=7)])
        code, _, err = run("kicad_apply.py", self.args(rj=self.path("r2.json", json.dumps(res))), fake=True)
        self.assertError(code, err, "do not belong together")
        res = dict(RESULT, vias=[dict(RESULT["vias"][0], to_layer=4)])
        code, _, err = run("kicad_apply.py", self.args(rj=self.path("r3.json", json.dumps(res))), fake=True)
        self.assertError(code, err, "copper layers")
        code, _, err = run("kicad_apply.py", self.args(rj=self.path("r4.json", json.dumps({"vias": []}))), fake=True)
        self.assertError(code, err, "no 'segs' list")
        self.assertFalse(os.path.exists(self.out))

    def test_layer_mismatch_with_the_pcb(self):
        code, _, err = run("kicad_apply.py", self.args(), fake=True, mode="layers")
        self.assertError(code, err, "differ from the board JSON")

    def test_save_failure_leaves_no_file(self):
        code, _, err = run("kicad_apply.py", self.args(), fake=True, mode="save_fails")
        self.assertError(code, err, "cannot write", "disk full")
        self.assertFalse(os.path.exists(self.out))
        self.assertEqual([f for f in os.listdir(self.d) if "tmp" in f], [])

    def test_without_pcbnew(self):
        code, _, err = run("kicad_apply.py", self.args())
        self.assertError(code, err, "pcbnew")

    def test_incomplete_result_warns(self):
        res = dict(RESULT, incomplete_nets=["A"])
        code, _, err = run("kicad_apply.py", self.args(rj=self.path("r5.json", json.dumps(res))), fake=True)
        self.assertEqual(code, 0, err)
        self.assertIn("leaves 1 net(s) incomplete: A", err)


class PipelineScriptTests(Tmp):
    def test_shell_syntax_and_usage(self):
        script = os.path.join(TOOLS, "route_board.sh")
        self.assertEqual(subprocess.run(["bash", "-n", script]).returncode, 0)
        p = subprocess.run(["bash", script], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("usage:", p.stderr)

    def test_stops_at_the_first_failure(self):
        script = os.path.join(TOOLS, "route_board.sh")
        env = dict(os.environ, KICAD_PYTHON=sys.executable, TRACEWRIGHT_CLI="/bin/false")
        env.pop("PYTHONPATH", None)
        p = subprocess.run(["bash", script, self.pcb, self.out], capture_output=True, text=True, env=env)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("kicad_dump.py: error:", p.stderr, "the dump's error is shown, not swallowed")
        self.assertNotIn("== route", p.stderr, "the pipeline stopped after the failing dump")


if __name__ == "__main__":
    unittest.main()
