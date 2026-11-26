"""The language model writes a PROGRAM that writes the correction's G-code (`--plan-fix program`).

Program-aided generation (PAL, Gao et al. 2023; Program of Thoughts, Chen et al. 2022; Code as Policies,
Liang et al. 2023): instead of the model typing every coordinate and extrusion value of every changed
layer (LLMGcodeWriter: one call per layer, ~1,800 output tokens each, and the arithmetic is where it goes
wrong), it writes one short function `write_layer(layer) -> str` once per correction. An interpreter runs
it on each changed layer's toolpaths. The checks are unchanged: the same per-layer safety check and
read-back (shape vs plan), the same function check of the whole part, the same file check. A failing
program goes back to the model with the problems and its own code (self-debugging: Chen et al. 2023,
Reflexion: Shinn et al. 2023), up to `rounds` times; layers that still fail are written by our writer.

The program runs in a separate, isolated Python process (`python -I`) with a CPU-time, memory and wall-clock
limit, no imports, no names or attributes starting with "_", and a short whitelist of builtins (plus
`math`). Its only input is the layer data, its only output the G-code text, which is then checked as
above before anything can reach a printer.
"""
import ast
import json
import subprocess
import sys

from .deciders import parse_reply
from .gcode_writer import (FEED, RETRACT, RFEED, TRAVEL, ZFEED, ZHOP, LLMGcodeWriter, check_layer, layer_context,
                           read_back)
from ..geometry.ops import iou

SYSTEM = f"""You write a Python function that writes the G-code for ONE layer of a 3D print on a Bambu
Lab P1S (0.4 mm nozzle, PLA, 1.75 mm filament). It will be run on every changed layer of a repair.
The printer is already set up: absolute X/Y/Z (G90), RELATIVE extrusion (M83: each E is the filament
length for that move only), nozzle hot, fan on. Write only motion lines.

def write_layer(layer) -> str, where layer is a dict like the example you are given:
  layer["z"]                 the layer's height (mm)
  layer["paths"]             list of paths, IN THIS ORDER; each path is a dict with
      "feature"  (str), "width_mm", "e_per_mm" (filament mm per mm of path), "points" [[x, y], ...] (bed mm)

For EACH path, in order, the function writes exactly:
  G1 E-{RETRACT} F{RFEED}                 retract
  G1 Z<z + {ZHOP}> F{ZFEED}               lift clear of the part
  ;TYPE:<the path's feature>
  G0 X<first point x> Y<first point y> F{TRAVEL}   travel to the path's first point
  G1 Z<z> F{ZFEED}                        back down to the layer height
  G1 E{RETRACT} F{RFEED}                  prime
  then for every next point: G1 X<x> Y<y> E<e> F{FEED}
      where e = (distance from the previous point in mm) * e_per_mm of that path.
Numbers: X, Y, Z with 3 decimals, E with 5 decimals. Lines separated by "\\n".
Never write any other command (no G28, G29, G2, G3, G90, G91, G92, M-codes, temperatures). Never extrude
while lifted, never move Z anywhere else.

The function runs in a sandbox: no imports, no names starting with "_"; available: math (already imported),
abs, min, max, round, len, range, enumerate, zip, sum, float, int, str, list, dict, tuple, sorted, format.
If `previous_attempts` is given, your earlier code failed the checks with those problems: fix it.
Reply with JSON only: {{"code": "<the Python source of write_layer>"}}"""

SAFE_BUILTINS = ("abs", "min", "max", "round", "len", "range", "enumerate", "zip", "sum", "float", "int", "str",
                 "list", "dict", "tuple", "sorted", "format", "bool", "isinstance", "reversed", "map", "any", "all")
BANNED_NAMES = {"open", "exec", "eval", "compile", "globals", "locals", "vars", "getattr", "setattr", "delattr",
                "input", "breakpoint", "help", "exit", "quit", "memoryview", "type", "object", "super", "classmethod",
                "staticmethod", "property", "dir", "id", "hash"}

RUNNER = r"""
import json, math, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
resource.setrlimit(resource.RLIMIT_AS, (1 << 29, 1 << 29))
job = json.loads(sys.stdin.read())
import builtins
safe = {k: getattr(builtins, k) for k in job["builtins"]}
env = {"__builtins__": safe, "math": math}
out = []
try:
    exec(compile(job["code"], "<model>", "exec"), env)
    f = env.get("write_layer")
    if not callable(f):
        raise ValueError("the code does not define write_layer(layer)")
    for ctx in job["layers"]:
        try:
            t = f(ctx)
            out.append(t if isinstance(t, str) else "")
            if not isinstance(t, str):
                out[-1] = None
        except Exception as e:
            out.append({"error": f"{type(e).__name__}: {e}"[:300]})
    print(json.dumps({"ok": True, "layers": out}))
except Exception as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}))
"""


def static_problems(code: str):
    """Reasons to refuse the code before running it (empty = may run in the sandbox)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await,
                          ast.ClassDef)):
            bad.append(f"not allowed: {type(n).__name__}")
        elif isinstance(n, ast.Name) and (n.id.startswith("_") or n.id in BANNED_NAMES):
            bad.append(f"not allowed: name {n.id}")
        elif isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            bad.append(f"not allowed: attribute {n.attr}")
    return sorted(set(bad))[:5]


def run_program(code: str, layers: list, timeout=30):
    """Runs write_layer on each layer dict in an isolated process -> (texts or None per layer, error)."""
    bad = static_problems(code)
    if bad:
        return None, "; ".join(bad)
    job = json.dumps(dict(code=code, layers=layers, builtins=SAFE_BUILTINS))
    try:
        r = subprocess.run([sys.executable, "-I", "-S", "-c", RUNNER], input=job, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"the program ran longer than {timeout} s"
    try:
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return None, ("the program crashed: " + (r.stderr or "")[-300:]).strip()
    if not res["ok"]:
        return None, res["error"]
    return res["layers"], None


class LLMGcodeProgramWriter(LLMGcodeWriter):
    """The model writes one G-code program per correction; the same checks as LLMGcodeWriter."""

    def __init__(self, complete, name="llm", rounds=3, max_layers=60):
        super().__init__(complete, name=name, rounds=rounds, max_layers=max_layers)
        from .usage import labelled
        self.complete = labelled(complete, "write G-code program")

    def _write_layers(self, layers, k, layer_h, origin):
        ctxs, jobs = [], []
        for j, lay in enumerate(layers):
            jb, ctx = layer_context(lay, k + j + 1, layer_h, origin)
            jobs.append(jb)
            ctxs.append(ctx)
        example = dict(ctxs[0], paths=[dict(p, points=p["points"][:6] + (["..."] if len(p["points"]) > 6 else []))
                                       for p in ctxs[0]["paths"][:4]])
        done = [None] * len(layers)
        tries, code = [], ""
        for attempt in range(1, self.rounds + 1):
            todo = [j for j in range(len(layers)) if done[j] is None]
            user = json.dumps(dict(example_layer=example, layers_to_write=len(todo),
                                   previous_attempts=tries[-2:]), default=str)
            rec = dict(program_attempt=attempt, layers=len(todo))
            try:
                code = str(parse_reply(self.complete(SYSTEM, user))["code"])
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"[:300]
                self.transcript.append(rec)
                tries.append(dict(code="", problems=[f"no usable reply ({type(e).__name__})"]))
                continue
            texts, err = run_program(code, [ctxs[j] for j in todo])
            rec.update(code=code, code_lines=code.count("\n") + 1)
            problems = []
            if err:
                problems = [err]
            else:
                for j, t in zip(todo, texts):
                    no = k + j + 1
                    if not isinstance(t, str):
                        problems.append(f"layer {no}: " + (t.get("error") if isinstance(t, dict) else "no text returned"))
                        continue
                    text = t.strip() + "\n"
                    p = check_layer(text, layers[j], jobs[j], layer_h, origin)
                    back = read_back(text, layers[j], no, layer_h, origin) if not p else None
                    if back is not None:
                        match = iou(back.region, layers[j].region) if not back.region.is_empty else 0.0
                        if match < 0.95:
                            p.append(f"the printed shape matches the planned layer only {match:.0%} (need 95%)")
                    if p:
                        problems += [f"layer {no}: {q}" for q in p[:3]]
                    else:
                        done[j] = dict(layer=no, text=text, by=self.name, attempts=attempt, shape=back,
                                       shape_match=round(match, 4))
            rec.update(problems=problems[:10], accepted=sum(d is not None for d in done))
            self.transcript.append(rec)
            if all(d is not None for d in done):
                break
            tries.append(dict(code=code, problems=problems[:8]))
        for j in range(len(layers)):
            if done[j] is None:
                done[j] = dict(self._ours(layers[j], k + j + 1, layer_h, origin,
                                          tries[-1]["problems"] if tries else []), attempts=self.rounds)
        self.code = code
        return done
