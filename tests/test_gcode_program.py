"""Program-aided G-code writer: sandbox refusals and limits, and the cascade decider's escalation."""
from recovery.agent.deciders import CascadeDecider, RuleDecider, ambiguity
from recovery.agent.gcode_program import run_program, static_problems

GOOD = '''
def write_layer(layer):
    out = []
    for p in layer["paths"]:
        x0, y0 = p["points"][0]
        out.append("G0 X{:.3f} Y{:.3f} F7200".format(x0, y0))
        for x, y in p["points"][1:]:
            e = math.hypot(x - x0, y - y0) * p["e_per_mm"]
            out.append("G1 X{:.3f} Y{:.3f} E{:.5f} F1800".format(x, y, e))
            x0, y0 = x, y
    return "\\n".join(out)
'''
LAYER = dict(z=1.0, paths=[dict(feature="Outer wall", e_per_mm=0.03, points=[[0, 0], [3, 4]])])


def test_program_runs_in_sandbox():
    texts, err = run_program(GOOD, [LAYER, LAYER])
    assert err is None and len(texts) == 2
    assert texts[0].splitlines()[-1] == "G1 X3.000 Y4.000 E0.15000 F1800"


def test_refuses_imports_and_dunders():
    assert static_problems("import os\ndef write_layer(l): return ''")
    assert static_problems("def write_layer(l): return ().__class__.__name__")
    assert static_problems("def write_layer(l): return open('/etc/passwd').read()")
    texts, err = run_program("import os\ndef write_layer(l): return ''", [LAYER])
    assert texts is None and "Import" in err


def test_no_builtins_beyond_whitelist_and_time_limit():
    _, err = run_program("def write_layer(l):\n    return str(__import__)", [LAYER])
    assert err                                            # refused statically (name starts with _)
    texts, err = run_program("def write_layer(l):\n    while True: pass", [LAYER], timeout=3)
    assert texts is None and err


def _sit(described, continue_ok=True, fidelity=None, overhang=0.0, evidence=""):
    s = dict(observation=dict(label="dent test", described=described, evidence=dict(detector=evidence)),
             function_if_continue=dict(continue_ok=continue_ok, features=[
                 dict(feature="supported", ok=True, detail="", metrics=dict(max_overhang_mm2=overhang))]))
    if fidelity is not None:
        s["correction"] = dict(fade_layers=10, fidelity=fidelity, features=[])
    return s


class _Boom:
    name = "llm"

    def decide(self, situation, options):
        raise AssertionError("the model must not be called")


OPTS = [dict(id="resume"), dict(id="stop")]


def test_cascade_skips_the_model_when_the_checks_settle_it():
    s = _sit("camera (side view): dent, front wall -> 'dent 0 -10 3'; fit -> 'dent 0 -10 3'")
    assert ambiguity(s, OPTS) == []
    out = CascadeDecider(_Boom()).decide(s, OPTS)
    assert out["action"] == "resume" and out["escalated"] == []


def test_cascade_escalates_on_disagreement_low_fidelity_and_margins():
    assert ambiguity(_sit("camera (side view): none; fit -> 'poke 1 2'"), OPTS)
    assert ambiguity(_sit("camera (side view): dent; fit -> 'dent 1 2 3'", fidelity=0.6), OPTS)
    assert ambiguity(_sit("camera (side view): dent; fit -> 'dent 1 2 3'", overhang=5.9), OPTS)
    s = _sit("camera (side view): none; fit -> 'poke 1 2'")
    out = CascadeDecider(RuleDecider()).decide(s, OPTS)    # the "model" here is the rules: just check the path
    assert out["escalated"]
