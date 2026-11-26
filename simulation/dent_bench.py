"""Recovery benchmark on the simulated P1S: a person dents or pokes a container mid-print; what happens
to the finished part under each policy?

Each case: part, pause layer, change ('dent X Y DEPTH' / 'poke X Y' / 'none'). Policies:
- ignore   resume as planned, whatever happened
- scrap    stop whenever the measurement says something changed
- agent    the rules decider: resume if the part still works, correct (new G-code for the rest) if
           the correction works, else stop

Measurement: 'truth' gives the agent the exact change (upper bound); 'camera' uses the side-view dent
detector on the rendered before/after frames (kind, wall, position) with the true depth typed in, as
on the real printer. The finished part is checked against its function spec on the shape actually
printed (recovery/geometry/spec.py: closed walls, no leak between layers, capacity).

    python -m simulation.dent_bench --n 150 --measure truth fit --out results/dent_bench
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from recovery.agent import ActionGate, AutoApprover, PrinterTools, RuleDecider, run_agent
from recovery.agent.loop import DentTest
from recovery.agent.measure import FitSideViewMeasure, ScriptedMeasure, SideViewMeasure
from recovery.agent.rehearse import PlannedPauseSim
from recovery.geometry.spec import check
from recovery.parts import get_part

PARTS = ("parts/print/water-tray/water-tray.yaml", "parts/cup.yaml", "parts/mug.yaml")
POLICIES = ("ignore", "scrap", "agent", "llm", "llm_plan", "llm_gcode", "llm_prog", "cascade_prog")
# llm        OpenAI decides (resume / correct / stop); the correction comes from the search, as for "agent"
# llm_plan   OpenAI decides and proposes the correction (fade length), the checks accept or reject it
# llm_gcode  as llm_plan, and a model writes the changed layers' G-code; the sim prints it read back
# llm_prog   as llm_plan, and the model writes ONE program that writes those layers (program-aided, sandboxed)
# cascade_prog  llm_prog, but the decision goes to the model only when the checks leave it open
#            (recovery/agent/deciders.ambiguity); otherwise the rules decide
DEPTHS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)


class Fixed:
    def __init__(self, policy):
        self.policy, self.name = policy, policy

    def decide(self, situation, options):
        ids = {o["id"] for o in options}
        go_on = "resume" if "resume" in ids else "continue"
        if self.policy == "ignore":
            return dict(action=go_on, reason="ignore", source=self.name)
        changed = situation["observation"].get("described") or ""
        seen = any(w in changed.split("->")[-1] for w in ("dent", "poke"))
        return dict(action="stop" if seen else go_on, reason="scrap on any change", source=self.name)


def cases(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        path = PARTS[i % len(PARTS)]
        p = get_part(path)
        nom = p.layers()
        base = int(round((p.spec.get("container") or {}).get("base_h", 1.0) / p.layer_h))
        pause = int(rng.integers(max(base + 6, int(0.3 * len(nom))), int(0.75 * len(nom))))
        r = rng.random()
        th = rng.uniform(0, 2 * np.pi)
        x, y = 100 * np.cos(th), 100 * np.sin(th)               # nearest outer wall in that direction
        lay = nom[pause - 1].region
        cx, cy = lay.centroid.x, lay.centroid.y
        x, y = cx + x, cy + y
        if r < 0.1:
            change = "none"
        elif r < 0.25:
            change = f"poke {x:.1f} {y:.1f}"
        else:
            change = f"dent {x:.1f} {y:.1f} {DEPTHS[rng.integers(len(DEPTHS))]:g}"
        out.append(dict(id=i, part=path, pause=pause, change=change))
    return out


class CachedMeasure:
    """The same measurement for every policy of a case: the frames are rendered with the case's seed, so the
    camera measurement is deterministic; it is computed once and kept on disk (the fit takes ~25 s)."""

    def __init__(self, inner, path):
        self.inner, self.path, self.evidence = inner, Path(path), None

    def __call__(self, tools):
        import pickle
        if self.path.exists():
            new, desc, self.evidence = pickle.loads(self.path.read_bytes())
            return new, desc
        new, desc = self.inner(tools)
        self.evidence = getattr(self.inner, "evidence", None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(pickle.dumps((new, desc, self.evidence)))
        return new, desc


def run_case(c, policy, measure, out_dir, dent_ckpt="runs/dent", keep=None, cache_dir=None):
    """One case under one policy -> a result row. keep (a dict) also gets the sim, the agent's result and the
    nominal layers, for the videos."""
    p = get_part(c["part"])
    nom = p.layers()
    pr = PlannedPauseSim(nom, None, seed=c["id"], pause_at=c["pause"])
    tools = PrinterTools(pr, p)
    if measure == "truth":
        m = ScriptedMeasure(c["change"])
    else:
        depth = float(c["change"].split()[3]) if c["change"].startswith("dent") else 1.5
        M = FitSideViewMeasure if measure == "fit" else SideViewMeasure
        m = M(dent_ckpt, depth=lambda wall, x, y: depth)
        if cache_dir:
            m = CachedMeasure(m, Path(cache_dir) / f"{c['id']:04d}_{c['pause']}_{measure}.pkl")
    applied = {}
    test = DentTest(person=lambda: applied.setdefault("new", pr.user_change(c["change"])), measure=m)
    usage, planner = None, None
    if policy.startswith("llm") or policy == "cascade_prog":
        from recovery.agent.cli import GCODE_MODEL, OPENAI_MODEL, load_dotenv, make_decider, make_planner
        from recovery.agent.deciders import openai_complete
        from recovery.agent.usage import Usage
        import os
        load_dotenv()
        usage = Usage()
        dec = make_decider("openai", openai_model=OPENAI_MODEL, usage=usage)
        kind = dict(llm="search", llm_plan="llm", llm_gcode="gcode", llm_prog="program", cascade_prog="program")[policy]
        gc = None
        if kind in ("gcode", "program"):
            gc = (openai_complete("https://api.openai.com", GCODE_MODEL, timeout=600,
                                  api_key=os.environ["OPENAI_API_KEY"], usage=usage), f"openai:{GCODE_MODEL}")
        planner = make_planner(kind, dec, gc)
        if policy == "cascade_prog":
            from recovery.agent.deciders import CascadeDecider
            dec = CascadeDecider(dec)
    else:
        dec = RuleDecider() if policy == "agent" else Fixed(policy)
    gate = ActionGate(tools, AutoApprover(), log=lambda *a: None)
    t0 = time.time()
    res = run_agent(tools, dec, gate, out_dir=str(out_dir), dent_test=test, monitor=False, log=lambda *a: None,
                    planner=planner, usage=usage)
    if keep is not None:
        keep.update(sim=pr, res=res, nom=nom, part=p)
    actions = [e["action"] for e in res["events"]]
    extra = {}
    if res["events"]:
        e = res["events"][0]
        extra["source"] = (e.get("recommendation") or {}).get("source")
        corr = e["situation"].get("correction") or {}
        extra["planned_by"] = corr.get("planned_by")
        extra["fade"] = corr.get("fade_layers")
        extra["gcode_by"] = corr.get("gcode_by")
        extra["reason"] = (e.get("recommendation") or {}).get("reason")
        extra["escalated"] = (e.get("recommendation") or {}).get("escalated")
        gb = corr.get("gcode_layers") or []
        extra["gcode_layers_by_model"] = sum(1 for q in gb if q.get("by") != "our writer") if gb else None
    if usage is not None:
        extra["llm"] = usage.totals()["total"]
    described = res["events"][0]["situation"]["observation"].get("described") if res["events"] else None
    if pr.cancelled:
        outcome, ok = "scrapped", False
    else:
        truth = check(pr.printed, nom, p.spec, p.layer_h)
        ok = bool(truth.ok)
        outcome = "works" if ok else "defective"
    return dict(c, policy=policy, measure=measure, actions=actions, described=described, outcome=outcome,
                layers_done=int(pr.n_done), layers_total=len(nom), secs=round(time.time() - t0, 1), **extra)


def summarise(rows):
    """Per measure and policy: works / scrapped / defective, and rescues (agent works where ignore did not)."""
    out = {}
    by = {(r["measure"], r["policy"], r["id"]): r for r in rows}
    for r in rows:
        if r["policy"] == "ignore":
            for meas in {q["measure"] for q in rows}:
                by.setdefault((meas, "ignore", r["id"]), r)
    for meas in sorted({r["measure"] for r in rows}):
        s = {}
        for pol in POLICIES:
            rs = [r for r in rows if r["measure"] == meas and r["policy"] == pol]
            if rs:
                s[pol] = {k: sum(r["outcome"] == k for r in rs) for k in ("works", "scrapped", "defective")} | dict(n=len(rs))
        ids = sorted({r["id"] for r in rows if r["measure"] == meas})
        s.setdefault("ignore", {k: sum(by[(meas, "ignore", i)]["outcome"] == k for i in ids if (meas, "ignore", i) in by)
                                for k in ("works", "scrapped", "defective")})
        bad = [i for i in ids if (meas, "ignore", i) in by and by[(meas, "ignore", i)]["outcome"] != "works"]
        s["ignore_fails"] = len(bad)
        s["agent_rescues"] = sum(by.get((meas, "agent", i), {}).get("outcome") == "works" for i in bad)
        good = [i for i in ids if (meas, "ignore", i) in by and by[(meas, "ignore", i)]["outcome"] == "works"]
        s["agent_breaks_or_scraps_good"] = sum(by.get((meas, "agent", i), {}).get("outcome") != "works" for i in good)
        s["scrap_scraps_good"] = sum(by.get((meas, "scrap", i), {}).get("outcome") != "works" for i in good)
        out[meas] = s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--measure", nargs="+", default=["truth", "camera"], choices=["truth", "camera", "fit"])
    ap.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
    ap.add_argument("--ids", type=int, nargs="*", help="only these case ids")
    ap.add_argument("--dent-model", default="runs/dent")
    ap.add_argument("--out", default="results/dent_bench")
    ap.add_argument("--cache-measure", action="store_true", help="measure each case once, share it across policies")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = set()
    rows = []
    if rows_path.exists():
        rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
        done = {(r["id"], r["policy"], r["measure"]) for r in rows}
    cs = cases(a.n, a.seed)
    (out / "cases.json").write_text(json.dumps(cs, indent=1))
    with rows_path.open("a") as f:
        for c in cs:
            if a.ids and c["id"] not in a.ids:
                continue
            for meas in a.measure:
                for pol in a.policies:
                    if (c["id"], pol, meas) in done:
                        continue
                    try:
                        r = run_case(c, pol, meas, out / "runs" / f"{c['id']:03d}_{meas}_{pol}", a.dent_model,
                                     cache_dir=out / "measure_cache" if a.cache_measure else None)
                    except Exception as e:                       # keep going; the row records the error
                        r = dict(c, policy=pol, measure=meas, outcome="error", error=f"{type(e).__name__}: {e}")
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(f"{c['id']:3d} {Path(c['part']).stem:10s} L{c['pause']:<3d} {c['change']:24s} "
                          f"{meas:6s} {pol:6s} -> {r.get('actions')} {r['outcome']}", flush=True)
    summ = summarise(rows)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
