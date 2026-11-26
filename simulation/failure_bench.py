"""100 failures: how many does the camera detect, and how many does the agent turn into working parts?

A failure here is a print that a person dents or pokes mid-print and that would NOT work if the printer
simply carried on (checked by printing it on in the sim, policy "ignore", with the exact change). Random
cases (simulation/dent_bench.cases: tray, cup, mug; dent 0.5-5 mm, poke, pause at 30-75 % height) are
screened until `--failures` of them fail. Each is then run with every policy, the camera measuring the
change ("fit": detector + render-and-compare, computed once per case and shared by the policies).

  detected   the camera measurement reports a change (dent or poke) at the pause
  kind right ... and calls it the right kind (dent vs poke)
  recovered  the finished part works (spec check on the shape actually printed)
  stopped    the agent stopped the print (filament saved; the right call for a poke through the wall,
             which no new G-code can close)

    python -m simulation.failure_bench --failures 100 --policies agent llm_prog cascade_prog
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from . import dent_bench as DB


def detected(r):
    d = r.get("described") or ""
    if "fit" in d:
        return "fit: no change" not in d
    return bool(d) and "side view): none" not in d


def kind_right(r):
    d = r.get("described") or ""
    fit = d.split("fit -> '")[-1] if "fit -> '" in d else ""
    return detected(r) and fit.split(" ")[0] == r["change"].split()[0]


def summarise(rows, failures):
    ids = set(failures)
    out = dict(failures=len(ids))
    by_kind = Counter(r["change"].split()[0] for r in rows if r["policy"] == "ignore" and r["id"] in ids)
    out["failures_by_kind"] = dict(by_kind)
    out["failures_by_part"] = dict(Counter(Path(r["part"]).stem for r in rows if r["policy"] == "ignore" and r["id"] in ids))
    for pol in sorted({r["policy"] for r in rows} - {"ignore"}):
        rs = [r for r in rows if r["policy"] == pol and r["id"] in ids and r["outcome"] != "error"]
        if not rs:
            continue
        n = len(rs)
        c = Counter(r["outcome"] for r in rs)
        llm = [r.get("llm") or {} for r in rs]
        s = dict(n=n, detected=sum(detected(r) for r in rs), kind_right=sum(kind_right(r) for r in rs),
                 recovered=c["works"], stopped=c["scrapped"], defective=c["defective"],
                 errors=sum(r["outcome"] == "error" for r in rows if r["policy"] == pol and r["id"] in ids),
                 recovered_dents=sum(r["outcome"] == "works" for r in rs if r["change"].startswith("dent")),
                 dents=sum(r["change"].startswith("dent") for r in rs),
                 pokes_stopped=sum(r["outcome"] == "scrapped" for r in rs if r["change"].startswith("poke")),
                 pokes=sum(r["change"].startswith("poke") for r in rs),
                 llm_calls=sum(u.get("calls", 0) for u in llm), llm_cost_usd=round(sum(u.get("cost_usd", 0) for u in llm), 4),
                 escalated=sum(bool(r.get("escalated")) for r in rs),
                 corrections=sum("correct" in (r.get("actions") or []) for r in rs),
                 gcode_layers_by_model=sum(r.get("gcode_layers_by_model") or 0 for r in rs),
                 mean_secs=round(sum(r.get("secs", 0) for r in rs) / n, 1))
        s["by_part"] = {p: dict(n=sum(Path(r["part"]).stem == p for r in rs),
                                recovered=sum(Path(r["part"]).stem == p and r["outcome"] == "works" for r in rs))
                        for p in sorted({Path(r["part"]).stem for r in rs})}
        out[pol] = s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--failures", type=int, default=100)
    ap.add_argument("--pool", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--measure", default="fit", choices=["truth", "camera", "fit"])
    ap.add_argument("--policies", nargs="+", default=["agent", "llm_prog", "cascade_prog"],
                    choices=[p for p in DB.POLICIES if p != "ignore"])
    ap.add_argument("--dent-model", default="runs/dent")
    ap.add_argument("--out", default="results/failure_bench")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()] if rows_path.exists() else []
    done = {(r["id"], r["policy"], r["measure"]) for r in rows}
    cs = DB.cases(a.pool, a.seed)
    (out / "cases.json").write_text(json.dumps(cs, indent=1))
    with rows_path.open("a") as f:
        def run(c, pol, meas):
            if (c["id"], pol, meas) in done:
                return next(r for r in rows if (r["id"], r["policy"], r["measure"]) == (c["id"], pol, meas))
            try:
                r = DB.run_case(c, pol, meas, out / "runs" / f"{c['id']:03d}_{meas}_{pol}", a.dent_model,
                                cache_dir=out / "measure_cache")
            except Exception as e:
                r = dict(c, policy=pol, measure=meas, outcome="error", error=f"{type(e).__name__}: {e}")
            rows.append(r)
            done.add((c["id"], pol, meas))
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{c['id']:3d} {Path(c['part']).stem:10s} L{c['pause']:<3d} {c['change']:24s} {meas:5s} {pol:12s} "
                  f"-> {r.get('actions')} {r['outcome']}  {(r.get('llm') or {}).get('cost_usd', '')}", flush=True)
            return r

        failures = []
        for c in cs:                                    # screen: which cases fail if nobody acts?
            if len(failures) >= a.failures:
                break
            if run(c, "ignore", "truth")["outcome"] == "defective":
                failures.append(c["id"])
        (out / "failures.json").write_text(json.dumps(failures))
        print(f"{len(failures)} failures", flush=True)
        for c in cs:
            if c["id"] in failures:
                for pol in a.policies:
                    run(c, pol, a.measure)
    summ = summarise(rows, failures)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
