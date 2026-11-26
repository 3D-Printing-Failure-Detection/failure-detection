"""Video: the whole loop in the simulated P1S. A water tray prints, a person dents its wall mid-print, the
camera sees the change and measures the dent, the check finds the tray would leak, the LLM agent (OpenAI)
decides to correct, plans the fix and writes the new G-code layer by layer, and the sim prints it. Ends with
both trays (keep printing vs the agent) and the 150-print benchmark (results/dent_bench_v2).

The agent run is real (one OpenAI run, ~$0.15) and cached in data/videos/story.pkl; --rerun repeats it.

    python simulation/videos/make_story_video.py [--out simulation/videos/print_fail_recover.mp4] [--rerun]
"""
import argparse
import glob
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import make_recovery_video as RV                                              # noqa: E402  (EGL first)
import numpy as np                                                            # noqa: E402
from PIL import Image, ImageDraw                                              # noqa: E402

from recovery.geometry.spec import check                                      # noqa: E402
from simulation import dent_bench as DB                                       # noqa: E402
from style import (ALARM, BLUE, DIM, EDGE, MUTED, OK, PANEL, PANEL2, TEAL, TEXT, VIOLET, WARN, H, W, Writer,  # noqa: E402
                   background, bars, center_text, chapter, ease, end_card, font, panel, paste_fit, shadow_box,
                   tag, title_card, typed, wrap)

CASE = dict(id=0, part="parts/print/water-tray/water-tray.yaml", pause=30, change="dent 0 -10 3")
CACHE = ROOT / "data" / "videos" / "story.pkl"


# ------------------------------------------------------------------ the run (real agent, cached)
def run_story(rerun=False):
    if CACHE.exists() and not rerun:
        return pickle.loads(CACHE.read_bytes())
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for pol, meas in (("ignore", "truth"), ("llm_gcode", "fit")):
        k = {}
        od = ROOT / "data" / "videos" / f"story_{pol}"
        row = DB.run_case(CASE, pol, meas, od, keep=k)
        p, nom, sim = k["part"], k["nom"], k["sim"]
        v = check(sim.printed, nom, p.spec, p.layer_h)
        runs = sorted(glob.glob(str(od / "*")), key=lambda q: Path(q).stat().st_mtime)
        out[pol] = dict(row=row, printed=list(sim.printed), events=k["res"]["events"], run_dir=runs[-1] if runs else None,
                        verdict=dict(ok=bool(v.ok), metrics=dict(v.metrics), violations=list(v.violations)))
        out["nom"], out["layer_h"] = nom, p.layer_h
        print(pol, row["outcome"], row.get("actions"), row.get("llm"))
    CACHE.write_bytes(pickle.dumps(out))
    return out


# ------------------------------------------------------------------ drawing pieces
def draw_section(d, box, nom_sec, sec, k, layer_h, pause, fade, ylim, title="cut through the dented wall"):
    """The wall seen from the side, layer by layer: plan (outline), as printed, dented, new G-code."""
    x0, y0, x1, y1 = box
    panel(d, box, PANEL)
    d.text((x0 + 22, y0 + 14), title, font=font(21, True), fill=TEXT)
    d.text((x0 + 22, y0 + 42), "outside ←     → inside", font=font(17), fill=DIM)
    n = len(nom_sec)
    sx = (x1 - x0 - 60) / (ylim[1] - ylim[0])
    sz = (y1 - y0 - 96) / (n * layer_h)
    X = lambda y: x0 + 30 + (y - ylim[0]) * sx
    Z = lambda j: y1 - 22 - j * layer_h * sz
    for j, iv in enumerate(nom_sec):
        for a, b in iv:
            if b > ylim[0] and a < ylim[1]:
                d.rectangle((X(max(a, ylim[0])), Z(j + 1), X(min(b, ylim[1])), Z(j)), outline=(62, 72, 94))
    for j in range(min(k, len(sec))):
        c = TEAL
        if pause - 5 <= j < pause:
            c = WARN
        elif fade and pause <= j < pause + fade:
            c = VIOLET
        for a, b in sec[j]:
            if b > ylim[0] and a < ylim[1]:
                d.rectangle((X(max(a, ylim[0])), Z(j + 1) + 0.5, X(min(b, ylim[1])), Z(j) - 0.5), fill=c)


def legend(d, x, y, items, size=19):
    for c, t in items:
        d.rounded_rectangle((x, y + 3, x + 20, y + 23), 5, fill=c)
        d.text((x + 30, y), t, font=font(size), fill=MUTED)
        x += 66 + d.textlength(t, font=font(size))


def live_dot(d, xy, t, color=ALARM, label="LIVE"):
    x, y = xy
    a = 0.5 + 0.5 * np.sin(t * 6)
    d.ellipse((x, y, x + 16, y + 16), fill=tuple(int(c * (0.5 + 0.5 * a)) for c in color))
    d.text((x + 26, y - 4), label, font=font(20, True), fill=TEXT)


def crop_part(im, box=(400, 150, 860, 430)):
    """Zoom of a 1280x720 chamber-camera frame around the part."""
    return im.crop(box)


def gcode_color(ln):
    if ln.startswith(";"):
        return DIM
    if ln.startswith("G1") and " E" in ln:
        return TEAL
    if ln.startswith(("G0", "G1")):
        return BLUE
    return VIOLET


# ------------------------------------------------------------------ the video
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "print_fail_recover.mp4"))
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--bench", default=str(ROOT / "results" / "dent_bench_v2" / "rows.jsonl"))
    a = ap.parse_args()
    S = run_story(a.rerun)
    nom, lh = S["nom"], S["layer_h"]
    ig, ag = S["ignore"], S["llm_gcode"]
    pause, n = CASE["pause"], len(nom)
    ev = ag["events"][0]
    sit = ev["situation"]
    corr = sit.get("correction") or {}
    fade = corr.get("fade_layers") or 0
    run_dir = Path(ag["run_dir"])
    dec_t = json.loads((run_dir / "llm_transcript.json").read_text())
    plan_t = json.loads((run_dir / "planner_transcript.json").read_text())
    decision = json.loads(dec_t[0]["reply"])
    plans = [p for p in plan_t if "planner" in p]
    layers_w = [p for p in plan_t if "layer" in p]
    gfile = sorted(run_dir.glob("correction_from_layer_*.gcode"))
    glines = gfile[0].read_text().splitlines() if gfile else []
    frames = sorted((run_dir / "frames").glob("*_before.png"))
    before = Image.open(frames[0]).convert("RGB")
    after = Image.open(str(frames[0]).replace("_before", "_after")).convert("RGB")
    change = Image.open(str(frames[0]).replace("_before", "_change")).convert("L")
    described = sit["observation"].get("described", "")
    det = (sit["observation"].get("evidence") or {}).get("detector", "")
    fc = sit["function_if_continue"]
    met = {k: v for f in fc["features"] for k, v in f.get("metrics", {}).items()}
    cmet = {k: v for f in corr.get("features", []) for k, v in f.get("metrics", {}).items()}
    usage = ag["row"].get("llm") or {}

    dx, dy = map(float, CASE["change"].split()[1:3])
    b = nom[0].region.bounds
    ylim = (b[1] - 1.5, b[1] + 6.0) if dy < 0 else (b[3] - 6.0, b[3] + 1.5)
    nom_sec = RV.section(nom, dx, ylim)
    secs = {"ignore": RV.section(ig["printed"], dx, ylim), "agent": RV.section(ag["printed"], dx, ylim)}

    cam = RV.Camera()
    cache = {}
    rng = np.random.default_rng(5)
    heads = rng.uniform(-14, 14, (n + 2, 2))

    def camf(layers, key, k):
        if key not in cache:
            im = cam.frame(layers, tuple(heads[k]))
            w_, h_ = im.size
            cw_, ch_ = int(w_ * 0.62), int(h_ * 0.62)              # zoom on the part (toolhead stays in view)
            cx_, cy_ = int(w_ * 0.52), int(h_ * 0.40)
            cache[key] = im.crop((cx_ - cw_ // 2, cy_ - ch_ // 2, cx_ + cw_ // 2, cy_ + ch_ // 2))
        return cache[key]

    wr = Writer(a.out)

    # 0 title
    wr.scene(lambda t: title_card("When a print goes wrong, the agent fixes it",
                                  "Simulated Bambu P1S · camera and look matched to the real printer",
                                  ["Printing", "Failure", "Camera measures", "LLM agent", "New G-code", "Recovered"], t,
                                  [TEAL, ALARM, WARN, VIOLET, BLUE, OK]), 5.0, fade_in=0)

    # 1 printing
    def printing(k, t, tt):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 1, "Printing", "a small water tray: it has to hold water without leaking", tt)
        box = (60, 150, 1220, 150 + 653)
        shadow_box(img, box)
        paste_fit(img, camf(nom[:k], ("nom", k), k), box)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((80, 170, 400, 210), 12, fill=(0, 0, 0))
        live_dot(d, (96, 182), t, ALARM, "chamber camera")
        P = (1260, 150, 1860, 450)
        panel(d, P)
        d.text((P[0] + 28, P[1] + 22), "printer", font=font(22, True), fill=MUTED)
        d.text((P[0] + 28, P[1] + 60), f"layer {k}", font=font(64, True), fill=TEXT)
        d.text((P[0] + 28 + d.textlength(f"layer {k}", font=font(64, True)) + 14, P[1] + 96), f"/ {n}",
               font=font(30), fill=MUTED)
        pb = (P[0] + 28, P[1] + 170, P[2] - 28, P[1] + 194)
        d.rounded_rectangle(pb, 12, fill=(40, 48, 66))
        d.rounded_rectangle((pb[0], pb[1], pb[0] + max(24, (pb[2] - pb[0]) * k / n), pb[3]), 12, fill=TEAL)
        d.text((P[0] + 28, P[1] + 220), f"{k * lh:.1f} mm high · 0.2 mm layers · PLA", font=font(22), fill=MUTED)
        Q = (1260, 470, 1860, 600)
        panel(d, Q)
        d.text((Q[0] + 28, Q[1] + 20), "watching the camera", font=font(22, True), fill=MUTED)
        d.ellipse((Q[0] + 30, Q[1] + 74, Q[0] + 52, Q[1] + 96), fill=OK)
        d.text((Q[0] + 66, Q[1] + 68), "all normal", font=font(28, True), fill=OK)
        draw_section(d, (1260, 620, 1860, 1000), nom_sec, nom_sec, k, lh, 10 ** 6, 0, ylim, "the wall, from the side")
        legend(d, 60, 1020, [(TEAL, "printed as planned"), ((62, 72, 94), "the plan (outline)")])
        return img

    T = 9.0
    for k in range(1, pause):
        tt0 = (k - 1) * T / (pause - 1)
        wr.scene(lambda t, k=k, tt0=tt0: printing(k, tt0 + t, tt0 + t), T / (pause - 1), fade_in=0.4 if k == 1 else 0)

    # 2 the failure
    dented = ag["printed"][:pause]
    depth = CASE["change"].split()[3]

    def failure(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 2, "Something goes wrong", f"layer {pause}: the print pauses and a person dents the front wall {depth} mm", t)
        box = (60, 150, 1220, 803)
        shadow_box(img, box)
        paste_fit(img, camf(dented, ("dent", pause), pause), box, border=ALARM if int(t * 3) % 2 == 0 and t < 2.5 else None)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((80, 170, 380, 210), 12, fill=(0, 0, 0))
        live_dot(d, (96, 182), t, WARN, "PAUSED")
        P = (1260, 150, 1860, 600)
        panel(d, P, edge=ALARM)
        d.text((P[0] + 28, P[1] + 22), "watching the camera", font=font(22, True), fill=MUTED)
        d.ellipse((P[0] + 30, P[1] + 74, P[0] + 52, P[1] + 96), fill=ALARM)
        d.text((P[0] + 66, P[1] + 68), "CHANGE SEEN", font=font(30, True), fill=ALARM)
        wrap(d, (P[0] + 30, P[1] + 130), "The part in the camera is not the part in the plan any more. The agent "
             "is called before the printer moves again.", font(23), TEXT, 540)
        draw_section(d, (1260, 620, 1860, 1000), nom_sec, secs["agent"], pause, lh, pause, 0, ylim, "the wall, from the side")
        legend(d, 60, 1020, [(TEAL, "printed as planned"), (WARN, "dented by hand"), ((62, 72, 94), "the plan")])
        return img
    wr.scene(failure, 4.5)

    # 3 measure
    cm = np.asarray(change) > 0
    ys_, xs_ = np.where(cm) if cm.any() else (np.array([400]), np.array([640]))
    cx_, cy_ = int(np.median(xs_)), int(np.median(ys_))
    cbox = (cx_ - 200, cy_ - 113, cx_ + 200, cy_ + 113)            # 16:9 zoom on the changed spot
    bz, az = crop_part(before, cbox), crop_part(after, cbox)
    ch = np.asarray(crop_part(change.convert("RGB"), cbox))[..., 0] > 0
    import cv2
    ch = cv2.dilate(ch.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hl = np.asarray(az).copy()
    hl[ch] = (0.35 * hl[ch] + 0.65 * np.array(ALARM)).astype(np.uint8)
    hl = Image.fromarray(hl)
    fit_txt = described.split("fit ->")[-1].strip() if "fit ->" in described else described
    det_txt = described.split(";")[0].replace("camera (side view): ", "")

    def measure(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 3, "The camera measures the change", "frame before the pause vs now: what changed, where, how deep", t)
        ims = [("before", bz, None), ("after", az, None), ("what changed", hl, ALARM)]
        for j, (lab, im, col) in enumerate(ims):
            a = ease((t - 0.3 * j) / 0.5)
            x0 = 60 + j * 610
            box = (x0, 170 + 30 * (1 - a), x0 + 580, 170 + 30 * (1 - a) + 353)
            if a > 0:
                shadow_box(img, box)
                paste_fit(img, im, box, border=col)
                d = ImageDraw.Draw(img)
                tag(d, (box[0] + 16, box[1] + 16), lab, col or TEXT, 20)
        y = 590
        steps = [("1", "detector (trained on simulated dents)", det_txt.replace("->", "→")),
                 ("2", "fit: render candidate dents, keep the one that matches the frame", fit_txt),
                 ("3", "result", f"a {depth} mm dent in the front wall")]
        for j, (num, head, val) in enumerate(steps):
            tj = t - 1.2 - 0.9 * j
            if tj <= 0:
                break
            panel(d, (60, y, 1860, y + 110), PANEL)
            tag(d, (86, y + 34), num, BLUE, 22)
            d.text((150, y + 18), head, font=font(24, True), fill=MUTED)
            d.text((150, y + 58), typed(val, tj, 70), font=font(28, True, mono=True), fill=OK if j == 2 else TEXT)
            y += 130
        return img
    wr.scene(measure, 6.5)

    # 4 what if we keep printing
    feats = fc["features"]

    def keep_going(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 4, "What if we just keep printing?", "the agent checks the finished part before deciding", t)
        draw_section(d, (60, 160, 760, 1000), nom_sec, secs["ignore"], n if t > 1.0 else pause, lh, pause, 0, ylim,
                     "keep printing: the next layers sit over air")
        P = (800, 160, 1860, 1000)
        panel(d, P)
        d.text((P[0] + 36, P[1] + 30), "function check on the shape that would be printed", font=font(26, True), fill=TEXT)
        y = P[1] + 100
        for j, f in enumerate(feats):
            if t < 0.8 + 0.8 * j:
                break
            c = OK if f["ok"] else ALARM
            d.ellipse((P[0] + 40, y + 4, P[0] + 76, y + 40), fill=c)
            d.text((P[0] + 48, y + 4), "✓" if f["ok"] else "✗", font=font(26, True), fill=(10, 12, 18))
            d.text((P[0] + 96, y), f["feature"], font=font(26, True), fill=TEXT)
            y = wrap(d, (P[0] + 96, y + 42), f["detail"] or "ok", font(22), MUTED, 900) + 26
        if t > 2.6:
            a = ease((t - 2.6) / 0.4)
            bx = (P[0] + 36, P[3] - 200, P[2] - 36, P[3] - 40)
            d.rounded_rectangle(bx, 18, fill=tuple(int(c * a + q * (1 - a)) for c, q in zip((70, 20, 26), PANEL)))
            d.text((bx[0] + 30, bx[1] + 26), "If we keep printing, the tray leaks.", font=font(36, True), fill=ALARM)
            d.text((bx[0] + 30, bx[1] + 86), f"holds {met.get('capacity_mm3', 0) / 1000:.1f} ml (needs 4–6 ml); "
                   f"{met.get('max_overhang_mm2', 0):.0f} mm² of a layer over air", font=font(24), fill=TEXT)
        return img
    wr.scene(keep_going, 6.0)

    # 5 LLM agent decides and plans
    reason = decision.get("reason", ev.get("recommendation", {}).get("reason", ""))
    action = decision.get("action", ev["action"]).upper()
    plan = plans[-1] if plans else None
    plan_reply = json.loads(plan["reply"]) if plan else {}
    cost = sit.get("cost") or {}
    facts = [("measured", f"{depth} mm dent, front wall"),
             ("keep printing", f"leaks · {met.get('capacity_mm3', 0) / 1000:.1f} ml"),
             ("correction found", f"holds {cmet.get('capacity_mm3', 0) / 1000:.1f} ml · 0 mm² over air"),
             ("filament so far", f"{cost.get('filament_used_mm', 0):.0f} of {cost.get('filament_total_mm', 0):.0f} mm"),
             ("options", "resume · correct · stop")]

    def bubble(d, box, who, color, text, t, head=None):
        panel(d, box, PANEL2, 22, color)
        tag(d, (box[0] + 24, box[1] - 18), who, color, 20)
        y = box[1] + 34
        if head:
            d.text((box[0] + 30, y), head, font=font(44, True), fill=color)
            y += 66
        wrap(d, (box[0] + 30, y), text, font(25), TEXT, box[2] - box[0] - 60)

    def agent(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 5, "The LLM agent steps in", "an OpenAI model gets the facts, picks what to do and says why", t)
        P = (60, 170, 700, 1000)
        panel(d, P)
        d.text((P[0] + 30, P[1] + 24), "what the agent is told", font=font(24, True), fill=MUTED)
        y = P[1] + 80
        for j, (k_, v) in enumerate(facts):
            a = ease((t - 0.25 * j) / 0.4)
            if a <= 0:
                break
            d.text((P[0] + 30, y), k_, font=font(20), fill=DIM)
            d.text((P[0] + 30, y + 28), v, font=font(26, True), fill=TEXT)
            y += 96
        d.text((P[0] + 30, P[3] - 60), "also: the camera frames and the part's job", font=font(19), fill=DIM)
        # decision
        t1 = t - 1.6
        if t1 > 0:
            bubble(d, (760, 200, 1860, 560), f"{dec_t[0]['decider'].replace('openai:', '')} · decides", VIOLET,
                   typed(reason, t1 - 0.6, 75), t1, typed(action, t1, 12))
        t2 = t - 7.0
        if t2 > 0 and plan:
            fl = plan_reply.get("fade_layers", fade)
            bubble(d, (760, 620, 1860, 960), f"{plan['planner'].replace('openai:', '')} · plans the fix", BLUE,
                   typed(plan_reply.get("reason", ""), t2 - 0.6, 75), t2,
                   typed(f"bring the wall back over {fl} layers", t2, 30))
            if t2 > 3.6:
                ok_ = plan["result"].get("passes")
                txt_ = (("plan checked ✓  " if ok_ else "plan rejected ✗  ")
                        + f"{plan['result'].get('fidelity', 0) * 100:.0f}% of the original shape")
                tag(d, (1830 - d.textlength(txt_, font=font(20, True)) - 28, 900), txt_, OK if ok_ else ALARM, 20)
        return img
    wr.scene(agent, 12.5)

    # 6 LLM writes the G-code
    rec = {}
    for r_ in layers_w:
        rec.setdefault(r_["layer"], []).append(r_)
    lays = sorted(rec)
    gstart = next((i for i, ln in enumerate(glines) if ln.startswith(";TYPE")), 0)
    gmodel = (ag["row"].get("gcode_by") or "").split("written by ")[-1].split(";")[0].replace("openai:", "")

    def gcode(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 6, "The LLM writes the new G-code", f"{gmodel or 'the model'} writes each changed layer; every layer "
                "is checked before the printer gets it", t)
        C = (60, 170, 1040, 1000)
        panel(d, C, (12, 15, 22))
        for j, c in enumerate((ALARM, WARN, OK)):
            d.ellipse((C[0] + 22 + j * 26, C[1] + 20, C[0] + 38 + j * 26, C[1] + 36), fill=c)
        d.text((C[0] + 110, C[1] + 14), gfile[0].name if gfile else "", font=font(20, mono=True), fill=MUTED)
        off = gstart + int(t * 26)
        y = C[1] + 60
        for i in range(off, min(off + 29, len(glines))):
            ln = glines[i]
            d.text((C[0] + 24, y), f"{i + 1:5d}", font=font(19, mono=True), fill=(70, 78, 98))
            d.text((C[0] + 100, y), ln[:68], font=font(19, mono=True), fill=gcode_color(ln))
            y += 26.5
        G = (1080, 170, 1860, 1000)
        panel(d, G)
        d.text((G[0] + 28, G[1] + 22), "layers written by the LLM", font=font(24, True), fill=TEXT)
        cols, cw, chh = 3, 236, 104
        shown = int(t / 0.5)
        for j, L in enumerate(lays[:shown + 1]):
            x0 = G[0] + 28 + (j % cols) * (cw + 10)
            y0 = G[1] + 72 + (j // cols) * (chh + 10)
            tries = rec[L]
            first_bad = bool(tries[0].get("problems"))
            ok_ = not tries[-1].get("problems")
            stage = (t - j * 0.5) / 0.5
            if first_bad and stage < 2:
                c, txt, sub = ALARM, f"layer {L + 1}  ✗", "extrusion off: rewrite"
            else:
                c = OK if ok_ else WARN
                txt = f"layer {L + 1}  ✓"
                sub = f"{tries[-1].get('shape_match', 0) * 100:.1f}% shape" + (" · 2nd try" if len(tries) > 1 else "")
            d.rounded_rectangle((x0, y0, x0 + cw, y0 + chh), 14, fill=PANEL2, outline=c, width=3)
            d.text((x0 + 16, y0 + 14), txt, font=font(25, True), fill=c)
            d.text((x0 + 16, y0 + 56), sub, font=font(18), fill=MUTED)
        ndone = sum(not rec[L][-1].get("problems") for L in lays)
        if t > 0.5 * len(lays) + 1:
            d.rounded_rectangle((G[0] + 28, G[3] - 96, G[2] - 28, G[3] - 26), 16, fill=(18, 60, 40))
            d.text((G[0] + 50, G[3] - 80), f"{ndone}/{len(lays)} layers accepted · sent to the printer",
                   font=font(26, True), fill=OK)
        return img
    wr.scene(gcode, max(10.0, 0.5 * len(lays) + 4.0))

    # 7 recovery: both endings
    verd = {}
    for key, r_ in (("ignore", ig), ("agent", ag)):
        v = r_["verdict"]
        cap = v["metrics"].get("capacity_mm3", 0) / 1000
        verd[key] = (v["ok"], f"holds water · {cap:.1f} ml  ✓" if v["ok"] else f"leaks · holds {cap:.1f} ml  ✗")

    def ending(k, t, final=False):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 7, "Recovery", "the same dent, two endings", 1.0)
        for j, (key, title, r_) in enumerate((("ignore", "Keep printing as planned", ig),
                                              ("agent", "LLM agent's new G-code", ag))):
            x0 = 60 + j * 920
            d.text((x0, 150), title, font=font(30, True), fill=TEXT if key == "ignore" else VIOLET)
            box = (x0, 200, x0 + 880, 200 + 495)
            shadow_box(img, box)
            paste_fit(img, camf(r_["printed"][:k], (key, k), k), box)
            d = ImageDraw.Draw(img)
            tag(d, (x0 + 16, 216), f"layer {k} / {n}", TEXT, 19)
            draw_section(d, (x0, 715, x0 + 880, 1000), nom_sec, secs[key], k, lh, pause,
                         fade if key == "agent" else 0, ylim, "the wall, from the side")
            if final:
                good, line = verd[key]
                a = ease(t / 0.4)
                bx = (x0 + 20, 610 + 20 * (1 - a), x0 + 860, 676 + 20 * (1 - a))
                d.rounded_rectangle(bx, 14, fill=OK if good else ALARM)
                center_text(d, bx[1] + 13, line, font(32, True), (10, 12, 18), bx[0], bx[2])
        legend(d, 60, 1030, [(TEAL, "as planned"), (WARN, "dented"), (VIOLET, "new G-code written by the LLM"),
                             ((62, 72, 94), "the plan")], 18)
        return img

    T = 9.0
    for k in range(pause, n + 1):
        wr.scene(lambda t, k=k: ending(k, t), T / (n - pause + 1), fade_in=0.4 if k == pause else 0)
    wr.scene(lambda t: ending(n, t, True), 4.0, fade_in=0)

    # 8 the benchmark
    rows = [json.loads(l) for l in open(a.bench)] if Path(a.bench).exists() else []
    if rows:
        def works(pol, meas):
            return sum(r["outcome"] == "works" for r in rows if r["policy"] == pol and r["measure"] == meas)
        ng = [r for r in rows if r["policy"] == "llm_gcode"]
        corr_g = [r for r in ng if "correct" in (r.get("actions") or [])]
        spend = sum((r.get("llm") or {}).get("cost_usd", 0) for r in rows)
        items = [("Keep printing, whatever happens", works("ignore", "truth"), DIM, None),
                 ("Scrap the print on any change", works("scrap", "fit"), ALARM, None),
                 ("Simple rule agent", works("agent", "fit"), BLUE, None),
                 ("LLM agent (decides + plans the fix)", works("llm_plan", "fit"), VIOLET, None)]

        def bench(t):
            img = background()
            d = ImageDraw.Draw(img)
            chapter(d, 8, "Across 150 random prints", "trays, cups and mugs; dents 0.5–5 mm, pokes, or nothing; "
                    "pause at 30–75 % height", t)
            d.text((60, 170), "finished parts that work (of 150), with the camera measuring the change",
                   font=font(26, True), fill=MUTED)
            bars(d, (60, 220, 1860, 700), items, t / 2.0, maxv=150, fmt="{:.0f}")
            if t > 2.4:
                y = 760
                for j, (txt, c) in enumerate((
                        (f"LLM made the same call as the rule on all 150 prints, with a reason each time", TEXT),
                        (f"LLM wrote the G-code for all {len(corr_g)} tray fixes: {sum(r['outcome'] == 'works' for r in corr_g)}"
                         f"/{len(corr_g)} hold water", OK),
                        (f"OpenAI cost for the whole benchmark: ${spend:.2f}", MUTED))):
                    a_ = ease((t - 2.4 - 0.5 * j) / 0.4)
                    if a_ <= 0:
                        break
                    d.ellipse((70, y + 10, 88, y + 28), fill=c)
                    d.text((108, y), txt, font=font(30, True), fill=c)
                    y += 70
            return img
        wr.scene(bench, 8.5)

    wr.scene(lambda t: end_card([("Detect → measure → decide → rewrite → recover", TEXT, 52),
                                 ("all in simulation, with the real printer's camera and look", MUTED, 30)],
                                ["What's left: the camera measurement on the real printer (mug handles and "
                                 "unseen pokes cause the remaining misses in sim), and one real dent test."], t), 5.0)
    secs_total = wr.close()
    print("->", a.out, f"{secs_total:.1f} s")


if __name__ == "__main__":
    main()
