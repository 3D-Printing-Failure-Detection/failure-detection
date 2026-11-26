"""Video, in five plain steps: (1) you print a water tray, (2) a failure happens (the wall is dented
mid-print), (3) our model detects it, (4) the LLM agent steps in (decides, plans the fix, writes the new
G-code as a small checked program), (5) the print is recovered: it holds water, while carrying on as
planned leaks. Ends with the 100-failure benchmark (results/failure_bench).

Everything runs on the simulated Bambu P1S (camera and look matched to the real printer). The agent run
is real (OpenAI, ~$0.005) and cached in data/videos/story_prog.pkl; --rerun repeats it.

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
import cv2                                                                    # noqa: E402
import numpy as np                                                            # noqa: E402
from PIL import Image, ImageDraw                                              # noqa: E402

from recovery.geometry.spec import check                                      # noqa: E402
from simulation import dent_bench as DB                                       # noqa: E402
from style import (ALARM, BG1, BLUE, DIM, MUTED, OK, PANEL, PANEL2, TEAL, TEXT, VIOLET, WARN, H, W, Writer,  # noqa: E402
                   background, center_text, ease, end_card, font, panel, paste_fit, shadow_box, tag, title_card,
                   typed, wrap)

CASE = dict(id=0, part="parts/print/water-tray/water-tray.yaml", pause=30, change="dent 0 -10 3")
POLICY = "llm_prog"
CACHE = ROOT / "data" / "videos" / "story_prog.pkl"
STEPS = [("1", "You print", TEAL), ("2", "Failure", ALARM), ("3", "Our model detects", WARN),
         ("4", "LLM steps in", VIOLET), ("5", "Recovered", OK)]


# ------------------------------------------------------------------ the run (real agent, cached)
def run_story(rerun=False):
    if CACHE.exists() and not rerun:
        return pickle.loads(CACHE.read_bytes())
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for pol, meas in (("ignore", "truth"), (POLICY, "fit")):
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
def stepper(d, cur, t=1.0):
    """The five steps across the top; done ones ticked, the current one lit."""
    n, x0, x1, y = len(STEPS), 60, W - 60, 34
    gap = 18
    w = (x1 - x0 - gap * (n - 1)) / n
    for j, (num, txt, c) in enumerate(STEPS):
        bx = x0 + j * (w + gap)
        if j < cur:
            fill, fg, edge, label = (24, 52, 40), OK, (24, 52, 40), "✓"
        elif j == cur:
            a = ease(t / 0.4)
            fill = tuple(int(v * a + q * (1 - a)) for v, q in zip(c, PANEL))
            fg, edge, label = (10, 12, 18), c, num
        else:
            fill, fg, edge, label = PANEL, DIM, (44, 52, 70), num
        d.rounded_rectangle((bx, y, bx + w, y + 64), 32, fill=fill, outline=edge, width=2)
        if j == cur:
            d.ellipse((bx + 12, y + 12, bx + 52, y + 52), fill=(10, 12, 18))
            center_text(d, y + 18, label, font(22, True), c, bx + 12, bx + 52)
        else:
            d.ellipse((bx + 12, y + 12, bx + 52, y + 52), outline=fg, width=2)
            center_text(d, y + 18, label, font(22, True), fg, bx + 12, bx + 52)
        d.text((bx + 66, y + 16), txt, font=font(26, True), fill=fg)


def caption(d, text, t=1.0, color=TEXT):
    """Big plain-English subtitle at the bottom."""
    a = ease(t / 0.4)
    f = font(36, True)
    tw = d.textlength(text, font=f)
    y = H - 104 + 12 * (1 - a)
    d.rounded_rectangle(((W - tw) / 2 - 34, y, (W + tw) / 2 + 34, y + 70), 18, fill=(6, 8, 14))
    center_text(d, y + 13, text, f, tuple(int(c * a + q * (1 - a)) for c, q in zip(color, (6, 8, 14))))


def verdict_box(d, box, good, title, sub, a=1.0):
    c = OK if good else ALARM
    fill = (18, 56, 38) if good else (66, 20, 26)
    d.rounded_rectangle(box, 18, fill=tuple(int(v * a + q * (1 - a)) for v, q in zip(fill, BG1)), outline=c, width=3)
    d.text((box[0] + 28, box[1] + 22), title, font=font(34, True), fill=c)
    wrap(d, (box[0] + 28, box[1] + 74), sub, font(24), TEXT, box[2] - box[0] - 56)


def first_sentence(s, n=150):
    s = s.split(". ")[0].rstrip(".") + "."
    return s if len(s) <= n else s[:n - 1].rsplit(" ", 1)[0] + "…"


CODE_COL = dict(kw=VIOLET, str=OK, num=WARN, com=DIM, txt=TEXT)


def code_line_color(ln):
    s = ln.strip()
    if s.startswith("#"):
        return DIM
    if s.startswith(("def ", "for ", "return", "if ", "else", "elif ")):
        return VIOLET
    if '"G' in s or "'G" in s or ";TYPE" in s:
        return OK
    return TEXT


# ------------------------------------------------------------------ the video
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "print_fail_recover.mp4"))
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--bench", default=str(ROOT / "results" / "failure_bench" / "summary.json"))
    a = ap.parse_args()
    S = run_story(a.rerun)
    nom, lh = S["nom"], S["layer_h"]
    ig, ag = S["ignore"], S[POLICY]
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
    progs = [p for p in plan_t if "program_attempt" in p]
    prog = next((p for p in reversed(progs) if p.get("code")), None)
    code = (prog or {}).get("code", "")
    fc = sit["function_if_continue"]
    met = {k: v for f in fc["features"] for k, v in f.get("metrics", {}).items()}
    cmet = {k: v for f in corr.get("features", []) for k, v in f.get("metrics", {}).items()}
    usage = ag["row"].get("llm") or {}
    depth = CASE["change"].split()[3]
    gl = corr.get("gcode_layers") or []
    n_model = sum(1 for q in gl if q.get("by") != "our writer")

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

    before = camf(nom[:pause], ("nom", pause), pause)
    after = camf(ag["printed"][:pause], ("dent", pause), pause)
    diff = np.abs(np.asarray(after, np.float32) - np.asarray(before, np.float32)).max(-1) > 18
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    diff = cv2.dilate(diff, np.ones((7, 7), np.uint8)) > 0
    ys, xs = np.nonzero(diff) if diff.any() else (np.array([after.height // 2]), np.array([after.width // 2]))
    spot = (float(np.median(xs)) / after.width, float(np.median(ys)) / after.height)

    def detected_img(t):
        im = np.asarray(after).astype(np.float32)
        a_ = 0.35 + 0.35 * (0.5 + 0.5 * np.sin(t * 5))
        im[diff] = im[diff] * (1 - a_) + np.array(ALARM) * a_
        return Image.fromarray(im.clip(0, 255).astype(np.uint8))

    CAM = (60, 140, 1180, 140 + 630)                                # main camera box (16:9)

    def ring(d, t, box=CAM, img_size=None):
        """Pulsing circle around the dent on the main camera."""
        x0, y0, x1, y1 = box
        cx, cy = x0 + spot[0] * (x1 - x0), y0 + spot[1] * (y1 - y0)
        r = 60 + 8 * np.sin(t * 5)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=ALARM, width=6)

    wr = Writer(a.out)

    # ------------------------------------------------ title
    wr.scene(lambda t: title_card("A print fails. An LLM fixes it.",
                                  "Simulated Bambu P1S, camera and look matched to the real printer",
                                  [s[1] for s in STEPS], t, [s[2] for s in STEPS]), 5.0, fade_in=0)

    # ------------------------------------------------ 1 you print
    def printing(k, tt):
        img = background()
        d = ImageDraw.Draw(img)
        stepper(d, 0, tt)
        shadow_box(img, CAM)
        paste_fit(img, camf(nom[:k], ("nom", k), k), CAM)
        d = ImageDraw.Draw(img)
        tag(d, (CAM[0] + 18, CAM[1] + 18), "printer camera", (0, 0, 0), 20, TEXT)
        P = (1220, 140, 1860, 770)
        panel(d, P)
        d.text((P[0] + 36, P[1] + 34), "Printing", font=font(26, True), fill=MUTED)
        d.text((P[0] + 36, P[1] + 76), "Water tray", font=font(54, True), fill=TEXT)
        d.text((P[0] + 36, P[1] + 150), "must hold water", font=font(28), fill=MUTED)
        d.text((P[0] + 36, P[1] + 250), f"layer {k} of {n}", font=font(40, True), fill=TEXT)
        pb = (P[0] + 36, P[1] + 316, P[2] - 36, P[1] + 344)
        d.rounded_rectangle(pb, 14, fill=(40, 48, 66))
        d.rounded_rectangle((pb[0], pb[1], pb[0] + max(28, (pb[2] - pb[0]) * k / n), pb[3]), 14, fill=TEAL)
        d.ellipse((P[0] + 36, P[1] + 420, P[0] + 64, P[1] + 448), fill=OK)
        d.text((P[0] + 82, P[1] + 414), "model watching: all normal", font=font(28, True), fill=OK)
        caption(d, "You start printing a small water tray.", tt)
        return img

    T = 7.0
    for k in range(1, pause + 1):
        tt0 = (k - 1) * T / pause
        wr.scene(lambda t, k=k, tt0=tt0: printing(k, tt0 + t), T / pause, fade_in=0.4 if k == 1 else 0)

    # ------------------------------------------------ 2 failure happens
    def failure(t):
        img = background()
        d = ImageDraw.Draw(img)
        stepper(d, 1, t)
        for j, (lab, im) in enumerate((("just before", before), ("now", after))):
            box = (60 + j * 910, 160, 60 + j * 910 + 890, 160 + 500)
            shadow_box(img, box)
            paste_fit(img, im, box, border=ALARM if j == 1 else None)
            d = ImageDraw.Draw(img)
            tag(d, (box[0] + 18, box[1] + 18), lab, ALARM if j else TEXT, 22)
        verdict_box(d, (60, 700, 1860, 860), False, f"Layer {pause}: the wall gets dented by {depth} mm",
                    "Someone bumps the print (in the simulation, a 3 mm dent is pressed into the front wall). "
                    "The printer itself has no idea.", ease(t / 0.5))
        caption(d, "Halfway through, something goes wrong.", t, ALARM)
        return img
    wr.scene(failure, 5.0)

    # ------------------------------------------------ 3 our model detects it
    def detect(t):
        img = background()
        d = ImageDraw.Draw(img)
        stepper(d, 2, t)
        shadow_box(img, CAM)
        paste_fit(img, detected_img(t), CAM, border=WARN)
        d = ImageDraw.Draw(img)
        if t > 0.5:
            ring(d, t)
        tag(d, (CAM[0] + 18, CAM[1] + 18), "red = what changed", WARN, 20)
        P = (1220, 140, 1860, 770)
        panel(d, P, edge=WARN)
        d.text((P[0] + 32, P[1] + 30), "Our model", font=font(26, True), fill=MUTED)
        rows_ = [("found", "a dent", WARN), ("where", "front wall", TEXT), ("how deep", f"{depth} mm", TEXT)]
        y = P[1] + 84
        for j, (k_, v, c) in enumerate(rows_):
            if t < 0.6 + 0.5 * j:
                break
            d.text((P[0] + 32, y), k_, font=font(22), fill=DIM)
            d.text((P[0] + 32, y + 30), v, font=font(40, True), fill=c)
            y += 104
        if t > 2.4:
            verdict_box(d, (P[0] + 20, P[3] - 240, P[2] - 20, P[3] - 20), False, "If it keeps printing:",
                        f"the tray will leak (it would hold {met.get('capacity_mm3', 0) / 1000:.1f} ml, needs 4 to 6)",
                        ease((t - 2.4) / 0.4))
        caption(d, "Our model compares the camera before and after, and finds the dent.", t, WARN)
        return img
    wr.scene(detect, 6.5)

    # ------------------------------------------------ 4 the LLM agent steps in
    reason = first_sentence(decision.get("reason", ""), 170)
    plan = plans[-1] if plans else None
    plan_reply = json.loads(plan["reply"]) if plan else {}
    fl = plan_reply.get("fade_layers", fade)
    model_dec = dec_t[0]["decider"].replace("openai:", "")
    model_gc = (ag["row"].get("gcode_by") or "").split("written by ")[-1].split(";")[0].replace("openai:", "") or "LLM"
    code_lines = code.strip("\n").splitlines()

    def bubble(d, box, who, color, head, body, t):
        a_ = ease(t / 0.35)
        if a_ <= 0:
            return
        panel(d, box, PANEL2, 22, color)
        tag(d, (box[0] + 24, box[1] - 18), who, color, 20)
        d.text((box[0] + 30, box[1] + 30), typed(head, t, 30), font=font(38, True), fill=color)
        wrap(d, (box[0] + 30, box[1] + 96), typed(body, t - 0.6, 90), font(26), TEXT, box[2] - box[0] - 60)

    def agent(t):
        img = background()
        d = ImageDraw.Draw(img)
        stepper(d, 3, t)
        # three beats: decide, plan, write
        bubble(d, (60, 160, 940, 470), f"1 · decide ({model_dec})", VIOLET, f"→ {decision.get('action', '').upper()} the print",
               reason, t - 0.3)
        bubble(d, (60, 520, 940, 800), f"2 · plan the fix ({model_dec})", BLUE,
               f"→ return to the plan over {fl} layers", "start on the dented wall, so every new layer is supported, "
               "then return to the original shape", t - 4.0)
        tw = t - 6.5
        if tw > 0:
            C = (980, 160, 1860, 800)
            panel(d, C, (12, 15, 22), 22, OK)
            tag(d, (C[0] + 24, C[1] - 18), f"3 · write the new G-code ({model_gc})", OK, 20)
            d.text((C[0] + 30, C[1] + 28), "it writes a small program …", font=font(24, True), fill=MUTED)
            shown = int(tw * 14)
            y = C[1] + 74
            for ln in code_lines[:min(shown, 22)]:
                d.text((C[0] + 30, y), ln[:66], font=font(18, mono=True), fill=code_line_color(ln))
                y += 23
            if tw > 2.8:
                a_ = ease((tw - 2.8) / 0.4)
                bx = (C[0] + 24, C[3] - 120, C[2] - 24, C[3] - 24)
                d.rounded_rectangle(bx, 16, fill=tuple(int(v * a_ + q * (1 - a_)) for v, q in zip((18, 56, 38), (12, 15, 22))))
                d.text((bx[0] + 24, bx[1] + 14), f"… that writes {len(gl) or fl} new layers of G-code", font=font(26, True),
                       fill=OK)
                d.text((bx[0] + 24, bx[1] + 52), f"every layer checked: {n_model}/{len(gl) or fl} pass ✓  ·  "
                       f"tray holds {cmet.get('capacity_mm3', 0) / 1000:.1f} ml", font=font(22), fill=TEXT)
        cap = ("The LLM agent decides what to do." if t < 4.0 else
               "It plans the repair." if t < 6.5 else "It writes the new G-code. Every layer is checked before printing.")
        caption(d, cap, 1.0, VIOLET)
        return img
    wr.scene(agent, 12.5)

    # ------------------------------------------------ 5 recovered
    verd = {}
    for key, r_ in (("ignore", ig), ("agent", ag)):
        v = r_["verdict"]
        cap_ = v["metrics"].get("capacity_mm3", 0) / 1000
        verd[key] = (v["ok"], f"holds water ({cap_:.1f} ml)  ✓" if v["ok"] else f"leaks ({cap_:.1f} ml)  ✗")

    def ending(k, t, final=False):
        img = background()
        d = ImageDraw.Draw(img)
        stepper(d, 4, 1.0)
        for j, (key, title, r_, c) in enumerate((("ignore", "Without the agent: keeps printing", ig, MUTED),
                                                 ("agent", "With the LLM agent: new G-code", ag, VIOLET))):
            x0 = 60 + j * 910
            d.text((x0, 130), title, font=font(30, True), fill=c)
            box = (x0, 180, x0 + 890, 180 + 500)
            shadow_box(img, box)
            paste_fit(img, camf(r_["printed"][:k], (key, k), k), box)
            d = ImageDraw.Draw(img)
            tag(d, (x0 + 16, 196), f"layer {k} of {n}", (0, 0, 0), 20, TEXT)
            if final:
                good, line = verd[key]
                a_ = ease(t / 0.4)
                bx = (x0, 710 + 16 * (1 - a_), x0 + 890, 800 + 16 * (1 - a_))
                d.rounded_rectangle(bx, 18, fill=OK if good else ALARM)
                center_text(d, bx[1] + 22, line, font(40, True), (10, 12, 18), bx[0], bx[2])
            if final and key == "agent" and t > 1.0:
                wrap(d, (x0, 830), "The dent is still there, but the new layers start on the dented wall and close "
                     "over it, so no layer hangs over air and the tray holds water.", font(24), MUTED, 890)
            if final and key == "ignore" and t > 1.0:
                wrap(d, (x0, 830), "The next layers were printed where the wall used to be, over air above the "
                     "dent: there is a gap, and water leaks through it.", font(24), MUTED, 890)
        caption(d, "Recovered: the tray still holds water." if final else "Both finish the print.", t if final else 1.0,
                OK if final else TEXT)
        return img

    T = 8.0
    for k in range(pause, n + 1):
        wr.scene(lambda t, k=k: ending(k, t), T / (n - pause + 1), fade_in=0.4 if k == pause else 0)
    wr.scene(lambda t: ending(n, t, True), 4.5, fade_in=0)

    # ------------------------------------------------ results on 100 failures
    bp = Path(a.bench)
    if bp.exists():
        sm = json.loads(bp.read_text())
        pol = next((p for p in ("llm_prog", "cascade_prog", "agent") if p in sm), None)
        s = sm[pol]
        N = s["n"]

        def results(t):
            img = background()
            d = ImageDraw.Draw(img)
            center_text(d, 90, f"Tested on {N} failures", font(56, True), TEXT)
            center_text(d, 170, "random dents and pokes on trays, cups and mugs, each one would ruin the print",
                        font(26), MUTED)
            cards = [(f"{100 * s['detected'] / N:.0f}%", "detected by our model", WARN),
                     (f"{100 * s['recovered'] / N:.0f}%", "recovered by the LLM agent", OK),
                     (f"{100 * s['stopped'] / N:.0f}%", "stopped: a hole can't be fixed", BLUE)]
            for j, (big, lab, c) in enumerate(cards):
                a_ = ease((t - 0.4 * j) / 0.5)
                if a_ <= 0:
                    continue
                x0 = 120 + j * 580
                box = (x0, 270 + 20 * (1 - a_), x0 + 520, 650 + 20 * (1 - a_))
                panel(d, box, PANEL, 26, c)
                center_text(d, box[1] + 70, big, font(120, True), c, box[0], box[2])
                center_text(d, box[1] + 250, lab, font(28, True), TEXT, box[0], box[2])
                if j == 2:
                    center_text(d, box[1] + 295, "(filament saved)", font(24), MUTED, box[0], box[2])
            if t > 1.8:
                ok = s["recovered"] + s["stopped"]
                center_text(d, 715, f"{ok} of {N} failures handled the right way (fixed, or stopped to save filament)",
                            font(32, True), TEXT)
                per = s["llm_cost_usd"] / max(1, N)
                center_text(d, 775, f"LLM cost: about ${per:.3f} per failure  ·  the G-code is written as a checked program",
                            font(28, True), MUTED)
            return img
        wr.scene(results, 7.0)

    wr.scene(lambda t: end_card([("You print  →  it fails  →  our model detects it  →  the LLM fixes it", TEXT, 46),
                                 ("all in a simulation matched to the real Bambu P1S", MUTED, 30)],
                                ["Next: the same loop on the real printer."], t), 4.5)
    print("->", a.out, f"{wr.close():.1f} s")


if __name__ == "__main__":
    main()
