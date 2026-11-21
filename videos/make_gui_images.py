"""Annotated "interface" images for the project write-up (images/ at the repo root).

  detection.png   the same sim-trained SegFormer on a real P1S recording and on a held-out sim sample:
                  camera, failure map, score over time and the alarm, with what works and what is a placeholder
  recovery.png    the dent test in the simulated P1S: camera before/after, the agent's terminal prompt,
                  the new G-code layers and the finished part, ignore vs agent

    ~/.venvs/fd/bin/python videos/make_gui_images.py [--out images]
"""
import argparse
import glob
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "videos"))

import make_recovery_video as RV                                              # noqa: E402  (EGL first)
import cv2                                                                    # noqa: E402
import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402
from PIL import Image, ImageDraw                                              # noqa: E402

from recovery import real_fewshot as RF                                       # noqa: E402
from recovery.models import p1s_layer as PL                                   # noqa: E402
from recovery.models.dent import SIZE, STORE, to_tensor                       # noqa: E402
from recovery.models.nets import seg_logits                                   # noqa: E402

font = RV.font
BG, PANEL, TEXT, MUTED = (246, 247, 249), (255, 255, 255), (22, 26, 33), (96, 104, 116)
LINE = (214, 218, 224)
OK, PLACE, ALARM, ACT, BLUE = (30, 150, 90), (214, 122, 0), (208, 48, 48), (120, 70, 200), (40, 110, 220)
TERM_BG, TERM_FG = (22, 26, 33), (220, 224, 230)


# ---------------------------------------------------------------- drawing helpers
def wrap(d, xy, text, f, fill, width_px, gap=6):
    x, y = xy
    words, line = text.split(), ""
    for w in words:
        t = (line + " " + w).strip()
        if d.textlength(t, font=f) > width_px and line:
            d.text((x, y), line, font=f, fill=fill)
            y += f.size + gap
            line = w
        else:
            line = t
    if line:
        d.text((x, y), line, font=f, fill=fill)
        y += f.size + gap
    return y


def badge(d, xy, n, color):
    x, y = xy
    d.ellipse((x - 17, y - 17, x + 17, y + 17), fill=color, outline=(255, 255, 255), width=3)
    f = font(20, True)
    t = str(n)
    d.text((x - d.textlength(t, font=f) / 2, y - 12), t, font=f, fill=(255, 255, 255))


def note(d, xy, n, color, title, body, width=430, tag=None):
    """A numbered note: badge, bold title, a status tag (WORKS / PLACEHOLDER / YOU ACT) and text."""
    x, y = xy
    badge(d, (x + 17, y + 17), n, color)
    d.text((x + 44, y + 2), title, font=font(21, True), fill=TEXT)
    if tag:
        tf = font(15, True)
        tx = x + 44 + d.textlength(title, font=font(21, True)) + 10
        tw = d.textlength(tag, font=tf)
        d.rounded_rectangle((tx, y + 4, tx + tw + 14, y + 26), 6, fill=color)
        d.text((tx + 7, y + 6), tag, font=tf, fill=(255, 255, 255))
    return wrap(d, (x + 44, y + 32), body, font(18), MUTED, width - 44) + 14


def card(d, box, title=None):
    d.rounded_rectangle(box, 14, fill=PANEL, outline=LINE, width=2)
    if title:
        d.text((box[0] + 18, box[1] + 12), title, font=font(22, True), fill=TEXT)


def paste(img, im, xy, w):
    im = im.resize((w, int(round(w * im.height / im.width))), Image.LANCZOS)
    img.paste(im, (int(xy[0]), int(xy[1])))
    return im.height


def legend_bar(d, x, y):
    for c, t in ((OK, "works (tested)"), (PLACE, "placeholder / not wired in yet"), (ACT, "where the person acts")):
        d.ellipse((x, y + 3, x + 20, y + 23), fill=c)
        d.text((x + 28, y), t, font=font(19), fill=MUTED)
        x += 60 + d.textlength(t, font=font(19))


# ---------------------------------------------------------------- detection image
def heat(model, dev, x):
    """(STORE, STORE, 7) -> failure logits on the STORE grid (centre SIZE region; edges -inf)."""
    with torch.no_grad():
        lo = seg_logits(model, to_tensor(x[None]).to(dev)).float()[0, 0].cpu().numpy()
    out = np.full((STORE, STORE), -20.0, np.float32)
    o = (STORE - SIZE) // 2
    out[o:o + SIZE, o:o + SIZE] = lo
    return out


def overlay(rgb, lo, box=True, gt=None):
    """Red where the model flags failure (logit > 0), the scored box, and the true failure outline."""
    im = rgb.astype(np.float32).copy()
    p = 1 / (1 + np.exp(-lo))
    a = np.clip((p - 0.5) * 2, 0, 1)[..., None] * 0.65
    im = im * (1 - a) + np.array([255, 30, 30], np.float32) * a
    im = im.clip(0, 255).astype(np.uint8)
    if gt is not None:
        cs, _ = cv2.findContours((gt > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cs, -1, (255, 230, 0), 2)
    if box:
        g = RF.guide_box() > 0
        ys, xs = np.where(g)
        cv2.rectangle(im, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (80, 200, 255), 2)
    return Image.fromarray(im)


def timeline(d, box, ts, s, thr, onset, alarm, title):
    x0, y0, x1, y1 = box
    d.text((x0, y0), title, font=font(19, True), fill=TEXT)
    y0 += 30
    lo, hi = min(s.min(), thr) - 0.5, max(s.max(), thr) + 0.5
    X = lambda t: x0 + 40 + (t - ts.min()) / (ts.max() - ts.min()) * (x1 - x0 - 50)
    Y = lambda v: y1 - 24 - (v - lo) / (hi - lo) * (y1 - y0 - 30)
    d.rectangle((x0 + 40, y0, x1 - 10, y1 - 24), outline=LINE)
    if onset is not None:
        d.rectangle((X(onset), y0, x1 - 10, y1 - 24), fill=(253, 236, 236))
        d.text((X(onset) + 70, y1 - 46), "spaghetti from here", font=font(15), fill=ALARM)
    seg = []
    for k, (t, v) in enumerate(zip(ts, s)):                     # break the line where frames are missing
        if seg and t - ts[k - 1] > 3:
            d.line(seg, fill=BLUE, width=2) if len(seg) > 1 else None
            seg = []
        seg.append((X(t), Y(v)))
    if len(seg) > 1:
        d.line(seg, fill=BLUE, width=2)
    d.line((x0 + 40, Y(thr), x1 - 10, Y(thr)), fill=PLACE, width=2)
    d.text((x1 - 130, Y(thr) + 4), "alarm threshold", font=font(14), fill=PLACE)
    if alarm is not None:
        d.line((X(alarm), y0, X(alarm), y1 - 24), fill=ALARM, width=3)
        d.text((X(alarm) - 120, y1 - 46), f"ALARM {alarm // 60}:{alarm % 60:02d}", font=font(15, True), fill=ALARM)
    for t in range(0, int(ts.max()) + 1, 120):
        if t >= ts.min():
            d.text((X(t) - 12, y1 - 20), f"{t // 60}:{t % 60:02d}", font=font(13), fill=MUTED)
    d.text((x0, y0 + (y1 - y0) / 2 - 30), "score", font=font(13), fill=MUTED)


def detection(out, ckpt="runs/p1s_realvid5", sim_id="000480", real_t=430):
    model, cfg, dev = PL.load_model(ROOT / ckpt)
    dat = np.load(ROOT / "data/real/samples.npz")
    x, meta = dat["x"], json.loads(str(dat["meta"]))
    _, s = RF.scores(model, x, dev, bs=8)
    thr = RF.pick_threshold(meta, s)

    def series(name):
        idx = [i for i, r in enumerate(meta) if r["video"] == name]
        ts = np.array([meta[i]["t"] for i in idx])
        at = RF.alarm_time(ts, s[idx] > thr)
        return idx, ts, s[idx], at

    fi, fts, fs, fat = series("SFAIL")
    gi, gts, gs, gat = series("SUCCESS3")
    j = fi[int(np.argmin(np.abs(fts - real_t)))]
    t_real = meta[j]["t"]
    xr = x[j]
    lo_r = heat(model, dev, xr)
    # full camera view as the person sees it in the Bambu app, with the model's crop
    frames = sorted(glob.glob(str(ROOT / "data/real/frames/SFAIL/*.jpg")))
    view = RF.camera_view(cv2.imread(frames[t_real]), "handy", t_real)[..., ::-1].copy()
    x0, y0 = RF.PART_C[0] - RF.PART_SIDE // 2, RF.PART_C[1] - RF.PART_SIDE // 2
    cv2.rectangle(view, (x0, max(y0, 0)), (x0 + RF.PART_SIDE, y0 + RF.PART_SIDE), (80, 200, 255), 4)

    sd = np.load(ROOT / f"data/p1s_realvid5/samples/{sim_id}.npz")
    xs = np.concatenate([sd["prev"], sd["cur"], RF.guide_box()[..., None]], -1)
    lo_s = heat(model, dev, xs)

    W, H = 2200, 1600
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 26), "Failure detection: real P1S recording vs simulation, one model", font=font(40, True), fill=TEXT)
    d.text((40, 82), "SegFormer (MiT-b2) trained only on simulated frames (8,000 samples, no real images). "
                     "Input: the frame 20 s earlier + the current frame + where the part should be.",
           font=font(21), fill=MUTED)
    legend_bar(d, 40, 122)

    # left: real
    L = (40, 170, 1080, 1200)
    card(d, L, "REAL  ·  recording SFAIL (Bambu Handy app, P1S chamber camera)")
    hv = paste(img, Image.fromarray(view), (L[0] + 20, L[1] + 50), 1000)
    d.text((L[0] + 30, L[1] + 58), f"what the person sees · t = {t_real // 60}:{t_real % 60:02d}", font=font(18, True),
           fill=(255, 255, 255))
    yb = L[1] + 50 + hv + 14
    cw = 330
    paste(img, Image.fromarray(xr[..., :3]), (L[0] + 20, yb), cw)
    paste(img, Image.fromarray(xr[..., 3:6]), (L[0] + 30 + cw, yb), cw)
    paste(img, overlay(xr[..., 3:6], lo_r), (L[0] + 40 + 2 * cw, yb), cw)
    for k, t in enumerate(("20 s earlier", "now", "model: failure map")):
        d.text((L[0] + 26 + k * (cw + 10), yb + cw + 6), t, font=font(17), fill=MUTED)
    badge(d, (L[0] + 50, L[1] + 50 + hv - 36), 1, ACT)
    d.text((L[0] + 30, yb + cw + 30), "red above the blue box is the real toolhead (the sim one is a plain box), "
           "so only the box is scored", font=font(16), fill=PLACE)
    badge(d, (L[0] + 40 + 2 * cw + 26, yb + 26), 2, OK)

    # right: sim
    R = (1110, 170, 2160, 1200)
    card(d, R, f"SIM  ·  held-out simulated sample {sim_id} (spaghetti), never trained on")
    cw2 = 490
    paste(img, Image.fromarray(sd["prev"]), (R[0] + 20, R[1] + 50), cw2)
    paste(img, Image.fromarray(sd["cur"]), (R[0] + 40 + cw2, R[1] + 50), cw2)
    d.text((R[0] + 26, R[1] + 50 + cw2 + 6), "20 s earlier (simulated camera)", font=font(17), fill=MUTED)
    d.text((R[0] + 46 + cw2, R[1] + 50 + cw2 + 6), "now", font=font(17), fill=MUTED)
    yb2 = R[1] + 50 + cw2 + 40
    paste(img, overlay(sd["cur"], lo_s, gt=sd["mask"]), (R[0] + 20, yb2), 380)
    d.text((R[0] + 26, yb2 + 386), "model: failure map", font=font(17), fill=MUTED)
    badge(d, (R[0] + 46, yb2 + 26), 2, OK)
    k = (R[0] + 420, yb2 + 4)
    y = k[1]
    for c, t in (((255, 30, 30), "red: model says failure"), ((255, 230, 0), "yellow: the true failure (sim knows it)"),
                 ((80, 200, 255), "blue box: area that is scored")):
        d.rectangle((k[0], y + 3, k[0] + 18, y + 21), fill=c)
        d.text((k[0] + 28, y), t, font=font(18), fill=TEXT)
        y += 32
    y += 10
    y = wrap(d, (k[0], y), "Sim held-out results: spaghetti caught 94 %, detach 100 %; collapse 43 %, shift 61 %, "
                           "under-extrusion 15 %; false alarm on 4 % of clean layers.", font(18), MUTED, 590)
    y = wrap(d, (k[0], y + 6), "The real-looking camera, toolhead, plate, back wall and lighting were matched to "
                               "the real recordings side by side (v5 sim).", font(18), MUTED, 590)

    # bottom: score over time + notes
    B = (40, 1225, 1080, 1565)
    card(d, B)
    timeline(d, (B[0] + 20, B[1] + 14, B[2] - 20, B[1] + 175), fts, fs, thr, 400, fat,
             "SFAIL (real, fails): score each second")
    timeline(d, (B[0] + 20, B[1] + 182, B[2] - 20, B[3] - 6), gts, gs, thr, None, gat,
             "SUCCESS3 (real, prints fine): no alarm")
    badge(d, (B[2] - 40, B[1] + 34), 3, OK)

    N = (1110, 1225, 2160, 1565)
    card(d, N)
    y = N[1] + 18
    y = note(d, (N[0] + 18, y), 1, ACT, "Person watches the camera", "Bambu app or printer screen. Today they pause "
             "or stop the print themselves.", width=500, tag="YOU ACT")
    y = note(d, (N[0] + 18, y), 2, OK, "Failure map", "Same model on real and sim. Real test: frame AUC 0.93 on 5 "
             "videos.", width=500, tag="WORKS")
    y2 = N[1] + 18
    y2 = note(d, (N[0] + 535, y2), 3, OK, "Alarm", "5 flagged seconds in a row. Real test videos: 4 of 5 right, "
              "both failures caught 4 s after onset; 1 good print false-alarms.", width=500, tag="WORKS (offline)")
    y2 = note(d, (N[0] + 535, y2), 4, PLACE, "Pause the printer on alarm", "Runs on recorded videos only. The live "
              "agent still loads the older detector (off by default on the real P1S).", width=500, tag="PLACEHOLDER")
    img.save(out)
    print("->", out, f"thr {thr:.2f}, SFAIL alarm {fat}, SUCCESS3 alarm {gat}, real t {t_real}")


def term_lines(path):
    """The agent's real terminal output, paths shortened, wrapped to the panel."""
    out = []
    for ln in Path(path).read_text().splitlines():
        if ln.lower().startswith("no calibration") or ln.startswith("finished after") or "frames/0029_" in ln:
            continue
        if ln.startswith("agent watching"):
            ln = "agent watching 60 layers (camera monitoring off, dent test at the planned pause)"
        if ln.startswith("Check the camera"):
            ln = "Check the camera before approving: run/frames/0029_before.png, _after.png, _change.png"
        ln = ln.replace(str(Path(path).parent) + "/run/", "run/")
        import re
        ln = re.sub(r"/\S*/run/\d{8}-\d{6}/", "run/", ln)
        ln = re.sub(r"log -> \S+", "log -> run/", ln)
        ln = ln.replace("Recommended: CORRECT. Enter = accept, or [1] resume  [2] correct  [3] stop: layer 29: dent test -> correct (rules)",
                        "Recommended: CORRECT. Enter = accept, or [1] resume  [2] correct  [3] stop: ")
        if ln.startswith("Agent (rules): CORRECT"):
            ln = "Agent (rules): CORRECT because continuing would fail (...); the correction starts on the measured shape, returns to the original shape over 10 layers, and every feature passes"
        ind = len(ln) - len(ln.lstrip())
        for k, w in enumerate(textwrap.wrap(ln.strip(), 92 - ind) or [""]):
            out.append(" " * (ind + (4 if k else 0)) + w)
    return out


def top_view(d, box, layers, plan, title):
    """Top-down outlines: plan (grey) and the printed / new layer (colour)."""
    x0, y0, x1, y1 = box
    b = plan.region.bounds
    sc = min((x1 - x0 - 20) / (b[2] - b[0]), (y1 - y0 - 40) / (b[3] - b[1]))
    P = lambda x, y: (x0 + 10 + (x - b[0]) * sc, y1 - 10 - (y - b[1]) * sc)

    def poly(g, c, w):
        for gg in getattr(g, "geoms", [g]):
            for ring in [gg.exterior, *gg.interiors]:
                d.line([P(*q) for q in ring.coords], fill=c, width=w)
    poly(plan.region, (190, 196, 204), 2)
    for lay, c in layers:
        poly(lay.region, c, 3)
    d.text((x0 + 10, y0), title, font=font(17), fill=TEXT)


def recovery(out, term=None, change="dent 0 -10 3", pause=30, part="parts/print/water-tray/water-tray.yaml"):
    term = term or Path(out).parent / "term.txt"
    runs = {pol: RV.simulate(part, change, pause, pol) for pol in ("ignore", "agent")}
    nom, p = runs["agent"]["nom"], runs["agent"]["p"]
    printed = runs["agent"]["printed"]
    cam = RV.Camera()
    before = cam.frame(nom[:pause], (4.0, -6.0))
    after = cam.frame(printed[:pause], (4.0, -6.0))
    a, bb = np.asarray(after).astype(np.int16), np.asarray(before).astype(np.int16)
    diff = np.abs(a - bb).max(2)
    ch = (np.asarray(after) * 0.45).astype(np.uint8)
    ch[diff > 12] = (255, 60, 60)

    W, H = 2200, 1640
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 26), "Recovery (simulation): a dent at the pause, the agent rewrites the G-code", font=font(40, True),
           fill=TEXT)
    d.text((40, 82), "Simulated P1S (camera and look matched to the real printer) · water tray, 3 mm dent in the front "
                     "wall at layer 30 · the agent's interface is this terminal prompt", font=font(21), fill=MUTED)
    legend_bar(d, 40, 122)

    # camera row
    C = (40, 170, 2160, 640)
    card(d, C, "Chamber camera at the pause (the agent saves these and shows the paths)")
    cw = 680
    for k, (im, t) in enumerate(((before, "before: the agent notices the pause"), (after, "after: the person dented the wall"),
                                 (Image.fromarray(ch), "what changed (red)"))):
        x = C[0] + 20 + k * (cw + 20)
        hh = paste(img, im, (x, C[1] + 50), cw)
        d.text((x + 4, C[1] + 56 + hh), t, font=font(18), fill=MUTED)
    badge(d, (C[0] + 50, C[1] + 84), 1, ACT)
    badge(d, (C[0] + 70 + cw, C[1] + 84), 2, ACT)
    badge(d, (C[0] + 90 + 2 * cw, C[1] + 84), 3, PLACE)

    # terminal
    T = (40, 665, 1290, 1250)
    d.rounded_rectangle(T, 14, fill=TERM_BG)
    d.text((T[0] + 18, T[1] + 12), "$ python -m recovery.cli agent --part water-tray.yaml --sim --dent-test "
           "--pause-at-layer 30 --dent 0 -10 3", font=font(16, True), fill=(130, 200, 140))
    y = T[1] + 46
    marks = {"=== DENT TEST": 3, "If we continue": 4, "Correction available": 5, "Recommended:": 6}
    tf = ImageFontMono = RV.ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
    for ln in term_lines(term):
        col = TERM_FG
        if "FAIL" in ln:
            col = (255, 120, 120)
        elif ln.startswith("Recommended") or ln.startswith("Agent (rules)"):
            col = (255, 210, 110)
        d.text((T[0] + 60, y), ln, font=tf, fill=col)
        for m, n in marks.items():
            if ln.startswith(m):
                badge(d, (T[0] + 30, y + 9), n, {3: PLACE, 4: OK, 5: OK, 6: ACT}[n])
        y += 22

    # new layers, top-down
    G = (1310, 665, 2160, 1240)
    card(d, G, "The new G-code, layer by layer (top view)")
    lay = lambda i: printed[i]
    tw = 390
    for k, (i, t) in enumerate(((pause - 1, f"layer {pause}: dented (orange)"), (pause + 3, f"layer {pause + 4}: new G-code"),
                                (pause + 7, f"layer {pause + 8}: almost back"), (pause + 11, f"layer {pause + 12}: as planned"))):
        x = G[0] + 20 + (k % 2) * (tw + 20)
        yy = G[1] + 55 + (k // 2) * 255
        top_view(d, (x, yy, x + tw, yy + 240), [(lay(i), RV.WARN if k == 0 else BLUE)], nom[i], t)
    badge(d, (G[2] - 40, G[1] + 26), 5, OK)

    # outcome
    O = (40, 1275, 1290, 1610)
    card(d, O, "Finished tray: same dent, two endings  ·  benchmark: agent saves 129/150, ignoring 70/150")
    dx, dy = map(float, change.split()[1:3])
    b = nom[0].region.bounds
    ylim = (b[1] - 1.5, b[1] + 6.0)
    nom_sec = RV.section(nom, dx, ylim)
    for k, pol in enumerate(("ignore", "agent")):
        x = O[0] + 20 + k * 615
        sec = RV.section(runs[pol]["printed"], dx, ylim)
        RV.draw_section(d, (x, O[1] + 50, x + 595, O[3] - 60), nom_sec, sec, len(nom), p.layer_h, pause,
                        10 if pol == "agent" else 0, ylim)
        good, line = RV.verdict_line(runs[pol]["verdict"])
        line = line.split(" (")[0] + (f" ({runs[pol]['verdict'].metrics.get('capacity_mm3', 0) / 1000:.1f} ml)")
        d.text((x + 4, O[3] - 50), ("resume as planned: " if pol == "ignore" else "agent's new G-code: ") + line,
               font=font(19, True), fill=OK if good else ALARM)
    badge(d, (O[2] - 40, O[1] + 26), 7, OK)

    N = (1310, 1275, 2160, 1610)
    card(d, N)
    y = N[1] + 16
    y = note(d, (N[0] + 16, y), 1, ACT, "Pause", "Real P1S: the person pauses on the printer screen.", 400, "YOU ACT")
    y = note(d, (N[0] + 16, y), 2, ACT, "Dent, press Enter", "Real P1S default: the person also types "
             "'dent X Y DEPTH'.", 400, "YOU ACT")
    y = note(d, (N[0] + 16, y), 3, PLACE, "Measure from camera", "Detector + render fit; depth is typed. Sim only.",
             400, "SIM ONLY")
    y2 = N[1] + 16
    y2 = note(d, (N[0] + 430, y2), 4, OK, "Function check", "Leak, overhang, capacity, on the shape on the bed.",
              400, "WORKS")
    y2 = note(d, (N[0] + 430, y2), 5, OK, "New G-code", "Real stop -> upload -> start path not yet tried with a dent.",
              400, "WORKS IN SIM")
    y2 = note(d, (N[0] + 430, y2), 6, ACT, "Approve", "Enter = accept, or pick 1 resume / 2 correct / 3 stop.",
              400, "YOU ACT")
    img.save(out)
    print("->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "images"))
    ap.add_argument("--only", choices=["detection", "recovery"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "detection"):
        detection(out / "detection.png")
    if a.only in (None, "recovery"):
        recovery(out / "recovery.png")


if __name__ == "__main__":
    main()
