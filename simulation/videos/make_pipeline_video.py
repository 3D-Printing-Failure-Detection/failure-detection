"""Video: the real -> sim -> real pipeline for failure detection. Real P1S recordings; why the first simulation
didn't transfer; how the sim was matched to the real camera; 8,000 simulated samples; the SegFormer that
learns from them; and the same model, never shown a real frame in training, watching the real test videos
(failure map and score live, the alarm), with the results.

Needs data/real (frames, samples.npz), data/p1s_layer_v3 (old sim), data/p1s_realvid5 (matched sim) and the
model runs/p1s_realvid5.

    python simulation/videos/make_pipeline_video.py [--out simulation/videos/real_to_sim_to_real.mp4]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cv2                                                                    # noqa: E402
import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402
from PIL import Image, ImageDraw                                              # noqa: E402

from recovery.models import p1s_layer as PL                                   # noqa: E402
from recovery.models.dent import SIZE, STORE, to_tensor                       # noqa: E402
from recovery.models.nets import seg_logits                                   # noqa: E402
from simulation import real_fewshot as RF                                     # noqa: E402
from style import (ALARM, BLUE, DIM, MUTED, OK, PANEL, PANEL2, TEAL, TEXT, VIOLET, WARN, W, Writer,  # noqa: E402
                   background, bars, center_text, chapter, ease, end_card, font, panel, paste_fit, shadow_box,
                   tag, title_card, wrap)

KIND = dict(spaghetti="spaghetti", detach="detached", collapse="collapse", shift="layer shift",
            under_extrusion="under-extrusion", ok="no failure")
KCOL = dict(spaghetti=ALARM, detach=WARN, collapse=VIOLET, shift=BLUE, under_extrusion=TEAL, ok=OK)


def real_view(name, t):
    fs = sorted(glob.glob(str(ROOT / "data/real/frames" / name / "*.jpg")))
    f = cv2.imread(fs[min(t, len(fs) - 1)])
    return Image.fromarray(RF.camera_view(f, RF.VIDEOS[name]["layout"], t)[..., ::-1])


def red(rgb, lo):
    """Red where the model says failure, only in the part box."""
    lo = np.where(RF.guide_box() > 0, lo, -20.0)
    im = rgb.astype(np.float32)
    p = 1 / (1 + np.exp(-lo))
    a = np.clip((p - 0.5) * 2, 0, 1)[..., None] * 0.7
    im = im * (1 - a) + np.array(ALARM, np.float32) * a
    return Image.fromarray(im.clip(0, 255).astype(np.uint8))


@torch.no_grad()
def heatmaps(model, dev, x, bs=8):
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            lo = seg_logits(model, to_tensor(x[i:i + bs]).to(dev)).float()[:, 0].cpu().numpy()
        m = np.full((len(lo), STORE, STORE), -20.0, np.float32)
        o = (STORE - SIZE) // 2
        m[:, o:o + SIZE, o:o + SIZE] = lo
        out.append(m)
    return np.concatenate(out)


def score_plot(d, box, ts, s, thr, k, onset, alarm, color):
    """Score so far (up to index k), the alarm line, the failing stretch shaded."""
    x0, y0, x1, y1 = box
    panel(d, box, PANEL)
    lo, hi = np.quantile(s, 0.02) - 0.3, max(s.max(), thr) + 1.0
    sc = np.clip(s, lo, hi)
    X = lambda t: x0 + 20 + (t - ts.min()) / (ts.max() - ts.min()) * (x1 - x0 - 40)
    Y = lambda v: y1 - 34 - (v - lo) / (hi - lo) * (y1 - y0 - 60)
    if onset is not None:
        d.rectangle((X(onset), y0 + 12, x1 - 20, y1 - 34), fill=(60, 26, 32))
        d.text((X(onset) + 10, y0 + 18), "print failing", font=font(17), fill=ALARM)
    d.line((x0 + 20, Y(thr), x1 - 20, Y(thr)), fill=WARN, width=2)
    d.text((x0 + 26, Y(thr) - 26), "alarm line", font=font(16, True), fill=WARN)
    seg = []
    for j in range(k + 1):
        if seg and ts[j] - ts[j - 1] > 15:
            if len(seg) > 1:
                d.line(seg, fill=color, width=4)
            seg = []
        seg.append((X(ts[j]), Y(sc[j])))
    if len(seg) > 1:
        d.line(seg, fill=color, width=4)
    if seg:
        cx, cy = seg[-1]
        d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=TEXT)
    if alarm is not None and ts[k] >= alarm:
        d.line((X(alarm), y0 + 12, X(alarm), y1 - 34), fill=ALARM, width=4)
    t = int(ts[k])
    d.text((x0 + 20, y1 - 28), f"print time {t // 60}:{t % 60:02d}", font=font(17), fill=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "real_to_sim_to_real.mp4"))
    ap.add_argument("--ckpt", default="runs/p1s_realvid5")
    a = ap.parse_args()

    model, _, dev = PL.load_model(ROOT / a.ckpt)
    dat = np.load(ROOT / "data/real/samples.npz")
    x, meta = dat["x"], json.loads(str(dat["meta"]))
    _, s = RF.scores(model, x, dev, bs=8)
    thr = RF.pick_threshold(meta, s)

    def series(name, stride):
        idx = [i for i, r in enumerate(meta) if r["video"] == name]
        ts = np.array([meta[i]["t"] for i in idx])
        al = RF.alarm_time(ts, s[idx] > thr)
        keep = list(range(0, len(idx), stride))
        hm = heatmaps(model, dev, x[[idx[j] for j in keep]])
        return dict(idx=idx, ts=ts, s=s[idx], alarm=al, keep=keep, hm=hm)

    sf, sg = series("SFAIL", 2), series("SUCCESS3", 1)
    print("thr", thr, "alarms", sf["alarm"], sg["alarm"])

    sims = sorted(glob.glob(str(ROOT / "data/p1s_realvid5/samples/*.npz")))
    lab = lambda p: json.loads(Path(p.replace("samples", "labels").replace(".npz", ".json")).read_text())
    rng = np.random.default_rng(1)
    pick = [sims[i] for i in rng.choice(len(sims), 120, replace=False)]
    simgrid = []
    for p in pick:
        L = lab(p)
        if not L.get("visible", True):
            continue
        z = np.load(p)
        simgrid.append((z["cur"], z["mask"], L["kind"]))
    v3 = sorted(glob.glob(str(ROOT / "data/p1s_layer_v3/images/*_cur.jpg")))[:200:25]
    v3c = [Image.fromarray(RF.part_crop(cv2.imread(p))[..., ::-1]) for p in v3]
    realc = [Image.fromarray(x[meta.index(next(r for r in meta if r["video"] == v and r["t"] >= tt))][..., 3:6])
             for v, tt in (("SUCCESS4", 300), ("SFAIL", 500), ("SUCCESS3", 200), ("SDFail", 140))]

    wr = Writer(a.out)

    # 0 title
    wr.scene(lambda t: title_card("Real → Sim → Real", "teach a failure detector on simulation, test it on the real Bambu P1S",
                                  ["Real camera", "Match the sim", "8,000 sim samples", "Train", "Test on real"], t,
                                  [WARN, VIOLET, BLUE, TEAL, OK]), 5.0, fade_in=0)

    # 1 the real printer
    vids = [("SFAIL", "fails: spaghetti", ALARM), ("SUCCESS3", "prints fine (tower)", OK), ("SFAIL2", "fails: spaghetti", ALARM)]
    lens = {v: len(glob.glob(str(ROOT / "data/real/frames" / v / "*.jpg"))) for v, _, _ in vids}
    vcache = {}

    def realv(v, t):
        tt = int(t)
        if (v, tt) not in vcache:
            if len(vcache) > 30:
                vcache.clear()
            vcache[(v, tt)] = real_view(v, tt).resize((640, 360), Image.LANCZOS)
        return vcache[(v, tt)]

    def real(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 1, "The real printer", "7 recordings of the P1S chamber camera · 2,757 one-second samples", t)
        for j, (v, lab_, c) in enumerate(vids):
            x0 = 60 + j * 610
            box = (x0, 180, x0 + 580, 180 + 326)
            shadow_box(img, box)
            q = (t / 9.0) * 0.95
            paste_fit(img, realv(v, int(q * (lens[v] - 1))), box)
            d = ImageDraw.Draw(img)
            tag(d, (x0 + 14, 194), v, (0, 0, 0), 18, TEXT)
            d.text((x0, 520), lab_, font=font(26, True), fill=c)
        y = 600
        for j, (txt, c) in enumerate((("2 videos (one fail, one success) only set the alarm threshold", MUTED),
                                      ("5 videos are held out for the test: 2 fail, 3 succeed", MUTED),
                                      ("the model itself never trains on a single real frame", TEXT))):
            if t > 1.5 + j * 1.2:
                d.ellipse((70, y + 12, 88, y + 30), fill=c if c == TEXT else BLUE)
                d.text((110, y), txt, font=font(32, True), fill=c)
                y += 74
        return img
    wr.scene(real, 9.0)

    # 2 first sim didn't look real
    def oldsim(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 2, "The first simulation didn't look real", "same crop around the part, real vs simulated", t)
        k = int(t / 1.2)
        for j, (lab_, ims, c) in enumerate((("real P1S", realc, WARN), ("old sim (v3)", v3c, DIM))):
            x0 = 160 + j * 560
            box = (x0, 190, x0 + 500, 690)
            shadow_box(img, box)
            paste_fit(img, ims[k % len(ims)], box)
            d = ImageDraw.Draw(img)
            d.text((x0, 710), lab_, font=font(30, True), fill=c)
        P = (1300, 260, 1860, 640)
        panel(d, P, PANEL, edge=ALARM)
        d.text((P[0] + 36, P[1] + 30), "on the real test videos", font=font(24), fill=MUTED)
        d.text((P[0] + 36, P[1] + 80), "AUC 0.36", font=font(80, True), fill=ALARM)
        wrap(d, (P[0] + 36, P[1] + 200), "worse than guessing (0.5): it learnt the sim's look, not what failure looks like",
             font(24), TEXT, 490)
        return img
    wr.scene(oldsim, 6.0)

    # 3 match the sim
    fixes = [("Camera", "fitted to the real frames from the plate edges and brim: 34 px → 8 px error"),
             ("Printer", "toolhead, nozzle and gantry always in view and moving; textured plate; LED light"),
             ("Print", "the real teal filament, brims, the two real parts + 160 random shapes"),
             ("Failures", "spaghetti and detach as the real printer shows them, plus collapse, shift, under-extrusion"),
             ("Look (v5)", "darker cooler plate, blue-grey back wall, blur, crop jitter, no colour casts")]
    v5c = [Image.fromarray(c) for c, _, _ in simgrid]

    def match(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 3, "Match the sim to the real camera", "put real and sim crops side by side, fix what differs, repeat", t)
        k = int(t / 1.2)
        for j, (lab_, ims, c) in enumerate((("real P1S", realc, WARN), ("matched sim (v5)", v5c, VIOLET))):
            x0 = 60 + j * 450
            box = (x0, 190, x0 + 420, 610)
            shadow_box(img, box)
            paste_fit(img, ims[k % len(ims)], box)
            d = ImageDraw.Draw(img)
            d.text((x0, 628), lab_, font=font(28, True), fill=c)
        y = 190
        for j, (h, b) in enumerate(fixes):
            a_ = ease((t - 0.6 - 1.4 * j) / 0.5)
            if a_ <= 0:
                break
            bx = (980 + 30 * (1 - a_), y, 1860, y + 150)
            panel(d, bx, PANEL)
            d.ellipse((bx[0] + 24, y + 26, bx[0] + 60, y + 62), fill=OK)
            d.text((bx[0] + 32, y + 26), "✓", font=font(26, True), fill=(10, 12, 18))
            d.text((bx[0] + 80, y + 22), h, font=font(28, True), fill=TEXT)
            wrap(d, (bx[0] + 80, y + 66), b, font(21), MUTED, 760)
            y += 166
        if t > 8.5:
            d.text((60, 700), "test AUC on real:  0.36 → 0.83 (v4) → 0.89 (v5)", font=font(34, True), fill=OK)
        return img
    wr.scene(match, 11.0)

    # 4 8,000 samples
    def grid(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 4, "Generate 8,000 simulated samples", "each: frame from 20 s ago, frame now, and where the failure is", t)
        cols, rows, cs, g = 9, 3, 200, 16
        x0 = (W - cols * cs - (cols - 1) * g) / 2
        shown = int(t * 14)
        for j in range(min(shown, cols * rows)):
            cur, m, kind = simgrid[j % len(simgrid)]
            im = cur.copy()
            if kind != "ok" and m.max() > 0:
                cs_, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, cs_, -1, (255, 70, 70), 3)
            xx, yy = x0 + (j % cols) * (cs + g), 170 + (j // cols) * (cs + 40 + g)
            paste_fit(img, im, (xx, yy, xx + cs, yy + cs), 12)
            d = ImageDraw.Draw(img)
            d.text((xx + 4, yy + cs + 6), KIND[kind], font=font(18, True), fill=KCOL[kind])
        cnt = min(8000, int(8000 * ease(t / 4.0)))
        center_text(d, 960, f"{cnt:,} samples · 15 min to generate · red outline = the failure the model must find",
                    font(28, True), TEXT)
        return img
    wr.scene(grid, 6.5)

    # 5 train
    sample = simgrid[3]
    prev_im = np.load(pick[3])["prev"] if True else None

    def train(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 5, "Train the detector on sim only", "SegFormer (MiT-b2) · 11 minutes on one GPU", t)
        ins = [("20 s ago", prev_im), ("now", sample[0]), ("where the part is", np.repeat(RF.guide_box()[..., None], 3, -1))]
        for j, (lab_, im) in enumerate(ins):
            a_ = ease((t - 0.3 * j) / 0.4)
            if a_ <= 0:
                continue
            y = 190 + j * 270
            paste_fit(img, im, (80, y, 320, y + 240), 12)
            d = ImageDraw.Draw(img)
            d.text((340, y + 100), lab_, font=font(24, True), fill=MUTED)
        if t > 1.2:
            d.line((620, 590, 760, 590), fill=MUTED, width=5)
            d.polygon([(780, 590), (756, 574), (756, 606)], fill=MUTED)
            panel(d, (800, 400, 1200, 780), PANEL2, 24, VIOLET)
            center_text(d, 520, "SegFormer", font(46, True), VIOLET, 800, 1200)
            center_text(d, 590, "MiT-b2 encoder", font(26), MUTED, 800, 1200)
            center_text(d, 630, "7 input channels", font(26), MUTED, 800, 1200)
        if t > 2.2:
            d.line((1220, 590, 1360, 590), fill=MUTED, width=5)
            d.polygon([(1380, 590), (1356, 574), (1356, 606)], fill=MUTED)
            cur, m, kind = sample
            ov = cur.astype(np.float32)
            a_ = (m > 127)[..., None] * 0.7
            ov = Image.fromarray((ov * (1 - a_) + np.array(ALARM) * a_).astype(np.uint8))
            paste_fit(img, ov, (1400, 380, 1820, 800), 14, ALARM)
            d = ImageDraw.Draw(img)
            d.text((1400, 820), "failure map → one score per frame", font=font(26, True), fill=TEXT)
            d.text((1400, 860), "alarm: score over the line for 5 s", font=font(22), fill=MUTED)
        return img
    wr.scene(train, 6.0)

    # 6 back to the real printer
    T = 17.0

    def test(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 6, "Back to the real printer", "the sim-trained model watching two real test videos it has never seen", t)
        for j, (S, title, c, onset) in enumerate(((sf, "real print that FAILS (spaghetti)", ALARM, 400),
                                                 (sg, "real print that SUCCEEDS", OK, None))):
            x0 = 60 + j * 920
            q = min(t / T, 1.0)
            kk = min(int(q * (len(S["keep"]) - 1)), len(S["keep"]) - 1)
            i = S["keep"][kk]
            rgb = x[S["idx"][i]][..., 3:6]
            box = (x0, 200, x0 + 430, 630)
            shadow_box(img, box)
            paste_fit(img, Image.fromarray(rgb), box)
            box2 = (x0 + 450, 200, x0 + 880, 630)
            paste_fit(img, red(rgb, S["hm"][kk]), box2)
            d = ImageDraw.Draw(img)
            d.text((x0, 150), title, font=font(30, True), fill=c)
            tag(d, (x0 + 12, 212), "camera", (0, 0, 0), 17, TEXT)
            tag(d, (x0 + 462, 212), "red = model says failure", (0, 0, 0), 17, TEXT)
            score_plot(d, (x0, 650, x0 + 880, 900), S["ts"], S["s"], thr, i, onset, S["alarm"], BLUE)
            al = S["alarm"]
            if al is not None and S["ts"][i] >= al:
                if int(t * 4) % 2 == 0 or S["ts"][i] > al + 30:
                    d.rounded_rectangle((x0, 920, x0 + 880, 1000), 16, fill=ALARM)
                    center_text(d, 938, f"ALARM · {int(al - onset)} s after the spaghetti started" if onset else "FALSE ALARM",
                                font(32, True), (10, 12, 18), x0, x0 + 880)
            elif onset is None and q >= 1:
                d.rounded_rectangle((x0, 920, x0 + 880, 1000), 16, fill=OK)
                center_text(d, 938, "no alarm for the whole print  ✓", font(32, True), (10, 12, 18), x0, x0 + 880)
        return img
    wr.scene(test, T + 2.5)

    # 7 results
    items = [("old sim, no real data", 0.36, ALARM, None),
             ("2 real videos only (no sim)", 0.18, DIM, None),
             ("old sim + fine-tune on 2 real videos", 0.89, BLUE, None),
             ("matched sim v5, no real frames", 0.89, VIOLET, None),
             ("matched sim v5, scoring the print only", 0.93, OK, None)]
    verdicts = [("SFAIL", "fails", "caught in 4 s", True), ("SFAIL2", "fails", "caught in 4 s", True),
                ("SUCCESS", "fine", "false alarm", False), ("SUCCESS2", "fine", "no alarm", True),
                ("SUCCESS3", "fine", "no alarm", True)]

    def results(t):
        img = background()
        d = ImageDraw.Draw(img)
        chapter(d, 7, "Results on the 5 real test videos", "AUC: 1.0 = every failing frame scores above every good one, "
                "0.5 = guessing", t)
        bars(d, (60, 170, 1150, 760), items, t / 2.0, maxv=1.0, fmt="{:.2f}", label_w=560, size=28)
        P = (1200, 170, 1860, 760)
        panel(d, P)
        d.text((P[0] + 30, P[1] + 24), "alarm per test video", font=font(26, True), fill=TEXT)
        y = P[1] + 84
        for j, (v, kind, res, good) in enumerate(verdicts):
            if t < 1.0 + 0.4 * j:
                break
            c = OK if good else ALARM
            d.ellipse((P[0] + 30, y + 4, P[0] + 66, y + 40), fill=c)
            d.text((P[0] + 38, y + 4), "✓" if good else "✗", font=font(26, True), fill=(10, 12, 18))
            d.text((P[0] + 86, y), v, font=font(26, True), fill=TEXT)
            d.text((P[0] + 290, y + 2), f"{kind} · {res}", font=font(24), fill=c)
            y += 72
        if t > 3.2:
            d.text((P[0] + 30, P[3] - 110), "4 / 5 right", font=font(54, True), fill=OK)
        if t > 4.0:
            wrap(d, (60, 800), "Trained on simulation only, the model ranks real failing frames above good ones as well as a "
                 "model given real data. Still to fix: one good real print (SUCCESS, the head sits lower in that recording) "
                 "false-alarms, and the alarm line still comes from 2 real videos.", font(27), MUTED, 1800)
        return img
    wr.scene(results, 9.5)

    wr.scene(lambda t: end_card([("Trained in simulation. Tested on the real printer.", TEXT, 54),
                                 ("AUC 0.36 → 0.93 · both real failures caught within 4 s", OK, 34)],
                                ["Next: more real good-print recordings to set the alarm line, and run it live on the printer."],
                                t), 5.0)
    print("->", a.out, f"{wr.close():.1f} s")


if __name__ == "__main__":
    main()
