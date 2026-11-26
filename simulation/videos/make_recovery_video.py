"""Recovery demo video: the water tray is dented mid-print on the simulated P1S (camera fitted to the real
printer, real-matched look from simulation/p1s_realvid_data.py). Left: resume as planned (ignore). Right:
the agent measures the dent, checks the function, writes new G-code that starts on the dented wall and
returns to the original over 10 layers, and prints it. Each side: the chamber camera, and a cut through
the dented wall (the G-code change, layer by layer). The end card shows the function check of both
finished trays and the recovery benchmark (results/dent_bench/summary.json) if it is there.

    ~/.venvs/fd/bin/python videos/make_recovery_video.py [--change "dent 0 -10 3"] [--pause 30] [--out ...]
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from recovery import p1s_view as V                                            # noqa: E402  (EGL first)
import imageio.v2 as imageio                                                  # noqa: E402
import numpy as np                                                            # noqa: E402
from PIL import Image, ImageDraw, ImageFont                                   # noqa: E402
from shapely.geometry import LineString                                       # noqa: E402

from recovery.agent import ActionGate, AutoApprover, PrinterTools, RuleDecider, run_agent   # noqa: E402
from recovery.agent.loop import DentTest                                      # noqa: E402
from recovery.agent.measure import ScriptedMeasure                            # noqa: E402
from recovery.agent.rehearse import PlannedPauseSim                           # noqa: E402
from simulation.dent_bench import Fixed                                    # noqa: E402
from recovery.geometry.spec import check                                      # noqa: E402
from recovery.parts import get_part                                           # noqa: E402
from simulation.p1s_realvid_data import CAMERA, real_look, render                # noqa: E402

W, H, FPS = 1920, 1080, 15
BG, PANEL, TEXT, MUTED = (14, 17, 23), (26, 31, 40), (235, 238, 243), (140, 148, 160)
OK, WARN, ALARM, BLUE = (64, 196, 120), (240, 176, 60), (232, 64, 64), (110, 160, 255)
TEAL = (64, 184, 156)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
XY, YAW = (128.0, 126.0), 0.0


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def simulate(part_path, change, pause, policy):
    p = get_part(part_path)
    nom = p.layers()
    pr = PlannedPauseSim(nom, None, seed=1, pause_at=pause)
    tools = PrinterTools(pr, p)
    test = DentTest(person=lambda: pr.user_change(change), measure=ScriptedMeasure(change))
    dec = RuleDecider() if policy == "agent" else Fixed(policy)
    res = run_agent(tools, dec, ActionGate(tools, AutoApprover(), log=lambda *a: None),
                    out_dir=str(ROOT / "data" / "recovery_video" / policy), dent_test=test, monitor=False, log=lambda *a: None)
    verdict = check(pr.printed, nom, p.spec, p.layer_h)
    return dict(p=p, nom=nom, printed=list(pr.printed), events=res["events"], verdict=verdict)


class Camera:
    """Chamber-camera frames of a layer stack, zoomed on the part, with the real-matched look."""

    def __init__(self, seed=11):
        self.cam = V.P1SCamera.load(ROOT / CAMERA) if (ROOT / CAMERA).exists() else V.P1SCamera.default()
        self.seed = seed

    def frame(self, layers, head_dxy=(0.0, 0.0)):
        top_z = layers[-1].z if layers else 0.0
        head = (XY[0] + head_dxy[0], XY[1] + head_dxy[1])
        look, _ = real_look(np.random.default_rng(self.seed), self.cam, head, V.plate_z_mm(self.cam, top_z, 0.0))
        look = V.Look(**{**look.__dict__, "filament_rgb": (0.25, 0.72, 0.61)})
        meshes = {"base": V.stack_mesh(layers, bulge_mm=0.05)} if layers else {}
        rgb, _, _ = render(self.cam, look, meshes, XY, YAW, top_z, 0.0)
        cx, cy, hw, hh = 615, 330, 300, 169                      # 16:9 zoom around the part
        return Image.fromarray(rgb[cy - hh:cy + hh, cx - hw:cx + hw])


def section(layers, x0, ylim):
    """Cut through the part at x = x0: per layer, the material intervals along y."""
    line = LineString([(x0, ylim[0] - 5), (x0, ylim[1] + 5)])
    out = []
    for lay in layers:
        g = lay.region.intersection(line)
        segs = [g] if g.geom_type == "LineString" else list(getattr(g, "geoms", []))
        out.append([(min(s.coords[0][1], s.coords[-1][1]), max(s.coords[0][1], s.coords[-1][1]))
                    for s in segs if s.geom_type == "LineString" and s.length > 0])
    return out


def draw_section(d, box, nom_sec, sec, k, layer_h, pause, fade, ylim):
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, 12, fill=PANEL)
    n = len(nom_sec)
    sx = (x1 - x0 - 60) / (ylim[1] - ylim[0])
    sz = (y1 - y0 - 50) / (n * layer_h)
    X = lambda y: x0 + 30 + (y - ylim[0]) * sx
    Z = lambda j: y1 - 20 - j * layer_h * sz
    for j, iv in enumerate(nom_sec):                            # the plan, as outlines
        for a, b in iv:
            if b > ylim[0] and a < ylim[1]:
                d.rectangle((X(max(a, ylim[0])), Z(j + 1), X(min(b, ylim[1])), Z(j)), outline=(70, 78, 92))
    for j in range(min(k, len(sec))):
        c = TEAL
        if pause - 5 <= j < pause:
            c = WARN                                            # dented layers
        elif fade and pause <= j < pause + fade:
            c = BLUE                                            # new G-code: back to the plan
        for a, b in sec[j]:
            if b > ylim[0] and a < ylim[1]:
                d.rectangle((X(max(a, ylim[0])), Z(j + 1) + 0.5, X(min(b, ylim[1])), Z(j) - 0.5), fill=c)
    d.text((x0 + 16, y0 + 10), "cut through the dented wall (outside on the left)", font=font(18), fill=MUTED)


def panel(img, x0, title, sub, cam_img, nom_sec, sec, k, layer_h, pause, fade, ylim, verdict=None):
    d = ImageDraw.Draw(img)
    pw = 920
    d.text((x0, 26), title, font=font(34, True), fill=TEXT)
    d.text((x0, 72), sub, font=font(22), fill=MUTED)
    cam_img = cam_img.resize((pw, int(pw * cam_img.height / cam_img.width)))
    img.paste(cam_img, (x0, 112))
    ch = cam_img.height
    d.text((x0 + 12, 120), f"chamber camera · layer {k}", font=font(20, True), fill=TEXT)
    draw_section(d, (x0, 112 + ch + 14, x0 + pw, H - 60), nom_sec, sec, k, layer_h, pause, fade, ylim)
    if verdict is not None:
        good, line = verdict
        yb = 112 + ch - 58
        d.rounded_rectangle((x0 + 10, yb, x0 + pw - 10, yb + 46), 10, fill=OK if good else ALARM)
        d.text((x0 + 26, yb + 7), line, font=font(26, True), fill=(10, 12, 16))


def legend(img):
    d = ImageDraw.Draw(img)
    x, y = 40, H - 40
    for c, t in ((TEAL, "printed as planned"), (WARN, "dented by hand"), (BLUE, "new G-code from the agent"),
                 ((70, 78, 92), "the plan (outline)")):
        d.rectangle((x, y + 4, x + 18, y + 22), fill=c)
        d.text((x + 26, y), t, font=font(20), fill=MUTED)
        x += 60 + d.textlength(t, font=font(20))


def card(lines, sub=()):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    y = H / 2 - 30 * (len(lines) + len(sub))
    for t, c, sz in lines:
        f = font(sz, True)
        d.text(((W - d.textlength(t, font=f)) / 2, y), t, font=f, fill=c)
        y += sz + 24
    y += 16
    for para in sub:
        for t in textwrap.wrap(para, 95):
            f = font(28)
            d.text(((W - d.textlength(t, font=f)) / 2, y), t, font=f, fill=MUTED)
            y += 42
        y += 8
    return np.asarray(img)


def verdict_line(v, scrapped=False):
    cap = v.metrics.get("capacity_mm3")
    if v.ok:
        return True, f"holds water ({cap / 1000:.1f} ml)  ✓"
    leak = v.metrics.get("leak_mm2", 0)
    return False, (f"leaks between layers ({leak:.0f} mm² over air)  ✗" if leak else "fails: " + v.violations[0][:60])


def bench_lines(path=ROOT / "results" / "dent_bench" / "summary.json"):
    if not path.exists():
        return []
    s = json.loads(path.read_text())
    meas = next((k for k in ("fit", "camera", "truth") if k in s), None)
    m = s.get(meas)
    meas = {"fit": "camera", "truth": "exact"}.get(meas, meas)
    if not m:
        return []
    n = m["agent"]["n"]
    f = lambda pol: f"{m[pol]['works']}/{n}"
    return [f"Benchmark: {n} random dents and pokes on a tray, a cup and a mug ({meas} measurement)",
            f"finished part works:  ignore {f('ignore')}  ·  scrap {f('scrap')}  ·  agent {f('agent')}",
            f"agent rescued {m['agent_rescues']} of the {m['ignore_fails']} prints that ignoring would have ruined"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="parts/print/water-tray/water-tray.yaml")
    ap.add_argument("--change", default="dent 0 -10 3")
    ap.add_argument("--pause", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "data" / "videos" / "sim_recovery_dent.mp4"))
    ap.add_argument("--layer-s", type=float, default=0.25)
    a = ap.parse_args()
    runs = {pol: simulate(a.part, a.change, a.pause, pol) for pol in ("ignore", "agent")}
    nom = runs["agent"]["nom"]
    p = runs["agent"]["p"]
    ev = runs["agent"]["events"][0]
    sit = ev["situation"]
    fade = (sit.get("correction") or {}).get("fade_layers") or 0
    dx, dy = map(float, a.change.split()[1:3])
    b = nom[0].region.bounds
    ylim = (b[1] - 1.5, b[1] + 6.0) if dy < 0 else (b[3] - 6.0, b[3] + 1.5)
    nom_sec = section(nom, dx, ylim)
    secs = {pol: section(r["printed"], dx, ylim) for pol, r in runs.items()}
    cam = Camera()
    rng = np.random.default_rng(3)
    w = imageio.get_writer(a.out, fps=FPS, codec="libx264", quality=None, pixelformat="yuv420p", macro_block_size=8,
                           output_params=["-crf", "30", "-preset", "slow"])
    put = lambda frame, s: [w.append_data(frame) for _ in range(max(1, int(round(s * FPS))))]

    depth = a.change.split()[3]
    put(card([("Recovering a dented print: the agent rewrites the G-code", TEXT, 46)],
             ["Simulated Bambu P1S · camera and look matched to the real printer",
              f"Water tray (must hold water) · at layer {a.pause} a person dents the front wall {depth} mm",
              "left: resume as planned    ·    right: the agent"]), 3.5)

    n = len(nom)
    titles = dict(ignore=("Resume as planned", "nobody changes the G-code"),
                  agent=("Agent", "measure · check function · new G-code · resume"))
    cam_cache = {}

    def cam_frame(layers, key):
        if key not in cam_cache:
            cam_cache[key] = cam.frame(layers, tuple(rng.uniform(-12, 12, 2)))
        return cam_cache[key]

    def frame(k, note=None, verdicts=None):
        img = Image.new("RGB", (W, H), BG)
        for j, pol in enumerate(("ignore", "agent")):
            r = runs[pol]
            layers = nom[:k] if k < a.pause else r["printed"][:k]
            same = k <= a.pause
            ci = cam_frame(layers, ("both" if same else pol, k, k == a.pause))
            panel(img, 40 + j * 960, *titles[pol], ci, nom_sec,
                  secs[pol] if k >= a.pause else nom_sec, k, p.layer_h, a.pause, fade if pol == "agent" else 0, ylim,
                  verdicts[pol] if verdicts else None)
        legend(img)
        if note:
            d = ImageDraw.Draw(img)
            f = font(30, True)
            tw = d.textlength(note, font=f)
            d.rounded_rectangle(((W - tw) / 2 - 24, 440, (W + tw) / 2 + 24, 500), 12, fill=(0, 0, 0))
            d.text(((W - tw) / 2, 452), note, font=f, fill=WARN)
        return np.asarray(img)

    for k in range(1, a.pause):
        put(frame(k), a.layer_s * (0.5 if k < a.pause - 8 else 1))
    put(frame(a.pause, f"layer {a.pause}: print paused, a person dents the front wall {depth} mm"), 3.0)

    # the agent's check, as it reported it
    fc = sit["function_if_continue"]
    bad = [f for f in fc["features"] if not f["ok"]]
    corr = sit.get("correction") or {}
    lines = [("The agent at the pause", TEXT, 40)]
    met = {k: v for f in fc["features"] for k, v in f.get("metrics", {}).items()}
    cmet = {k: v for f in corr.get("features", []) for k, v in f.get("metrics", {}).items()}
    wall = "front" if dy < 0 else "back"
    sub = [f"measured: a {depth} mm dent in the {wall} wall",
           ("resume as planned: " + (f"the next layer would hang {met.get('max_overhang_mm2', 0):.0f} mm² over air, "
            f"the tray would leak and hold {met.get('capacity_mm3', 0) / 1000:.1f} ml  ->  FAILS" if bad else "every check passes")),
           f"new G-code: start on the dented wall, move back to the plan over {fade} layers  ->  "
           + (f"holds water ({cmet.get('capacity_mm3', 0) / 1000:.1f} ml)  ->  PASSES"
              if all(f["ok"] for f in corr.get("features", [])) else "still fails"),
           f"decision: {ev['action'].upper()}"]
    put(card(lines, sub), 6.0)

    for k in range(a.pause + 1, n + 1):
        put(frame(k), a.layer_s * (1 if k <= a.pause + fade + 3 else 0.5))
    verdicts = {pol: verdict_line(r["verdict"]) for pol, r in runs.items()}
    put(frame(n, verdicts=verdicts), 4.0)
    end = [("Same dent, two endings", TEXT, 44),
           ("resume as planned: " + verdicts["ignore"][1], OK if verdicts["ignore"][0] else ALARM, 32),
           ("agent (new G-code): " + verdicts["agent"][1], OK if verdicts["agent"][0] else ALARM, 32)]
    put(card(end, bench_lines()), 6.0)
    w.close()
    print("->", a.out, {pol: str(r["verdict"]) for pol, r in runs.items()})


if __name__ == "__main__":
    main()
