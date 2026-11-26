"""Where the agent's measurement of a change comes from during a dent test.

- ManualMeasure: a person types what the part now looks like ('dent X Y DEPTH', 'poke X Y',
  'none'; part-centred mm, e.g. the tray's front wall middle is 0 -10). The decision, approval
  and action steps are the same as with the camera.
- ScriptedMeasure: the same, given in advance (rehearsal and tests).
- SideViewMeasure: the printer camera (front-left, low, wide lens). The dent detector
  (recovery/models/dent.py) compares the frames saved before and after the change and says
  dent / poke / none, which wall and where along it; the person types the depth of a dent. Opt-in
  (--measure sideview) on the real printer until it is scored on real dent-test photos.
Each returns (new shapes for the top layers or None, a description for the log). A measure may set
`evidence` (a dict) for the approval prompt."""
import numpy as np

from .rehearse import change_from

PROMPT = ("Describe the part now (mm from the part centre): 'dent X Y DEPTH', 'poke X Y' or 'none'\n"
          "  tray: front wall middle = 0 -10, right wall middle = 15 0 > ")


class ManualMeasure:
    name = "manual"

    def __init__(self, ask=input, show=print, taper_layers=5):
        self.ask, self.show, self.taper = ask, show, taper_layers

    def __call__(self, tools):
        top = tools.known[-self.taper:]
        while True:
            desc = self.ask(PROMPT).strip() or "none"
            try:
                return change_from(desc, top), desc
            except ValueError as e:
                self.show(e)


class ScriptedMeasure:
    name = "scripted"

    def __init__(self, description, taper_layers=5):
        self.description, self.taper = description, taper_layers

    def __call__(self, tools):
        return change_from(self.description, tools.known[-self.taper:]), self.description


DEPTH_PROMPT = ("The camera sees a DENT on the {wall} wall at ({x:.1f}, {y:.1f}) mm. How deep is it, in mm?\n"
                "  (decides resume vs correct: on the tray 1 to 1.5 mm still passes, 2 mm and more needs correct) > ")


def ask_depth(wall, x, y, ask=input, show=print):
    """The person types the depth of a dent the camera found (the detector does not measure depth)."""
    while True:
        a = ask(DEPTH_PROMPT.format(wall=wall, x=x, y=y)).strip()
        try:
            d = float(a)
            if d > 0:
                return d
        except ValueError:
            pass
        show("type the depth in mm, e.g. 1.5")


class SideViewMeasure:
    """Dent / poke / none from the before and after frames of the pause, in the P1S camera's own view.
    The camera gives the kind, the wall and the position; the detector does not measure depth, and depth
    decides resume vs correct, so `depth(wall, x, y)` supplies it: the person types it on the real printer,
    a rehearsal passes the scripted depth. A poke always opens the wall."""
    name = "sideview"

    def __init__(self, ckpt="runs/dent", cam=None, depth=ask_depth, taper_layers=5, yaw_deg=0.0):
        from ..models.dent import DentDetector
        self.det = DentDetector(ckpt, cam)
        self.depth, self.taper, self.yaw = depth, taper_layers, yaw_deg
        self.evidence = None

    def __call__(self, tools):
        before, after = tools.pause_frames
        top = tools.known[-self.taper:]
        origin = getattr(tools.pr, "origin", None) or tools.part.origin
        r = self.det.predict(before[..., ::-1], after[..., ::-1], origin, self.yaw, top[-1].z,
                             bounds=top[-1].region.bounds)
        min_area = self.det.cfg["min_area"]
        p_dent, p_poke = r["p_dent_vs_poke"]
        self.evidence = dict(kind=r["kind"], changed_px=r["change_px_crop"], min_px=min_area,
                             p_dent=p_dent, p_poke=p_poke, wall=r["wall"],
                             p_wall=r["wall_prob"].get(r["wall"]) if r["wall"] else None)
        note = f"camera (side view): {r['kind']}"
        if r["kind"] == "none" or r["at_mm"] is None:
            return None, note
        x, y = r["at_mm"]
        if r["kind"] == "dent":
            depth = float(self.depth(r["wall"], x, y))
            desc = f"dent {x:.1f} {y:.1f} {depth:g}"
        else:
            desc = f"poke {x:.1f} {y:.1f}"
        return change_from(desc, top), f"{note}, {r['wall']} wall -> '{desc}'" + (
            " (depth typed by the person)" if r["kind"] == "dent" and self.depth is ask_depth else "")


def describe_evidence(e):
    """One line on how sure the camera is, for the approval prompt."""
    if not e:
        return ""
    s = f"detector: {e['kind']}; changed area {e['changed_px']} px (needs {e['min_px']} px to count)"
    if e["kind"] != "none":
        s += f"; dent {e['p_dent']:.0%} / poke {e['p_poke']:.0%}; {e['wall']} wall {e['p_wall']:.0%}"
    if e["kind"] == "none" or e["changed_px"] < 2 * e["min_px"]:
        s += "  <- close to the threshold: check the images"
    return s


class FitSideViewMeasure(SideViewMeasure):
    """SideViewMeasure, then a fit of the change to the frames (analysis by synthesis). The detector's
    wall and position are only good to 1-2 mm, and on a 1.2-2 mm wall that is the difference between a
    correction that sits on the wall and one that hangs over air. So: render the part with candidate
    changes (no change; dents of two depths and pokes, every `step_mm` around the outer wall), keep the
    one whose before->after change looks most like the one the camera saw, then refine its position to
    `fine_mm` near it. The depth of a dent is still typed by the person (the fit only places it).

    In the rehearsal the frames come from the same renderer, so this is an upper bound for the real
    printer, where the rendered look only approximates the camera (fitted camera, simulation/p1s_realvid_data)."""
    name = "sideview+fit"

    def __init__(self, *args, step_mm=2.0, fine_mm=0.5, fit_depths=(1.5, 4.0), look=None, **kw):
        super().__init__(*args, **kw)
        self.step, self.fine, self.fit_depths, self.look = step_mm, fine_mm, fit_depths, look

    def _renders(self, tools, descs):
        """Blurred BGR render of the part with each candidate change applied to its top layers."""
        import cv2
        from .. import p1s_view as V
        known, lo = tools.known, len(tools.known) - self.taper
        origin = getattr(tools.pr, "origin", None) or tools.part.origin
        base = V.stack_mesh(known[:lo])
        out = {}
        for i in range(0, len(descs), 4):                       # a scene holds at most 5 meshes
            parts = {"base": base}
            for j, d in enumerate(descs[i:i + 4]):
                top = list(known[lo:])
                new = change_from(d, top) or []
                if new:
                    top[len(top) - len(new):] = new
                parts[f"c{j}"] = V.stack_mesh(known[:lo] + top, lo)
            with V.P1SScene(self.det.cam, self.look or V.Look(), parts, origin, self.yaw, known[-1].z) as sc:
                if self._box is None:                          # crop everything to the part (+ margin)
                    _, dep = sc.render(["base", "c0"], scene=False)
                    ys, xs = np.nonzero(dep < dep.max() * 0.98)          # background = far plane
                    m = 40
                    self._box = (max(ys.min() - m, 0), ys.max() + m, max(xs.min() - m, 0), xs.max() + m)
                y0, y1, x0, x1 = self._box
                for j, d in enumerate(descs[i:i + 4]):
                    rgb, _ = sc.render(["base", f"c{j}"])
                    out[d] = cv2.GaussianBlur(rgb[y0:y1, x0:x1, ::-1].astype(np.float32), (0, 0), 1.5)
        return out

    def _ring(self, top, step):
        """Points every `step` mm around the outer wall of the top layer (part-centred mm)."""
        reg = top.region
        poly = max(reg.geoms, key=lambda g: g.area) if reg.geom_type == "MultiPolygon" else reg
        ext = poly.exterior
        return [ext.interpolate(s).coords[0] for s in np.arange(0, ext.length, step)]

    def _fit(self, tools, descs, obs, cache):
        need = [d for d in descs if d not in cache]
        cache.update(self._renders(tools, need))
        ref = cache["none"]
        roi = None
        for d in descs:
            m = np.abs(cache[d] - ref).max(-1) > 3
            roi = m if roi is None else roi | m
        roi = roi | (np.abs(obs).max(-1) > 6)
        if not roi.any():
            return "none", {}
        err = {d: float(((obs - (cache[d] - ref))[roi] ** 2).mean()) for d in descs}
        return min(err, key=err.get), err

    def __call__(self, tools):
        import cv2
        new, note = super().__call__(tools)
        guess = self.evidence
        self._box = None
        cache = {"none": None}
        cache.update(self._renders(tools, ["none"]))
        y0, y1, x0, x1 = self._box
        before, after = (f[y0:y1, x0:x1] for f in tools.pause_frames)
        obs = cv2.GaussianBlur(after.astype(np.float32), (0, 0), 1.5) - cv2.GaussianBlur(before.astype(np.float32), (0, 0), 1.5)
        top = tools.known[-self.taper:]
        pts = self._ring(top[-1], self.step)
        descs = ["none"] + [f"dent {x:.2f} {y:.2f} {d:g}" for x, y in pts for d in self.fit_depths] + \
                [f"poke {x:.2f} {y:.2f}" for x, y in pts[::2]]
        best, err = self._fit(tools, descs, obs, cache)
        if best != "none":                                       # refine the position along the wall
            w = best.split()
            bx, by = float(w[1]), float(w[2])
            near = [(x, y) for x, y in self._ring(top[-1], self.fine) if np.hypot(x - bx, y - by) <= self.step * 1.5]
            if w[0] == "dent":
                fine = ["none"] + [f"dent {x:.2f} {y:.2f} {w[3]}" for x, y in near]
            else:
                fine = ["none"] + [f"poke {x:.2f} {y:.2f}" for x, y in near]
            best, err = self._fit(tools, fine + [best], obs, cache)
        self.evidence = dict(guess or {}, fit=best, fit_candidates=len(cache))
        if best == "none":
            return None, f"{note}; fit: no change"
        w = best.split()
        x, y = float(w[1]), float(w[2])
        if w[0] == "dent":
            depth = float(self.depth(guess.get("wall") if guess else None, x, y))
            desc = f"dent {x:.1f} {y:.1f} {depth:g}"
        else:
            desc = f"poke {x:.1f} {y:.1f}"
        return change_from(desc, top), f"{note}; fit -> '{desc}'"
