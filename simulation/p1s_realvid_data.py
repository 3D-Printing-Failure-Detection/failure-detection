"""Sim data made to look like the real P1S live-camera recordings in data/real (Bambu Handy / Studio).

What the real recordings showed (docs: results/real_fewshot) and how this generator copies it:
- camera: fitted to real frames (data/real/camera_fit.npz: plate edges + brim at the bed centre);
- the toolhead is always in view right above the part (white body, black shroud with a white label, brass
  nozzle) and moves between frames; the X gantry rods cross the top of the view;
- textured plate: grey-brown speckle with sparkle and a soft glare, a bright steel edge;
- teal-green PLA (as printed) half the time, with an auto brim disc under the part;
- failures seen on the real printer: SPAGHETTI (strands curling off the top and falling around the part)
  and DETACH (the part knocked loose, dragged and tipped, strands from the nozzle); collapse, shift and
  under-extrusion from recovery/deform.py are kept at lower weight;
- the sample is exactly the real test's input (simulation/real_fewshot.py): a fixed square crop at the bed
  centre, the frame a few layers earlier (head elsewhere), now, and the same fixed box as guide. Some
  pairs have the bed in a different place in the earlier frame (start of print), labelled by the current
  frame, as on the real printer.

    python -m simulation.p1s_realvid_data gen --n 6000 --out data/p1s_realvid
    python -m simulation.p1s_realvid_data build --data data/p1s_realvid
    python -m simulation.p1s_realvid_data train --crops data/p1s_realvid/crops.npz --out runs/p1s_realvid
"""
from recovery import p1s_view as V                 # first: selects the EGL backend before MuJoCo loads

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point
from shapely.prepared import prep

from recovery.deform import random_failure
from recovery.types import Layer
from recovery.p1s_dent_data import FILAMENTS, PLATES, _jitter_rgb, _round_and_wobble, clean_mask
from recovery.p1s_layer_data import (CACHE_PARTS, TASKS_PER_WORKER, _nominal, default_parts, printed_stack,
                             safe_workers, stack_bounds)
from .real_fewshot import PART_C, PART_SIDE, guide_box
from recovery.models.dent import STORE

FAILURES = ("spaghetti", "detach", "collapse", "shift", "under_extrusion")   # 5 -> same net shape as v3
KINDS = ("ok",) + FAILURES
KIND_WEIGHTS = dict(spaghetti=2.0, detach=1.5, collapse=0.9, shift=0.9, under_extrusion=0.9)
REAL_PARTS = ("data/real/gcode/overhang.yaml", "data/real/gcode/tower.yaml")
CAMERA = "data/real/camera_fit.npz"
CHANGE_MM = 0.1
M = 1e-3


def default_config(**kw):
    cfg = dict(parts=default_parts(), real_parts=list(REAL_PARTS), p_real_part=0.4, shapes=160, p_shape=0.5,
               p_fail=0.55, kind_weights=KIND_WEIGHTS, since_layers=(1, 25), gap_layers=(1, 20),
               p_scene_change=0.08, p_empty=0.04, p_head_away=0.35, p_bed_low=0.12, crop_jitter_px=(15, (-50, 15)),
               blur_sigma=(0.2, 0.7), cool_wb=True, max_dim_mm=45.0, calib=CAMERA, seed=0, val_every=10)
    cfg.update(kw)
    return cfg


# ---------------------------------------------------------------- geometry helpers
def tube(P, r, m=6):
    """Open tube of radius r along the polyline P (N,3) -> verts, faces."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    a = np.where(np.abs(T[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    N = np.cross(T, a)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    B = np.cross(T, N)
    ang = 2 * np.pi * np.arange(m) / m
    ring = P[:, None] + r * (np.cos(ang)[None, :, None] * N[:, None] + np.sin(ang)[None, :, None] * B[:, None])
    n = len(P)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    a0 = i * m + j
    b0 = i * m + (j + 1) % m
    faces = np.concatenate([np.stack([a0, b0, b0 + m], -1).reshape(-1, 3), np.stack([a0, b0 + m, a0 + m], -1).reshape(-1, 3)])
    return ring.reshape(-1, 3), faces


def merge(meshes):
    vs, fs, k = [], [], 0
    for v, f in meshes:
        if len(f):
            vs.append(v)
            fs.append(f + k)
            k += len(v)
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.concatenate(vs), np.concatenate(fs)


def spaghetti(rng, top_region, z_support, z_nozzle, total_mm, nozzle_xy=None, r=None):
    """Strands extruded at the nozzle height that curl and fall onto the part top (inside `top_region`,
    at z_support) or the bed (z=0), piling up into a nest. Part frame, mm."""
    r = r or float(rng.uniform(0.18, 0.28))
    inside = prep(top_region) if not top_region.is_empty else None
    x0, y0, x1, y1 = top_region.bounds if not top_region.is_empty else (-5, -5, 5, 5)
    pile = {}
    strands, left = [], total_mm
    while left > 3:
        L = float(min(left, rng.uniform(12, 70)))
        left -= L
        p = np.array([rng.uniform(x0 - 2, x1 + 2), rng.uniform(y0 - 2, y1 + 2), z_nozzle])
        head, turn, step = rng.uniform(0, 2 * np.pi), 0.0, 0.6
        pts = [p.copy()]
        for _ in range(int(L / step)):
            turn = 0.85 * turn + rng.normal(0, 0.45)
            head += turn
            p = p + np.array([np.cos(head), np.sin(head), 0.0]) * step
            key = (int(p[0] // 1.5), int(p[1] // 1.5))
            on_part = inside is not None and inside.contains(Point(p[0], p[1]))
            floor = (z_support if on_part else 0.0) + r + pile.get(key, 0.0)
            p[2] = max(floor, p[2] - rng.uniform(0.2, 1.2) * step)
            if p[2] <= floor + 1e-6:
                pile[key] = pile.get(key, 0.0) + 0.5 * r
            pts.append(p.copy())
        strands.append(tube(np.array(pts), r))
    if nozzle_xy is not None and rng.random() < 0.6:                  # a strand still hanging off the nozzle
        top = np.array([nozzle_xy[0], nozzle_xy[1], z_nozzle + 0.5])
        end = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1), z_support + r])
        t = np.linspace(0, 1, 30)[:, None]
        wob = np.c_[rng.normal(0, 1.0, 30).cumsum() * 0.2, rng.normal(0, 1.0, 30).cumsum() * 0.2, np.zeros(30)]
        strands.append(tube(top + (end - top) * t + wob * np.sin(np.pi * t), r))
    return merge(strands)


def rigid(verts, rot_axis, angle_deg, shift_xy):
    """Tip the mesh over by angle around a horizontal axis through its footprint centre, rest it on the
    bed and slide it by shift_xy."""
    v = verts.copy()
    if not len(v):
        return v
    c = np.r_[v[:, :2].mean(0), 0.0]
    a = np.radians(angle_deg)
    k = np.r_[rot_axis, 0.0] / np.linalg.norm(rot_axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    v = (v - c) @ R.T + c
    v[:, 2] -= v[:, 2].min()
    v[:, :2] += shift_xy
    return v


# ---------------------------------------------------------------- printer look
def head_xml(hx, hy, nz, rng):
    """P1S toolhead (nozzle tip at hx, hy, nz in mm) and the X gantry, in the scene's world frame."""
    white = rng.uniform(0.78, 0.92) * np.array([0.97, 1.0, 1.03])
    black = rng.uniform(0.08, 0.16)
    g = lambda kind, size, pos, rgba, extra="": (
        f'<geom type="{kind}" size="{V._f(np.array(size) * M)}" pos="{V._f(np.array(pos) * M)}" rgba="{V._f(rgba)} 1" {extra}/>')
    parts = [
        g("cylinder", (0.8, 1.6), (hx, hy, nz + 1.6), (0.72, 0.55, 0.25)),                      # nozzle
        g("box", (5, 5, 2.5), (hx, hy, nz + 5.5), (0.22, 0.22, 0.23)),                            # heater block
        g("box", (24, 20, 5), (hx + 4, hy + 4, nz + 13), (black, black, black * 1.05)),          # shroud
        f'<geom type="box" size="{V._f(np.array((15, 0.3, 2.2)) * M)}" pos="{V._f(np.array((hx + 6, hy - 16.3, nz + 13.5)) * M)}" material="headwhite"/>',  # label
        f'<geom type="box" size="{V._f(np.array((27, 23, 27)) * M)}" pos="{V._f(np.array((hx, hy + 2, nz + 45)) * M)}" material="headwhite"/>',  # body
        g("cylinder", (11, 0.6), (hx + 13, hy - 21.5, nz + 45), (0.1, 0.1, 0.11), 'euler="90 0 0"'),  # fan
        f'<geom type="cylinder" fromto="{V._f(np.array([-60, hy + 10, nz + 72]) * M)} {V._f(np.array([320, hy + 10, nz + 72]) * M)}" '
        f'size="{7 * M}" rgba="0.12 0.12 0.13 1"/>',                                             # X rods
        f'<geom type="cylinder" fromto="{V._f(np.array([-60, hy + 34, nz + 60]) * M)} {V._f(np.array([320, hy + 34, nz + 60]) * M)}" '
        f'size="{5 * M}" rgba="0.2 0.2 0.21 1"/>',
    ]
    return "".join(parts)


def head_asset(rng):
    w = np.clip(rng.uniform(0.85, 1.0) * np.array([0.95, 0.98, 1.0]), 0, 1)
    w = w * rng.uniform(0.6, 0.9)
    return f'<material name="headwhite" rgba="{V._f(w)} 1" emission="{rng.uniform(0.0, 0.3):.3g}" specular="0.3"/>'


def plate_edge_xml(plate_z):
    """The steel sheet under the textured surface: its edge shows as a bright band near the camera."""
    return (f'<geom type="box" size="{V._f([V.BED_MM / 2 * M, V.BED_MM / 2 * M, 1.0 * M])}" '
            f'pos="{V._f([V.BED_MM / 2 * M, V.BED_MM / 2 * M, (plate_z - 2.0) * M])}" rgba="0.78 0.8 0.83 1"/>')


def chamber_xml(rng, nz):
    """What shows behind a lowered bed in the recordings: a white tag on the back wall and dark frame pillars."""
    tag = (f'<geom type="box" size="{V._f(np.array((rng.uniform(3, 6), 0.5, rng.uniform(15, 30))) * M)}" '
           f'pos="{V._f(np.array((rng.uniform(40, 220), 297, nz + rng.uniform(-50, 10))) * M)}" '
           f'rgba="{V._f(np.clip(rng.uniform(0.75, 0.95) * np.array([1, 0.93, 0.9]), 0, 1))} 1"/>')
    pil = "".join(f'<geom type="box" size="{V._f(np.array((rng.uniform(4, 10), rng.uniform(4, 10), 200)) * M)}" '
                  f'pos="{V._f(np.array((rng.uniform(-20, 280), rng.uniform(250, 292), nz)) * M)}" '
                  f'rgba="{V._f([rng.uniform(0.03, 0.1)] * 3)} 1"/>' for _ in range(int(rng.integers(0, 3))))
    return tag + pil


def real_look(rng, cam, head_xy, plate_z):
    nz = cam.calib_z_mm
    if rng.random() < 0.5:
        fil = _jitter_rgb((0.25, 0.72, 0.61), rng)                    # the teal-green PLA of the recordings
        fname = "teal_green"
    else:
        fname = list(FILAMENTS)[rng.integers(len(FILAMENTS))]
        fil = _jitter_rgb(FILAMENTS[fname], rng)
    if rng.random() < 0.92:                                           # textured PEI as recorded
        b = rng.uniform(0.7, 1.1)
        p1 = tuple(np.clip(np.array([0.33, 0.345, 0.37]) * b * rng.uniform(0.93, 1.07, 3), 0, 1))   # base (texture rgb1)
        p2 = tuple(np.clip(np.array([0.85, 0.80, 0.68]) * b, 0, 1))                                 # sparkle dots (markrgb)
        spec, pname = float(rng.uniform(0.25, 0.7)), "textured_pei_real"
    else:
        pname = list(PLATES)[rng.integers(len(PLATES))]
        p1, p2, spec = PLATES[pname]
    led = dict(pos=(float(rng.uniform(-10, 80)), float(rng.uniform(-10, 70)), nz + float(rng.uniform(170, 260))),
               target=(float(rng.uniform(90, 170)), float(rng.uniform(90, 170)), nz - 10.0),
               diffuse=float(rng.uniform(0.8, 1.25)), specular=float(rng.uniform(0.3, 0.7)), spot=True, shadow=False)
    lights = [led] + [dict(pos=(float(rng.uniform(0, 256)), float(rng.uniform(0, 256)), nz + float(rng.uniform(60, 200))),
                           target=(128.0, 128.0, nz - 10.0), diffuse=float(rng.uniform(0.1, 0.35)),
                           specular=0.05, spot=True, shadow=False) for _ in range(int(rng.integers(0, 3)))]
    gch = float(rng.uniform(0.2, 0.38))                              # blue-grey back wall
    extra = plate_edge_xml(plate_z) + chamber_xml(rng, nz) + ("" if head_xy is None else head_xml(head_xy[0], head_xy[1], nz, rng))
    look = V.Look(filament_rgb=fil, filament_specular=float(rng.uniform(0.2, 0.6)),
                  filament_shininess=float(rng.uniform(0.3, 0.8)), plate_rgb1=p1, plate_rgb2=p2,
                  plate_specular=spec, plate_random=float(rng.uniform(0.12, 0.3)),
                  plate_texrepeat=float(rng.uniform(1.0, 3.0)), plate_shininess=float(rng.uniform(0.2, 0.6)),
                  chamber_rgb=(gch * 0.88, gch * 0.95, gch * 1.08), ambient=float(rng.uniform(0.3, 0.5)),
                  headlight=float(rng.uniform(0.05, 0.25)), lights=lights, toolhead_xy=None, extra_xml=extra, extra_asset=head_asset(rng))
    return look, dict(filament=fname, plate=pname)


def with_brim(layers, rng):
    if rng.random() > 0.7 or not layers:
        return layers
    w = float(rng.uniform(2.0, 6.0))
    first = layers[0]
    return [Layer(first.z, first.region.buffer(w, quad_segs=8))] + list(layers[1:])


# ---------------------------------------------------------------- one sample
def pick_part(rng, cfg):
    for _ in range(20):
        if rng.random() < cfg["p_real_part"]:
            path = cfg["real_parts"][rng.integers(len(cfg["real_parts"]))]
        elif cfg.get("shapes") and rng.random() < cfg["p_shape"]:
            path = f"shape:{rng.integers(cfg['shapes'])}"
        else:
            path = cfg["parts"][rng.integers(len(cfg["parts"]))]
        part, nominal = _nominal(path)
        b = stack_bounds(nominal)
        if max(b[2] - b[0], b[3] - b[1]) <= cfg["max_dim_mm"] and len(nominal) >= 8:
            return path, part, nominal
    return path, part, nominal


def pick_kind(rng, cfg):
    p = np.array([cfg["kind_weights"][k] for k in FAILURES], float)
    return FAILURES[rng.choice(len(FAILURES), p=p / p.sum())]


class Print:
    """The part as printed after layer k (failure applied), as meshes in the part frame."""

    def __init__(self, nominal, kind, rng):
        self.nominal, self.kind, self.n = nominal, kind, len(nominal)
        self.k0 = int(rng.integers(max(3, self.n // 8), max(4, self.n - 2)))
        self.failure = None
        if kind in ("collapse", "shift", "under_extrusion"):
            self.failure = random_failure(nominal, rng, kind=kind, k0=self.k0)
            self.k0 = int(self.failure.k0)
        self.seed = int(rng.integers(1 << 30))
        self.detach = dict(axis=rng.normal(0, 1, 2), angle=float(rng.uniform(0, 100)),
                           shift=rng.normal(0, 1, 2) / np.sqrt(2) * rng.uniform(4, 28))
        self.per_layer_mm = float(rng.uniform(15, 50))

    def meshes(self, k, nozzle_xy, bulge):
        """{"base": layers that print fine, "fail": everything that is not as planned}."""
        nom = self.nominal
        if k <= 0:
            return {}
        if self.kind == "ok" or k <= self.k0:
            return {"base": V.stack_mesh(nom[:k], bulge_mm=bulge)}
        rng = np.random.default_rng([self.seed, k])
        s = k - self.k0
        if self.failure is not None:
            printed = printed_stack(nom, self.failure, k)
            return {"base": V.stack_mesh(printed[:self.k0], bulge_mm=bulge),
                    "fail": V.stack_mesh(printed, self.k0, None, bulge)}
        zn = nom[k - 1].z
        top = nom[self.k0 - 1]
        if self.kind == "spaghetti":
            spag = spaghetti(rng, top.region, top.z, zn, min(900, s * self.per_layer_mm), nozzle_xy)
            return {"base": V.stack_mesh(nom[:self.k0], bulge_mm=bulge), "fail": spag}
        # detach: the first layer (brim) stays, the body is knocked over and dragged, strands from the nozzle
        body_v, body_f = V.stack_mesh(nom[:self.k0], 1, None, bulge)
        body = (rigid(body_v, self.detach["axis"], self.detach["angle"], self.detach["shift"]), body_f)
        spag = spaghetti(rng, nom[0].region, nom[0].z, zn, min(500, s * self.per_layer_mm * 0.6), nozzle_xy)
        return {"base": V.stack_mesh(nom[:1], bulge_mm=bulge), "fail": merge([body, spag])}


def head_position(rng, xy, bounds, cfg):
    if rng.random() < cfg["p_head_away"]:
        return (float(np.clip(xy[0] + rng.uniform(-70, 70), 10, 246)), float(np.clip(xy[1] + rng.uniform(-30, 90), 10, 246)))
    return (float(xy[0] + rng.uniform(bounds[0] - 3, bounds[2] + 3)), float(xy[1] + rng.uniform(bounds[1] - 3, bounds[3] + 3)))


def crop_view(rgb, off=(0, 0)):
    x0, y0 = PART_C[0] - PART_SIDE // 2 + off[0], PART_C[1] - PART_SIDE // 2 + off[1]
    c = rgb[max(y0, 0):y0 + PART_SIDE, x0:x0 + PART_SIDE]
    return cv2.resize(c, (STORE, STORE), interpolation=cv2.INTER_AREA)


def render(cam, look, meshes, xy, yaw, top_z, drop, show_plan=None):
    parts = dict(meshes)
    if show_plan is not None:
        parts["plan"] = show_plan
    with V.P1SScene(cam, look, parts, xy, yaw, top_z, drop) as s:
        rgb, depth = s.render([k for k in meshes])
        plan_depth = s.render([k for k in parts if k in ("base", "plan")])[1] if show_plan is not None else None
    return rgb, depth, plan_depth


def make_sample(i, cfg):
    rng = np.random.default_rng([cfg["seed"], i])
    path, part, nominal0 = pick_part(rng, cfg)
    wob = _round_and_wobble(nominal0, rng, float(rng.uniform(0, 0.3)), float(rng.uniform(0, 0.03)))
    if any(w.region.is_empty and not o.region.is_empty for w, o in zip(wob, nominal0)):
        wob = list(nominal0)                                          # thin parts (the 0.5 mm tower): no rounding
    nominal = with_brim(wob, rng)
    n = len(nominal)
    kind = pick_kind(rng, cfg) if rng.random() < cfg["p_fail"] else "ok"
    pr = Print(nominal, kind, rng)
    if kind == "ok":
        k = 0 if rng.random() < cfg["p_empty"] else int(rng.integers(1, n + 1))
    else:
        k = int(min(n, pr.k0 + rng.integers(*cfg["since_layers"])))
    gap = int(rng.integers(*cfg["gap_layers"]))
    kp = max(0, k - gap)

    base = V.P1SCamera.load(cfg["calib"]) if cfg["calib"] and Path(cfg["calib"]).exists() else V.P1SCamera.default()
    cam = base.jittered(rng, pos_mm=1.5, rot_deg=0.6, f_rel=0.02, k1=0.02, k2=0.01)
    xy = (float(128 + rng.normal(0, 5)), float(126 + rng.normal(0, 5)))
    yaw = float(rng.uniform(0, 360))
    bounds = stack_bounds(nominal)
    bulge = float(rng.uniform(0.02, 0.08))
    drop = float(rng.uniform(0.0, 0.4))
    bed_low = kind == "ok" and rng.random() < cfg.get("p_bed_low", 0)   # start / end of print: bed far down
    if bed_low:
        drop = float(rng.uniform(15, 150))
    top_z = nominal[k - 1].z if k > 0 else 0.0
    head = head_position(rng, xy, bounds, cfg)
    look, look_lab = real_look(rng, cam, head, V.plate_z_mm(cam, top_z, drop))
    nozzle_local = None
    if head is not None:
        c, s_ = np.cos(np.radians(-yaw)), np.sin(np.radians(-yaw))
        d = np.array(head) - np.array(xy)
        nozzle_local = (c * d[0] - s_ * d[1], s_ * d[0] + c * d[1])

    cur_m = pr.meshes(k, nozzle_local, bulge)
    plan = V.stack_mesh(nominal[:k], bulge_mm=bulge) if k > 0 else None
    if kind != "ok" and k > 0:
        cur, d_print, d_plan = render(cam, look, cur_m, xy, yaw, top_z, drop,
                                      show_plan=plan if "fail" in cur_m else None)
        if d_plan is None:
            d_plan = d_print
        # the plan render shows base + plan; the base is shared so only the plan part matters
        mask = clean_mask(np.abs(d_print - d_plan) > CHANGE_MM)
    else:
        cur, _, _ = render(cam, look, cur_m, xy, yaw, top_z, drop)
        mask = np.zeros(cur.shape[:2], np.uint8)

    # earlier frame: kp layers, head elsewhere; sometimes the bed somewhere else (start of print)
    scene_change = rng.random() < cfg["p_scene_change"]
    p_top = nominal[kp - 1].z if kp > 0 else 0.0
    p_drop = drop + (float(rng.uniform(20, 120)) if scene_change else 0.0)
    head_p = head_position(rng, xy, bounds, cfg)
    look_p, _ = real_look(np.random.default_rng([cfg["seed"], i, 3]), cam, head_p, V.plate_z_mm(cam, p_top, p_drop))
    look_p = V.Look(**{**look.__dict__, "extra_xml": look_p.extra_xml, "lights": look.lights})
    prev, _, _ = render(cam, look_p, pr.meshes(kp, nozzle_local, bulge), xy, yaw, p_top, p_drop)

    jx, jy = cfg.get("crop_jitter_px", (0, 0))
    jy = (-jy, jy) if np.isscalar(jy) else jy                         # recordings: the plate sits lower in the crop
    off = (int(rng.integers(-jx, jx + 1)), int(rng.integers(jy[0], jy[1] + 1)))   # covers the leftover camera-fit error
    m = crop_view(mask, off)
    m = (m > 64).astype(np.uint8) * 255
    label = dict(id=f"{i:06d}", split="val" if cfg["val_every"] and i % cfg["val_every"] == 0 else "train",
                 part=part.name, kind=kind, layer=k, layers_total=n, prev_layer=kp, failure_started_layer=
                 None if kind == "ok" else int(pr.k0), scene_change=bool(scene_change), bed_low=bool(bed_low),
                 head_away=bool(np.hypot(head[0] - xy[0], head[1] - xy[1]) > 30), change_px=int((m > 0).sum()),
                 visible=bool(kind != "ok" and (m > 0).sum() >= 15), look=look_lab, part_xy_mm=[round(v, 2) for v in xy],
                 yaw_deg=round(yaw, 1))
    return crop_view(prev, off), crop_view(cur, off), m, label


def _write(i, cfg, out):
    lab_path = out / "labels" / f"{i:06d}.json"
    if lab_path.exists():
        return i, "skip"
    prev, cur, mask, label = make_sample(i, cfg)
    rng = np.random.default_rng([cfg["seed"], i, 7])
    ph0 = V.Photometric.sample(rng)
    if cfg.get("cool_wb"):                                            # the recordings are slightly blue, never pink
        ph0 = replace(ph0, wb=(float(rng.uniform(0.9, 1.04)), float(rng.uniform(0.95, 1.05)), float(rng.uniform(0.98, 1.12))))
    ph1 = ph0.perturbed(rng)
    imgs = []
    for rgb, ph in ((prev, ph0), (cur, ph1)):
        x = ph.apply(rgb, rng, jpeg=False)
        if cfg.get("blur_sigma") and rng.random() < 0.5:              # phone/stream softness of the recordings
            x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(*cfg["blur_sigma"])))
        if rng.random() < 0.7:                                        # stream / screen-recording resolution
            s = rng.uniform(0.45, 0.85)
            x = cv2.resize(cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (STORE, STORE))
        ok, buf = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, ph.jpeg_quality])
        imgs.append(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])
    np.savez_compressed(out / "samples" / f"{i:06d}.npz", prev=imgs[0], cur=imgs[1], mask=mask)
    tmp = lab_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(label))
    tmp.replace(lab_path)
    return i, label["kind"]


def _worker(args):
    i, cfg, out = args
    try:
        return _write(i, cfg, Path(out))
    except Exception as e:
        return i, f"error: {type(e).__name__}: {e}"


def generate(n, out, cfg, workers=None, start=0, log=print):
    out = Path(out)
    for d in ("samples", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "parts"} | dict(n_parts=len(cfg["parts"]))))
    jobs = [(i, cfg, str(out)) for i in range(start, start + n)]
    workers = safe_workers(workers, log)
    log(f"{n} samples with {workers} workers -> {out}")
    t0, errors, counts = time.time(), [], {}
    pool = mp.get_context("spawn").Pool(workers, maxtasksperchild=TASKS_PER_WORKER) if workers > 1 else None
    it = pool.imap_unordered(_worker, jobs, chunksize=4) if pool else map(_worker, jobs)
    for done, (i, r) in enumerate(it, 1):
        if r.startswith("error"):
            errors.append((i, r))
        else:
            counts[r] = counts.get(r, 0) + 1
        if done % 100 == 0 or done == n:
            log(f"{done}/{n} ({time.time() - t0:.0f}s) {counts} errors {len(errors)}")
    if pool:
        pool.close()
        pool.join()
    for e in errors[:10]:
        log("  ", e)
    return counts, errors


def build(data_dir, out_path=None):
    data_dir = Path(data_dir)
    out_path = Path(out_path or data_dir / "crops.npz")
    labs = sorted((data_dir / "labels").glob("*.json"))
    X = np.zeros((len(labs), STORE, STORE, 7), np.uint8)
    Y = np.zeros((len(labs), STORE, STORE), np.uint8)
    g = guide_box()
    meta = dict(ids=[], split=[], part=[], change_px=[], visible=[], since=[], kind_name=[])
    kinds = np.zeros(len(labs), np.int64)
    for j, p in enumerate(labs):
        l = json.loads(p.read_text())
        d = np.load(data_dir / "samples" / f"{l['id']}.npz")
        X[j] = np.concatenate([d["prev"], d["cur"], g[..., None]], -1)
        Y[j] = d["mask"]
        kinds[j] = KINDS.index(l["kind"])
        for k in ("split", "part", "change_px", "visible"):
            meta[k].append(l[k])
        meta["ids"].append(l["id"])
        meta["kind_name"].append(l["kind"])
        meta["since"].append(None if l["failure_started_layer"] is None else l["layer"] - l["failure_started_layer"])
    np.savez(out_path, x=X, mask=Y, kind=kinds, meta=json.dumps(meta))
    print(f"{len(labs)} samples -> {out_path}")


def contact(data_dir, out, n=24):
    data_dir = Path(data_dir)
    labs = sorted((data_dir / "labels").glob("*.json"))[:n]
    rows = []
    for p in labs:
        l = json.loads(p.read_text())
        d = np.load(data_dir / "samples" / f"{l['id']}.npz")
        cur = d["cur"][..., ::-1].copy()
        cur[d["mask"] > 0] = (cur[d["mask"] > 0] * 0.6 + np.array([0, 0, 255]) * 0.4).astype(np.uint8)
        t = np.hstack([d["prev"][..., ::-1], cur])
        cv2.putText(t, f"{l['kind']} L{l['prev_layer']}->{l['layer']}{' SC' if l['scene_change'] else ''}", (4, 16), 0, 0.5, (0, 255, 255), 1)
        rows.append(cv2.resize(t, (384, 192)))
    while len(rows) % 4:
        rows.append(np.zeros_like(rows[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(rows[k:k + 4]) for k in range(0, len(rows), 4)]))


# ---------------------------------------------------------------- training (sim only)
def train(crops, out_dir, init="runs/p1s_layer", epochs=12, bs=32, lr=1e-4, seed=0, log=print):
    """Fine-tune the v3 sim model (or `init=None`: ImageNet MiT-b2) on this real-matched sim data. No real
    recording is used: the epoch is picked on the sim val split."""
    import torch
    from recovery.models import p1s_layer as PL
    from recovery.models.dent import to_tensor
    from recovery.models.nets import device, seg_logits
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = PL.load_crops(crops)
    split = np.array(d["meta"]["split"])
    tr, va = np.nonzero(split == "train")[0], np.nonzero(split == "val")[0]
    if init:
        model, _, dev = PL.load_model(init)
    else:
        dev = device()
        model = PL.build_model(pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    kind_t = torch.from_numpy(d["kind"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, hist, t0 = -1e9, [], time.time()
    for ep in range(epochs):
        model.train()
        tl = 0.0
        perm = rng.permutation(tr)
        for i in range(0, len(perm), bs):
            idx = np.sort(perm[i:i + bs])
            xb, mb = d["x"][idx], d["mask"][idx]
            if rng.random() < 0.5:
                xb, mb = xb[:, :, ::-1], mb[:, :, ::-1]
            x, m = to_tensor(np.ascontiguousarray(xb), np.ascontiguousarray(mb), train=True, rng=rng)
            x, m = x.to(dev), m.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                lo = seg_logits(model, x).float()
            loss = PL.model_loss(lo, m, kind_t[idx].to(dev))
            opt.zero_grad(), loss.backward(), opt.step(), sch.step()
            tl += loss.item() * len(idx)
        area, pk, mk = PL.raw_outputs(model, d["x"][va], dev)
        min_area = PL.tune_min_area(d["kind"][va], area, pk)
        pred = PL.decide(area, pk, min_area)
        kt = d["kind"][va]
        caught = float((pred[kt > 0] > 0).mean())
        fa = float((pred[kt == 0] > 0).mean())
        type_ok = float((pred[(kt > 0) & (pred > 0)] == kt[(kt > 0) & (pred > 0)]).mean()) if ((kt > 0) & (pred > 0)).any() else 0.0
        by = {k: round(float((pred[kt == j] > 0).mean()), 3) for j, k in enumerate(KINDS) if j and (kt == j).any()}
        h = dict(epoch=ep + 1, loss=tl / len(tr), min_area=int(min_area), caught=caught, false_alarm=fa,
                 type_ok=type_ok, caught_by_type=by)
        hist.append(h)
        log(f"epoch {ep + 1}/{epochs} loss {h['loss']:.3f} | sim val caught {caught:.3f} false-alarm {fa:.3f} "
            f"type-ok {type_ok:.3f} {by} (min area {min_area}) ({time.time() - t0:.0f}s)")
        score = caught - 2 * fa
        if score > best:
            best = score
            torch.save(model.state_dict(), out_dir / "model.pt")
            best_h = h
    (out_dir / "config.json").write_text(json.dumps(dict(
        seg_arch="nvidia/mit-b2", segmenter_config=model.config.to_dict(), size=256, store=STORE, kinds=list(KINDS),
        min_area=best_h["min_area"], crops=str(crops), init=init, epochs=epochs, bs=bs, lr=lr, seed=seed)))
    (out_dir / "val.json").write_text(json.dumps(dict(best=best_h, history=hist), indent=1))
    return best_h


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--n", type=int, default=6000)
    g.add_argument("--out", default="data/p1s_realvid")
    g.add_argument("--start", type=int, default=0)
    g.add_argument("--workers", type=int, default=None)
    g.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("build")
    b.add_argument("--data", default="data/p1s_realvid")
    c = sub.add_parser("contact")
    c.add_argument("--data", default="data/p1s_realvid")
    c.add_argument("--out", default="data/p1s_realvid/contact.jpg")
    t = sub.add_parser("train")
    t.add_argument("--crops", default="data/p1s_realvid/crops.npz")
    t.add_argument("--out", default="runs/p1s_realvid")
    t.add_argument("--init", default="runs/p1s_layer", help="checkpoint to start from; 'none' = ImageNet")
    t.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.crops, a.out, None if a.init == "none" else a.init, a.epochs)
    elif a.cmd == "gen":
        generate(a.n, a.out, default_config(seed=a.seed), a.workers, a.start)
    elif a.cmd == "build":
        build(a.data)
    else:
        contact(a.data, a.out)


if __name__ == "__main__":
    main()
