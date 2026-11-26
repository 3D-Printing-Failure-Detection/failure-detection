"""Few-shot test on real P1S recordings: train on 1 failure + 1 success video, test on the rest.

The recordings are phone/desktop screen recordings of the live camera (Bambu Handy or Bambu Studio), not
per-layer timelapses, and there is no calibrated plan outline. So each sample is: the camera view 20 s
earlier, the camera view now (both cropped to a fixed square around the part, which sits at the bed centre
in every print) and a fixed box where the part is, standing in for the plan outline. Same 7-channel input
and network as the sim model (recovery/models/p1s_layer.py), so the sim weights can be used directly.

    python -m simulation.real_fewshot prepare            # data/real/frames/* -> data/real/samples.npz
    python -m simulation.real_fewshot run                # zero-shot + two fine-tunes -> results/real_fewshot/
"""
import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

from recovery.models.dent import SIZE, STORE, to_tensor
from recovery.models.nets import device, seg_logits
from recovery.models import p1s_layer as PL

REAL = Path("data/real")
CAM_W, CAM_H = 1280, 720
PART_C, PART_SIDE = (615, 290), 340          # square around the part in the normalised camera view
GAP_S = 20                                    # "previous" frame this many seconds earlier

# video -> (label rule, layout). label: None = success (all ok); (last_ok_s, first_fail_s) for failures.
VIDEOS = dict(
    SDFail=dict(fail=(98, 119), layout="studio_rec",
                bad=[(99, 119), (150, 182), (197, 201), (205, 206)], part="overhang"),
    SFAIL=dict(fail=(390, 400), layout="handy", part="overhang"),
    SFAIL2=dict(fail=(325, 340), layout="handy", part="overhang"),
    SUCCESS=dict(fail=None, layout="handy", part="overhang"),
    SUCCESS4=dict(fail=None, layout="handy", part="overhang"),
    SUCCESS2=dict(fail=None, layout="handy", part="tower"),
    SUCCESS3=dict(fail=None, layout="handy", part="tower"),
)
TRAIN = ("SDFail", "SUCCESS4")


def camera_view(f, layout, t):
    """Frame of a screen recording -> the printer camera image alone, 1280x720."""
    if f.shape[0] > f.shape[1]:                                  # phone held sideways
        f = cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE)
    H, W = f.shape[:2]
    if layout == "handy":                                        # Bambu Handy full-screen live view
        c = f[:, int(W * 174 / 1920):int(W * 1746 / 1920)]
    elif t < 73:                                                 # Studio recording: full-screen camera first
        c = f[int(56 * H / 832):int(776 * H / 832)]
    else:                                                        # then the Device tab's camera panel
        c = f[int(130 * H / 832):int(441 * H / 832), int(199 * W / 1280):int(753 * W / 1280)]
    return cv2.resize(c, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)


def part_crop(view):
    x0, y0 = PART_C[0] - PART_SIDE // 2, PART_C[1] - PART_SIDE // 2
    c = view[max(y0, 0):y0 + PART_SIDE, x0:x0 + PART_SIDE]
    return cv2.resize(c, (STORE, STORE), interpolation=cv2.INTER_AREA)


def guide_box():
    g = np.zeros((STORE, STORE), np.uint8)                       # where the part is: middle 40 % of the crop
    a, b = int(STORE * 0.30), int(STORE * 0.70)
    g[int(STORE * 0.35):int(STORE * 0.80), a:b] = 255
    return g


def prepare(out=REAL / "samples.npz", sheet=REAL / "crops_check.jpg"):
    xs, rows, thumbs = [], [], []
    g = guide_box()
    for name, v in VIDEOS.items():
        fs = sorted(glob.glob(str(REAL / "frames" / name / "*.jpg")))
        bad = lambda t: any(a <= t < b for a, b in v.get("bad", []))
        crops = {}
        for t, p in enumerate(fs):
            if not bad(t):
                c = part_crop(camera_view(cv2.imread(p), v["layout"], t))
                if (c.mean(2) > 200).mean() < 0.3:                   # skip app pop-ups covering the camera
                    crops[t] = c[..., ::-1]                          # RGB
        for t, cur in crops.items():
            tp = max([s for s in crops if s <= t - GAP_S], default=None)
            if tp is None:
                continue
            if v["fail"] is None:
                y = 0
            elif t <= v["fail"][0]:
                y = 0
            elif t >= v["fail"][1]:
                y = 1
            else:
                continue                                         # unsure window around the onset
            xs.append(np.concatenate([crops[tp], cur, g[..., None]], -1))
            rows.append(dict(video=name, t=t, y=y, part=v["part"]))
        ts = sorted(crops)
        thumbs.append(np.hstack([cv2.resize(crops[ts[int(q * (len(ts) - 1))]][..., ::-1], (160, 160))
                                 for q in np.linspace(0.3, 1, 8)]))
    np.savez_compressed(out, x=np.stack(xs), meta=json.dumps(rows))
    cv2.imwrite(str(sheet), np.vstack(thumbs))
    n = {k: sum(r["video"] == k for r in rows) for k in VIDEOS}
    print(f"{len(rows)} samples -> {out}", n, f"check crops: {sheet}")


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def scores(model, x, dev, bs=64, region="box"):
    """Per sample: flagged area (px > 0.5) and a smooth score (mean of the top 1 % failure logits).
    region="box": only inside the part box (guide_box), where the part can be. On the real recordings the
    model's strongest response on good prints is the toolhead (the real one has the Bambu Lab front, the
    sim one is a plain box), which sits above the part; "crop": the whole crop."""
    model.eval()
    area, top = [], []
    inside = None
    for i in range(0, len(x), bs):
        t = to_tensor(x[i:i + bs]).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            lo = seg_logits(model, t).float()[:, 0]
        if region == "box":
            if inside is None:
                g = torch.tensor(guide_box() > 0, device=dev)[None, None].float()
                inside = Fn.interpolate(g, lo.shape[-2:], mode="nearest")[0, 0] > 0
            lo = lo[:, inside]
        else:
            lo = lo.flatten(1)
        area.append((lo > 0).sum(1).cpu().numpy())
        k = max(1, lo.shape[1] // 100)
        top.append(lo.topk(k, 1).values.mean(1).cpu().numpy())
    return np.concatenate(area), np.concatenate(top)


def alarm_time(ts, flagged, confirm=5):
    """First time `confirm` samples in a row are flagged (1 sample per second)."""
    run = 0
    for t, f in zip(ts, flagged):
        run = run + 1 if f else 0
        if run >= confirm:
            return t
    return None


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def report(meta, s, thr, label):
    vids = sorted({r["video"] for r in meta}, key=list(VIDEOS).index)
    out = []
    for v in vids:
        idx = [i for i, r in enumerate(meta) if r["video"] == v]
        ts = np.array([meta[i]["t"] for i in idx]); y = np.array([meta[i]["y"] for i in idx]); sv = s[idx]
        fl = sv >= thr
        at = alarm_time(ts, fl)
        f = VIDEOS[v]["fail"]
        if f is None:
            res = "false alarm" if at is not None else "no alarm (correct)"
        elif at is None:
            res = "missed"
        elif at < f[0]:
            res = f"false alarm before the failure (at {at // 60}:{at % 60:02d})"
        else:
            res = f"caught at {at // 60}:{at % 60:02d} ({at - f[1]:+d} s vs onset {f[1] // 60}:{f[1] % 60:02d})"
        out.append(dict(video=v, split="train" if v in TRAIN else "test", part=VIDEOS[v]["part"],
                        failure=f is not None, result=res, alarm_s=None if at is None else int(at),
                        flagged_ok_frames=float(fl[y == 0].mean()) if (y == 0).any() else None,
                        flagged_fail_frames=float(fl[y == 1].mean()) if (y == 1).any() else None))
    te = np.array([r["video"] not in TRAIN for r in meta]); y = np.array([r["y"] for r in meta])
    summary = dict(model=label, threshold=float(thr), test_frame_auc=auc(y[te], s[te]), videos=out)
    return summary


def pick_threshold(meta, s):
    """From the TRAINING videos only: just above the highest score on their ok frames."""
    tr_ok = np.array([r["video"] in TRAIN and r["y"] == 0 for r in meta])
    return float(np.quantile(s[tr_ok], 0.995)) + 1e-3


# ---------------------------------------------------------------- fine-tuning
def finetune(x, meta, init, epochs=8, bs=16, lr=5e-5, seed=0, log=print):
    """init: 'sim' (runs/p1s_layer weights), 'imagenet' (mit-b2 ImageNet weights, no sim training) or a
    checkpoint directory."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    if init == "sim":
        model, cfg, dev = PL.load_model("runs/p1s_layer")
    elif init != "imagenet":
        model, cfg, dev = PL.load_model(init)
    else:
        dev = device(); model = PL.build_model(pretrained=True).to(dev)
    tr = np.array([i for i, r in enumerate(meta) if r["video"] in TRAIN])
    y = torch.tensor([r["y"] for r in meta], dtype=torch.float32)
    w_pos = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)       # balance the few failure frames
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    t0 = time.time()
    for ep in range(epochs):
        model.train(); tl = 0.0
        for i in range(0, len(tr), bs):
            idx = rng.permutation(tr)[:bs] if False else tr[rng.permutation(len(tr))[:bs]]
            xb = x[idx].copy()
            if rng.random() < 0.5:                                # flip left/right
                xb = xb[:, :, ::-1]
            xb = np.clip(xb.astype(np.float32) * rng.uniform(0.8, 1.2, (len(idx), 1, 1, 1)), 0, 255).astype(np.uint8)
            t = to_tensor(np.ascontiguousarray(xb), train=True, rng=rng).to(dev); yb = y[idx].to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                lo = seg_logits(model, t).float()[:, 0]
            k = max(1, lo[0].numel() // 100)
            top = lo.flatten(1).topk(k, 1).values.mean(1)          # image-level: "is any part failing?"
            loss = Fn.binary_cross_entropy_with_logits(top, yb, pos_weight=w_pos.to(dev))
            okm = yb == 0                                          # ok frames: no pixel is a failure
            if okm.any():
                loss = loss + 0.5 * Fn.binary_cross_entropy_with_logits(lo[okm], torch.zeros_like(lo[okm]))
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        log(f"[{init}] epoch {ep + 1}/{epochs} loss {tl / max(1, len(tr) // bs):.3f} ({time.time() - t0:.0f}s)")
    return model, dev


def run(out_dir=Path("results/real_fewshot"), epochs=8):
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(REAL / "samples.npz"); x = d["x"]; meta = json.loads(str(d["meta"]))
    results = []
    model, cfg, dev = PL.load_model("runs/p1s_layer")             # A: sim model as is
    area, top = scores(model, x, dev)
    r = report(meta, area.astype(float), max(cfg["min_area"], 1), "A: sim model, no real training (flagged area)")
    results.append(r); print(json.dumps(r, indent=1))
    del model; torch.cuda.empty_cache()
    for init, label in (("sim", "B: sim model fine-tuned on 1 fail + 1 success"),
                        ("imagenet", "C: ImageNet weights fine-tuned on the same 2 videos (no sim)")):
        model, dev = finetune(x, meta, init, epochs=epochs)
        _, top = scores(model, x, dev)
        r = report(meta, top, pick_threshold(meta, top), label)
        results.append(r); print(json.dumps(r, indent=1))
        np.save(out_dir / f"scores_{init}.npy", top)
        del model; torch.cuda.empty_cache()
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    print("wrote", out_dir / "results.json")


def run_ckpt(ckpt, tag, out_dir=Path("results/real_fewshot"), epochs=8):
    """A model trained on sim only (`ckpt`): score it on the real recordings as is (zero-shot), then
    fine-tune it on the 2 training recordings like run B."""
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(REAL / "samples.npz"); x = d["x"]; meta = json.loads(str(d["meta"]))
    model, cfg, dev = PL.load_model(ckpt)
    _, top_crop = scores(model, x, dev, region="crop")
    area, top = scores(model, x, dev)
    res = [report(meta, top_crop, pick_threshold(meta, top_crop),
                  f"{tag} zero-shot, whole crop (old scoring), threshold from the 2 real training videos"),
           report(meta, area.astype(float), max(cfg["min_area"], 1),
                  f"{tag} zero-shot: sim only, alarm threshold from sim val (no real data at all)"),
           report(meta, top, pick_threshold(meta, top),
                  f"{tag} zero-shot: sim only, alarm threshold from the 2 real training videos")]
    res[1]["test_frame_auc_top1pct"] = res[2]["test_frame_auc"]
    np.save(out_dir / f"scores_{tag}_zeroshot.npy", top)
    del model; torch.cuda.empty_cache()
    model, dev = finetune(x, meta, ckpt, epochs=epochs)
    _, top = scores(model, x, dev)
    res.append(report(meta, top, pick_threshold(meta, top), f"{tag} + fine-tuned on 1 fail + 1 success"))
    np.save(out_dir / f"scores_{tag}_finetuned.npy", top)
    (out_dir / f"results_{tag}.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print("==", r["model"], "| test frame AUC", r["test_frame_auc"])
        for v in r["videos"]:
            print(f"   {v['split']:5} {v['video']:9} {v['result']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "eval"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--ckpt", default="runs/p1s_realvid")
    ap.add_argument("--tag", default="v4")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "run":
        run(epochs=a.epochs)
    else:
        run_ckpt(a.ckpt, a.tag, epochs=a.epochs)


if __name__ == "__main__":
    main()
