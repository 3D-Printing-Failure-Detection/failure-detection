# Report: sim-trained failure detection on real P1S videos, and recovery in sim

Branch `real-video-sim`. Short version first, details below.

## TL;DR

| Question | Answer | Verdict |
|---|---|---|
| Does a model trained only on simulation recognise real failures? | Frame by frame, mostly yes: AUC **0.89** on 5 real test videos (was 0.36 before matching the sim) | **good** |
| Is it good enough to raise the alarm on its own? | Not yet: **2 of 5** test videos come out right; it still needs 2 real videos to set its threshold | **not there yet** |
| Can the agent save a damaged print by changing the G-code? | In sim, yes: with an exact measurement of the dent, **134/150** parts work (ignore: 70/150), none ruined | **good** |
| ...when the camera has to measure the dent? | **97/150** work: better than ignoring (70), but the camera places dents 1-2 mm off, and the walls are only 1.2-2 mm thick | **ok, clear next step** |
| Recovery on the real printer? | Not tested (no network access to the printer; the real recordings are spaghetti/detach, which can't be saved anyway) | **open** |

## 1. The real data

Seven recordings of the P1S chamber camera (phone / screen recordings of the Bambu app), two parts:

| Video | Part | What happens | Used for |
|---|---|---|---|
| SDFail | overhang | spaghetti, then the part detaches (interruptions cut out) | training / threshold |
| SUCCESS4 | overhang | prints fine | training / threshold |
| SFAIL | overhang | spaghetti from ~6:40 | **test** |
| SFAIL2 | overhang | spaghetti from ~5:25 | **test** |
| SUCCESS | overhang | prints fine | **test** |
| SUCCESS2 | tower | prints fine | **test** |
| SUCCESS3 | tower | prints fine | **test** |

One frame per second, the part's area cropped at the bed centre, each frame compared with the frame 20 s
earlier: 2,757 real samples. An alarm needs 5 flagged seconds in a row.

## 2. Making the sim look like the real printer

The model sees MuJoCo renders of the P1S chamber camera. To make them look like the real footage:

- **Camera:** fitted to the real frames from the plate edges and the brim (error 34 px -> about 8 px).
- **Printer:** the toolhead (white body, black shroud, label, brass nozzle) and gantry rods always in view,
  moving between frames; textured plate with sparkle and a steel edge; LED lighting.
- **Print:** the teal-green filament half the time, brims, the two real parts plus 160 random shapes.
- **Failures as seen on the real printer:** spaghetti (strands piling around the part, one hanging from
  the nozzle) and detach (part knocked over and dragged), plus collapse, shift and under-extrusion.
- **v5 fixes**, found by putting real and sim crops side by side (`docs/real-vs-sim.jpg`):
  darker, cooler plate; dimmer toolhead; blue-grey back wall with the white tag and frame pillars;
  frames with the bed lowered (start/end of a print); crop jitter for the remaining camera error;
  blur; no pink colour casts.

8,000 sim samples, about 15 minutes to generate, 11 minutes to train.

## 3. Detection results on the real test videos

AUC: 1.0 = every failing frame scores above every good frame, 0.5 = random.

| Model | Real videos in training | Test AUC |
|---|---|---|
| old sim (v3), no real data | none | 0.36 |
| ImageNet start, fine-tuned on 2 real videos (no sim) | 2 | 0.18 |
| old sim + fine-tuned on 2 real videos | 2 | 0.89 |
| matched sim v4 | none* | 0.83 |
| **matched sim v5** | **none*** | **0.89** |
| matched sim v5 + fine-tuned on 2 real videos | 2 | 0.88 |

\*Weights trained on sim only; the alarm threshold is set from the 2 real training videos. With a
threshold from sim alone, every video raises a false alarm (AUC 0.69-0.72).

Alarms, per test video:

| Test video | v4 sim only | **v5 sim only** | v5 + fine-tune |
|---|---|---|---|
| SFAIL (fail) | caught +23 s | **caught +4 s** | caught +4 s |
| SFAIL2 (fail) | missed | alarm ~2 min early | alarm early |
| SUCCESS (ok) | false alarm | false alarm | false alarm |
| SUCCESS2 (ok, tower) | no alarm ✓ | false alarm | false alarm |
| SUCCESS3 (ok, tower) | no alarm ✓ | **no alarm ✓** | false alarm |
| correct | 3/5 | 2/5 | 1/5 |

On sim validation, v5 catches spaghetti 94 % and detach 100 % of the time, but collapse only 43 %, shift 61 % and
under-extrusion 15 %, with false alarms on 4 % of clean layers.

What it means:
- **Matching the sim worked:** without a single real training frame, the model ranks real failing
  frames above good ones almost as well as it can get with real data (0.89 vs 0.89). Starting from
  ImageNet with only the 2 real videos fails (0.18), so the sim is doing the work.
- **The alarm isn't reliable yet:** the scores of real good prints sit close to the threshold. SUCCESS
  (a wider part filmed differently) false-alarms with every model.
- **Five test videos is a small test.** One video flipping changes the alarm count by 20 %; treat
  AUC differences under ~0.03 as noise.

## 4. Recovery in simulation: dent, check, new G-code

The loop (from `agent-pipeline`, now in main): the print pauses, a person dents or pokes a wall, the
agent measures the change, checks whether the finished part would still work (closed walls, no leak
between layers, holds enough water) and picks **resume**, **correct** (new G-code that starts on the
dented wall and returns to the original shape over ~10 layers) or **stop**.

Benchmark (`python -m recovery.eval.dent_bench`): 150 random cases on the water tray, cup and mug,
pause at 30-75 % height, dent 0.5-5 mm, poke through the wall, or nothing. Every finished part is checked
on the shape actually printed.

| Policy | Part works | Scrapped | Finishes but fails |
|---|---|---|---|
| ignore (resume as planned) | 70 | 0 | 80 |
| scrap on any change (exact) | 16 | 134 | 0 |
| **agent, exact measurement** | **134** | 16 | **0** |
| scrap on any change (camera) | 35 | 104 | 11 |
| **agent, camera measurement** | **97** | 18 | 35 |

By kind of change (exact measurement):

| Change | ignore works | agent works | agent's action |
|---|---|---|---|
| nothing (16) | 16 | 16 | resume |
| small dent ≤ 1.5 mm (43) | 41 | 43 | resume |
| deep dent ≥ 2 mm (67) | 5 | **67** | correct |
| poke through the wall (24) | 8 | 8 | stop when it leaks |

- **With an exact measurement, recovery works:** every deep dent is saved by new G-code, and the agent
  never ruins or scraps a part that was fine.
- **With the camera, 30 of the 80 ruined prints are saved.** The correction is fine, but the measurement
  isn't: the dent is placed 1-2 mm off or on the wrong wall, some dents look like pokes (stopped), and
  some dents are missed (resumed). With 1.2-2 mm walls, a correction 1.5 mm off still hangs over air.

**Video:** `videos/sim_recovery_dent.mp4` (33 s). A 3 mm dent in the tray's front wall at layer 30: on the
left, resume as planned (leaks, 2.3 ml); on the right, the agent's new G-code (holds water, 5.2 ml). Each
side shows the camera, and a cut through the wall layer by layer so you can see the new G-code bring the
wall back.

## 5. Is it looking good or bad?

**Good:**
- Sim-to-real for detection works: 0.36 -> 0.89 AUC with no real training data.
- Recovery by changing the G-code clearly beats ignoring and scrapping in sim (134 vs 70 vs 16 of 150).
- Everything is reproducible: scripts, logs, one command per experiment.

**Weak / honest caveats:**
- The real alarm is 2 of 5 right; it is not ready to stop a real print on its own.
- Only 5 real test videos, 2 part shapes, one printer, one filament.
- Recovery is shown only in sim, on dents. Real spaghetti and detach can't be recovered; the right
  action there is stop.
- The camera-based dent measurement is the weak link of recovery (97 vs 134).

## 6. What would help most next

1. **More real good-print recordings** (any parts) to set the alarm threshold, and ignoring the first
   minute and bed-moving frames: the cheapest fix for the false alarms.
2. **Locate dents more precisely:** render candidate dents and pick the one that matches the camera
   frame. That closes most of the gap between 97 and 134.
3. **One real recovery test** if the printer becomes reachable (Ethernet or same network): pause,
   dent the tray, let the agent correct, then fill it with water.

## Reproduce

```bash
python -m recovery.real_fewshot prepare                      # real frames -> data/real/samples.npz
python -m recovery.p1s_realvid_data gen --n 8000 --out data/p1s_realvid5
python -m recovery.p1s_realvid_data build --data data/p1s_realvid5
python -m recovery.p1s_realvid_data train --crops data/p1s_realvid5/crops.npz --out runs/p1s_realvid5
python -m recovery.real_fewshot eval --ckpt runs/p1s_realvid5 --tag v5
python -m recovery.eval.dent_bench --n 150 --measure truth camera --out results/dent_bench
python videos/make_recovery_video.py
```

Logs: `data/logs/p1s_realvid5.log`, `data/logs/dent_bench.log`. Results: `results/real_fewshot/`,
`results/dent_bench/`. More detail: `docs/sim-to-real-and-recovery.md`.
