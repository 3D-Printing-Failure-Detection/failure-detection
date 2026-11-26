# Report: sim-trained failure detection on real P1S videos, and recovery in sim

Short version first, details below.

## TL;DR

| Question | Answer | Verdict |
|---|---|---|
| Does a model trained only on simulation recognise real failures? | Frame by frame, mostly yes: AUC **0.89** on 5 real test videos (was 0.36 before matching the sim) | **good** |
| Is it good enough to raise the alarm on its own? | Better: scoring only the print area (not the toolhead) gives AUC **0.93** and **4 of 5** test videos right (was 2/5); one good print still false-alarms, and the threshold still comes from 2 real videos | **ok, not finished** |
| Can the agent save a damaged print by changing the G-code? | In sim, yes: with an exact measurement of the dent, **133/150** parts work (ignore: 78/150), none ruined (main's narrower dent; was 134/150 with the old wider dent) | **good** |
| ...when the camera has to measure the dent? | **128/150** work after fitting rendered dents to the camera frame; 6 finish defective, 2 good parts lost | **good (in sim)** |
| Can an LLM (OpenAI) run the recovery instead of the rule? | Yes: gpt-4.1-mini deciding and planning the fix gets the same 128/150; gpt-5.4-mini wrote the corrected G-code for all 20 tray corrections, all work. $3 for the whole run | **good (in sim)** |
| 100 failures (prints that would be ruined): detected? recovered? | Detected **97 %**; recovered (part works) **72 %**, i.e. 72 of 76 dents; 21 of 24 pokes stopped (can't be fixed); **93 %** handled the right way. LLM cost **$0.0036 per failure** | **good (in sim)** |
| Cheaper way to call the LLM? | The LLM writes one checked *program* that writes the G-code (PAL / Code as Policies), instead of typing every layer: same results, **29× cheaper**, **43× fewer output tokens**, works on all parts. Plus a cascade that asks the LLM only when the checks don't settle the case | **good** |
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
- **v5 fixes**, found by putting real and sim crops side by side (`images/real-vs-sim.jpg`):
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

### Fix: score the print, not the toolhead

Looking at the false alarms, the hot pixels were on the real toolhead (the label and front of the
Bambu head), which the sim draws as a plain box. Scoring only the area where the print is
(rows 35-80 %, columns 30-70 % of the crop, the same box the model gets as a guide) fixes most of them.
Same weights, same threshold rule (from the 2 training videos):

| Test video | v5, whole crop | **v5, print area** |
|---|---|---|
| SFAIL (fail) | caught +4 s | **caught +4 s** |
| SFAIL2 (fail) | alarm ~2 min early | **caught +4 s** |
| SUCCESS (ok) | false alarm | false alarm |
| SUCCESS2 (ok, tower) | false alarm | **no alarm ✓** |
| SUCCESS3 (ok, tower) | no alarm ✓ | **no alarm ✓** |
| correct | 2/5 | **4/5** |
| frame AUC | 0.89 | **0.93** |

v4 with the same scoring: AUC 0.92, also 4/5.

Tried and worse: fine-tuning v5 on the 2 real videos with this scoring (AUC 0.89, early false
alarms), and a threshold set from sim alone (0.79, false alarms everywhere).

Still wrong: **SUCCESS**. In that recording the head sits lower in the image, inside the print area,
and the plate holds several small parts. I left it alone rather than tune on a test video. Also, the
training video SDFail is now missed at its own threshold, so the margin is thin.

## 4. Recovery in simulation: dent, check, new G-code

The loop (from `agent-pipeline`, now in main): the print pauses, a person dents or pokes a wall, the
agent measures the change, checks whether the finished part would still work (closed walls, no leak
between layers, holds enough water) and picks **resume**, **correct** (new G-code that starts on the
dented wall and returns to the original shape over ~10 layers) or **stop**.

Benchmark (`python -m simulation.dent_bench`): 150 random cases on the water tray, cup and mug,
pause at 30-75 % height, dent 0.5-5 mm, poke through the wall, or nothing. Every finished part is checked
on the shape actually printed.

| Policy | Part works | Scrapped | Finishes but fails |
|---|---|---|---|
| ignore (resume as planned) | 70 | 0 | 80 |
| scrap on any change (exact) | 16 | 134 | 0 |
| **agent, exact measurement** | **134** | 16 | **0** |
| scrap on any change (camera) | 35 | 104 | 11 |
| agent, camera (detector only) | 97 | 18 | 35 |
| scrap on any change (camera + fit) | 21 | 127 | 2 |
| **agent, camera + fit** | **129** | 15 | **6** |

By kind of change (exact measurement):

| Change | ignore works | agent works | agent's action |
|---|---|---|---|
| nothing (16) | 16 | 16 | resume |
| small dent ≤ 1.5 mm (43) | 41 | 43 | resume |
| deep dent ≥ 2 mm (67) | 5 | **67** | correct |
| poke through the wall (24) | 8 | 8 | stop when it leaks |

- **With an exact measurement, recovery works:** every deep dent is saved by new G-code, and the agent
  never ruins or scraps a part that was fine.
- **With the camera detector alone, 30 of the 80 ruined prints were saved.** The dent was placed 1-2 mm
  off or on the wrong wall, some dents looked like pokes, some were missed. With 1.2-2 mm walls, a
  correction 1.5 mm off still hangs over air.
- **Fix: fit the dent by rendering it** (`FitSideViewMeasure`, `--measure fit`). The agent renders
  candidate changes (no change, a dent every 2 mm around the wall, a poke) from the fitted camera,
  compares each with the before→after difference in the real frame, then refines every 0.5 mm near the
  best one. Now **61 of the 80** are saved, and only 2 good parts are lost (stopped by mistake). About
  10-30 s per pause.
- **What still fails (8 cases):** 5 on the mug, whose handle and hidden back wall confuse the fit (a
  dent read as a poke or on the wrong side), and 3 pokes it doesn't see at all (resumed, then leak).
- **Caveat:** in sim, the fit renders with the same renderer that made the "camera" frames, so this is
  an optimistic number. On the real printer the render won't match the frame this well.

### Rerun on main's narrower dent, and an LLM in the loop (`results/dent_bench_v2/`)

Main changed the simulated hand dent from 4 mm to 3 mm wide (matches real dents), so the benchmark was
rerun (the tables above are the old wider dent). Same 150 cases; "camera" is camera + fit.

| Policy | Works | Scrapped | Fails | Saved (of 72 ignore ruins) | Good parts lost (of 78) | Cost |
|---|---|---|---|---|---|---|
| ignore | 78 | 0 | 72 | - | - | - |
| scrap, exact | 16 | 134 | 0 | 0 | 62 | - |
| rule agent, exact | **133** | 17 | 0 | 55 | 0 | - |
| scrap, camera | 21 | 127 | 2 | 0 | 57 | - |
| rule agent, camera | **128** | 16 | 6 | 52 | 2 | - |
| LLM decides (gpt-4.1-mini), camera | **128** | 16 | 6 | 52 | 2 | $0.07 |
| LLM decides + plans the fix, camera | **128** | 16 | 6 | 52 | 2 | $0.10 |
| LLM also writes the G-code (gpt-5.4-mini), trays only (50) | 45 | 4 | 1 | 20 of 25 | 0 of 25 | $2.81 |

- **The LLM made the same call as the rule on every one of the 150 prints** (resume / correct / stop), and
  gave a reason each time, e.g. "continuing will leave a cavity that leaks; the correction restores
  liquid holding with no overhang, so correct" or "new layers would be unsupported and it leaks: stop".
- **Planning:** the rule always fades the correction back over 10 layers; the LLM picked its own length
  (10 to 76 layers, most often 10 or 20). Every plan it proposed passed the checks and the part worked.
- **Writing G-code:** on all 20 tray corrections, gpt-5.4-mini wrote the changed layers (15/15 in 19
  cases, 14/15 in one); the safety check accepted them, the sim printed them, and every part holds
  water. Same outcome as our own G-code writer, case for case. (An earlier trial on the mug: 0/15
  layers accepted, $2.24, which is why G-code writing was limited to trays.)
- **What still fails is the measurement, not the decision:** the 6 defective and 2 lost parts are the
  same for rule and LLM: mug dents read as pokes on the handle side, and pokes the camera doesn't see.
- Total OpenAI spend: $2.98 for this run (+$4.12 for the earlier trials).

**Videos:** `videos/print_fail_recover.mp4`: a 3 mm dent in the tray's front wall at layer 30. The camera
measures it, the check finds the tray would leak, and the LLM agent decides to correct, plans the fix and writes
the new G-code. Keep printing leaks; the agent's tray holds water. `videos/real_to_sim_to_real.mp4`: the
detection pipeline.

## 4b. 100 failures, and optimizing how the agent calls the LLM (`results/failure_bench/`)

**Setup.** Random cases are drawn (tray, cup, mug; dent 0.5-5 mm or a poke; pause at 30-75 % height). Each
is screened by printing it on with nobody acting ("ignore", exact change), and kept only if the part would
not work. The first 100 such cases (76 dents, 24 pokes) are then run with every agent. The camera measures
the change (fit), computed once per case and shared by all agents.

| Agent | Detected | Recovered (works) | Stopped | Still ruined | LLM calls | LLM cost |
|---|---|---|---|---|---|---|
| Rule | 97 | 72 | 21 | 7 | 0 | - |
| LLM decides + writes the G-code as a program (`llm_prog`) | 97 | **72** | 21 | 7 | 330 | **$0.36** |
| Cascade: LLM only on ambiguous cases + program (`cascade_prog`) | 97 | **72** | 21 | 7 | **253** (25 decisions) | **$0.27** |

- Every stop is a poke; a hole can't be printed over.
- What still fails is measurement:
  - 3 pokes are not seen (in 1 of them the detector saw it, but the fit said "no change");
  - 4 mug dents next to the handle are located on the wrong side, so the fix goes in the wrong place.

**Program-aided G-code** (`recovery/agent/gcode_program.py`):
- The idea comes from PAL (Gao et al. 2023), Program of Thoughts (Chen et al. 2022) and Code as Policies
  (Liang et al. 2023).
- The LLM writes `write_layer(layer)` once per correction, and an isolated sandbox runs it on every
  changed layer. The sandbox has:
  - no imports and no `_` names;
  - whitelisted builtins plus `math`;
  - CPU, memory and time limits.
- The checks are unchanged:
  - the per-layer safety check;
  - read-back against the plan (≥95 % IoU);
  - the function check, then the file check.
- Failing code goes back to the LLM with the problems (Self-Debug, Chen et al. 2023; Reflexion, Shinn et
  al. 2023).

| Same 50 trays | LLM types each layer (`llm_gcode`) | LLM writes a program (`llm_prog`) |
|---|---|---|
| Parts that work | 45 | 45 |
| LLM-written layers accepted | 284 / 546 (capped at 15 per fix) | 453 / 546 (every changed layer) |
| Calls / output tokens / cost | 384 / 547 k / $2.81 | 106 / 12.6 k / **$0.10** |

On the 100 failures, the program writer handled all 76 corrections (3,332 layers on tray, cup and mug).
- Every layer passed.
- 61 programs passed first time, and 15 after one round of feedback.
- The fallback writer was never needed.

The old per-layer writer failed the checks on the mug.

**Cascade decider** (`CascadeDecider`, `ambiguity()` in `recovery/agent/deciders.py`):
- The literature behind it: FrugalGPT (Chen et al. 2023), AutoMix (Aggarwal et al. 2023), KnowNo
  (Ren et al. 2023) and LLM-Modulo (Kambhampati et al. 2024).
- The rule decides when the verifiers settle the case. The LLM is asked only when:
  - the evidence is near the detection threshold;
  - the detector and the fit disagree;
  - an overhang or leak is within a margin of its limit;
  - the only passing fix keeps < 85 % of the design.
- The motivation: on 150 prints the LLM never disagreed with the rule, so asking it every time buys
  nothing.
- **Result:**
  - It escalated 25 / 100: 11 near-limit overhangs, 12 detector-vs-fit disagreements, 2 with weak evidence only.
  - Outcomes are identical; LLM decisions drop 100 → 25, and cost $0.36 → $0.27.
  - It flagged 3 of the 7 cases that end up ruined (pokes), but the LLM, seeing the same measurement,
    resumed. The next gain is in measurement (e.g. a second view when escalated), not the decider.

**Bug found and fixed in this run:**
- `run_case` built the LLM agent only for policy names starting with `llm`, so the first `cascade_prog`
  run silently fell back to "scrap" (98 / 100 stopped).
- Those rows are kept in `rows.with_broken_cascade.jsonl`, and the policy was re-run after the fix.

## 5. Is it looking good or bad?

**Good:**
- Sim-to-real for detection works: 0.36 -> 0.89 AUC with no real training data.
- Recovery by changing the G-code clearly beats ignoring and scrapping in sim: 129/150 measured from the
  camera (134 with an exact measurement), vs 70 ignoring and 21 scrapping.
- The real alarm is now right on 4 of 5 test videos (both failures caught 4 s in).
- Everything is reproducible: scripts, logs, one command per experiment.

**Weak / honest caveats:**
- One good real print (SUCCESS) still false-alarms, and the threshold still needs real good-print videos;
  not ready to stop a real print on its own.
- Only 5 real test videos, 2 part shapes, one printer, one filament.
- Recovery is shown only in sim, on dents. Real spaghetti and detach can't be recovered; the right
  action there is stop.
- The dent fit is checked only in sim, against the same renderer: expect it to be worse on real frames.

## 6. What would help most next

1. **More real good-print recordings** (any parts) to set the alarm threshold, and ignoring the first
   minute and bed-moving frames: the cheapest fix for the false alarms.
2. **Test the dent fit on one real before/after frame pair** (a dented tray on the real printer) to see
   how much of the sim gain is real.
3. **One real recovery test** if the printer becomes reachable (Ethernet or same network): pause,
   dent the tray, let the agent correct, then fill it with water.

## Reproduce

```bash
python -m simulation.real_fewshot prepare                      # real frames -> data/real/samples.npz
python -m simulation.p1s_realvid_data gen --n 8000 --out data/p1s_realvid5
python -m simulation.p1s_realvid_data build --data data/p1s_realvid5
python -m simulation.p1s_realvid_data train --crops data/p1s_realvid5/crops.npz --out runs/p1s_realvid5
python -m simulation.real_fewshot eval --ckpt runs/p1s_realvid5 --tag v5
python -m simulation.dent_bench --n 150 --measure truth camera fit --out results/dent_bench
bash simulation/run_dent_bench_v2.sh                           # narrower dent + LLM policies (needs OPENAI_API_KEY in .env)
bash simulation/run_failure_bench.sh                           # 100 failures; program vs per-layer G-code on 50 trays
python simulation/videos/make_story_video.py && python simulation/videos/make_pipeline_video.py
```

Logs: `data/logs/p1s_realvid5.log`, `data/logs/dent_bench.log`. Results: `results/real_fewshot/`,
`results/dent_bench/`. More detail: `NOTES.md`.
