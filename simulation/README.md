# Simulation: detect print failures, then recover with an LLM agent

Everything here runs on a **simulated Bambu P1S** (MuJoCo) whose camera and look were matched to the real
printer. Two parts:

1. **Detection (real → sim → real).** A failure detector trained only on simulated camera images,
   tested on real P1S recordings.
2. **Recovery (sim).** When a print is damaged mid-print, an agent measures the damage. If the part
   would fail, it writes new G-code so the part still works. An LLM (OpenAI) can make the decision,
   plan the fix and write the G-code.

## Highlights: 100 failures

100 prints that **would have been ruined** if the printer had carried on: random dents (0.5-5 mm) and
pokes through the wall on trays, cups and mugs, at a random height. The camera does all the measuring
(`failure_bench.py`, `results/failure_bench`).

| | |
|---|---|
| **Total failures** | **100** (76 dents, 24 pokes) |
| **Failure detection success rate** (our model sees the change and gets the kind right) | **97 %** |
| **Failure → recovery success rate** (the finished part works) | **72 %** — **95 %** of the dents (72 / 76) |
| Stopped early, because a hole can't be printed over (filament saved) | 21 % (21 of 24 pokes) |
| **Handled the right way** (recovered, or stopped on a hole) | **93 %** |
| Still ruined | 7 % (3 pokes the camera missed; 4 mug dents next to the handle located in the wrong place) |
| LLM cost | **$0.0036 per failure** (gpt-4.1-mini decides, gpt-5.4-mini writes the G-code as a program) |

Detection is our own vision model, not the LLM. The LLM steps in after the alarm: it decides what to do
and writes the repair.

## Videos

| Video | What it shows |
|---|---|
| [`videos/real_to_sim_to_real.mp4`](videos/real_to_sim_to_real.mp4) | The detection pipeline: real recordings → why the first sim failed → matching the sim → 8,000 sim samples → training → the model watching real test videos live → results |
| [`videos/print_fail_recover.mp4`](videos/print_fail_recover.mp4) | The whole loop in five steps: **you print → failure → our model detects → the LLM steps in → recovered**. A water tray is dented at layer 30. Carrying on, it leaks. With the LLM's new G-code, it holds water. Ends with the 100-failure results |
| [`videos/clips/agent_catches_failure.mp4`](videos/clips/agent_catches_failure.mp4) | 24 s clip of the key moment: the dent → our model detects it and predicts a leak → the LLM decides, plans and writes the new G-code (cut from `print_fail_recover.mp4`, 12.0-36.2 s) |

---

## 1. Detection: how many failures does it catch?

**The model:** SegFormer (MiT-b2). It gets the frame from 20 s ago, the frame now, and a box marking
where the part is. For every pixel it outputs "failure here or not", and that map becomes one score
per frame. The alarm goes off when the score stays above the line for 5 seconds.

**How it was trained:**
- **Data:** 8,000 simulated samples only (`p1s_realvid_data.py`).
- **Failures shown:** spaghetti, the part detaching, collapse, layer shift and under-extrusion.
- **Matching the sim to the real printer:**
  - the camera fitted to real frames (34 px → 8 px error);
  - the real toolhead and gantry in view;
  - the textured plate, LED light and teal filament;
  - darker plate, blue-grey back wall, blur and crop jitter.

**On the real printer** (5 held-out recordings; `real_fewshot.py`):

| | |
|---|---|
| Frame-level AUC (1.0 = perfect, 0.5 = guessing) | **0.93** (first sim: 0.36) |
| Real failures caught | **2 / 2**, both **4 s** after spaghetti started |
| Real good prints with no false alarm | 2 / 3 |
| Videos right overall | **4 / 5** |

The model never trained on a real frame. The 2 extra real recordings were used only to set the
alarm line.

**On held-out sim samples**, it catches:
- spaghetti 94 % of the time;
- detach 100 %;
- shift 61 %;
- collapse 43 %;
- under-extrusion 15 %.

It flags 4 % of clean layers by mistake.

## 2. Recovery: how the agent fixes a print

```
 printing ──► pause ──► camera: what changed? ──► check: would the part still work?
                                  │                          │
                       measure kind, wall,          yes ──► RESUME
                       position, depth                   no  ──► is there a fix that works?
                                                                     yes ──► CORRECT (new G-code)
                                                                     no  ──► STOP (save filament)
```

1. **The print pauses**, and a person dents or pokes a wall. In the benchmark this happens at a random
   layer, 30-75 % of the way up.
2. **The camera measures the change** (`recovery/agent/measure.py`, `FitSideViewMeasure`):
   - A dent detector trained on simulated dents gives the kind, the wall and the position.
   - The agent then renders candidate dents (every 2 mm around the wall, then every 0.5 mm near the
     best one) and keeps the one that best matches the before → after difference.
3. **Function check on the shape that would be printed** (`recovery/geometry/spec.py`):
   - Is every new layer supported by the one below?
   - Are the walls closed, with no leak between layers?
   - Does it hold the right amount of water?

   If you keep printing over a deep dent, the next layers hang over air and the tray leaks.
4. **Decide: resume, correct or stop.** Either a simple rule or an **LLM** (gpt-4.1-mini) makes the
   call. The LLM gets:
   - the measurement and the check results;
   - the correction on offer;
   - the filament used so far.

   It answers with an action and a reason, e.g. *"Continuing will not hold liquid due to leakage, but the
   correction restores all features… making correction the best option."*
5. **Plan the fix.** The new G-code starts on the dented wall and moves back to the original shape
   over N layers. The rule uses 10 layers; the LLM chooses N itself. Every plan is re-checked before
   anyone uses it.
6. **Write the G-code.** Our writer can do this, or the LLM (gpt-5.4-mini) writes each changed layer.
   Every layer it writes is checked (extrusion per mm, moves, shape vs the plan). A bad layer is sent
   back once and rewritten, and the sim prints the G-code as read back from the file.
7. **The sim finishes the print**, and the finished part is checked against the same spec.

### Results: 150 random prints

The prints are trays, cups and mugs. Each gets a dent of 0.5-5 mm, a poke through the wall, or
nothing, and the camera does the measuring (`dent_bench.py`, `results/dent_bench_v2`).

| Who handles it | Parts that work | Ruined prints saved (of 72) | Good prints lost (of 78) | OpenAI cost |
|---|---|---|---|---|
| Keep printing, whatever happens | 78 | - | - | - |
| Scrap on any change | 21 | 0 | 57 | - |
| Simple rule agent | **128** | 52 | 2 | - |
| LLM decides | **128** | 52 | 2 | $0.07 |
| LLM decides + plans the fix | **128** | 52 | 2 | $0.10 |
| LLM also writes the G-code (50 trays) | 45 / 50 | 20 / 25 | 0 / 25 | $2.81 |

With an exact measurement instead of the camera, the rule agent gets 133 / 150 and never ruins a
good part.

- **The LLM made the same call as the rule on all 150 prints**, and gave a reason each time.
- **It planned its own fixes** (10 to 76 layers). Every one passed the checks.
- **It wrote the G-code for all 20 tray corrections**, and all 20 trays hold water. On the mug, its
  layers didn't pass the checks in a trial, so G-code writing runs on trays only.
- **What still fails is the camera measurement, not the decision.** Mug dents are read as pokes on
  the handle side, and some pokes the camera doesn't see.

---

## 3. Optimizing how the agent calls the LLM

In the first version the LLM did a lot of work that didn't need an LLM, and did it the expensive way:
- It typed out the G-code itself: every coordinate and extrusion value of every changed layer, one call
  per layer.
  - That's ~1,800 output tokens per layer, $0.14 per correction.
  - It only worked on the tray (its arithmetic broke on the mug).
- It was asked to decide every case, even when the checks already settled it. It agreed with the rule
  on all 150 prints.

Two changes, both from the literature:

### 3a. The LLM writes a program, not the G-code

*Program-aided generation:* let the model write code and let an interpreter do the arithmetic.
- PAL, Gao et al. 2023
- Program of Thoughts, Chen et al. 2022
- Code as Policies, Liang et al. 2023

Here the LLM writes **one** short function, `write_layer(layer) -> str`, per correction
(`recovery/agent/gcode_program.py`, `--plan-fix program`). It sees one example layer: the toolpaths,
widths and filament per mm.

- **The sandbox runs it on every changed layer.** That's a separate isolated Python process with:
  - no imports and no `_` names;
  - a whitelist of builtins plus `math`;
  - CPU, memory and time limits.
- **Every layer it produces goes through the same checks as before:**
  - the safety check (allowed commands, extrusion per mm, no extruding while lifted);
  - read-back (the printed shape must match the plan, ≥95 %);
  - the function check of the whole part, then the file check.
- **If a layer fails,** the code goes back to the LLM with the problems, and the LLM fixes its own code.
  This is self-debugging (Self-Debug, Chen et al. 2023; Reflexion, Shinn et al. 2023). It gets up to 3
  rounds; anything still failing falls back to our writer.

**The same 50 trays, the LLM writing every changed layer:**

| | LLM types each layer | LLM writes a program |
|---|---|---|
| Parts that work | 45 / 50 | 45 / 50 |
| Layers written by the LLM (and accepted) | 284 of 546 (capped at 15 per fix) | **453 of 546** (all changed layers) |
| LLM calls | 384 | **106** |
| Output tokens | 547 k | **12.6 k** (43× fewer) |
| Cost | $2.81 | **$0.10** (29× cheaper) |

**On the 100 failures** it wrote the repair for every dent:
- 76 corrections, **3,332 layers**, on trays, cups *and* mugs;
- every layer passed the checks;
- 61 programs worked first time, the other 15 after one round of feedback;
- no layer needed our writer.

### 3b. Ask the LLM only when the checks don't settle it

*Model cascade / selective escalation:* a cheap tier answers the easy cases, and the expensive model
gets only the uncertain ones.
- FrugalGPT, Chen et al. 2023
- AutoMix, Aggarwal et al. 2023
- KnowNo, Ren et al. 2023 ("ask for help when uncertain")
- LLM-Modulo, Kambhampati et al. 2024 (LLM proposes, verifiers decide)

`CascadeDecider` in `recovery/agent/deciders.py` works like this:
- The rule decides when the verifiers' answer is trustworthy.
- `ambiguity()` escalates to the LLM only when:
  - the camera evidence is close to the detection threshold;
  - the detector and the fit disagree on whether anything changed;
  - the overhang is within ±30 % of its limit, or a leak is marginal;
  - the only passing fix keeps < 85 % of the design.

Every decision records which tier made it and why.

**On the 100 failures:**
- The LLM was asked to decide **25 of 100** cases:
  - 11 overhangs near their limit;
  - 12 where the detector and the fit disagree;
  - 2 with weak camera evidence only.
- Outcomes are identical to asking it every time.
- Decision calls drop from 100 to 25. The whole run goes from 330 to 253 calls, **$0.36 → $0.27**; the
  program writing is now most of the cost.

| 100 failures | Recovered | Stopped | Still ruined | LLM decisions | LLM calls | Cost |
|---|---|---|---|---|---|---|
| Rule only | 72 | 21 | 7 | 0 | 0 | - |
| LLM decides every case + program G-code | 72 | 21 | 7 | 100 | 330 | $0.36 |
| **Cascade** + program G-code | 72 | 21 | 7 | **25** | **253** | **$0.27** |

**What the cascade shows honestly:**
- It flagged 3 of the 7 cases that end up ruined: pokes where the camera evidence was weak or the
  detector and fit disagreed.
- The LLM still chose to resume on them, because it saw the same measurement.
- So the remaining errors need a better measurement (e.g. a second camera view on escalation), not a
  better decision-maker.

---

## Files

| File | What it does |
|---|---|
| `p1s_realvid_data.py` | Real-matched sim: renders 8,000 samples (`gen`), crops them (`build`), trains the SegFormer (`train`) |
| `real_fewshot.py` | Real recordings → crops and labels (`prepare`); scores, alarm threshold and test on the real videos (`eval`) |
| `dent_bench.py` | Recovery benchmark: random dents and pokes, policies `ignore`, `scrap`, `agent` (rule), `llm`, `llm_plan`, `llm_gcode`, `llm_prog` (program-aided G-code), `cascade_prog` (+ selective escalation) |
| `failure_bench.py`, `run_failure_bench.sh` | The 100-failure benchmark behind the highlights (screens random cases until 100 would fail, then runs the agents) |
| `run_dent_bench_v2.sh` | The full benchmark run behind the table above (restarts itself if it runs out of memory) |
| `videos/make_pipeline_video.py` | Renders `real_to_sim_to_real.mp4` |
| `videos/make_story_video.py` | Renders `print_fail_recover.mp4` (runs the real LLM agent once, < $0.01, cached) |
| `videos/make_recovery_video.py`, `videos/make_gui_images.py` | The older side-by-side recovery video and the `images/` screenshots |
| `videos/style.py` | Shared look for the videos |
| `REPORT.md`, `NOTES.md` | Full write-up with every experiment and number |

The shared pieces stay in `recovery/`:
- the simulated printer (`p1s_view.py`);
- the agent loop and tools (`agent/`), including the program-aided G-code writer (`agent/gcode_program.py`)
  and the cascade decider (`agent/deciders.py`);
- the dent detector (`models/dent.py`);
- the function checks (`geometry/spec.py`).

## Reproduce

Run from the repo root. The LLM steps need `OPENAI_API_KEY` in `.env`.

```bash
python -m simulation.real_fewshot prepare
python -m simulation.p1s_realvid_data gen   --n 8000 --out data/p1s_realvid5
python -m simulation.p1s_realvid_data build --data data/p1s_realvid5
python -m simulation.p1s_realvid_data train --crops data/p1s_realvid5/crops.npz --out runs/p1s_realvid5
python -m simulation.real_fewshot eval --ckpt runs/p1s_realvid5 --tag v5
PY=python bash simulation/run_dent_bench_v2.sh
PY=python bash simulation/run_failure_bench.sh     # 100 failures + program-vs-raw comparison
python simulation/videos/make_pipeline_video.py
python simulation/videos/make_story_video.py
```

## Caveats

- **Detection:**
  - Tested on only 5 real test videos, 2 part shapes and one printer.
  - One good real print still false-alarms.
  - The alarm isn't wired to stop the real printer yet.
- **Recovery is shown in simulation only:**
  - The dent fit is scored against the same renderer that made the "camera" frames, so expect it to be
    worse on real frames.
  - Real spaghetti and detach can't be repaired; the right call there is stop.
