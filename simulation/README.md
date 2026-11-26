# Simulation: detect print failures, then recover with an LLM agent

Everything here runs on a **simulated Bambu P1S** (MuJoCo) whose camera and look were matched to the real
printer. Two parts:

1. **Detection (real → sim → real).** A failure detector trained only on simulated camera images,
   tested on real P1S recordings.
2. **Recovery (sim).** When a print is damaged mid-print, an agent measures the damage. If the part
   would fail, it writes new G-code so the part still works. An LLM (OpenAI) can make the decision,
   plan the fix and write the G-code.

## Videos

| Video | What it shows |
|---|---|
| [`videos/real_to_sim_to_real.mp4`](videos/real_to_sim_to_real.mp4) | The detection pipeline: real recordings → why the first sim failed → matching the sim → 8,000 sim samples → training → the model watching real test videos live → results |
| [`videos/print_fail_recover.mp4`](videos/print_fail_recover.mp4) | The whole loop: a water tray prints → someone dents it → the camera measures it → the check says it would leak → the LLM agent decides, plans and writes new G-code → the tray holds water. Ends with the 150-print benchmark |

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

## Files

| File | What it does |
|---|---|
| `p1s_realvid_data.py` | Real-matched sim: renders 8,000 samples (`gen`), crops them (`build`), trains the SegFormer (`train`) |
| `real_fewshot.py` | Real recordings → crops and labels (`prepare`); scores, alarm threshold and test on the real videos (`eval`) |
| `dent_bench.py` | Recovery benchmark: random dents and pokes, policies `ignore`, `scrap`, `agent` (rule), `llm`, `llm_plan`, `llm_gcode` |
| `run_dent_bench_v2.sh` | The full benchmark run behind the table above (restarts itself if it runs out of memory) |
| `videos/make_pipeline_video.py` | Renders `real_to_sim_to_real.mp4` |
| `videos/make_story_video.py` | Renders `print_fail_recover.mp4` (runs the real LLM agent once, ~$0.15, cached) |
| `videos/make_recovery_video.py`, `videos/make_gui_images.py` | The older side-by-side recovery video and the `images/` screenshots |
| `videos/style.py` | Shared look for the videos |
| `REPORT.md`, `NOTES.md` | Full write-up with every experiment and number |

The shared pieces stay in `recovery/`:
- the simulated printer (`p1s_view.py`);
- the agent loop and tools (`agent/`);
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
