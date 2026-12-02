# 3D-print failure detection and recovery

A 3D print that fails halfway up is usually thrown away. This project watches the print with the
printer's camera, catches the failure, and then lets an LLM agent decide what to do:

- **resume**, if the part will still work;
- **correct**, by writing new G-code for the remaining layers so the part still works;
- **stop**, if nothing can save it, which saves the filament.

It targets the **Bambu Lab P1S**. Everything can also run on a simulated P1S (MuJoCo) whose camera and
look were matched to the real printer, so no printer is needed.

> **Full details, every result, and how to run it yourself:
> [simulation/README.md](simulation/README.md).**

![The model watching two real prints: it alarms on the failing one, stays quiet on the good one](simulation/images/real-detection-live.jpg)

## Highlights: 100 failures

The test set is 100 simulated prints that would have been ruined if the printer had carried on:
random dents and pokes on trays, cups and mugs, at a random height.

| | |
|---|---|
| **Failures** | **100** (76 dents, 24 pokes) |
| **Failure detected** (our vision model, not the LLM) | **97 %** |
| **Failure → recovered** (the finished part works) | **72 %**, and **95 %** of the dents |
| Stopped early on a hole that can't be printed over | 21 % |
| **Handled the right way** (recovered, or stopped on a hole) | **93 %** |
| LLM cost | **$0.0036 per failure** |

**On real P1S recordings**, the detector was trained only on simulated images and never saw a real frame:
- frame-level AUC of **0.93**, up from 0.36 for the first, unmatched sim;
- both real failures caught, 4 s after the spaghetti started;
- 4 of 5 real videos called correctly.

## What we do, in two parts

### 1. Detection: real → sim → real

1. **Real:** we recorded real P1S prints, some failing and some succeeding.
2. **Sim:** a detector trained on a plain MuJoCo sim failed on that real video (AUC 0.36). We then
   matched the sim to the real printer:
   - fitted the camera to real frames;
   - added the real toolhead, plate texture, lighting and filament colour;
   - added blur and crop jitter.
3. **Train:** we rendered 8,000 sim samples (spaghetti, detach, collapse, layer shift,
   under-extrusion) and trained a SegFormer. It compares the frame from 20 s ago with the frame now
   and marks the pixels where the print is failing.
4. **Real:** we tested it on held-out real recordings. The alarm fires when the failure score stays
   high for 5 s.

### 2. Recovery: the LLM agent

![Our model finds the dent and predicts that the tray will leak](simulation/images/agent-detects-dent.jpg)

1. The print is damaged mid-print, for example a dent or a poke in the wall.
2. **Measure:** a dent detector plus render-and-compare fitting finds the kind, wall, position and
   depth.
3. **Check:** we compute whether carrying on would give a part that works. Is every layer supported?
   Is the wall closed? Does it hold water?
4. **Decide:** the LLM (gpt-4.1-mini) chooses resume, correct or stop, and gives a reason. A cascade
   only asks the LLM when the checks don't settle the case (25 of 100).
5. **Write the fix:** the LLM (gpt-5.4-mini) writes one short program that generates the new G-code
   for every changed layer. The program runs in a sandbox, and every layer is checked before use.
   This is 29× cheaper than having the LLM type the G-code layer by layer.
6. **Finish the print and check it:** the finished part is checked against the same function spec.

![Without the agent the tray leaks; with the LLM's new G-code it holds water](simulation/images/leaks-vs-holds-water.jpg)

Videos:
- [`simulation/videos/real_to_sim_to_real.mp4`](simulation/videos/real_to_sim_to_real.mp4): the detection pipeline.
- [`simulation/videos/print_fail_recover.mp4`](simulation/videos/print_fail_recover.mp4): the whole loop.
- [`simulation/videos/clips/agent_catches_failure.mp4`](simulation/videos/clips/agent_catches_failure.mp4): 24 s of the key moment.

## On the real printer

The same agent has run end to end on a real P1S with a water tray. A person paused the print, dented
the wall and typed in the dent. The agent then resumed, or uploaded corrected layers. In one run
gpt-5.4-mini wrote 15 of 15 fix layers. Each passed the safety check first time, and read back, each
matched the plan at 99.4–99.6 %. The run cost $0.15.

Known limits:
- The P1S ignores the laptop's start command, so a person starts the uploaded file.
- The chamber camera is too far away and too side-on to measure a 3 mm dent, so the dent is typed in.

![The real run: gpt-5.4-mini writes the G-code of the 15 fix layers; each layer is read back and compared with the plan](docs/media/llm-writes-repair.gif)

![The real tray, dented at the pause and then finished with the LLM's correction](docs/media/real-tray-dent-and-fix.jpg)

The same dent with and without the agent, in 3D: the
[project website](https://3d-printing-failure-detection.github.io/failure-detection/) (interactive,
source in [`docs/index.html`](docs/index.html)) or the
[10 s video](docs/media/with-without-agent-3d.mp4).

Guides:
- [recovery/agent/README.md](recovery/agent/README.md): how the agent works.
- [recovery/agent/PRINTER_TEST.md](recovery/agent/PRINTER_TEST.md): steps for the person at the printer.

```bash
# rehearse on the simulated printer (no printer needed)
python -m recovery.cli agent --part parts/print/water-tray/water-tray.yaml --sim --dent-test \
    --pause-at-layer 30 --dent 0 -10 3 --monitor off --decider openai --plan-fix program
# real P1S (slice the tray in Bambu Studio first)
python -m recovery.cli agent --part parts/print/water-tray/water-tray.yaml --dent-test \
    --gcode water-tray.gcode.3mf --ip IP --serial SERIAL --code CODE --decider openai --plan-fix gcode
```

## Repository

| Path | What's in it |
|---|---|
| [`simulation/`](simulation/README.md) | The experiments: sim data generation and detector training, the real-video test, the recovery benchmarks, the videos, and the full report |
| `recovery/` | The library they use: the simulated P1S (`p1s_view.py`), the agent (`agent/`), the dent detector (`models/dent.py`), function checks (`geometry/spec.py`), G-code handling (`gcode.py`), and the P1S connection (`printer/bambu.py`) |
| `parts/` | Part descriptions (shape plus what the part must do): water tray, cup, mug, and more |
| `tests/` | `python -m pytest tests -q` |
| `docs/` | The project website (interactive 3D of the dent test) and the real-printer media |

Older experiments are kept on the [`sandbox`](https://github.com/3D-Printing-Failure-Detection/failure-detection/tree/sandbox) branch, and nothing was lost from history:
- the top-down camera rig and the boundary and temporal models;
- the stress-test (FEA) commands;
- the Gradio app and calibration tools;
- the old docs and report.

## Quick start

```bash
git clone https://github.com/3D-Printing-Failure-Detection/failure-detection.git
cd failure-detection
python3 -m venv .venv && source .venv/bin/activate        # Python 3.10-3.12
pip install -r requirements.txt
python -m pytest tests -q                                  # 134 passed, 4 skipped
```

Then follow **[simulation/README.md → Run it yourself](simulation/README.md#run-it-yourself)**.
