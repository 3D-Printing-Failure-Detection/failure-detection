# Sim matched to the real P1S, and recovery by new G-code (sim)

## 1. Detection: sim matched to the real recordings, tested on real videos

Real data: 7 phone/screen recordings of the P1S chamber camera (`data/real`, not in git). Train/threshold
videos: SDFail (spaghetti + detach) and SUCCESS4. Test: SFAIL, SFAIL2 (failures), SUCCESS, SUCCESS2,
SUCCESS3 (good prints). Score: frame AUC on the 5 test videos; alarm = 5 flagged seconds in a row.

| Model | Real frames in training | Test frame AUC |
|---|---|---|
| v3 sim (old look), zero-shot | none | 0.36 |
| v4 matched sim (fitted camera, toolhead, plate, filament, spaghetti/detach) | none* | 0.83 |
| v5 matched sim + fixes from the side-by-side below | none* | **0.89** |
| v3 + fine-tune on the 2 real videos | 2 videos | 0.89 |
| v5 + fine-tune on the 2 real videos | 2 videos | 0.88 |

\*The alarm threshold comes from the 2 real training videos; with a threshold from sim alone every
video raises a false alarm (AUC 0.69-0.72): real frames still look a bit stranger to the model than sim.

v5 fixes (`simulation/p1s_realvid_data.py`), found by comparing real and sim crops side by side
(`images/real-vs-sim.jpg`): darker, cooler plate; dimmer toolhead; blue-grey back wall with the white tag
and frame pillars; frames with the bed lowered (start/end of print); crop jitter for the leftover camera
fit error; blur; cool white balance; collapse/shift/under-extrusion weighted up.

With v5 and no real training, SFAIL is caught 4 s after it starts (v4: 23 s) and SDFail is caught; SFAIL2
alarms ~2 min early, SUCCESS and SUCCESS2 raise false alarms, SUCCESS3 is clean. Five test videos is a
small test: treat differences of a few hundredths in AUC as noise.

## 2. Recovery: dent mid-print, agent rewrites the G-code (sim)

`python -m simulation.dent_bench --n 150` (results/dent_bench). 150 random cases on the water tray,
the cup and the mug: a person pauses the print at 30-75 % height and dents a wall (0.5-5 mm) or pokes
through it, or does nothing. The finished part is checked on the shape actually printed (closed walls,
no leak between layers, capacity).

| Policy | Measurement | Part works | Scrapped | Finished but fails |
|---|---|---|---|---|
| ignore (resume as planned) | - | 70 | 0 | 80 |
| scrap on any change | exact | 16 | 134 | 0 |
| **agent** (resume / new G-code / stop) | exact | **134** | 16 | **0** |
| scrap on any change | camera | 35 | 104 | 11 |
| **agent** | camera | **97** | 18 | 35 |

- Exact measurement: of the 80 prints that ignoring ruins, the agent saves 64 with new G-code (the
  other 16 are pokes through the wall: stop is right); it never breaks or scraps a print that was fine.
- Camera measurement (side-view dent detector, depth typed in): 30 of 80 saved. The losses come from
  the measurement, not the correction: the dent placed 1-2 mm off along the wall or on the wrong wall
  (a 1.2-2 mm wall leaves no room, the new layers hang over air), dents read as pokes (stopped), and
  missed dents and pokes (resumed).
- So the next lever is locating the dent more precisely (e.g. fit the dent position by rendering
  candidates and matching the after-frame), not the G-code change.

Video: `videos/sim_recovery_dent.mp4` (`videos/make_recovery_video.py`): 3 mm dent in the tray, resume
as planned (leaks, 2.3 ml) vs the agent's new G-code (holds water, 5.2 ml), camera view and a cut
through the wall layer by layer.

## Update: fixes for the weak parts

- **Real alarm:** score only the print area (the guide box), not the whole crop; the real Bambu
  toolhead was causing the false alarms. v5: AUC 0.89 -> 0.93, test videos right 2/5 -> 4/5
  (`simulation/real_fewshot.py`, `scores(..., region="box")`). SUCCESS still false-alarms.
- **Dent measurement:** `FitSideViewMeasure` (`--measure fit`) renders candidate dents and pokes
  and picks the one matching the before/after camera difference. Recovery benchmark, agent:
  97 -> 129 of 150 parts work (exact measurement: 134). Optimistic, since sim frames and fit
  renders come from the same renderer.
