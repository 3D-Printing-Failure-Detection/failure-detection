"""python -m recovery.cli <command>   (the real-printer side; the simulation lives in simulation/)

  agent        agentic monitoring of a P1S print: pause, function check, the decider recommends
               resume / correct / stop, a person approves (see recovery/agent/README.md)
  llm-check    test the agent's language model on two sample alarms
  check-gcode  offline: what the parser makes of a sliced Bambu Studio file (layers, outlines)
"""
import argparse
import sys
from pathlib import Path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="recovery")
    sub = ap.add_subparsers(dest="cmd", required=True)
    from .agent.cli import add_arguments as agent_arguments, add_decider_arguments
    agent_arguments(sub.add_parser("agent"))
    add_decider_arguments(sub.add_parser("llm-check"))
    cg = sub.add_parser("check-gcode")
    cg.add_argument("file", help="Bambu Studio .gcode.3mf or a plain .gcode")
    cg.add_argument("--plate", type=int, default=1)
    cg.add_argument("--out", default="results/check-gcode", help="where to save the layer preview")
    a = ap.parse_args(argv)
    if a.cmd == "llm-check":
        from .agent.cli import llm_check
        llm_check(a)
        return
    if a.cmd == "agent":
        from .agent.cli import main as agent_main
        agent_main(a)
        return
    if a.cmd == "check-gcode":
        from .gcode import inspect_gcode
        from .parts import Part
        from .slicing import read_gcode_3mf
        rep = inspect_gcode(read_gcode_3mf(a.file, a.plate))
        for k, v in rep.items():
            print(f"{k:22s} {v}")
        try:
            part = Part.from_gcode(a.file, plate=a.plate)
            part.layers()                     # also checks the part fits the camera field of view
        except ValueError as e:
            raise SystemExit(f"NOT USABLE: {e}")
        from .viz import layer_preview
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{part.name}_layers.png"
        layer_preview(part.layers(), f"{part.name}: {len(part.layers())} layers, {part.layer_h} mm").savefig(path, dpi=140)
        ok = rep["layers_with_material"] > 0 and not part.dropped_layers and \
            rep["slicer_total_layers"] in (None, len(part.layers()))
        print(f"preview -> {path}")
        print("verdict:", "looks usable" if ok else "CHECK: layer count/empty layers differ from the slicer's")
        return


if __name__ == "__main__":
    main()
