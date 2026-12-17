"""Run the robot on many random layouts and count how often it succeeds.

    python tests/run_tests.py                      # all suites, 3 layouts each, colour detector (fast)
    python tests/run_tests.py --suite sort         # one suite
    python tests/run_tests.py --seeds 12           # more layouts (seed 1..12)
    python tests/run_tests.py --detector dino      # GroundingDINO (loads the model once; ~2 GB RAM)
    python tests/run_tests.py --wrist              # also use the camera on the robot's hand
    python tests/run_tests.py --camera-error 0.01 -0.01 8          # overhead camera is off (robot does not know)
    python tests/run_tests.py --camera-error 0.01 -0.01 8 --wrist  # ... and the wrist camera corrects for it

Success is decided by the simulator's own ground truth (is the cube really in the bowl / on the
stack?), not by what the robot's camera believes. Ollama is not used here (it cannot share
memory with GroundingDINO in a default-size WSL); sentences are read by the pattern matcher.
"""
import argparse
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `import src...` works

from src.pipeline import run  # noqa: E402
from src.perception import make_detector  # noqa: E402

SUITES = {
    "pickplace": [
        "Pick up the orange ball and place it in the blue bowl",
        "Pick up the purple cylinder and place it in the cyan tray",
        "Pick up the red cube and place it in the cyan tray",
        "Pick up the yellow cube and place it in the blue bowl",
        "Pick up the green cube and place it in the cyan tray",
        "Pick up the orange ball and place it in the cyan tray",
    ],
    "stack": [
        "Stack the red cube on the green cube",
        "Put the yellow cube on top of the red cube",
        "Stack the green cube on the yellow cube",
        "Place the red cube on the purple cylinder",
        "Pick up the yellow cube and place it on the green cube",
    ],
    "tower3": [
        "Build a tower with the red, green and yellow cubes",
        "Make a tower from the yellow cube, the red cube and the green cube",
        "Stack the red cube on the green cube and the yellow cube on top",
        "Build a tower with the purple cylinder, the red cube and the green cube",
    ],
    "tower4": [
        "Build a tower with the red, green, yellow and pink cubes",
        "Make a tower from the pink cube, the yellow cube, the green cube and the red cube",
        "Build a tower with the purple cylinder, the red cube, the green cube and the yellow cube",
    ],
    "sort": [
        "Sort the cubes by colour",
        "Please sort the cubes into the bowls that match their colour",
        "Sort the red and pink cubes by colour",
        "Sort the green, yellow and red cubes by colour",
    ],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=[*SUITES, "all"], default="all")
    ap.add_argument("--seeds", type=int, default=3, help="number of random layouts (seeds 1..N)")
    ap.add_argument("--detector", choices=["color", "dino"], default="color")
    ap.add_argument("--wrist", action="store_true", help="use the wrist camera too")
    ap.add_argument("--camera-error", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    metavar=("DX", "DY", "DEG"), help="pretend the overhead camera is off by this")
    args = ap.parse_args()

    detector = make_detector(args.detector)  # load once, reuse for every run
    names = list(SUITES) if args.suite == "all" else [args.suite]
    total = passed = 0
    for name in names:
        s_total = s_pass = 0
        for seed in range(1, args.seeds + 1):
            for prompt in SUITES[name]:
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        ok = bool(run(prompt, use_llm=False, seed=seed, detector=detector,
                                      use_wrist=args.wrist, camera_error=tuple(args.camera_error)))
                    error = ""
                except Exception as e:  # a crash counts as a failure, but keep going
                    ok, error = False, f"  ({type(e).__name__}: {e})"
                s_total += 1
                s_pass += ok
                if not ok:
                    print(f"  FAIL [{name}] seed {seed}: {prompt}{error}")
        print(f"{name:10s} {s_pass}/{s_total}")
        total += s_total
        passed += s_pass
    print(f"TOTAL      {passed}/{total}")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
