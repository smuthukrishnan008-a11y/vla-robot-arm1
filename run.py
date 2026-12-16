"""Entry point:  python run.py --prompt "Pick up the red cube and place it in the blue bowl" """
import argparse
from src.pipeline import run

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="Pick up the red cube and place it in the blue bowl")
ap.add_argument("--gui", action="store_true", help="show the 3D window")
ap.add_argument("--detector", choices=["color", "dino"], default="color")
ap.add_argument("--no-llm", action="store_true", help="skip Ollama, use regex parsing")
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--wrist", action="store_true", help="also look with the camera on the robot's hand")
ap.add_argument("--camera-error", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                metavar=("DX", "DY", "DEG"),
                help="pretend the overhead camera is really DX, DY metres off and rotated DEG degrees "
                     "(to test --wrist), e.g. --camera-error 0.01 -0.01 8")
a = ap.parse_args()
run(a.prompt, gui=a.gui, detector=a.detector, use_llm=not a.no_llm, seed=a.seed,
    use_wrist=a.wrist, camera_error=tuple(a.camera_error))
