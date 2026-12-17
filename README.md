# Vision-Language-Action robot arm (simple version)

Type a sentence. A simulated Franka robot arm looks at the table, understands what you asked, and does it.

![Robot arm picking a red cube and placing it in the blue bowl](demo.jpg)
*The simulated Franka arm after placing the red cube in the blue bowl. The left panels show what the robot's camera sees.*

```
"Pick up the red cube and place it in the blue bowl"
"Build a tower with the red, green, yellow and pink cubes"
"Sort the cubes by colour"
```

## What it can do

| You say | What the robot does |
|---|---|
| `Pick up the red cube and place it in the blue bowl` | Pick one object, put it in a bowl or tray. |
| `Stack the red cube on the green cube` | Put one object on top of another (also: "put X on top of Y", "place X onto Y"). |
| `Build a tower with the red, green and yellow cubes` | Stack 3 or 4 objects. Listed order = bottom to top. Also "make a tower from...", "pile". |
| `Sort the cubes by colour` | Put each cube in the bowl of its own colour. Name colours to sort only those ("sort the red and pink cubes"). |

## How it works (6 simple steps)

| Step | File | What happens |
|------|------|--------------|
| 1 | `starter_code/sim_env.py` | Builds the world: floor, robot arm, coloured objects, an overhead camera. |
| 2 | `src/language.py` | Turns your sentence into a list of steps ("move X to Y"). A small AI (Ollama + Qwen) reads simple commands; a pattern matcher is the backup, and reads tower and sort commands. |
| 3 | `src/perception.py` | Finds the named object in the camera picture -> a pixel. Two finders: a colour finder (fast) and GroundingDINO (understands any text phrase). |
| 4 | `src/projection.py` | Pixel + depth -> a real 3D point (x, y, z), using the camera maths. |
| 5 | `src/robot_control.py` | Moves the hand to a 3D point (inverse kinematics), opens/closes the gripper. |
| 6 | `src/pipeline.py` | Runs it all, one step at a time: look -> move above -> down -> grip -> lift -> move over target -> lower -> release. |

`run.py` is the button you press. A command with several steps (tower, sort) looks at the table again before each step.

## Setup (one time)

PyBullet needs a C++ compiler on Windows, so use **WSL2** (Ubuntu). Inside WSL:

```bash
sudo apt update && sudo apt install -y build-essential python3-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 ~/vla-venv
uv pip install --python ~/vla-venv/bin/python numpy opencv-python-headless requests pybullet
```

Optional extras:

- **Ollama (reads simple sentences with a small AI):** install it, start `ollama serve`, then `ollama pull qwen2.5:0.5b`. Without it, a pattern matcher is used (use `--no-llm`).
- **GroundingDINO (finds objects from any text):** needs a GPU. `uv pip install --python ~/vla-venv/bin/python "torch>=2.6" torchvision --index-url https://download.pytorch.org/whl/cu124` and `uv pip install --python ~/vla-venv/bin/python transformers pillow`. The ~700 MB model downloads on first use.

## Run it

From the project folder, inside WSL:

```bash
~/vla-venv/bin/python run.py --no-llm
~/vla-venv/bin/python run.py --prompt "Build a tower with the red, green and yellow cubes" --gui
~/vla-venv/bin/python run.py --prompt "Sort the cubes by colour" --detector dino
```

| Option | Meaning |
|---|---|
| `--prompt "..."` | What to do. |
| `--gui` | Show a 3D window (works through WSLg). |
| `--no-llm` | Skip Ollama, use the pattern matcher. |
| `--detector dino` | Use GroundingDINO instead of the colour finder (~2 min per run on a GTX 1650). |
| `--seed N` | Same random object layout every time. |

## Test it

```bash
~/vla-venv/bin/python tests/run_tests.py                  # all suites, 3 layouts each (fast)
~/vla-venv/bin/python tests/run_tests.py --suite tower4 --seeds 12
~/vla-venv/bin/python tests/run_tests.py --detector dino  # loads GroundingDINO once
```

Success is judged by the simulator's own positions (is the cube really in the bowl / on the stack?), not by what the robot believes. Last results, colour detector: pick-and-place, stacking, towers of 3 and 4, and sorting all passed on 6 layouts each (132/132). GroundingDINO passed every suite it was run on (4 to 6 layouts each).

## The scenes

**Default scene:** red, green, yellow and pink cubes; an orange ball; a purple cylinder; a blue bowl and a cyan tray. Spots are random, spaced so the open gripper never touches a neighbour.

**Sorting scene** (chosen automatically when the command contains "sort"): four cubes (red, green, yellow, pink) and four small bowls, each in the colour of one cube.

**Add your own object:** add one line to `OBJECTS` in `starter_code/sim_env.py` (give it a colour no other object has), and a colour range to `COLOR_RANGES` in `src/perception.py`.

## Things worth knowing (design choices and limits)

- **Sticky grasp (a simulation shortcut).** PyBullet's Panda fingers have tiny contact patches, so a cube held by friction alone twisted and slid 1-2 cm while carried, too sloppy to stack. When both fingers really touch the same object after closing, it is welded to the hand; opening the gripper removes the weld. Real robots do not get this for free. (`src/robot_control.py`)
- **Stacking uses measured height.** The camera sees the top of the target, so its depth tells the arm how high to release. Balls are not stackable targets (they roll).
- **The arm starts folded to the side.** It used to hang under the camera and hide objects. Now it folds away, the camera looks, then the arm lifts up and over the table so it never sweeps through the objects. Vertical moves go in short hops for the same reason.
- **Same-colour objects are told apart by size** (a red cube vs a red bowl): "bowl / tray / box" = the big one, anything else = the small one. The thresholds come from measured detections.
- **Small objects are located by their top face** (the part nearest the camera), which is about 5 mm more accurate than a plain colour blob.
- **Ollama is only used for simple "move X to Y" sentences.** Tower and sort sentences go to the pattern matcher first. The tiny model sometimes answers wrongly, so its words are checked against your sentence.
- **Memory (WSL has ~3.8 GB by default).** GroundingDINO (~2.9 GB) and Ollama (~0.5 GB) cannot be loaded at the same time. `run.py` is safe: it reads the sentence with Ollama first, Ollama unloads itself right away, and only then is GroundingDINO loaded. A script that keeps GroundingDINO loaded and also calls Ollama will be killed ("Out of memory"). Fix: parse first, or put `memory=6GB` in `C:\Users\<you>\.wslconfig` and run `wsl --shutdown`.
- **Limits:** one scene of cubes, a ball and a cylinder; towers tested up to 4 objects (add cubes to `OBJECTS` for taller, practical limit about 6 at the 0.30 m hover height); only cubes are sorted.


## Wrist camera (optional)

A small camera on the robot's hand looks straight down between the fingers (`src/wrist_camera.py`).

**Why:** the overhead camera sees the table once, from far away. If it is slightly off (bumped, rotated), every position is wrong. The wrist camera looks again from close up, and its position comes from the arm's own joints, so it does not depend on the overhead camera.

**How it works (simple steps):**
1. The overhead camera finds each object, as before.
2. The hand (still empty) moves over the object and looks with the wrist camera.
3. It moves by the difference and looks again, until the correction is under 4 mm.
4. It does the same for the target, then picks and places at the corrected positions.

**Safety checks:** a wrist result is ignored if the camera is tilted, if the object's height disagrees with the overhead camera, or if it is more than 8 cm away from the overhead estimate. The robot then keeps the overhead estimate.

```
python run.py --wrist --prompt "Stack the red cube on the green cube"
python run.py --wrist --camera-error 0.01 -0.01 8 --prompt "..."   # pretend the overhead camera is off
python tests/run_tests.py --camera-error 0.01 -0.01 8 --wrist
```

**Results (colour detector, 132 runs each):**

| Overhead camera | Wrist camera | Passed |
|---|---|---|
| correct | off | 132/132 |
| correct | on | 132/132 |
| off by 1 cm, 1 cm, 8 degrees | off | 28/132 |
| off by 1 cm, 1 cm, 8 degrees | on | 132/132 |

**Limits:** the sticky grasp is still used (it fixes a physics problem, not a sensing one). The wrist camera was tested with the colour detector only, not GroundingDINO.

## Credits

This project was built with reference to [Vision-Language-Action-Implementation](https://github.com/N1CKX-MU/Vision-Language-Action-Implementation) by N1CKX-MU. Simulation uses [PyBullet](https://pybullet.org); object finding uses [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) and [Ollama](https://ollama.com). Parts of the code were written with the help of an AI coding assistant (Claude).
