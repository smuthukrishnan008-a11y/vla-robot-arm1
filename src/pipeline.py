"""STEP 6 - Put it all together: words -> eyes -> 3D point -> arm moves.

A command becomes a list of steps. "Pick up the red cube and place it in the blue bowl" is 1 step.
"Build a tower with the red, green and yellow cubes" is 2 steps (green on red, yellow on green).
Every step starts with a fresh camera picture, so the arm always sees the real, current scene.
"""
import numpy as np

from starter_code.sim_env import SimEnv
from src.language import parse_plan, is_sort_command
from src.wrist_camera import WristCamera
from src.perception import CONTAINER_WORDS, make_detector
from src.projection import pixel_to_world, refine_top_face
from src.robot_control import Robot

HOVER = 0.30   # height of the hand when travelling
GRASP_Z = 0.02  # fingertip height when gripping (the tracked link is the fingertip centre)
DROP_Z = 0.15   # fingertip height to release over the bowl (walls are 0.055 high)
MAX_GRIP_WIDTH = 0.05  # an object's top height ~ its width for cubes/balls; the cylinder is 5 cm wide but 6 cm tall
STACK_CLEARANCE = 0.01  # release this far above the target's top surface
MAX_WRIST_CORRECTION = 0.08  # m: a wrist-camera answer further than this from the overhead one is not trusted
MAX_HEIGHT_MISMATCH = 0.03   # m: wrist and overhead cameras must agree on the object's height
MIN_LOOK_DOWN = 0.995       # cos(~6 deg): the wrist camera must point this close to straight down
SERVO_DONE = 0.004          # m: stop re-looking once the correction is smaller than this
# A target that is not a container word (bowl/tray/box) means "stack on it".


def locate(env, detector, phrase):
    rgb, depth = env.get_camera_image()
    u, v = detector.find(rgb, phrase)
    if any(w in CONTAINER_WORDS for w in phrase.split()):
        u, v = u + 0.5, v + 0.5  # containers are big: the plain centre is fine
    else:
        u, v = refine_top_face(depth, u, v)  # small objects: use the exact centre of the top face
    pos = pixel_to_world(u, v, depth, env.K, env.cam_to_world)
    print(f"[vision] '{phrase}' at pixel ({u:.1f},{v:.1f}) -> world {pos.round(3)}")
    return pos


def is_stacking(target):
    return not any(w in CONTAINER_WORDS for w in target.split())


def wrist_look(robot, wrist, det, phrase, coarse):
    """Look at `phrase` with the WRIST camera from where the hand is now.

    Returns a refined world position. If the object is not clearly seen where it was expected
    (not found, or the answer is far from the overhead estimate), keep the overhead estimate."""
    rgb, depth, K, cam_to_world = wrist.capture()
    # Near the edge of the arm's reach the hand tilts, and a tilted view gives biased positions.
    # Only trust the wrist camera when it looks (almost) straight down.
    looks_down = float(-(cam_to_world[:3, :3] @ [0, 0, -1])[2])
    if looks_down < MIN_LOOK_DOWN:
        print(f"[wrist] hand is tilted (looks {looks_down:.3f} of straight down); keeping overhead estimate")
        return coarse
    try:
        u, v = det.find(rgb, phrase, depth=depth, K=K)
    except Exception as e:  # not visible: do not let a missing detection stop the task
        print(f"[wrist] '{phrase}' not seen ({type(e).__name__}); keeping overhead estimate")
        return coarse
    if any(w in CONTAINER_WORDS for w in phrase.split()):
        u, v = u + 0.5, v + 0.5
    else:  # centre of the top face; the search window is ~3 cm in real size, whatever the distance
        radius = int(np.clip(0.03 * K[0, 0] / depth[v, u], 4, 25))
        u, v = refine_top_face(depth, u, v, radius=radius)
    pos = pixel_to_world(u, v, depth, K, cam_to_world)
    shift = float(np.hypot(*(pos[:2] - coarse[:2])))
    # The same object cannot change height between the two cameras. A big difference means the
    # wrist camera is looking at something else (e.g. the cube held in the hand, close to the lens).
    if abs(pos[2] - coarse[2]) > MAX_HEIGHT_MISMATCH:
        print(f"[wrist] '{phrase}' height differs by {abs(pos[2] - coarse[2]) * 100:.0f} cm; ignoring")
        return coarse
    if shift > MAX_WRIST_CORRECTION:
        print(f"[wrist] '{phrase}' seen {shift * 100:.0f} cm from the overhead estimate; ignoring")
        return coarse
    print(f"[wrist] '{phrase}' corrected by {shift * 100:.1f} cm -> world {pos.round(3)}")
    return pos


def servo(robot, wrist, det, phrase, pos):
    """Closed loop: move the hand over `pos` at hover height, look, correct, repeat until the
    correction is tiny (or after 3 looks). Returns the final position."""
    for _ in range(3):
        robot.move_to([pos[0], pos[1], HOVER])
        new = wrist_look(robot, wrist, det, phrase, pos)
        moved = float(np.hypot(*(new[:2] - pos[:2])))
        pos = new
        if moved < SERVO_DONE:
            break
    robot.move_to([pos[0], pos[1], HOVER])
    return pos


def do_step(env, robot, det, source, target, wrist=None):
    """Look, then pick `source` and put it into / on top of `target`.
    With a wrist camera (`wrist`), the hand also looks again from close up before gripping
    and before letting go, and corrects its position."""
    src = locate(env, det, source)
    dst = locate(env, det, target)

    robot.unfold()  # only now: the overhead camera has already seen everything
    if wrist:
        # Look at BOTH with the wrist camera while the hand is still empty: once a cube is
        # held, it sits right under the lens and can confuse what the camera sees.
        src = servo(robot, wrist, det, source, src)
        dst = servo(robot, wrist, det, target, dst)
    # pick
    robot.move_to([src[0], src[1], HOVER])
    robot.move_vertical(src[0], src[1], HOVER, GRASP_Z)
    robot.gripper(open_=False, width=min(src[2], MAX_GRIP_WIDTH))
    robot.move_vertical(src[0], src[1], GRASP_Z, HOVER)
    # place
    robot.move_to([dst[0], dst[1], HOVER])

    stacking = is_stacking(target)
    if stacking:
        # The camera sees the TOP of each object, so its height (z) = how tall it is.
        # Release so the bottom of the held object just clears the target's top surface.
        held_half = src[2] / 2
        drop_z = dst[2] + held_half + STACK_CLEARANCE
        print(f"[plan] stacking: target top at z={dst[2]:.3f}, releasing at z={drop_z:.3f}")
    else:
        drop_z = DROP_Z
    robot.move_vertical(dst[0], dst[1], HOVER, drop_z, hops=6)  # slow, gentle landing
    robot.gripper(open_=True)
    robot.move_vertical(dst[0], dst[1], drop_z, HOVER)
    env.step(120)


def check(env, steps, sorting=False):
    """Check the result with the simulator's ground truth. Returns True/False/None (unknown)."""
    names = lambda phrase: phrase.replace(" ", "_")
    if not all(names(s) in env.objects and names(t) in env.objects for s, t in steps):
        return None
    all_ok = True
    for source, target in steps:
        a, b = env.object_position(names(source)), env.object_position(names(target))
        near = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        if is_stacking(target):
            # on top = centred over the target (within 3 cm) AND clearly higher than it
            ok = near < 0.03 and a[2] > b[2] + 0.03
            what = "stacked on" if ok else "not on"
        else:
            ok = near < 0.07
            what = "inside" if ok else "not in"
        print(f"[result] {'SUCCESS' if ok else 'FAILED'}: {source} is {what} the {target}")
        all_ok &= ok
    if len(steps) > 1:
        if sorting:
            print(f"[result] {'SUCCESS' if all_ok else 'FAILED'}: sorted {len(steps)} cubes "
                  f"({', '.join(s for s, _ in steps)}) into their colour's bowl")
        else:
            print(f"[result] {'SUCCESS' if all_ok else 'FAILED'}: tower of {len(steps) + 1} "
                  f"({' < '.join([steps[0][1]] + [s for s, _ in steps])})")
    return all_ok


def run(prompt, gui=False, detector="color", use_llm=True, seed=None, scene=None,
        use_wrist=False, camera_error=(0.0, 0.0, 0.0)):
    """use_wrist: also look with the camera on the hand before gripping / releasing.
    camera_error: (dx m, dy m, rotation degrees) - pretend the overhead camera is really off by this."""
    steps = parse_plan(prompt, use_llm)
    for source, target in steps:
        print(f"[language] pick '{source}'  ->  place at '{target}'")

    sorting = is_sort_command(prompt)
    scene = scene or ("sort" if sorting else "default")  # sorting needs the scene with matching bowls
    env = SimEnv(gui=gui, seed=seed, scene=scene, camera_error=camera_error)
    robot = Robot(env)
    wrist = WristCamera(env.robot) if use_wrist else None
    # `detector` is "color" / "dino", or an already-loaded detector object (reuse it to skip reloading)
    det = make_detector(detector) if isinstance(detector, str) else detector

    for k, (source, target) in enumerate(steps):
        if k > 0:
            robot.fold()  # get out of the camera's way so it can see the table again
        if len(steps) > 1:
            print(f"[step {k + 1}/{len(steps)}]")
        do_step(env, robot, det, source, target, wrist)

    success = check(env, steps, sorting)
    if gui:
        input("Press Enter to close...")
    env.close()
    return success  # True / False, or None if the objects are not in the scene to check
