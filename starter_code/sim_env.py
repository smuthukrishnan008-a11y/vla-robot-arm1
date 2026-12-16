"""STEP 1 - The simulated world: floor, Franka robot arm, coloured objects, camera."""
import os
import random
import numpy as np
import pybullet as p
import pybullet_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BOWL_URDF = os.path.join(ROOT, "urdf", "bowl.urdf")

# Spawn spacing: two objects must be at least (radius_a + radius_b + FINGER_GAP) apart,
# so the open gripper (fingers at table height) never touches a neighbour.
SMALL_RADIUS = 0.03       # cubes, ball, cylinder
CONTAINER_RADIUS = 0.09   # bowl / tray (0.14 m square, so the corner is ~0.1 m from the centre)
FINGER_GAP = 0.05

# name -> (colour rgba, shape, size). Shapes: cube (half side), ball (radius),
# cylinder (radius, height) or container (loads the bowl URDF).
# TO ADD AN OBJECT: add one line here (+ its colour to COLOR_RANGES in src/perception.py).
OBJECTS = {
    "red_cube": ((1, 0, 0, 1), "cube", 0.02),
    "green_cube": ((0, 0.8, 0, 1), "cube", 0.02),
    "yellow_cube": ((1, 1, 0, 1), "cube", 0.02),
    "pink_cube": ((1, 0.4, 0.7, 1), "cube", 0.02),
    "orange_ball": ((1, 0.5, 0, 1), "ball", 0.025),
    "purple_cylinder": ((0.6, 0.1, 0.8, 1), "cylinder", (0.025, 0.06)),
    "blue_bowl": ((0.1, 0.2, 0.9, 1), "container", None),
    "cyan_tray": ((0, 0.8, 0.8, 1), "container", None),
}

# The SORTING scene: four cubes and four small bowls, each bowl the same colour as one cube.
# (For containers the "size" is a scale factor for the bowl model; 0.7 = a 10 cm bowl.)
SORT_BOWL_SCALE = 0.7
SORT_OBJECTS = {
    "red_cube": OBJECTS["red_cube"],
    "green_cube": OBJECTS["green_cube"],
    "yellow_cube": OBJECTS["yellow_cube"],
    "pink_cube": OBJECTS["pink_cube"],
    "red_bowl": ((1, 0, 0, 1), "container", SORT_BOWL_SCALE),
    "green_bowl": ((0, 0.8, 0, 1), "container", SORT_BOWL_SCALE),
    "yellow_bowl": ((1, 1, 0, 1), "container", SORT_BOWL_SCALE),
    "pink_bowl": ((1, 0.4, 0.7, 1), "container", SORT_BOWL_SCALE),
}
SCENES = {"default": OBJECTS, "sort": SORT_OBJECTS}


class SimEnv:
    WIDTH, HEIGHT, FOV = 640, 480, 60.0
    NEAR, FAR = 0.1, 2.0

    def __init__(self, gui=False, seed=None, scene="default", camera_error=(0.0, 0.0, 0.0)):
        random.seed(seed)
        self.scene = scene
        # how far the overhead camera is REALLY off from where the robot thinks it is:
        # (dx metres, dy metres, rotation in degrees)
        self.camera_error = camera_error
        p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        # more solver work per step = firmer contacts, so a gripped object does not creep
        p.setPhysicsEngineParameter(numSolverIterations=300, enableConeFriction=1)
        p.loadURDF("plane.urdf")
        self.robot = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True)
        self.objects = {}
        self._spawn_objects()
        self._setup_camera()

    # ---- objects -------------------------------------------------------
    def _plan_layout(self, objects):
        """Pick a random spot for every object so that none are too close. Returns
        {name: (x, y)}. If a random attempt runs out of room, start over (up to 200 times)."""
        # place the big containers first, while there is still room
        order = sorted(objects.items(), key=lambda kv: kv[1][1] != "container")
        for _ in range(200):
            placed, spots = [], {}  # placed: (x, y, footprint radius)
            for name, (color, shape, size) in order:
                r = CONTAINER_RADIUS * (size or 1.0) if shape == "container" else SMALL_RADIUS
                for _ in range(300):  # try random spots until the gripper fits between objects
                    x, y = random.uniform(0.30, 0.70), random.uniform(-0.30, 0.30)
                    if all(np.hypot(x - px, y - py) > r + pr + FINGER_GAP for px, py, pr in placed):
                        placed.append((x, y, r))
                        spots[name] = (x, y)
                        break
                else:
                    break  # no room for this object: restart the whole layout
            else:
                return spots
        raise RuntimeError("Could not find a layout with enough free space")

    def _spawn_objects(self):
        objects = SCENES[self.scene]
        for name, (x, y) in self._plan_layout(objects).items():
            color, shape, size = objects[name]
            self.objects[name] = self._make(shape, size, color, x, y)
        self.step(120)  # let everything settle

    @staticmethod
    def _make(shape, size, color, x, y):
        if shape == "container":
            body = p.loadURDF(BOWL_URDF, [x, y, 0.0], globalScaling=size or 1.0)
            for i in range(len(p.getVisualShapeData(body))):  # recolour every wall
                p.changeVisualShape(body, -1, shapeIndex=i, rgbaColor=color)
            return body
        if shape == "cube":
            kw_c = kw_v = dict(halfExtents=[size] * 3)
            z, geom = size, p.GEOM_BOX
        elif shape == "ball":
            kw_c, kw_v, z = dict(radius=size), dict(radius=size), size
            geom = p.GEOM_SPHERE
        else:  # cylinder
            r, h = size
            kw_c, kw_v, z = dict(radius=r, height=h), dict(radius=r, length=h), h / 2
            geom = p.GEOM_CYLINDER
        col = p.createCollisionShape(geom, **kw_c)
        vis = p.createVisualShape(geom, rgbaColor=color, **kw_v)
        body = p.createMultiBody(0.1, col, vis, [x, y, z])
        # spinningFriction is what stops a gripped object from twisting/pitching between the
        # finger pads; rollingFriction is what stops a ball rolling away on the table
        p.changeDynamics(body, -1, lateralFriction=1.5, rollingFriction=0.01,
                         spinningFriction=1.0, linearDamping=0.5, angularDamping=0.5)
        return body

    # ---- camera --------------------------------------------------------
    def _setup_camera(self):
        eye, target = [0.5, 0.0, 1.0], [0.5, 0.0, 0.0]  # looking straight down
        nominal_view = p.computeViewMatrix(eye, target, [1, 0, 0])
        # The camera that really takes the picture may sit a little off from where the robot
        # THINKS it is (a "calibration error", e.g. the camera got bumped). The robot's maths
        # (cam_to_world below) always uses the nominal position; only the picture is shifted.
        # A plain sideways shift moves the cube AND its target by the same amount, so the two
        # errors cancel. A ROTATION does not (the error grows with distance from the camera's
        # centre), so it is the realistic kind of error to test with.
        dx, dy, yaw_deg = self.camera_error
        yaw = np.radians(yaw_deg)
        self.view = p.computeViewMatrix([eye[0] + dx, eye[1] + dy, eye[2]],
                                        [target[0] + dx, target[1] + dy, target[2]],
                                        [np.cos(yaw), np.sin(yaw), 0])
        self.proj = p.computeProjectionMatrixFOV(
            self.FOV, self.WIDTH / self.HEIGHT, self.NEAR, self.FAR)
        f = (self.HEIGHT / 2) / np.tan(np.radians(self.FOV) / 2)
        self.K = np.array([[f, 0, self.WIDTH / 2],
                           [0, f, self.HEIGHT / 2],
                           [0, 0, 1]])
        # world <- camera (OpenGL convention: camera looks down its -z axis)
        self.cam_to_world = np.linalg.inv(np.array(nominal_view).reshape(4, 4).T)

    def get_camera_image(self):
        """Returns (rgb HxWx3 uint8, depth HxW in metres)."""
        _, _, rgba, depth_buf, _ = p.getCameraImage(
            self.WIDTH, self.HEIGHT, self.view, self.proj)
        rgb = np.array(rgba, dtype=np.uint8).reshape(self.HEIGHT, self.WIDTH, 4)[:, :, :3]
        d = np.array(depth_buf).reshape(self.HEIGHT, self.WIDTH)
        depth = self.FAR * self.NEAR / (self.FAR - (self.FAR - self.NEAR) * d)
        return rgb, depth

    # ---- misc ----------------------------------------------------------
    def step(self, n=1):
        for _ in range(n):
            p.stepSimulation()

    def object_position(self, name):
        return p.getBasePositionAndOrientation(self.objects[name])[0]

    def close(self):
        p.disconnect()
