"""STEP 5b - Wrist camera: a small camera on the robot's hand, looking down between the fingers.

Why it helps: the overhead camera sees the whole table once, from far away. The wrist camera
looks again from close up, right before the hand grips or lets go, so the arm can correct
small position errors. Its position comes from the arm's own joint angles (forward
kinematics), so it stays accurate even if the overhead camera is a bit off.
"""
import numpy as np
import pybullet as p

HAND_FRAME = 8                       # panda_hand link; its +z axis points from the palm to the fingertips
MOUNT = np.array([0.07, 0.0, 0.03])  # camera position in the hand frame (m): 7 cm to the side of the
                                     # fingers, so a held object does not block the view straight below


class WristCamera:
    WIDTH, HEIGHT, FOV = 320, 240, 70.0
    NEAR, FAR = 0.02, 1.5

    def __init__(self, robot_id):
        self.robot = robot_id
        f = (self.HEIGHT / 2) / np.tan(np.radians(self.FOV) / 2)
        self.K = np.array([[f, 0, self.WIDTH / 2], [0, f, self.HEIGHT / 2], [0, 0, 1]])
        self.proj = p.computeProjectionMatrixFOV(self.FOV, self.WIDTH / self.HEIGHT, self.NEAR, self.FAR)

    def capture(self):
        """Returns (rgb HxWx3, depth HxW in metres, K, cam_to_world) for the hand's CURRENT pose."""
        pos, orn = p.getLinkState(self.robot, HAND_FRAME, computeForwardKinematics=True)[4:6]
        R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        eye = np.array(pos) + R @ MOUNT
        view = p.computeViewMatrix(eye, eye + R @ [0, 0, 1], R @ [1, 0, 0])
        _, _, rgba, depth_buf, _ = p.getCameraImage(self.WIDTH, self.HEIGHT, view, self.proj)
        rgb = np.array(rgba, dtype=np.uint8).reshape(self.HEIGHT, self.WIDTH, 4)[:, :, :3]
        d = np.array(depth_buf).reshape(self.HEIGHT, self.WIDTH)
        depth = self.FAR * self.NEAR / (self.FAR - (self.FAR - self.NEAR) * d)
        cam_to_world = np.linalg.inv(np.array(view).reshape(4, 4).T)
        return rgb, depth, self.K, cam_to_world
