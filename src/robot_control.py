"""STEP 5 - Robot: move the Franka hand to a spot, open/close the gripper."""
import numpy as np
import pybullet as p

ARM_JOINTS = list(range(7))
FINGERS = [9, 10]
HAND_LINK = 11
SQUEEZE = 0.002  # each finger presses this far (m) into the object
HAND_DOWN = p.getQuaternionFromEuler([np.pi, 0, 0])  # hand pointing straight down
# Start pose: arm folded off to the side, so it does not block the overhead camera
# (every link stays within x < 0.05 m, while objects are at x >= 0.30 m).
HOME = [1.5, 0.6, 0, -2.8, 0, 1.6, 0.78]
RAISED_SIDE = [1.5, -0.5, 0, -2.2, 0, 1.7, 0.78]   # same side, arm lifted high
RAISED_FRONT = [0.0, -0.5, 0, -2.2, 0, 1.7, 0.78]  # swung over the table, still high


class Robot:
    def __init__(self, env):
        self.env, self.id = env, env.robot
        for j, q in zip(ARM_JOINTS, HOME):
            p.resetJointState(self.id, j, q)
        # Grippy fingertips: stops a lifted object sliding or twisting in the grip
        for f in FINGERS:
            p.changeDynamics(self.id, f, lateralFriction=3.0, spinningFriction=0.5,
                             rollingFriction=0.05)
        self.gripper(open_=True)

    def unfold(self):
        """Leave the folded start pose WITHOUT sweeping through the objects:
        1) lift the arm up while it is still off to the side,
        2) swing it over the table at that safe height (all links stay above z = 0.25)."""
        for target in (RAISED_SIDE, RAISED_FRONT):
            for j, q in zip(ARM_JOINTS, target):
                p.setJointMotorControl2(self.id, j, p.POSITION_CONTROL, q, force=200)
            self.env.step(200)

    def fold(self):
        """The reverse of unfold(): go back up, swing to the side, fold away.
        Used between steps so the camera can see the table again."""
        for target in (RAISED_FRONT, RAISED_SIDE, HOME):
            for j, q in zip(ARM_JOINTS, target):
                p.setJointMotorControl2(self.id, j, p.POSITION_CONTROL, q, force=200)
            self.env.step(200)

    def gripper(self, open_, width=None):
        """open_=True opens fully. open_=False closes: if `width` (metres, the object's size
        between the fingers) is given, each finger stops at half that width minus a 2 mm
        squeeze, which holds the object exactly centred. Without it, the fingers close fully."""
        if open_:
            target = 0.04
        elif width is not None:
            target = max(width / 2 - SQUEEZE, 0.0)
        else:
            target = 0.0
        for f in FINGERS:
            p.setJointMotorControl2(self.id, f, p.POSITION_CONTROL, target, force=100)
        self.env.step(80)
        if open_:
            # Only now (fingers fully open, no longer touching) switch collisions back on.
            # Doing it earlier makes the overlapping fingers "pop" the object sideways.
            self._release()
        else:
            self._attach_if_gripping()

    # -- simulation shortcut: "sticky" grasp ---------------------------------------------
    # PyBullet's Panda fingers have tiny, oddly shaped contact patches, so an object gripped
    # by friction alone slowly twists and slides (1-2 cm) while the arm moves. That is too
    # imprecise to stack cubes. So when BOTH fingers really touch the same object after
    # closing, we weld that object to the hand; opening the gripper removes the weld.
    def _attach_if_gripping(self):
        touched = [{c[2] for c in p.getContactPoints(bodyA=self.id, linkIndexA=f)} for f in FINGERS]
        bodies = (touched[0] & touched[1]) - {self.id}
        if not bodies:
            return  # nothing between the fingers: no grasp
        body = bodies.pop()
        hand = 8  # panda_hand link (the grasp-target link has no mass)
        hpos, horn = p.getLinkState(self.id, hand)[:2]
        bpos, born = p.getBasePositionAndOrientation(body)
        inv_pos, inv_orn = p.invertTransform(bpos, born)
        rel_pos, rel_orn = p.multiplyTransforms(inv_pos, inv_orn, hpos, horn)  # hand in object frame
        self._weld = p.createConstraint(self.id, hand, body, -1, p.JOINT_FIXED, [0, 0, 0],
                                        [0, 0, 0], rel_pos, [0, 0, 0, 1], rel_orn)
        p.changeConstraint(self._weld, maxForce=500, erp=0.9)
        # While welded, the fingers must not push on the object (that fights the weld and tilts it)
        self._held_body = body
        for link in (hand, *FINGERS):
            p.setCollisionFilterPair(self.id, body, link, -1, enableCollision=0)

    def _release(self):
        if getattr(self, "_weld", None) is not None:
            p.removeConstraint(self._weld)
            for link in (8, *FINGERS):
                p.setCollisionFilterPair(self.id, self._held_body, link, -1, enableCollision=1)
            self._weld = None

    def is_holding(self):
        return getattr(self, "_weld", None) is not None

    def move_to(self, xyz, steps=240):
        """Inverse kinematics: ask PyBullet which joint angles put the hand at xyz."""
        for _ in range(3):  # refine a few times for accuracy
            joints = p.calculateInverseKinematics(
                self.id, HAND_LINK, xyz, HAND_DOWN, maxNumIterations=200, residualThreshold=1e-4)
            for j in ARM_JOINTS:
                p.setJointMotorControl2(self.id, j, p.POSITION_CONTROL, joints[j], force=200)
            self.env.step(steps // 3)

    def move_vertical(self, x, y, z_from, z_to, hops=4, steps=120):
        """Go straight up or down in several short hops. One big move can swing the arm
        sideways on the way (the joints interpolate, the hand does not travel in a line),
        which can knock over what the hand is standing next to."""
        for z in np.linspace(z_from, z_to, hops + 1)[1:]:
            self.move_to([x, y, z], steps=steps)

    def hand_position(self):
        return p.getLinkState(self.id, HAND_LINK)[0]
