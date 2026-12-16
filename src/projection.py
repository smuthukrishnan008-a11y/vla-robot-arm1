"""STEP 4 - Geometry: pixel (u, v) + depth -> real 3D point in the robot's world."""
import numpy as np


def refine_top_face(depth, u, v, radius=14, tolerance=0.004):
    """Find the centre of an object's TOP face near pixel (u, v).

    A colour blob also contains the object's side faces, which pulls its centre by ~5 mm.
    The top face is the part nearest the camera, so keep only pixels whose depth is within
    `tolerance` metres of the nearest one, and average those. Returns pixel-centre coordinates
    (floats) where pixel i covers [i, i + 1]."""
    h, w = depth.shape
    v0, v1 = max(v - radius, 0), min(v + radius + 1, h)
    u0, u1 = max(u - radius, 0), min(u + radius + 1, w)
    win = depth[v0:v1, u0:u1]
    ys, xs = np.nonzero(win < win.min() + tolerance)
    return u0 + xs.mean() + 0.5, v0 + ys.mean() + 0.5


def pixel_to_world(u, v, depth, K, cam_to_world):
    """(u, v) are pixel-centre coordinates (floats allowed).
    depth = distance (metres) from the camera along its viewing direction."""
    z = depth[int(v), int(u)]
    # pixel -> camera coords:  [x, y, z] = z * inverse(K) * [u, v, 1]
    x, y, _ = z * (np.linalg.inv(K) @ np.array([u, v, 1.0]))
    # image y points down, OpenGL camera y points up and looks along -z
    point_cam = np.array([x, -y, -z, 1.0])
    return (cam_to_world @ point_cam)[:3]
