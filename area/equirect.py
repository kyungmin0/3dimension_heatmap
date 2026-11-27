"""Render pinhole (perspective) views from an equirectangular 360° frame."""

import math

import cv2
import numpy as np

# Front of the car is the horizontal centre of the equirectangular frame (yaw 0).
VIEWS = {'front': 0.0, 'right': 90.0, 'back': 180.0, 'left': -90.0}


class PerspectiveView:
    """One virtual pinhole camera looking from the 360° camera centre.

    Camera axes: x right, y down, z forward. ``yaw`` turns right, ``pitch`` tilts up.
    The intrinsics are exact by construction: f = size / 2 / tan(fov / 2).
    """

    def __init__(self, name, yaw_deg, src_w, src_h, size=960, fov_deg=90.0, pitch_deg=0.0):
        self.name, self.size = name, size
        self.f = size / 2 / math.tan(math.radians(fov_deg) / 2)
        self.cx = self.cy = (size - 1) / 2

        j, i = np.mgrid[0:size, 0:size].astype(np.float64)
        rays = np.stack([(i - self.cx) / self.f, (j - self.cy) / self.f, np.ones_like(i)], -1)
        yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
        r_pitch = np.array([[1, 0, 0],
                            [0, math.cos(pitch), math.sin(pitch)],
                            [0, -math.sin(pitch), math.cos(pitch)]])
        r_yaw = np.array([[math.cos(yaw), 0, math.sin(yaw)],
                          [0, 1, 0],
                          [-math.sin(yaw), 0, math.cos(yaw)]])
        world = rays @ (r_yaw @ r_pitch).T
        x, y, z = world[..., 0], world[..., 1], world[..., 2]
        lon = np.arctan2(x, z)                      # -pi..pi, 0 = front, + = right
        lat = -np.arctan2(y, np.hypot(x, z))        # + = up
        self.map_x = ((lon / (2 * math.pi) + 0.5) * src_w - 0.5).astype(np.float32)
        self.map_y = ((0.5 - lat / math.pi) * src_h - 0.5).astype(np.float32)

    def render(self, equi):
        return cv2.remap(equi, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def make_views(src_w, src_h, size=960, fov_deg=90.0, names=tuple(VIEWS)):
    return [PerspectiveView(n, VIEWS[n], src_w, src_h, size, fov_deg) for n in names]
