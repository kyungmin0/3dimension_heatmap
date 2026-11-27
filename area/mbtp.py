"""Physical area of a bounding box from a metric depth map: CP baseline and MBTP.

Reference: Wang et al., "Robust Video-Based Pothole Detection and Area Estimation
for Intelligent Vehicles with Depth Map and Kalman Smoothing", arXiv:2505.21049.

Back-projection (paper Eq. 6-7), pinhole camera, depth Z in metres:
    X = (u - cx) / f * Z,   Y = (v - cy) / f * Z
"""

import math

import numpy as np
from numba import njit

ELLIPSE = math.pi / 4  # paper Eq. 12: object occupies roughly the inscribed ellipse


def corner_point_area(depth, box, f, cx, cy):
    """CP baseline: two diagonal box corners at their own depths, flat rectangle.

    The paper gives no formula, only that it uses the two diagonal corner depths and
    assumes a flat rectangle; this is that description implemented directly.
    """
    x1, y1, x2, y2 = box
    d1, d2 = depth[y1, x1], depth[y2 - 1, x2 - 1]
    if not (d1 > 0 and d2 > 0):
        return math.nan
    X1, Y1 = (x1 - cx) / f * d1, (y1 - cy) / f * d1
    X2, Y2 = (x2 - 1 - cx) / f * d2, (y2 - 1 - cy) / f * d2
    return abs(X2 - X1) * abs(Y2 - Y1)


@njit(cache=True, fastmath=True)
def _tri(ax, ay, az, bx, by, bz, cx_, cy_, cz, use_3d):
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = cx_ - ax, cy_ - ay, cz - az
    if use_3d:  # true surface area: |u x v| / 2
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        return 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)
    return 0.5 * abs(ux * vy - uy * vx)  # paper Eq. 10: area in the X-Y plane


@njit(cache=True, fastmath=True)
def mbtp_area(depth, x1, y1, x2, y2, f, cx, cy, use_3d):
    """MBTP: triangulate every 2x2 pixel cell in the box and sum triangle areas.

    Each cell P0=(u,v) P1=(u+1,v) P2=(u,v+1) P3=(u+1,v+1) is split into
    (P0,P1,P2) and (P1,P3,P2), which tile the cell exactly. (The paper writes the
    second triangle as (P0,P2,P3), which overlaps the first and leaves a gap.)
    Cells with any non-positive depth are skipped. Result is multiplied by pi/4.
    """
    total = 0.0
    for v in range(y1, y2 - 1):
        for u in range(x1, x2 - 1):
            z0, z1 = depth[v, u], depth[v, u + 1]
            z2, z3 = depth[v + 1, u], depth[v + 1, u + 1]
            if z0 <= 0 or z1 <= 0 or z2 <= 0 or z3 <= 0:
                continue
            a0, a1 = (u - cx) / f, (u + 1 - cx) / f
            b0, b1 = (v - cy) / f, (v + 1 - cy) / f
            p0x, p0y = a0 * z0, b0 * z0
            p1x, p1y = a1 * z1, b0 * z1
            p2x, p2y = a0 * z2, b1 * z2
            p3x, p3y = a1 * z3, b1 * z3
            total += _tri(p0x, p0y, z0, p1x, p1y, z1, p2x, p2y, z2, use_3d)
            total += _tri(p1x, p1y, z1, p3x, p3y, z3, p2x, p2y, z2, use_3d)
    return total * 0.7853981633974483


def mbtp_area_numpy(depth, box, f, cx, cy, use_3d=False):
    """Vectorised NumPy version of mbtp_area (same result), for timing comparison."""
    x1, y1, x2, y2 = box
    z = depth[y1:y2, x1:x2].astype(np.float64)
    u = (np.arange(x1, x2) - cx) / f
    v = (np.arange(y1, y2) - cy) / f
    P = np.stack([u[None, :] * z, v[:, None] * z, z], -1)
    p0, p1, p2, p3 = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]
    valid = (z[:-1, :-1] > 0) & (z[:-1, 1:] > 0) & (z[1:, :-1] > 0) & (z[1:, 1:] > 0)

    def tri(a, b, c):
        e1, e2 = b - a, c - a
        if use_3d:
            return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1)
        return 0.5 * np.abs(e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0])

    return float(((tri(p0, p1, p2) + tri(p1, p3, p2)) * valid).sum() * ELLIPSE)


def mbtp_area_python(depth, box, f, cx, cy, use_3d=False):
    """Plain Python loops (no JIT), the paper's un-accelerated case; slow."""
    tri = _tri.py_func
    x1, y1, x2, y2 = box
    d = depth[y1:y2, x1:x2].tolist()
    total = 0.0
    for v in range(y1, y2 - 1):
        for u in range(x1, x2 - 1):
            r0, r1, c = d[v - y1], d[v + 1 - y1], u - x1
            z0, z1, z2, z3 = r0[c], r0[c + 1], r1[c], r1[c + 1]
            if z0 <= 0 or z1 <= 0 or z2 <= 0 or z3 <= 0:
                continue
            a0, a1, b0, b1 = (u - cx) / f, (u + 1 - cx) / f, (v - cy) / f, (v + 1 - cy) / f
            p0, p1 = (a0 * z0, b0 * z0, z0), (a1 * z1, b0 * z1, z1)
            p2, p3 = (a0 * z2, b1 * z2, z2), (a1 * z3, b1 * z3, z3)
            total += tri(*p0, *p1, *p2, use_3d) + tri(*p1, *p3, *p2, use_3d)
    return total * ELLIPSE
