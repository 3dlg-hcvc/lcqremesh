"""Nearest-surface queries for immutable meshes, with Trimesh's tie handling.

A compiled AABB tree avoids Rtree's Python candidate lists and sorting every
nearby triangle. Only the nearest two candidates need the original vectorized
point/triangle calculation. Ambiguous distances use Trimesh's full query so its
face ordering and normal-based choice remain unchanged.
"""
from __future__ import annotations


import numpy as np
from numba import njit
from trimesh.constants import tol
from trimesh.triangles import closest_point
from trimesh.util import diagonal_dot

ZERO = float(tol.zero)


@njit(cache=True)
def _distance(triangle, p):
    # The region tests match trimesh.triangles.closest_point, including its
    # tolerance at edges. No fastmath: near edges the branch decision matters.
    ax, ay, az = triangle[0]
    bx, by, bz = triangle[1]
    cx, cy, cz = triangle[2]
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = p[0] - ax, p[1] - ay, p[2] - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    qx, qy, qz = ax, ay, az
    if not (d1 < ZERO and d2 < ZERO):
        bpx, bpy, bpz = p[0] - bx, p[1] - by, p[2] - bz
        d3 = abx * bpx + aby * bpy + abz * bpz
        d4 = acx * bpx + acy * bpy + acz * bpz
        if d3 > -ZERO and d4 <= d3:
            qx, qy, qz = bx, by, bz
        else:
            vc = d1 * d4 - d3 * d2
            if vc < ZERO and d1 > -ZERO and d3 < ZERO:
                v = d1 / (d1 - d3)
                qx, qy, qz = ax + v * abx, ay + v * aby, az + v * abz
            else:
                cpx, cpy, cpz = p[0] - cx, p[1] - cy, p[2] - cz
                d5 = abx * cpx + aby * cpy + abz * cpz
                d6 = acx * cpx + acy * cpy + acz * cpz
                if d6 > -ZERO and d5 <= d6:
                    qx, qy, qz = cx, cy, cz
                else:
                    vb = d5 * d2 - d1 * d6
                    if vb < ZERO and d2 > -ZERO and d6 < ZERO:
                        w = d2 / (d2 - d6)
                        qx, qy, qz = ax + w * acx, ay + w * acy, az + w * acz
                    else:
                        va = d3 * d6 - d5 * d4
                        if va < ZERO and d4 - d3 > -ZERO and d5 - d6 > -ZERO:
                            w = (d4 - d3) / (d4 - d3 + d5 - d6)
                            qx, qy, qz = bx + w * (cx - bx), by + w * (cy - by), bz + w * (cz - bz)
                        else:
                            denom = 1.0 / (va + vb + vc)
                            v, w = vb * denom, vc * denom
                            qx, qy, qz = ax + abx * v + acx * w, ay + aby * v + acy * w, az + abz * v + acz * w
    dx, dy, dz = p[0] - qx, p[1] - qy, p[2] - qz
    return dx * dx + dy * dy + dz * dz


@njit(cache=True)
def _box_distance(bounds, p):
    distance = 0.0
    for k in range(3):
        d = max(bounds[0, k] - p[k], 0.0, p[k] - bounds[1, k])
        distance += d * d
    return distance


@njit(cache=True)
def _partition(order, centres, start, stop, mid, axis):
    low, high = start, stop - 1
    while low < high:
        pivot = centres[order[(low + high) // 2], axis]
        i, j = low, high
        while i <= j:
            while centres[order[i], axis] < pivot:
                i += 1
            while centres[order[j], axis] > pivot:
                j -= 1
            if i <= j:
                order[i], order[j] = order[j], order[i]
                i, j = i + 1, j - 1
        if mid <= j:
            high = j
        elif mid >= i:
            low = i
        else:
            break


@njit(cache=True)
def _build_tree(lower, upper, centres, leaf_size):
    count = len(lower)
    order = np.arange(count, dtype=np.int64)
    bounds = np.empty((2 * count, 2, 3))
    children = np.full((2 * count, 2), -1, dtype=np.int64)
    leaves = np.zeros((2 * count, 2), dtype=np.int64)
    leaves[0, 1] = count
    node, end = 0, 1
    while node < end:
        start, size = leaves[node]
        cmin, cmax = np.full(3, np.inf), np.full(3, -np.inf)
        bounds[node, 0], bounds[node, 1] = np.inf, -np.inf
        for j in range(start, start + size):
            face = order[j]
            for k in range(3):
                bounds[node, 0, k] = min(bounds[node, 0, k], lower[face, k])
                bounds[node, 1, k] = max(bounds[node, 1, k], upper[face, k])
                cmin[k], cmax[k] = min(cmin[k], centres[face, k]), max(cmax[k], centres[face, k])
        if size > leaf_size:
            axis = np.argmax(cmax - cmin)
            half = size // 2
            _partition(order, centres, start, start + size, start + half, axis)
            children[node, 0], children[node, 1] = end, end + 1
            leaves[end, 0], leaves[end, 1] = start, half
            leaves[end + 1, 0], leaves[end + 1, 1] = start + half, size - half
            leaves[node, 1] = 0
            end += 2
        node += 1
    return order, bounds[:end].copy(), children[:end].copy(), leaves[:end].copy()


@njit(cache=True)
def _nearest_two(triangles, order, bounds, children, leaves, points):
    ids = np.empty((len(points), 2), dtype=np.int64)
    stack = np.empty(64, dtype=np.int64)  # balanced tree, at most one sibling per level
    for i in range(len(points)):
        p = points[i]
        first, second = np.inf, np.inf
        a, b = -1, -1
        stack[0] = 0
        size = 1
        while size:
            size -= 1
            node = stack[size]
            if _box_distance(bounds[node], p) > second * (1.0 + 1e-12) + 1e-24:
                continue
            start, count = leaves[node]
            if count:
                for j in range(start, start + count):
                    face = order[j]
                    distance = _distance(triangles[face], p)
                    if distance < first:
                        second, b = first, a
                        first, a = distance, face
                    elif distance < second:
                        second, b = distance, face
            else:
                left, right = children[node]
                if _box_distance(bounds[left], p) < _box_distance(bounds[right], p):
                    stack[size], stack[size + 1] = right, left
                else:
                    stack[size], stack[size + 1] = left, right
                size += 2
        ids[i, 0], ids[i, 1] = a, b if b >= 0 else a
    return ids


class SurfaceQuery:
    """A nearest-surface index built once for a mesh that will not change."""

    def __init__(self, mesh, leaf_size=8):
        self.mesh = mesh
        self.triangles = np.array(mesh.triangles, dtype=np.float64)
        if not len(self.triangles):
            raise ValueError("nearest-surface queries need at least one triangle")
        if leaf_size < 1:
            raise ValueError("leaf_size must be positive")
        edges = self.triangles[:, 1:] - self.triangles[:, :1]
        cross = np.cross(edges[:, 0], edges[:, 1])
        # Ill-conditioned and degenerate triangles retain Trimesh's complete
        # calculation: its absolute region tolerances can leave their AABBs.
        edge2 = np.max(np.sum(edges ** 2, axis=2), axis=1)
        self.legacy = bool(np.any(np.sum(cross ** 2, axis=1) <= 1e-20 * edge2 ** 2))
        if self.legacy:
            return
        lower, upper = self.triangles.min(axis=1), self.triangles.max(axis=1)
        # Include the tiny extrapolation allowed by the region tolerances.
        all_edges = np.concatenate((edges, (self.triangles[:, 2] - self.triangles[:, 1])[:, None]), axis=1)
        shortest = np.sqrt(np.min(np.sum(all_edges ** 2, axis=2), axis=1))
        margin = np.maximum(1e-10 * np.maximum(upper - lower, 1.0), (8 * ZERO / shortest)[:, None])
        lower, upper = lower - margin, upper + margin
        centres = self.triangles.mean(axis=1)
        self.order, self.bounds, self.children, self.leaves = _build_tree(lower, upper, centres, leaf_size)

    def on_surface(self, points):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points must be a finite (n, 3) array")
        if self.legacy:
            return self.mesh.nearest.on_surface(points)
        ids = _nearest_two(self.triangles, self.order, self.bounds, self.children, self.leaves, points)
        candidates = closest_point(self.triangles[ids.reshape(-1)], np.repeat(points, 2, axis=0)).reshape(-1, 2, 3)
        delta = points[:, None, :] - candidates
        squared = diagonal_dot(delta.reshape(-1, 3), delta.reshape(-1, 3)).reshape(-1, 2)
        best = squared.argmin(axis=1)
        row = np.arange(len(points))
        result = candidates[row, best].copy()
        distance = squared[row, best] ** 0.5
        faces = ids[row, best].copy()
        # Preserve exactly the original candidate-order / normal tie break,
        # including points on an edge where more than two faces may be tied.
        tolerance = np.maximum(tol.merge, 64 * np.finfo(float).eps * squared.max(axis=1))
        ambiguous = ((np.ptp(squared, axis=1) < tolerance)
                     & (ids[:, 0] != ids[:, 1]))
        if ambiguous.any():
            result[ambiguous], distance[ambiguous], faces[ambiguous] = self.mesh.nearest.on_surface(points[ambiguous])
        return result, distance, faces


def surface_query(mesh):
    """A closest-point query on `mesh`'s surface."""
    return SurfaceQuery(mesh)
