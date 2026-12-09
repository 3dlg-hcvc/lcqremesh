#!/usr/bin/env python3
"""Trace a cross field's streamlines on a triangle mesh.

A closed edge loop can only come from a field line that closes, so the loop
extraction (`lcqremesh.loops.rings`) traces field lines to find the loops the
parameterization can hold closed. The tracer works on the per-face field as it
is, with no vertex averaging, which would smooth the field and flatter the
closure test.

Tracer: piecewise-straight within each triangle. On entering a face the incoming
direction is transported across the shared edge (unfolding rotation about the edge
axis) and then snapped to whichever of the four field directions {+-u, +-v} it is
closest to. The field is constant per face, so the curve is only as smooth as the
field is, and the snap at every crossing is where a streamline drifts sideways.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _snap(direction, u, v):
    """Whichever of the four field directions the incoming one is closest to."""
    du = direction[0] * u[0] + direction[1] * u[1] + direction[2] * u[2]
    dv = direction[0] * v[0] + direction[1] * v[1] + direction[2] * v[2]
    out = np.empty(3)
    if abs(du) >= abs(dv):
        sign = 1.0 if du >= 0.0 else -1.0
        for k in range(3):
            out[k] = sign * u[k]
    else:
        sign = 1.0 if dv >= 0.0 else -1.0
        for k in range(3):
            out[k] = sign * v[k]
    return out


@njit(cache=True, fastmath=True)
def trace_streamline(seed_face, seed_point, seed_direction,
                     corners, triangle_2d, axis_one, axis_two, normals,
                     direction_u, direction_v, adjacency,
                     max_steps, max_length):
    """One streamline. Returns (points, faces, arc_lengths, stop_code).

    stop codes: 0 length budget, 1 step budget, 2 boundary, 3 degenerate step.
    """
    points = np.empty((max_steps + 1, 3))
    face_trace = np.empty(max_steps + 1, np.int64)
    arc = np.empty(max_steps + 1)

    face = seed_face
    point = seed_point.copy()
    direction = seed_direction.copy()
    points[0] = point
    face_trace[0] = face
    arc[0] = 0.0
    count = 1
    total = 0.0
    stop = 1

    for _ in range(max_steps):
        direction = _snap(direction, direction_u[face], direction_v[face])

        origin = corners[face, 0]
        e1 = axis_one[face]
        e2 = axis_two[face]
        qx = ((point[0] - origin[0]) * e1[0] + (point[1] - origin[1]) * e1[1]
              + (point[2] - origin[2]) * e1[2])
        qy = ((point[0] - origin[0]) * e2[0] + (point[1] - origin[1]) * e2[1]
              + (point[2] - origin[2]) * e2[2])
        dx = direction[0] * e1[0] + direction[1] * e1[1] + direction[2] * e1[2]
        dy = direction[0] * e2[0] + direction[1] * e2[1] + direction[2] * e2[2]

        best_t = 1.0e30
        best_edge = -1
        for corner in range(3):
            ax = triangle_2d[face, corner, 0]
            ay = triangle_2d[face, corner, 1]
            bx = triangle_2d[face, (corner + 1) % 3, 0]
            by = triangle_2d[face, (corner + 1) % 3, 1]
            ex = bx - ax
            ey = by - ay
            denominator = dx * ey - dy * ex
            if abs(denominator) < 1e-14:
                continue
            t = ((ax - qx) * ey - (ay - qy) * ex) / denominator
            s = ((ax - qx) * dy - (ay - qy) * dx) / denominator
            if t > 1e-9 and -1e-7 <= s <= 1.0 + 1e-7 and t < best_t:
                best_t = t
                best_edge = corner
        if best_edge < 0:
            stop = 3
            break

        exit_x = qx + best_t * dx
        exit_y = qy + best_t * dy
        exit_point = np.empty(3)
        for k in range(3):
            exit_point[k] = origin[k] + exit_x * e1[k] + exit_y * e2[k]

        step = 0.0
        for k in range(3):
            step += (exit_point[k] - point[k]) ** 2
        step = np.sqrt(step)
        total += step
        points[count] = exit_point
        face_trace[count] = face
        arc[count] = total
        count += 1
        if total >= max_length:
            stop = 0
            break

        neighbour = adjacency[face, best_edge]
        if neighbour < 0:
            stop = 2
            break

        # Unfold the direction about the shared edge.
        a = corners[face, best_edge]
        b = corners[face, (best_edge + 1) % 3]
        edge = np.empty(3)
        norm = 0.0
        for k in range(3):
            edge[k] = b[k] - a[k]
            norm += edge[k] * edge[k]
        norm = np.sqrt(norm)
        if norm < 1e-14:
            stop = 3
            break
        for k in range(3):
            edge[k] /= norm
        along = direction[0] * edge[0] + direction[1] * edge[1] + direction[2] * edge[2]
        here = np.cross(normals[face], edge)
        there = np.cross(normals[neighbour], edge)
        perpendicular = (direction[0] * here[0] + direction[1] * here[1]
                         + direction[2] * here[2])
        new_direction = np.empty(3)
        length = 0.0
        for k in range(3):
            new_direction[k] = along * edge[k] + perpendicular * there[k]
            length += new_direction[k] * new_direction[k]
        length = np.sqrt(length)
        if length < 1e-12:
            stop = 3
            break
        for k in range(3):
            new_direction[k] /= length

        direction = new_direction
        point = exit_point
        face = neighbour

    return points[:count], face_trace[:count], arc[:count], stop

