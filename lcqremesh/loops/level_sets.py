#!/usr/bin/env python3
"""The curves a per-vertex scalar's level sets make on a triangle mesh.

`isolines` marches the triangles to turn one level of the scalar into polylines,
closed where the level set closes. The field processing runs it on a geodesic
distance to find the rings round a protrusion's tip (`lcqremesh.field.repair`).
"""

from __future__ import annotations

import numpy as np


def _crossed_edges(faces, values, level):
    """For every triangle the level crosses, the two of its edges it crosses.

    A triangle is crossed exactly when one of its corners is on the other side
    of the level from the other two; that odd corner is the one both crossed
    edges are incident to, which is what makes the pairing unambiguous without
    any case table.
    """
    above = values > level
    corner_flags = above[faces]
    count = corner_flags.sum(axis=1)
    crossing = np.flatnonzero((count == 1) | (count == 2))
    if not len(crossing):
        return np.zeros((0, 2), np.int64), np.zeros((0, 2), np.int64)
    triangles = faces[crossing]
    flags = corner_flags[crossing]
    odd = np.where(count[crossing] == 1, flags.argmax(axis=1), flags.argmin(axis=1))
    rows = np.arange(len(triangles))
    apex = triangles[rows, odd]
    first = np.column_stack([apex, triangles[rows, (odd + 1) % 3]])
    second = np.column_stack([apex, triangles[rows, (odd + 2) % 3]])
    return first, second


def _chain(segments, node_count):
    """Walk an isoline's segments into polylines: open runs first, then rings.

    Each node is a crossed mesh edge and carries at most two segments (three or
    more only where the level passes exactly through a vertex), so the walk is
    just "keep going to the neighbour you did not come from". Open runs are
    consumed first, from their own loose ends, because a walk begun in the middle
    of one would yield two half-chains; whatever segments are left after that can
    only be rings, and a ring may be entered anywhere.
    """
    neighbours = [[] for _ in range(node_count)]
    for index, (a, b) in enumerate(segments):
        neighbours[a].append((b, index))
        neighbours[b].append((a, index))

    used = np.zeros(len(segments), dtype=bool)
    chains = []
    starts = ([node for node in range(node_count) if len(neighbours[node]) == 1]
              + list(range(node_count)))
    for start in starts:
        for _, first in neighbours[start]:
            if used[first]:
                continue
            path = [start]
            node, segment = start, first
            while True:
                used[segment] = True
                node = next(other for other, index in neighbours[node] if index == segment)
                path.append(node)
                following = [(other, index) for other, index in neighbours[node]
                             if not used[index]]
                if not following:
                    break
                node_next, segment = following[0]
                if node_next == path[0] and len(path) > 2:
                    used[segment] = True
                    path.append(path[0])
                    break
            chains.append(path)
    return chains


def isolines(vertices, faces, values, level, attributes=None):
    """Every curve of `{values == level}`, as closed rings and open arcs.

    Returns one dict per component with `points`, `closed` (a ring, versus an arc
    that ran into a mesh boundary), `arc_length`, and -- if `attributes` is given
    as a per-vertex array -- `attributes` interpolated onto the same samples.
    """
    first, second = _crossed_edges(faces, values, level)
    if not len(first):
        return []

    keys = np.sort(np.vstack([first, second]), axis=1)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    low, high = unique[:, 0], unique[:, 1]
    span = values[high] - values[low]
    fraction = np.where(np.abs(span) < 1e-30, 0.5, (level - values[low]) / span)
    fraction = np.clip(fraction, 0.0, 1.0)[:, None]
    points = vertices[low] + fraction * (vertices[high] - vertices[low])
    interpolated = (None if attributes is None else
                    attributes[low] + fraction * (attributes[high] - attributes[low]))

    segments = np.column_stack([inverse[:len(first)], inverse[len(first):]])
    components = []
    for path in _chain(segments, len(unique)):
        if len(path) < 3:
            continue
        index = np.asarray(path, dtype=np.int64)
        curve = points[index]
        component = {
            "points": curve,
            "closed": bool(index[0] == index[-1]),
            "arc_length": float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()),
        }
        if interpolated is not None:
            component["attributes"] = interpolated[index]
        components.append(component)
    return components
