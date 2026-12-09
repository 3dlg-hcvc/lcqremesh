"""Removing slivers from the input triangles before they are meshed.

A vertex left a hair from an edge (as decimation often leaves them) makes a needle (one edge a
twentieth of the others) and a cap (a 170-degree angle) beside it. The parameterization maps
such a triangle to almost no area, and whether its sign comes out folded is a coin
flip -- which libQEx then meshes as a knot of singularities, so whether a feature
comes out ringed can hinge on the density anywhere else on the surface.
Collapsing the needles' short edges takes both away.
"""
from __future__ import annotations

import heapq

import numpy as np


def _quality(points):
    """4 sqrt(3) area over the sum of squared edges: 1 for an equilateral triangle, 0 for a degenerate one."""
    a, b, c = points
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
    return 4 * np.sqrt(3) * area / max(float(((b - a) @ (b - a)) + ((c - b) @ (c - b)) + ((a - c) @ (a - c))), 1e-300)


def _normal(points):
    a, b, c = points
    n = np.cross(b - a, c - a)
    return n / max(float(np.linalg.norm(n)), 1e-300)


def _qualities(points):
    """The scalar quality formula batched over the unchanged initial mesh."""
    a, b, c = points[:, 0], points[:, 1], points[:, 2]
    ab, bc, ca = b - a, c - b, a - c
    area = 0.5 * np.linalg.norm(np.cross(ab, c - a), axis=1)
    denom = np.sum(ab * ab, axis=1) + np.sum(bc * bc, axis=1) + np.sum(ca * ca, axis=1)
    return 4 * np.sqrt(3) * area / np.maximum(denom, 1e-300)


def collapse_needles(vertices, triangles, short=0.25, min_quality=0.1, max_turn=45.0):
    """Collapse the short edge of every needle -- a triangle worse than `min_quality` whose shortest edge
    is under `short` of its longest -- where the collapse keeps the mesh a manifold (the link condition),
    keeps rims on the rim, and leaves no remaining triangle turned by more than `max_turn` degrees or
    worse than `min_quality` (or than it was). Other short edges stay: collapsing them too would take a
    large share of the triangles.

    Returns (vertices, triangles, the input triangle each output triangle is): the vertex that stays
    goes to the edge's midpoint, or to the rim when one end is on it.
    """
    vertices = np.array(vertices, dtype=np.float64)
    faces = [list(map(int, t)) for t in triangles]
    alive = [True] * len(faces)
    around = [set() for _ in range(len(vertices))]
    for f, t in enumerate(faces):
        for v in t:
            around[v].add(f)

    def edges_of(v):
        return {u for f in around[v] for u in faces[f] if u != v}

    def boundary_vertex(v):
        count = {}
        for f in around[v]:
            for u in faces[f]:
                if u != v:
                    count[u] = count.get(u, 0) + 1
        return any(c == 1 for c in count.values())

    def needle_edge(t):
        lengths = [float(np.linalg.norm(vertices[t[k]] - vertices[t[(k + 1) % 3]])) for k in range(3)]
        k = int(np.argmin(lengths))
        if lengths[k] < short * max(lengths) and _quality(vertices[t]) < min_quality:
            return lengths[k], min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3])
        return None

    points = vertices[np.asarray(faces)]
    lengths = np.linalg.norm(points - np.roll(points, -1, axis=1), axis=2)
    padding = 1 + 16 * np.finfo(np.float64).eps
    candidates = np.flatnonzero((lengths.min(1) <= padding * short * lengths.max(1))
                               & (_qualities(points) <= padding * min_quality))
    # Recheck candidates with the original scalar formula at thresholds.
    heap = [edge for edge in (needle_edge(faces[f]) for f in candidates) if edge is not None]
    heapq.heapify(heap)
    while heap:
        length, a, b = heapq.heappop(heap)
        shared = around[a] & around[b]
        if not shared or abs(float(np.linalg.norm(vertices[a] - vertices[b])) - length) > 1e-15:
            continue                      # gone, or moved since queued
        # Link condition: the common neighbours are exactly the shared triangles' third corners.
        opposite = {u for f in shared for u in faces[f] if u not in (a, b)}
        if edges_of(a) & edges_of(b) != opposite or len(shared) > 2:
            continue
        rim_a, rim_b = boundary_vertex(a), boundary_vertex(b)
        if rim_a and rim_b and len(shared) != 1:
            continue                      # an edge across the surface between two rim points
        if rim_b and not rim_a:
            a, b = b, a
            rim_a, rim_b = rim_b, rim_a
        target = vertices[a] if rim_a and not rim_b else 0.5 * (vertices[a] + vertices[b])
        changed = (around[a] | around[b]) - shared
        # A sliver's own normal is noise: it is held to the neighbourhood's instead.
        region = sum(_normal(vertices[faces[f]]) * _quality(vertices[faces[f]]) for f in around[a] | around[b])
        region = region / max(float(np.linalg.norm(region)), 1e-300)
        ok = True
        for f in changed:
            before = vertices[faces[f]]
            after = np.array([target if v in (a, b) else vertices[v] for v in faces[f]])
            q_before, q_after = _quality(before), _quality(after)
            facing = _normal(before) if q_before >= min_quality else region
            if q_after < min(min_quality, q_before) or facing @ _normal(after) < np.cos(np.radians(max_turn)):
                ok = False
                break
        if not ok:
            continue
        vertices[a] = target
        for f in shared:
            alive[f] = False
            for v in faces[f]:
                around[v].discard(f)
        for f in list(around[b]):
            faces[f] = [a if v == b else v for v in faces[f]]
            around[a].add(f)
        around[b] = set()
        for f in around[a]:
            edge = needle_edge(faces[f])
            if edge is not None:
                heapq.heappush(heap, edge)
    kept = np.flatnonzero(alive)
    out = np.array([faces[f] for f in kept], dtype=np.int64).reshape(-1, 3)
    used = np.unique(out)
    renumber = -np.ones(len(vertices), dtype=np.int64)
    renumber[used] = np.arange(len(used))
    return vertices[used], renumber[out], kept


def flip_caps(vertices, triangles, worst=0.2, max_dihedral=20.0):
    """Flip the longest edge of every triangle worse than `worst` where the triangle across it is within
    `max_dihedral` degrees of its plane and the flip leaves both better.

    Returns (triangles, the input triangle each output triangle takes its place from): a flipped pair
    both come from the larger of the two.
    """
    faces = [list(map(int, t)) for t in triangles]
    source = list(range(len(faces)))
    directed = {}
    for f, t in enumerate(faces):
        for k in range(3):
            directed[(t[k], t[(k + 1) % 3])] = f

    def area(t):
        p = vertices[t]
        return 0.5 * float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))

    def longest(f):
        t = faces[f]
        k = max(range(3), key=lambda k: float(np.linalg.norm(vertices[t[k]] - vertices[t[(k + 1) % 3]])))
        return t[k], t[(k + 1) % 3]

    queue = np.flatnonzero(_qualities(vertices[np.asarray(faces)])
                           <= worst * (1 + 16 * np.finfo(np.float64).eps)).tolist()
    cos_limit = np.cos(np.radians(max_dihedral))
    while queue:
        f1 = queue.pop()
        if _quality(vertices[faces[f1]]) >= worst:
            continue
        a, b = longest(f1)
        f2 = directed.get((b, a))
        if f2 is None:
            continue                       # the long edge is on a rim
        t1, t2 = faces[f1], faces[f2]
        c = next(v for v in t1 if v not in (a, b))
        d = next(v for v in t2 if v not in (a, b))
        if c == d or (c, d) in directed or (d, c) in directed:
            continue
        n1, n2 = _normal(vertices[t1]), _normal(vertices[t2])
        if n1 @ n2 < cos_limit:
            continue
        new1, new2 = [c, a, d], [c, d, b]
        average = n1 + n2
        if _normal(vertices[new1]) @ average <= 0 or _normal(vertices[new2]) @ average <= 0:
            continue                       # not convex: the flip would fold
        if min(_quality(vertices[new1]), _quality(vertices[new2])) <= min(_quality(vertices[t1]),
                                                                          _quality(vertices[t2])) + 1e-3:
            continue
        for t in (t1, t2):
            for k in range(3):
                directed.pop((t[k], t[(k + 1) % 3]), None)
        donor = source[f1] if area(t1) >= area(t2) else source[f2]
        faces[f1], faces[f2] = new1, new2
        source[f1] = source[f2] = donor
        for f, t in ((f1, new1), (f2, new2)):
            for k in range(3):
                directed[(t[k], t[(k + 1) % 3])] = f
        queue.extend((f1, f2))
        for t in (new1, new2):
            for k in range(3):
                g = directed.get((t[(k + 1) % 3], t[k]))
                if g is not None and _quality(vertices[faces[g]]) < worst:
                    queue.append(g)
    return np.array(faces, dtype=np.int64), np.array(source, dtype=np.int64)


def improve(vertices, triangles):
    """Caps flipped, needles collapsed, caps flipped again: (vertices, triangles, the input triangle each
    one's field direction comes from). A needle's collapse would thin the cap beside it, so caps go first."""
    triangles, first = flip_caps(vertices, triangles)
    vertices, triangles, kept = collapse_needles(vertices, triangles)
    triangles, second = flip_caps(vertices, triangles)
    return vertices, triangles, first[kept[second]]
