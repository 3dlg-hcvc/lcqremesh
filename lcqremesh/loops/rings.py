"""Loop extraction: closed field lines, grouped into the loop families a parameterization can close.

An edge loop of the quad mesh is an integer iso-line of its integer-grid map that
passes no singularity. Near a closed field line (a loop) gamma the iso-lines run
beside it, and they close exactly when the map's translation around gamma has no
component across gamma: the transverse holonomy (period) T(gamma) is zero.
Nothing in a least-squares seamless map makes T(gamma) vanish; it typically comes
out fractional, rounding makes it a nonzero integer, and every iso-line near
gamma becomes one long spiral. So the loops the field offers are found here and
handed to the parameterization as linear constraints T(gamma) = 0.

A ring class (loop family) is a homotopy class of closed field lines. On a genus-0
surface a simple closed curve is fixed up to isotopy by what lies on one side of
it -- here, the singularities and boundary loops on the side away from a reference
vertex. Every closed trace of one class has the same holonomy, so one constraint
serves the class.

The transverse holonomy of a dual cycle (faces f_0 .. f_{n-1}) is linear in
the map's wedge coordinates:

    T(gamma) = sum_i e_i . (x_i(exit_i) - x_i(entry_i))

with x_i the face's own chart, entry and exit the midpoints of the edges the
cycle crosses, and e_i the chart axis across the loop -- fixed in the first face
and carried face to face by the cut's quarter-turn transitions. Taking e_i from
each face's local geometry instead flips it wherever the face path zigzags, and
the sum stops being a holonomy (it can be fractional even on a map whose
translations are all integers). A cycle whose axis comes back turned has a
rotational holonomy and cannot be a loop.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field as dataclass_field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
from numba import njit

from lcqremesh.param import seamless
from lcqremesh.loops.trace import trace_streamline


@dataclass
class RingClass:
    """One ring class (loop family): a homotopy class of closed field lines, with its
    representative, the trace of least |holonomy|."""
    key: tuple                      # (singularities inside, boundary loops inside)
    cycle: list                     # dual cycle of the representative (face ids)
    points: np.ndarray              # traced polyline of the representative
    length: float                   # its arc length
    row: dict                       # transverse holonomy as {column: coefficient}
    holonomy: float                 # its value on the continuous map
    count: int                      # closed traces found in this class
    centroid: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(3))
    accepted: bool = True           # holonomy small enough to constrain


def face_lists(field):
    """The field's faces as nested lists, kept on the field: `shared_edge` is called
    very often, and on numpy rows it dominates the loop extraction's time."""
    lists = getattr(field, "_face_lists", None)
    if lists is None:
        lists = field._face_lists = field.faces.tolist()
    return lists


def shared_edge(faces, f, g):
    """The vertices faces `f` and `g` share, in `g`'s order; `faces` as `face_lists` gives them."""
    a = faces[f]
    return [v for v in faces[g] if v in a]


def transition_rotations(cut):
    """(f, g) -> the 2x2 rotation carrying f's chart directions into g's, for cut edges."""
    rotations = {}
    for transition in cut.transitions:
        f, g = transition["faces"]
        rotate = seamless.rotation(transition["quarters"])
        rotations[(f, g)] = rotate
        rotations[(g, f)] = rotate.T
    return rotations


@njit(cache=True)
def _holonomy_entries(faces, wedge, adjacent, turns, cycle, ax, ay):
    columns = np.empty(6 * len(cycle), dtype=np.int64)
    values = np.empty(6 * len(cycle), dtype=np.float64)
    count = 0
    first_x, first_y = ax, ay
    for i in range(len(cycle)):
        f, prev, nxt = cycle[i], cycle[i - 1], cycle[(i + 1) % len(cycle)]
        coordinate, value = (0, ax) if ax else (1, ay)
        # Shared corners can occur in any order; these half-unit additions
        # are exact, so summing after the walk preserves the sparse row.
        for sign, other in ((-1, prev), (1, nxt)):
            for k in range(3):
                v = faces[f, k]
                if v == faces[other, 0] or v == faces[other, 1] or v == faces[other, 2]:
                    columns[count] = 2 * wedge[f, k] + coordinate
                    values[count] = 0.5 * sign * value
                    count += 1
        for k in range(3):
            if adjacent[f, k] == nxt:
                turn = turns[f, k]
                if turn == 1:
                    ax, ay = -ay, ax
                elif turn == 2:
                    ax, ay = -ax, -ay
                elif turn == 3:
                    ax, ay = ay, -ax
                break
    return columns[:count], values[:count], ax == first_x and ay == first_y


def holonomy_row(cut, field, cycle, start_direction, rotations):
    """The transverse holonomy T of a closed dual cycle as a sparse row
    {wedge coordinate column: coefficient}, or None.

    None when the across-loop axis comes back turned: the cycle has a rotational
    holonomy and no iso-line can follow it.
    """
    turns = getattr(cut, "_holonomy_turns", None)
    if turns is None:
        turns = np.zeros(field.faces.shape, dtype=np.int64)
        for (f, g), rotate in rotations.items():
            k = np.flatnonzero(field.adjacent[f] == g)
            quarter = int(np.rint(np.arctan2(rotate[1, 0], rotate[0, 0]) / (np.pi / 2))) % 4
            turns[f, k] = quarter
        cut._holonomy_turns = turns
    f0 = cycle[0]
    left = np.cross(field.normals[f0], start_direction)
    du, dv = left @ cut.frame_u[f0], left @ cut.frame_v[f0]
    ax, ay = (int(np.sign(du)), 0) if abs(du) >= abs(dv) else (0, int(np.sign(dv)))
    columns, values, closed = _holonomy_entries(
        field.faces, cut.wedge, field.adjacent, turns, np.asarray(cycle, dtype=np.int64), ax, ay)
    if not closed:
        return None
    if not len(columns):
        return {}
    order = np.argsort(columns)
    columns, values = columns[order], values[order]
    start = np.r_[0, np.flatnonzero(np.diff(columns)) + 1]
    total = np.add.reduceat(values, start)
    keep = np.abs(total) > 1e-12
    return dict(zip(columns[start][keep].tolist(), total[keep].tolist()))


@njit(cache=True)
def _first_return(points, arc, direction, tolerance, min_arc, same_heading):
    if len(points) < 4:
        return -1
    heading_length = np.sqrt(np.sum(direction * direction))
    for j in range(1, len(points)):
        if arc[j] <= min_arc:
            continue
        dx, dy, dz = points[j] - points[0]
        if np.sqrt(dx * dx + dy * dy + dz * dz) >= tolerance:
            continue
        if not same_heading:
            return j
        # The heading is read on the segment before the returning sample.
        k = min(j, len(points) - 2) - 1
        step = points[k + 1] - points[k]
        length = max(np.sqrt(np.sum(step * step)), 1e-15)
        if np.sum(step * direction) / (length * heading_length) > 0.9:
            return j
    return -1


class _Tracer:
    """The numba streamline tracer set up on the combed frames of a cut mesh."""

    def __init__(self, field, cut):
        vertices, faces = field.vertices, field.faces
        corners = vertices[faces]
        e1 = corners[:, 1] - corners[:, 0]
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
        e2 = np.cross(field.normals, e1)
        local = corners - corners[:, :1]
        flat = np.stack([np.einsum("fij,fj->fi", local, e1), np.einsum("fij,fj->fi", local, e2)], axis=-1)
        self.arrays = tuple(np.ascontiguousarray(a) for a in (
            corners, flat, e1, e2, field.normals, cut.frame_u, cut.frame_v))
        self.adjacency = np.ascontiguousarray(field.adjacent.astype(np.int64))

    def closed(self, face, point, direction, max_length, tolerance, min_arc, max_steps=40000):
        """The trace from `point` cut at its first return near the seed, heading the same way, or None."""
        points, faces, arc, _ = trace_streamline(
            np.int64(face), np.ascontiguousarray(point), np.ascontiguousarray(direction),
            *self.arrays, self.adjacency, np.int64(max_steps), np.float64(max_length))
        j = _first_return(points, arc, direction, tolerance, min_arc, True)
        return None if j < 0 else (points[:j + 1], faces[:j + 1], float(arc[j]))


def _bridge(adjacent, start, goal, limit=400):
    """Shortest face path from `start` to `goal` through the dual graph."""
    if start == goal:
        return [start]
    parent = {start: None}
    queue = collections.deque([start])
    while queue:
        f = queue.popleft()
        for g in adjacent[f]:
            if g in parent:
                continue
            parent[g] = f
            if g == goal:
                path = [g]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return path[::-1]
            queue.append(g)
            if len(parent) > limit:
                return None
    return None


def face_cycle(adjacent, faces_visited):
    """The trace's faces closed into a simple dual cycle, or None."""
    cycle = [int(faces_visited[0])]
    for f in faces_visited[1:]:
        f = int(f)
        if f == cycle[-1]:
            continue
        if f in adjacent[cycle[-1]]:
            cycle.append(f)
        else:
            bridge = _bridge(adjacent, cycle[-1], f)
            if bridge is None:
                return None
            cycle.extend(bridge[1:])
    if cycle[-1] != cycle[0]:
        bridge = _bridge(adjacent, cycle[-1], cycle[0])
        if bridge is None:
            return None
        cycle.extend(bridge[1:-1])
    else:
        cycle = cycle[:-1]
    changed = True
    while changed and len(cycle) > 3:          # drop immediate back-and-forth steps
        changed = False
        n = len(cycle)
        for i in range(n):
            if cycle[i] == cycle[(i + 2) % n]:
                drop = {(i + 1) % n, (i + 2) % n}
                cycle = [f for j, f in enumerate(cycle) if j not in drop]
                changed = True
                break
    if len(cycle) < 3 or len(set(cycle)) != len(cycle):
        return None
    return cycle


class _Sides:
    """Which singularities and boundary loops lie on the far side of a dual cycle."""

    def __init__(self, field):
        faces = field.faces
        self.edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1),
                               axis=0)
        self.index = {(a, b): i for i, (a, b) in enumerate(self.edges.tolist())}
        self.vertex_count = len(field.vertices)
        following = {}
        for h in np.flatnonzero(field.opposite < 0):
            f, k = h // 3, h % 3
            following[int(faces[f, k])] = int(faces[f, (k + 1) % 3])
        self.loop_of, seen, loops = {}, set(), 0
        for start in following:
            if start in seen:
                continue
            v = start
            while v not in seen:
                seen.add(v)
                self.loop_of[v] = loops
                v = following[v]
            loops += 1
        sizes = collections.Counter(self.loop_of.values())
        largest = max(sizes, key=sizes.get) if sizes else None
        # The reference side: the longest boundary loop (vertex 0 on a closed surface).
        self.reference = min(v for v, i in self.loop_of.items() if i == largest) if sizes else 0
        self.representative = {}
        for v, i in self.loop_of.items():
            self.representative.setdefault(i, v)

    def far(self, field, cycle):
        """The vertices on the far side of a dual cycle, as a mask, or None if it does not split the surface in two."""
        faces = face_lists(field)
        crossed = []
        n = len(cycle)
        for i in range(n):
            e = shared_edge(faces, cycle[i], cycle[(i + 1) % n])
            if len(e) != 2:
                return None
            crossed.append(self.index[(min(e), max(e))])
        keep = np.ones(len(self.edges), bool)
        keep[crossed] = False
        a, b = self.edges[keep, 0], self.edges[keep, 1]
        graph = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(self.vertex_count,) * 2)
        _, label = csgraph.connected_components(graph, directed=False)
        sides = set(label[field.faces[cycle].reshape(-1)])
        reference = label[self.reference]
        if len(sides) != 2 or reference not in sides:
            return None
        return label == (sides - {reference}).pop()

    def inside(self, field, cycle, singular):
        far = self.far(field, cycle)
        if far is None:
            return None
        cones = tuple(sorted(int(s) for s in singular if far[s]))
        loops = tuple(sorted(i for i, v in self.representative.items() if far[v]))
        return cones, loops


def _raw_traces(field, cut, h, cell, tolerance, min_arc, max_length):
    tracer = _Tracer(field, cut)
    faces, vertices = field.faces, field.vertices
    centres = vertices[faces].mean(1)
    adjacent = [set(int(g) for g in field.adjacent[f] if g >= 0) for f in range(len(faces))]
    rotations = transition_rotations(cut)
    cells = np.floor(centres / (cell * h)).astype(np.int64)
    _, seeds = np.unique(cells, axis=0, return_index=True)
    raw = []
    for f in seeds:
        for direction in (cut.frame_u[f], cut.frame_v[f]):
            closed = tracer.closed(f, centres[f], direction, max_length, tolerance * h, min_arc * h)
            if closed is None:
                continue
            points, visited, length = closed
            cycle = face_cycle(adjacent, list(visited))
            if cycle is None:
                continue
            row = holonomy_row(cut, field, cycle, points[1] - points[0], rotations)
            if row is None:
                continue
            # Numba's returned prefix is a view of its 40001-sample buffer.
            # Cache just the retained loop, not nearly 1 MB per closed seed.
            raw.append((cycle, points.copy(), length, row))
    return len(seeds), raw


def discover(field, cut, h, continuous, cell=1.5, tolerance=2.5, min_arc=8.0, max_length=8.0,
             max_relative_holonomy=0.08, max_holonomy=4.0, cluster_radius=0.15, log=print):
    """The field's ring classes (loop families), most traces first: trace from a grid
    of seeds, close, classify.

    Seeds are one face per cell of a grid of `cell` edge lengths `h`, traced along
    both field directions. A trace counts as closed when it returns within
    `tolerance` edge lengths of its seed heading the same way, after at least
    `min_arc` edge lengths; the small gap is bridged through the dual graph. The
    holonomy is read on the continuous map (`continuous`, flat wedge coordinates).
    A class is accepted when its absolute transverse holonomy is at most
    `min(max_holonomy, max_relative_holonomy * length / h) + 0.5`; classes above
    that limit (spirals that shift too far per turn) are returned but not
    constrained. The traces are cached on `cut`, so a call with a new density only
    re-reads their holonomy.
    """
    key = (float(h), cell, tolerance, min_arc, max_length)
    cached = getattr(cut, "_ring_trace_cache", None)
    if cached is None or cached[0] != key:
        nseeds, raw = _raw_traces(field, cut, h, cell, tolerance, min_arc, max_length)
        cut._ring_trace_cache = (key, nseeds, raw)
    else:
        _, nseeds, raw = cached
    # Walks and their coefficient rows depend on the field, while each new
    # density changes the continuous map and hence the holonomy/classification.
    found = []
    for cycle, points, length, row in raw:
        value = sum(v * continuous[c] for c, v in row.items())
        found.append((round(value, 4), cycle, points, length, row, value))
    log(f"rings: {nseeds} seeds, {len(found)} closed traces without rotational holonomy")
    # Traces of one class share their holonomy exactly, so one trace per value is
    # classified -- except that different classes can share a value too: every
    # loop parallel to an aligned boundary has exactly zero. So within one value
    # the traces are also clustered by where they are.
    by_value = collections.defaultdict(list)
    for trace in found:
        by_value[trace[0]].append(trace)
    groups = []
    for traces in by_value.values():
        clusters = []
        for trace in sorted(traces, key=lambda t: t[3]):
            centre = trace[2].mean(0)
            home = next((c for c in clusters if np.linalg.norm(c[0] - centre) < cluster_radius), None)
            if home is None:
                clusters.append((centre, [trace]))
            else:
                home[1].append(trace)
        groups.extend(members for _, members in clusters)
    sides = _Sides(field)
    classes = {}
    for group in groups:
        _, cycle, points, length, row, value = min(group, key=lambda t: t[3])
        key = sides.inside(field, cycle, cut.singular)
        if key is None:
            continue
        entry = classes.get(key)
        members = len(group)
        centroid = np.mean([t[2].mean(0) for t in group], axis=0)
        if entry is None:
            classes[key] = RingClass(key, cycle, points, length, row, value, members, centroid)
        else:
            if abs(value) < abs(entry.holonomy):
                entry.cycle, entry.points, entry.length, entry.row, entry.holonomy = cycle, points, length, row, value
            entry.centroid = (entry.centroid * entry.count + centroid * members) / (entry.count + members)
            entry.count += members
    for ring in classes.values():
        limit = min(max_holonomy, max_relative_holonomy * ring.length / h) + 0.5
        ring.accepted = abs(ring.holonomy) <= limit
    rings = sorted(classes.values(), key=lambda r: -r.count)
    log(f"rings: {len(rings)} classes, {sum(r.accepted for r in rings)} accepted")
    return rings
