#!/usr/bin/env python3
"""Mesh files, quad-mesh connectivity, and a per-face cross field's matching and index.

A quad mesh is read as half-edges `h = 4*f + k` running from `F[f, k]` to
`F[f, (k + 1) % 4]`. At a regular interior vertex an arriving edge continues into
the edge opposite it, so the edges of a quad mesh fall into maximal straight
chains. A chain that closes is an edge loop; one that ends does so at an
irregular vertex or the boundary and is a separatrix. `TriangleField` holds a
cross field as one angle per triangle, with its matching across every edge and
the index that gives each vertex.
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

PI = np.pi


def read_polygons(path):
    """Vertices and faces of an OBJ, faces kept as given (any side count)."""
    vertices, faces = [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(x) for x in fields[1:4]])
        elif fields[0] == "f":
            ids = [int(x.split("/")[0]) for x in fields[1:]]
            faces.append([i - 1 if i > 0 else len(vertices) + i for i in ids])
    if not vertices or not faces:
        raise ValueError(f"{path}: no vertices or no faces")
    return np.asarray(vertices, dtype=np.float64), faces


def read_triangles(path):
    if Path(path).suffix.lower() == '.ply':
        import trimesh
        mesh = trimesh.load(path, process=False, maintain_order=True)
        return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    vertices, faces = read_polygons(path)
    if any(len(f) != 3 for f in faces):
        raise ValueError(f"{path}: expected an all-triangle OBJ")
    return vertices, np.asarray(faces, dtype=np.int64)


def obj_text(vertices, faces, comment=None):
    """The mesh as OBJ text (1-based faces), each line of `comment` as a comment; serialized once when several
    C++ drivers read the same geometry."""
    lines = []
    if comment:
        lines += [f"# {line}" for line in str(comment).splitlines()]
    lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices]
    lines += ["f " + " ".join(str(int(i) + 1) for i in face) for face in faces]
    return "\n".join(lines) + "\n"


def write_obj(path, vertices, faces, comment=None):
    Path(path).write_text(obj_text(vertices, faces, comment))


class QuadTopology:
    """Half-edge view of an all-quad mesh plus its straight-chain structure."""

    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        if self.faces.ndim != 2 or self.faces.shape[1] != 4:
            raise ValueError("QuadTopology needs an (n, 4) face array")
        flat = self.faces.reshape(-1)
        self.source = flat
        self.target = self.faces[:, [1, 2, 3, 0]].reshape(-1)
        order = {}
        for h, (a, b) in enumerate(zip(self.source, self.target)):
            key = (int(a), int(b))
            if key in order:
                raise ValueError(f"repeated half-edge {key}: mesh is not oriented-manifold")
            order[key] = h
        self.opposite = np.full(len(self.source), -1, dtype=np.int64)
        for h, (a, b) in enumerate(zip(self.source, self.target)):
            self.opposite[h] = order.get((int(b), int(a)), -1)
        self.outgoing = collections.defaultdict(list)
        for h, a in enumerate(self.source):
            self.outgoing[int(a)].append(h)
        self.boundary_vertices = set()
        for h in np.flatnonzero(self.opposite < 0):
            self.boundary_vertices.add(int(self.source[h]))
            self.boundary_vertices.add(int(self.target[h]))
        self.edges = {}
        for h, (a, b) in enumerate(zip(self.source, self.target)):
            self.edges.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(h)

    # -- half-edge primitives -------------------------------------------------
    @staticmethod
    def previous_halfedge(h):
        return 4 * (h // 4) + (h + 3) % 4

    def rotate(self, h):
        """The next half-edge leaving the same vertex, or -1 at a boundary gap."""
        return int(self.opposite[self.previous_halfedge(h)])

    def is_regular(self, vertex):
        if vertex in self.boundary_vertices:
            return len(self.outgoing[vertex]) == 2
        return len(self.outgoing[vertex]) == 4

    def irregular_vertices(self):
        return [v for v in range(len(self.vertices)) if not self.is_regular(v)]

    def straight(self, h):
        """Continuation of `h` past its target, or -1 where the chain must stop."""
        vertex = int(self.target[h])
        if vertex in self.boundary_vertices or len(self.outgoing[vertex]) != 4:
            return -1
        back = int(self.opposite[h])
        if back < 0:
            return -1
        once = self.rotate(back)
        return self.rotate(once) if once >= 0 else -1

    # -- chains ---------------------------------------------------------------
    def chains(self):
        """Maximal straight edge chains. Each undirected edge lies on exactly one.

        Returns a list of dicts with the ordered `vertices`, the undirected
        `edges`, and `closed`.
        """
        seen = set()
        result = []
        boundary = self.boundary_edges()
        for start in range(len(self.source)):
            key = (min(int(self.source[start]), int(self.target[start])),
                   max(int(self.source[start]), int(self.target[start])))
            if key in seen:
                continue
            forward = [start]
            closed = False
            h = start
            while True:
                h = self.straight(h)
                if h < 0:
                    break
                if h == start:
                    closed = True
                    break
                forward.append(h)
            walk = forward
            if not closed:
                back = []
                h = start
                while True:
                    h = self.opposite[h]
                    if h < 0:
                        break
                    h = self.straight(int(h))
                    if h < 0:
                        break
                    back.append(int(self.opposite[h]))
                    if back[-1] < 0:
                        back.pop()
                        break
                    h = back[-1]
                walk = list(reversed(back)) + forward
            edges = []
            for h in walk:
                a, b = int(self.source[h]), int(self.target[h])
                edges.append((min(a, b), max(a, b)))
            seen.update(edges)
            vertices = [int(self.source[walk[0]])] + [int(self.target[h]) for h in walk]
            ends = [] if closed else [vertices[0], vertices[-1]]
            result.append({"halfedges": walk, "vertices": vertices, "edges": edges,
                           "closed": closed, "ends": ends,
                           "irregular_ends": [v for v in ends if not self.is_regular(v)],
                           "boundary": all(e in boundary for e in edges)})
        return result

    def boundary_edges(self):
        return {(min(int(self.source[h]), int(self.target[h])),
                 max(int(self.source[h]), int(self.target[h])))
                for h in np.flatnonzero(self.opposite < 0)}

class TriangleField:
    """A per-face cross field on a triangle mesh, and the index it carries.

    Branch matchings encode quarter turns between neighbouring face frames.
    The vertex index includes both these turns and the rotation of the frames
    around the fan; summing matching integers alone is frame dependent.
    """

    def __init__(self, vertices, faces, directions):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        points = self.vertices[self.faces]
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        self.normals = normals / np.maximum(
            np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        self.e1 = _unit(_tangential(points[:, 1] - points[:, 0], self.normals))
        self.e2 = np.cross(self.normals, self.e1)
        self.u = _unit(_tangential(np.asarray(directions, dtype=np.float64), self.normals))
        self.v = np.cross(self.normals, self.u)
        self.theta = np.arctan2(np.sum(self.u * self.e2, axis=1),
                                np.sum(self.u * self.e1, axis=1))
        self.opposite, self.boundary_halfedges = _triangle_adjacency(self.faces)
        self.adjacent = np.where(self.opposite < 0, -1, self.opposite // 3).reshape(
            len(self.faces), 3)
        self.kappa = self._connection()

    def _connection(self):
        """Per half-edge rotation carrying the neighbour's frame into this one."""
        faces = len(self.faces)
        kappa = np.zeros((faces, 3))
        neighbour = self.adjacent.reshape(-1)
        inside = np.flatnonzero(neighbour >= 0)
        here = inside // 3
        there = neighbour[inside]
        carried = _rotate_between(self.e1[there], self.normals[there], self.normals[here])
        kappa.reshape(-1)[inside] = np.arctan2(
            np.sum(carried * self.e2[here], axis=1), np.sum(carried * self.e1[here], axis=1))
        # atan2 can choose +pi in both directions at a branch cut. Choose one
        # lift per edge so matchings and residuals share the same connection.
        canonical = inside[inside < self.opposite[inside]]
        kappa.reshape(-1)[self.opposite[canonical]] = -kappa.reshape(-1)[canonical]
        return kappa

    def matching(self, theta=None):
        """Per half-edge branch choice, as the integer number of quarter turns.

        `matching[3 * f + k]` compares face `f` with its neighbour across side `k`.
        It is decided once per edge from the lower-numbered half-edge and mirrored,
        so it is exactly antisymmetric: otherwise the two sides can round opposite
        ways where the residual sits on the 45-degree boundary and the index stops
        being well defined. Half-edges on the mesh boundary hold zero.
        """
        theta = self.theta if theta is None else np.asarray(theta)
        residual = np.zeros(len(self.opposite))
        inside = np.flatnonzero(self.opposite >= 0)
        here = inside // 3
        residual[inside] = (theta[here] - theta[self.adjacent.reshape(-1)[inside]]
                            - self.kappa.reshape(-1)[inside])
        quarters = np.round(residual / (PI / 2)).astype(np.int64)
        canonical = inside[inside < self.opposite[inside]]
        quarters[self.opposite[canonical]] = -quarters[canonical]
        return quarters

    def interior_vertices(self):
        on_rim = np.zeros(len(self.vertices), dtype=bool)
        if len(self.boundary_halfedges):
            rim = self.faces.reshape(-1)[self.boundary_halfedges]
            other = self.faces[:, [1, 2, 0]].reshape(-1)[self.boundary_halfedges]
            on_rim[rim] = True
            on_rim[other] = True
        return ~on_rim

    def index(self, matching=None):
        """Index in quarter turns per vertex, in the quad mesh's own convention.

        A valence-three vertex of a quad mesh reads +1 and a valence-five reads
        -1, matching `4 - degree`, so a field index can be compared with a
        reference mesh's irregularity directly. Boundary vertices read zero: their
        fan does not close and carries no index.
        """
        matching = self.matching() if matching is None else np.asarray(matching)
        # Sum transported, branch-adjusted turns and add the angle defect.
        # The defect accounts for holonomy on a curved piecewise-flat surface.
        total = np.zeros(len(self.vertices))
        np.add.at(total, self.faces.reshape(-1), self.residuals(self.theta, matching))
        total = np.rint((total + self.angle_defect()) / (PI / 2)).astype(np.int64)
        total[~self.interior_vertices()] = 0
        return total

    def angle_defect(self):
        """Integrated Gaussian curvature at each vertex, in radians."""
        p = self.vertices[self.faces]
        a = np.roll(p, -1, axis=1) - p
        b = np.roll(p, 1, axis=1) - p
        angles = np.arctan2(np.linalg.norm(np.cross(a, b), axis=2),
                            np.sum(a * b, axis=2))
        defect = np.full(len(self.vertices), 2 * PI)
        np.add.at(defect, self.faces.reshape(-1), -angles.reshape(-1))
        defect[~self.interior_vertices()] = 0
        return defect

    def singular_vertices(self, matching=None):
        index = self.index(matching)
        return {int(v): int(index[v]) for v in np.flatnonzero(index)}

    def directions(self, theta):
        theta = np.asarray(theta)
        return self.e1 * np.cos(theta)[:, None] + self.e2 * np.sin(theta)[:, None]

    def residuals(self, theta, matching):
        """Smoothness residual per half-edge, in radians.

        Anything past 45 degrees is a matching the field no longer supports: round
        it again and the index moves.
        """
        neighbour = self.adjacent.reshape(-1)
        out = np.zeros(len(neighbour))
        inside = np.flatnonzero(neighbour >= 0)
        here = inside // 3
        out[inside] = (theta[here] - theta[neighbour[inside]]
                       - self.kappa.reshape(-1)[inside] - (PI / 2) * matching[inside])
        return out


def _unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-300)


def _tangential(values, normals):
    return values - normals * np.sum(values * normals, axis=1, keepdims=True)


def _rotate_between(values, source_normals, target_normals):
    """Rotate tangent vectors about the shared edge, from one face plane to another."""
    axis = np.cross(source_normals, target_normals)
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    axis = np.where(length > 1e-14, axis / np.maximum(length, 1e-300), 0.0)
    cosine = np.clip(np.sum(source_normals * target_normals, axis=1), -1, 1)[:, None]
    sine = length
    return (values * cosine + np.cross(axis, values) * sine
            + axis * np.sum(axis * values, axis=1, keepdims=True) * (1 - cosine))


def _triangle_adjacency(faces):
    """Opposite half-edge per half-edge, and the half-edges with no opposite."""
    count = len(faces)
    pairs = np.stack([faces.reshape(-1), faces[:, [1, 2, 0]].reshape(-1)], axis=1)
    key = np.sort(pairs, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    sorted_key = key[order]
    same = np.flatnonzero(np.all(sorted_key[:-1] == sorted_key[1:], axis=1))
    if len(same) and np.any(np.diff(same) == 1):
        raise ValueError("edge shared by more than two triangles")
    opposite = np.full(3 * count, -1, dtype=np.int64)
    left, right = order[same], order[same + 1]
    opposite[left] = right
    opposite[right] = left
    return opposite, np.flatnonzero(opposite < 0)
