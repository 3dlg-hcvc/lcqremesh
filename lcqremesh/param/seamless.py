#!/usr/bin/env python3
"""The seamless map of a cross field, before any rounding, and the grid density it asks for.

The field is integrated globally rather than along one curve at a time:

1. `CutMesh` cuts the surface open into a disk along a tree that reaches every
   singularity and every boundary loop, and combs the field on the disk, so that
   away from the cut one branch of the cross is "u" and the next is "v";
2. `SeamlessMap` solves for the (u, v) that best follows the combed field, the two
   sides of every cut related by the quarter turn the field makes across it plus
   a translation, and every boundary loop running along an iso-line.

The loop extraction reads the transverse holonomy of its loop families off this
continuous map (`lcqremesh.loops.rings`); the integer map is AutoRemesher's
(`cpp/ring_parameterizer`).
`conformal_scale` is the grid density at which the field is closest to integrable.
"""
from __future__ import annotations

import collections

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit

from lcqremesh.mesh.linalg import spd_solve

PI = np.pi


def rotation(quarters):
    """Map from one chart's (u, v) to its neighbour's, for a frame turned `quarters`."""
    c, s = np.rint(np.cos(quarters * PI / 2)), np.rint(np.sin(quarters * PI / 2))
    return np.array([[c, s], [-s, c]])


def _rotate_in_plane(vector, normal, quarters):
    """A tangent vector turned `quarters` times ninety degrees about the normal."""
    for _ in range(quarters % 4):
        vector = np.cross(normal, vector)
    return vector


@njit(cache=True)
def _comb_tree(adjacent, opposite, matching, root):
    faces = len(adjacent)
    branch = np.full(faces, -1, dtype=np.int64)
    branch[root] = 0
    tree = np.zeros(3 * faces, dtype=np.bool_)
    queue = np.empty(faces, dtype=np.int64)
    queue[0] = root
    head, tail = 0, 1
    while head < tail:
        f = queue[head]
        head += 1
        for k in range(3):
            h, g = 3 * f + k, adjacent[f, k]
            if g < 0 or branch[g] >= 0:
                continue
            branch[g] = (branch[f] + matching[h]) % 4
            tree[h] = tree[opposite[h]] = True
            queue[tail] = g
            tail += 1
    return branch, tree


@njit(cache=True)
def _find_wedge(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def _wedge_roots(opposite, cut_halfedges):
    parent = np.arange(len(opposite))
    for h in range(len(opposite)):
        twin = opposite[h]
        if twin < 0 or h > twin or cut_halfedges[h]:
            continue
        f, k, g, j = h // 3, h % 3, twin // 3, twin % 3
        parent[_find_wedge(parent, h)] = _find_wedge(parent, 3 * g + (j + 1) % 3)
        parent[_find_wedge(parent, 3 * f + (k + 1) % 3)] = _find_wedge(parent, twin)
    roots = np.empty(len(parent), dtype=np.int64)
    for c in range(len(parent)):
        roots[c] = _find_wedge(parent, c)
    return roots


class CutMesh:
    """The surface cut open into a disk, with the field combed across it."""

    def __init__(self, field, singular, root=None):
        self.field = field
        self.vertices = field.vertices
        self.faces = field.faces
        self.singular = dict(singular)
        faces = len(self.faces)
        interior = field.interior_vertices()
        # -- comb over a dual spanning tree grown outward from a central face.
        matching = field.matching()
        root = int(np.argmin(np.linalg.norm(
            self.vertices[self.faces].mean(axis=1) - self.vertices.mean(axis=0), axis=1))
            if root is None else root)
        branch, tree = _comb_tree(field.adjacent, field.opposite, matching, root)
        if (branch < 0).any():
            raise ValueError("the mesh is not face-connected")
        normals = field.normals
        # `_rotate_in_plane` face by face, all faces at once: the same cross products.
        self.frame_u = np.array(field.u, dtype=np.float64)
        for turn in range(3):
            turning = branch % 4 > turn
            self.frame_u[turning] = np.cross(normals[turning], self.frame_u[turning])
        self.frame_v = np.cross(normals, self.frame_u)

        # -- the cut: interior edges the tree does not cross, minus dangling branches.
        cut = {}
        for h in range(3 * faces):
            twin = int(field.opposite[h])
            if twin < 0 or tree[h] or h > twin:
                continue
            a, b = int(self.faces[h // 3, h % 3]), int(self.faces[h // 3, (h % 3 + 1) % 3])
            cut[(min(a, b), max(a, b))] = h
        degree = collections.Counter()
        for a, b in cut:
            degree[a] += 1
            degree[b] += 1
        keep = lambda v: v in self.singular or not interior[v]
        leaves = [v for v, d in degree.items() if d == 1 and not keep(v)]
        incident = collections.defaultdict(set)
        for edge in cut:
            incident[edge[0]].add(edge)
            incident[edge[1]].add(edge)
        while leaves:
            v = leaves.pop()
            if degree[v] != 1 or keep(v):
                continue
            (edge,) = incident[v]
            del cut[edge]
            for w in edge:
                incident[w].discard(edge)
                degree[w] -= 1
                if degree[w] == 1 and not keep(w):
                    leaves.append(w)

        # -- wedges: corners at a vertex that the cut does not separate.
        cut_halfedges = np.zeros(3 * faces, dtype=bool)
        for h in cut.values():
            cut_halfedges[h] = cut_halfedges[field.opposite[h]] = True
        roots = _wedge_roots(field.opposite, cut_halfedges)
        _, self.wedge = np.unique(roots, return_inverse=True)
        self.wedge = self.wedge.reshape(faces, 3)
        self.wedge_count = int(self.wedge.max()) + 1

        # -- the quarter turn each cut edge makes between its two sides' frames.
        self.transitions = []
        for (a, b), h in cut.items():
            f, k = h // 3, h % 3
            twin = int(field.opposite[h])
            g = twin // 3
            p, q = int(self.faces[f, k]), int(self.faces[f, (k + 1) % 3])
            carried = _transport(self.frame_u[g], normals[g], normals[f])
            quarters = int(np.argmax([carried @ _rotate_in_plane(self.frame_u[f], normals[f], r)
                                      for r in range(4)]))
            self.transitions.append({
                "edge": (p, q), "faces": (f, g), "quarters": quarters,
                "wedges": ((int(self.wedge[f, self._corner(f, p)]),
                            int(self.wedge[f, self._corner(f, q)])),
                           (int(self.wedge[g, self._corner(g, p)]),
                            int(self.wedge[g, self._corner(g, q)])))})

    def _corner(self, face, vertex):
        return int(np.flatnonzero(self.faces[face] == vertex)[0])

def _transport(vector, source, target):
    axis = np.cross(source, target)
    sine = float(np.linalg.norm(axis))
    if sine < 1e-14:
        return vector
    axis = axis / sine
    turn = np.arctan2(sine, float(source @ target))
    c, s = np.cos(turn), np.sin(turn)
    return vector * c + np.cross(axis, vector) * s + axis * float(axis @ vector) * (1 - c)


class _Factorized:
    """The map's constrained least-squares system, factorized once and solved with refinement.

        [ M + eI   B^T ] [z]    [r]
        [ B       -eI  ] [mu] = [d]

    is what is factorized: the regularization e keeps redundant constraints from
    making it singular. Each solve is refined against the unregularized system
    (`exact`), so the constraints hold to rounding error instead of slipping by e.
    """

    def __init__(self, kkt, exact, count):
        self.factor = spla.splu(kkt)
        self.exact = exact
        self.count = count

    def solve(self, right, refinements=6):
        """Refine until the correction stops saying anything, at most `refinements` times."""
        solution = self.factor.solve(right)
        for _ in range(refinements):
            residual = right - self.exact @ solution
            if np.abs(residual).max() <= 1e-12 * max(np.abs(right).max(), 1.0):
                break
            step = self.factor.solve(residual)
            solution = solution + step
            if np.abs(step).max() <= 1e-13 * max(np.abs(solution).max(), 1.0):
                break
        return solution


class SeamlessMap:
    """The least-squares (u, v) on the cut mesh that best follows the combed field."""

    def __init__(self, cut, edge_length, scale=None, regularization=1e-9):
        field = cut.field
        faces = cut.faces
        points = cut.vertices[faces]
        normals = field.normals
        doubled = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        area = 0.5 * np.linalg.norm(doubled, axis=1)
        self.area = area
        # A zero-area triangle has no gradient to fit; it gets no energy, and its
        # corners follow its neighbours (otherwise the factorization is singular).
        solid = area > 1e-12 * max(float(area.mean()), 1e-300)
        gradients = []
        for i in range(3):
            opposite = points[:, (i + 2) % 3] - points[:, (i + 1) % 3]
            gradients.append(np.where(solid[:, None], np.cross(normals, opposite)
                                      / (2 * np.where(solid, area, 1.0)[:, None]), 0.0))
        gradients = np.stack(gradients, axis=1)               # (faces, 3 corners, 3)
        target = (1.0 / edge_length) * (np.ones(len(faces)) if scale is None
                                         else np.asarray(scale))
        count = cut.wedge_count
        weight = np.sqrt(area)
        # Rows in face / equation / corner order, built without a Python loop.
        row = 4 * len(faces)
        rows = np.repeat(np.arange(row), 3)
        cols = (2 * cut.wedge[:, None, :] + np.array([0, 0, 1, 1])[None, :, None]).reshape(-1)
        projected_u = np.sum(gradients * cut.frame_u[:, None, :], axis=2)
        projected_v = np.sum(gradients * cut.frame_v[:, None, :], axis=2)
        values = (weight[:, None, None] * np.stack(
            (projected_u, projected_v, projected_u, projected_v), axis=1)).reshape(-1)
        rhs = np.zeros((len(faces), 4))
        rhs[:, 0] = rhs[:, 3] = weight * target
        self.energy = sp.csr_matrix((values, (rows, cols)), shape=(row, 2 * count))
        self.energy_goal = rhs.reshape(-1)
        self.energy_rhs = self.energy_goal.copy()
        self.regularization = regularization
        self._cache = None                       # the factorization, kept while the energy holds

        # -- linear constraints that hold for every solve.
        self.constraints = []                    # (coefficients dict, value)
        for transition in cut.transitions:
            (fp, fq), (gp, gq) = transition["wedges"]
            rotate = rotation(transition["quarters"])
            for axis in range(2):
                coefficients = collections.defaultdict(float)
                coefficients[2 * gq + axis] += 1.0
                coefficients[2 * gp + axis] -= 1.0
                for other in range(2):
                    if rotate[axis, other]:
                        coefficients[2 * fq + other] -= rotate[axis, other]
                        coefficients[2 * fp + other] += rotate[axis, other]
                self.constraints.append((dict(coefficients), 0.0))
        for h in np.flatnonzero(field.opposite < 0):
            f, k = int(h) // 3, int(h) % 3
            p, q = int(faces[f, k]), int(faces[f, (k + 1) % 3])
            tangent = cut.vertices[q] - cut.vertices[p]
            along_u = abs(tangent @ cut.frame_u[f]) >= abs(tangent @ cut.frame_v[f])
            fixed = 1 if along_u else 0              # the coordinate constant along the edge
            wp, wq = int(cut.wedge[f, k]), int(cut.wedge[f, (k + 1) % 3])
            self.constraints.append(({2 * wq + fixed: 1.0, 2 * wp + fixed: -1.0}, 0.0))
        # The map is only defined up to a translation: pin one wedge.
        self.constraints += [({0: 1.0}, 0.0), ({1: 1.0}, 0.0)]
        self.solution = None

    def set_density(self, edge_length, scale=None):
        """Change only the target cell size, retaining the system's factorization.

        Coverage refinement changes the desired gradient, not its coefficients
        or the seam constraints, so the matrix need not be rebuilt and factorized
        again for every density.
        """
        target = (1.0 / edge_length) * (np.ones(len(self.area)) if scale is None
                                        else np.asarray(scale))
        rhs = self.energy_goal.reshape(-1, 4)
        rhs[:, 0] = rhs[:, 3] = np.sqrt(self.area) * target
        self.energy_rhs = self.energy_goal.copy()
        self.solution = None

    def _system(self):
        """The KKT matrix of the energy's normal equations and the constraints, regularized, and the
        same without the regularization."""
        rows, cols, values = [], [], []
        for index, (coefficients, _) in enumerate(self.constraints):
            for column, coefficient in coefficients.items():
                rows.append(index)
                cols.append(column)
                values.append(coefficient)
        count = self.energy.shape[1]
        size = len(self.constraints)
        constraint = sp.csr_matrix((values, (rows, cols)), shape=(size, count))
        normal = (self.energy.T @ self.energy).tocsr()
        kkt = sp.bmat([[normal + self.regularization * sp.identity(count), constraint.T],
                       [constraint, -self.regularization * sp.identity(size)]], format="csc")
        exact = kkt - sp.block_diag([self.regularization * sp.identity(count),
                                     -self.regularization * sp.identity(size)], format="csc")
        return kkt, exact, count

    def solve(self, refinements=6):
        """Constrained least squares, exact to rounding error.

        The KKT system is regularized so that redundant constraints do not make it
        singular, and the solution refined against the unregularized system so that
        they hold exactly (`_Factorized`). The factorization depends on the energy's
        coefficients and the constraints only, so a change of density reuses it.
        """
        if self._cache is None:
            self._cache = _Factorized(*self._system())
        right = np.concatenate([self.energy.T @ self.energy_rhs,
                                np.array([value for _, value in self.constraints])])
        solution = self._cache.solve(right, refinements)
        self.solution = solution[:self._cache.count].reshape(-1, 2)
        return self.solution


def conformal_scale(field, sign=1.0):
    """Log grid density that makes the field integrable, one value per vertex.

    A grid whose lines follow a cross field exactly and whose cells are squares
    is a conformal map, and for a conformal map the log of its local scale is the
    harmonic conjugate of its rotation angle (Cauchy-Riemann). So the field's own
    turning fixes how dense the grid has to be: across each mesh edge the log
    density changes by the field's rotation across that edge times the ratio of
    edge length to the distance between the two face centres. Solving that in
    least squares over all edges gives the density at which the field is closest
    to integrable. With a uniform density instead, the grid lines have to leave
    the field wherever it is not, which is exactly where separatrices go astray.
    Returns the log density per vertex with area-weighted mean exp(2 phi) = 1.
    """
    vertices, faces = field.vertices, field.faces
    residual = field.residuals(field.theta, field.matching())
    centres = vertices[faces].mean(axis=1)
    opposite = np.asarray(field.opposite)
    half = np.flatnonzero((opposite >= 0) & (np.arange(len(opposite)) < opposite))
    f, k = half // 3, half % 3
    g = opposite[half] // 3
    p = faces[f, k]
    q = faces[f, (k + 1) % 3]
    middle = 0.5 * (vertices[p] + vertices[q])
    dual = (np.linalg.norm(centres[f] - middle, axis=1)
            + np.linalg.norm(centres[g] - middle, axis=1))
    primal = np.linalg.norm(vertices[q] - vertices[p], axis=1)
    keep = (dual >= 1e-12) & (primal >= 1e-12)
    half, p, q = half[keep], p[keep], q[keep]
    dual, primal = dual[keep], primal[keep]
    weight = np.sqrt(dual / primal)
    row = len(half)
    rows = np.repeat(np.arange(row), 2)
    cols = np.column_stack([q, p]).reshape(-1)
    values = np.column_stack([weight, -weight]).reshape(-1)
    rhs = weight * sign * residual[half] * primal / dual
    # A vertex with no interior edge -- the tip of a triangle hanging off a boundary,
    # as cutting a symmetric mesh in half can leave -- has no equation: it is held
    # to its neighbours along its boundary edges instead.
    loose = np.bincount(np.concatenate([p, q]), minlength=len(vertices)) == 0
    rim = np.flatnonzero(opposite < 0)
    a, b = faces[rim // 3, rim % 3], faces[rim // 3, (rim % 3 + 1) % 3]
    tied = loose[a] | loose[b]
    a, b = a[tied], b[tied]
    rows = np.concatenate([rows, np.repeat(row + np.arange(len(a)), 2)])
    cols = np.concatenate([cols, np.column_stack([a, b]).reshape(-1)])
    values = np.concatenate([values, np.tile([1.0, -1.0], len(a))])
    rhs = np.concatenate([rhs, np.zeros(len(a))])
    row += len(a)
    rows = np.append(rows, row)
    cols = np.append(cols, 0)
    values = np.append(values, 1.0)
    rhs = np.append(rhs, 0.0)
    matrix = sp.csr_matrix((values, (rows, cols)), shape=(row + 1, len(vertices)))
    # The normal equations are a weighted Laplacian with one vertex pinned, so they
    # are solved directly rather than with an iterative least-squares solver.
    phi = spd_solve(matrix.T @ matrix, matrix.T @ rhs)
    points = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    face_phi = phi[faces].mean(axis=1)
    phi -= 0.5 * np.log(np.sum(area * np.exp(2 * face_phi)) / area.sum())
    return phi
