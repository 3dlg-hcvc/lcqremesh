"""Mirror symmetry: a mirror-symmetric input meshed into quads that are their own mirror image.

Meshed as it is, the two sides of a symmetric character come out different: the guiding
field is not exactly symmetric, and the field processing and the rounding treat the two
sides apart (one eye ringed, the other ringed by singularities). With the `symmetry`
parameters on, an input that is mirror-symmetric (`plane`) is cut at its plane (`half`),
and the half and its mirror image welded along the cut make a mesh that is exactly its
own mirror image (`whole`). The field is the half's, mirrored; the map
(`remesh.parameterize`) is solved on the whole with every corner tied to its image's, so
it is its own mirror image too, and so are libQEx's quads, except where libQEx put a
vertex in a fold differently on the two sides (`twins`). Both halves are meshed, as
candidates of their own (`candidates.Base`): the field can be better on one side in one
place and on the other side elsewhere.

Meshing only a half and welding its quads to their mirror image would make the plane a
rim: every singularity there comes out of even valence -- 2, merged into a pair of 3s,
or a pole of 6 -- and rim alignment and collars pile singularities against the cut.
Solved whole, the plane is no rim, but the field still decides what meets it, and a
mirrored field can put many singularities on the midline. So a strip along the plane is
held to run along it -- artists' meshes of characters typically run an edge loop down
the middle with almost every vertex on it regular --, the collars stop short of it so
that the field can turn into the strip off the plane (collars meeting at the plane leave
a fold there), and what the surface's own cones still put on the plane is moved off it
in mirror pairs (`hold`, `split_cones`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AXES = "xyz"


@dataclass(frozen=True)
class Plane:
    """The points p with normal . p = offset; `normal` is a unit vector."""
    normal: np.ndarray
    offset: float

    def distance(self, points):
        """Signed distance of each point from the plane, positive on the side the normal points to."""
        return np.asarray(points, dtype=np.float64) @ self.normal - self.offset

    def reflect(self, points):
        points = np.asarray(points, dtype=np.float64)
        return points - 2.0 * self.distance(points)[..., None] * self.normal

    def project(self, points):
        points = np.asarray(points, dtype=np.float64)
        return points - self.distance(points)[..., None] * self.normal

    def turn(self, vectors):
        """Directions mirrored."""
        vectors = np.asarray(vectors, dtype=np.float64)
        return vectors - 2.0 * (vectors @ self.normal)[..., None] * self.normal

    def describe(self):
        """'x = 0', or the normal and offset when the plane is no coordinate plane."""
        axis = int(np.argmax(np.abs(self.normal)))
        if abs(self.normal[axis]) == 1.0:
            return f"{AXES[axis]} = {self.offset * self.normal[axis]:.6g}"
        return f"{np.round(self.normal, 6).tolist()} . p = {self.offset:.6g}"


def plane(vertices, triangles, h, tolerance=0.25, share=0.01, limit=0.5, rounds=20, samples=4000):
    """The plane the surface is most nearly mirror-symmetric in, and how nearly: (Plane, measures), the
    measures being, for the mirror image of every face's centre, the share of the surface lying farther
    than `tolerance` h from the surface (`over_tolerance`), the farthest (`max`) and the area-weighted
    mean (`mean`), in h, and whether that is symmetric (`symmetric`: no more than `share` of it over
    `tolerance`, none over `limit`).

    A coordinate plane through the origin -- a mirror modifier's -- is taken as it is when it is
    symmetric. Otherwise the candidate nearest symmetric, of those and the principal planes through
    the centroid (a symmetric surface's mirror normal is a principal axis, and its centroid lies on
    the plane), is refined by reflective ICP (`_refine`): a model's plane of symmetry can lie a
    fraction of h off the nearest coordinate plane. Candidates are ranked on `samples` face centres
    drawn by area, and one whose mirror image lies over h and an edge from every vertex for a tenth
    of them is passed over: far from the surface, nearest-point queries are slow.
    """
    from scipy.spatial import cKDTree
    from trimesh import Trimesh
    from lcqremesh.mesh.proximity import surface_query
    vertices, triangles = np.asarray(vertices, dtype=np.float64), np.asarray(triangles, dtype=np.int64)
    corners = vertices[triangles]
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    weight = area / area.sum()
    centres = corners.mean(1)
    centroid = weight @ centres
    axes = np.linalg.eigh(((centres - centroid) * weight[:, None]).T @ (centres - centroid))[1].T
    drawn = centres[np.random.default_rng(0).choice(len(centres), min(samples, int((weight > 0).sum())),
                                                    replace=False, p=weight)]
    tree = cKDTree(vertices)
    reach = h + float(np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1).mean())
    query = surface_query(Trimesh(vertices, triangles, process=False))

    def measured(candidate):
        gap = query.on_surface(candidate.reflect(centres))[1] / h
        over = float(weight[gap > tolerance].sum())
        return {"over_tolerance": over, "max": float(gap.max()), "mean": float(weight @ gap),
                "symmetric": bool(over <= share and gap.max() <= limit)}

    def rough(candidate):
        """The mean gap over the sample, or inf for a candidate passed over."""
        mirrored = candidate.reflect(drawn)
        if np.isinf(tree.query(mirrored, distance_upper_bound=reach)[0]).mean() > 0.1:
            return np.inf
        return float(query.on_surface(mirrored)[1].mean() / h)

    origin = [Plane(np.eye(3)[k], 0.0) for k in range(3)]
    ranked = sorted(((rough(candidate), k, candidate) for k, candidate in
                     enumerate(origin + [Plane(axis, float(axis @ centroid)) for axis in axes])), key=lambda r: r[:2])
    exact = [found for found in ((candidate, measured(candidate)) for gap, k, candidate in ranked
                                 if k < 3 and gap < tolerance) if found[1]["symmetric"]]
    if exact:
        return min(exact, key=lambda found: found[1]["mean"])
    gap, _, candidate = ranked[0]
    if np.isinf(gap):
        far = tree.query(candidate.reflect(centres))[0] / h
        return candidate, {"over_tolerance": float(weight[far > tolerance].sum()), "max": float(far.max()),
                           "mean": float(weight @ far), "symmetric": False}
    tried = [(candidate, measured(candidate))]
    refined = _refine(candidate, drawn, query, h, rounds)
    tried.append((refined, measured(refined)))
    return min(tried, key=lambda found: (not found[1]["symmetric"], found[1]["mean"]))


def _refine(candidate, points, query, h, rounds, keep=0.9):
    """Reflective ICP: the plane bisecting each point (on the surface) and the surface point nearest its
    mirror image, over the `keep` nearest, again and again."""
    for _ in range(rounds):
        nearest, distance, _ = query.on_surface(candidate.reflect(points))
        near = distance <= np.quantile(distance, keep)
        pairs = (points - nearest)[near]
        normal = np.linalg.eigh(pairs.T @ pairs)[1][:, -1]
        normal = normal if normal @ candidate.normal >= 0 else -normal
        offset = float(np.mean(0.5 * (points[near] + nearest[near]) @ normal))
        done = np.linalg.norm(normal - candidate.normal) < 1e-9 and abs(offset - candidate.offset) < 1e-9 * h
        candidate = Plane(normal, offset)
        if done:
            break
    return candidate


@dataclass
class Half:
    """The input on one side of a plane, cut along it (`half`)."""
    plane: Plane
    side: int                  # +1: the side the plane's normal points to; -1: the other
    vertices: np.ndarray
    triangles: np.ndarray
    parent: np.ndarray         # per triangle, the input triangle it is (part of)
    of_input: np.ndarray       # per input vertex, its vertex here (-1: not here)
    ends: np.ndarray           # per vertex, the two ends of the input edge it lies on (one input vertex twice)
    along: np.ndarray          # and how far along that edge
    crossing: dict             # input edge (a, b), a < b, the plane cuts -> the vertex here where it does
    on_plane: np.ndarray       # per vertex: on the cut
    _input_points: np.ndarray = None   # the input's vertices, snapped as cut

    def values(self, per_vertex):
        """Per-vertex values of the input, here: interpolated where the cut splits an edge."""
        per_vertex = np.asarray(per_vertex)
        return (1.0 - self.along) * per_vertex[self.ends[:, 0]] + self.along * per_vertex[self.ends[:, 1]]

    def mirrored_vertices(self, vertices):
        """Input vertices as vertices here: their own where they lie on this side, else the one nearest
        their mirror image (the other side's half of a symmetric feature)."""
        vertices = np.asarray(vertices, dtype=np.int64)
        here = self.of_input[vertices]
        if (here < 0).any():
            from scipy.spatial import cKDTree
            points = self._input_points[vertices[here < 0]]
            here[here < 0] = cKDTree(self.vertices).query(self.plane.reflect(points))[1]
        return here

    def through(self, project):
        """`project` (points onto the surface) for points either side of the plane, done on this side: a
        point on the other side is mirrored over, projected and mirrored back, so that the corners of a
        folded quad and of its mirror image move alike (`remesh.untangle`)."""
        def mirrored(points):
            other = self.side * self.plane.distance(points) < 0
            on = project(np.where(other[:, None], self.plane.reflect(points), points))
            return np.where(other[:, None], self.plane.reflect(on), on)
        return mirrored

def half(vertices, triangles, plane, side=1, snap=0.1):
    """The input on the `side` of `plane` (`Half`), triangles across the plane split along it.

    Vertices within `snap` of a median edge length of the plane are put on it first, so the cut is
    the plane itself and leaves no slivers (a midline a few percent of an edge off the plane, cut
    there, leaves triangles too thin for the parameterization to hold the cut to a grid line) -- but
    not the corners of a triangle the snap would lay in the plane. A triangle with every
    corner on the plane lies in it, and goes to neither half; a vertex the cut leaves in two fans is
    split (`remesh.split_bowties`).
    """
    from lcqremesh.param.remesh import split_bowties
    vertices, triangles = np.asarray(vertices, dtype=np.float64), np.asarray(triangles, dtype=np.int64)
    edge = float(np.median(np.linalg.norm(vertices[triangles[:, 0]] - vertices[triangles[:, 1]], axis=1)))
    distance = side * plane.distance(vertices)
    sign = np.where(distance > snap * edge, 1, np.where(distance < -snap * edge, -1, 0))
    points = vertices.copy()
    # A triangle the snap would lay flat in the plane has its corners pushed off it instead, to the
    # snap's distance on their own side: a ribbon of surface thinner than the snap lying in the
    # plane would otherwise go to neither half, and the quads would lose it. (Left where they were,
    # a hair off the plane, its two sides would give the cut slivers the solve cannot take.)
    tiny = 1e-9 * float(np.abs(vertices).max())
    flat = (sign[triangles] == 0).all(axis=1) & (np.abs(distance[triangles]) > tiny).any(axis=1)
    loose = np.unique(triangles[flat])
    loose = loose[np.abs(distance[loose]) > tiny]
    sign[loose] = np.sign(distance[loose]).astype(sign.dtype)
    points[loose] += ((sign[loose] * snap * edge - distance[loose]) * side)[:, None] * plane.normal
    distance[loose] = sign[loose] * snap * edge
    points[sign == 0] = plane.project(points[sign == 0])
    added, ends, along, crossing = [], [], [], {}

    def cut(a, b):
        key = (min(a, b), max(a, b))
        if key not in crossing:
            t = distance[key[0]] / (distance[key[0]] - distance[key[1]])
            crossing[key] = len(vertices) + len(added)
            added.append(plane.project(points[key[0]] + t * (points[key[1]] - points[key[0]])))
            ends.append(key)
            along.append(t)
        return crossing[key]

    kept, parents = [], []
    for f, triangle in enumerate(triangles.tolist()):
        signs = sign[triangle]
        if (signs <= 0).all():
            continue
        if (signs >= 0).all():
            kept.append(triangle)
            parents.append(f)
            continue
        polygon = []                         # the part on this side, in the triangle's order
        for k in range(3):
            a, b = triangle[k], triangle[(k + 1) % 3]
            if sign[a] >= 0:
                polygon.append(a)
            if sign[a] * sign[b] < 0:
                polygon.append(cut(a, b))
        for j in range(1, len(polygon) - 1):
            kept.append([polygon[0], polygon[j], polygon[j + 1]])
            parents.append(f)
    points = np.concatenate([points, np.array(added).reshape(-1, 3)])
    ends = np.concatenate([np.repeat(np.arange(len(vertices)), 2).reshape(-1, 2),
                           np.array(ends, dtype=np.int64).reshape(-1, 2)])
    along = np.concatenate([np.zeros(len(vertices)), np.array(along)])
    on_plane = np.concatenate([sign == 0, np.ones(len(added), dtype=bool)])
    kept = np.array(kept, dtype=np.int64).reshape(-1, 3)
    parents = np.array(parents, dtype=np.int64)
    # A piece of the half lying within the snap of the plane is a sliver of surface the cut pinched off
    # (next to such a ribbon): the field and the map have nothing to hold it to the rest by, so it is dropped.
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph
    pairs = np.concatenate([kept[:, [0, 1]], kept[:, [1, 2]]])
    _, label = csgraph.connected_components(sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                                          shape=(len(points),) * 2), directed=False)
    offset = np.abs(plane.distance(points))
    flat = np.zeros(label.max() + 1, dtype=bool)
    flat[np.unique(label[kept[:, 0]])] = True
    np.logical_and.at(flat, label[kept.reshape(-1)], offset[kept.reshape(-1)] <= snap * edge)
    keep = ~flat[label[kept[:, 0]]]
    kept, parents = kept[keep], parents[keep]
    used = np.unique(kept)
    renumber = np.full(len(points), -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    split, origin = split_bowties(renumber[kept])
    pick = used[origin]
    return Half(plane, side, points[pick], split, parents, renumber[:len(vertices)],
                ends[pick], along[pick], {key: int(renumber[v]) for key, v in crossing.items()}, on_plane[pick],
                points[:len(vertices)])


@dataclass
class Whole:
    """A `Half` and its mirror image, welded along the cut (`whole`): a mesh that is exactly its own mirror
    image, the half's faces first and then theirs, (a, b, c) mirrored as (c', b', a')."""
    half: Half
    vertices: np.ndarray
    faces: np.ndarray
    twin: np.ndarray           # per vertex, its mirror image (itself on the cut)
    source: np.ndarray         # per vertex, the half's vertex it is or mirrors

    CORNERS = (2, 1, 0)        # per corner of a face, its image's corner at the mirror image of its vertex

    @property
    def plane(self):
        return self.half.plane

    @property
    def face_twin(self):
        n = len(self.faces) // 2
        return np.concatenate([np.arange(n, 2 * n), np.arange(n)])

    def symmetric(self, directions):
        """Per-face directions with the half's mirrored onto their images."""
        directions = np.asarray(directions, dtype=np.float64)
        n = len(self.faces) // 2
        return np.concatenate([directions[:n], self.plane.turn(directions[:n])])

    def both(self, vertices):
        """Vertices of the half (its numbering is kept here) with their mirror images, as a sorted list."""
        vertices = np.asarray(vertices, dtype=np.int64)
        return sorted(set(vertices.tolist()) | set(self.twin[vertices].tolist()))


def whole(part):
    """`part` (a `Half`) and its mirror image welded along the cut (`Whole`). Two vertices of the cut that an
    edge joins through the half's inside stay apart: welded, that edge would lie between four faces (as
    where the snap puts a fold of the surface on the plane)."""
    V, T = part.vertices, part.triangles
    n = len(V)
    on_cut = part.on_plane & boundary_vertices(T, n)
    sides = np.sort(np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
    unique, counts = np.unique(sides, axis=0, return_counts=True)
    inside = unique[counts == 2]
    joined = on_cut[inside[:, 0]] & on_cut[inside[:, 1]]
    on_cut[inside[joined].reshape(-1)] = False
    image = np.arange(n, 2 * n)
    image[on_cut] = np.flatnonzero(on_cut)
    faces = np.concatenate([T, image[T[:, ::-1]]])
    used = np.unique(faces)
    renumber = np.full(2 * n, -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    twin = np.concatenate([image, np.arange(n)])
    twin[image[on_cut]] = np.flatnonzero(on_cut)
    return Whole(part, np.concatenate([V, part.plane.reflect(V)])[used], renumber[faces], renumber[twin[used]],
                 used % n)


def boundary_vertices(faces, count):
    """Which of `count` vertices lie on an edge only one of `faces` (polygons, (n, k)) has."""
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    found = np.zeros(count, dtype=bool)
    found[unique[counts == 1].reshape(-1)] = True
    return found


def hold(field, whole, h, strip, margin, crossing=45.0):
    """What the field processing holds for the plane on a `Whole`'s field: its edges, as plates (half-edges,
    held to run along them as a rim is, `field.repair.align_to_boundary`), and that function's `held`: the
    faces within `strip` h of the plane, held to run along it (along the level sets of the distance from it),
    and those within `margin` h, with the same directions there, left free to turn into the strip where
    a collar or the given field crosses them.

    Held right up to the strip, collars meet it at an angle and the turn comes out a fold with
    singularities round it; with the margin free, rings round an eye near the plane end in a pair of 5s at
    the eye's inner corner, as artists' do. Only margin faces whose field runs more than the `turn`
    parameter's degrees off the plane's direction are freed: freed whole, the margin loses the rings that
    pass between a feature and the plane, running along it. Only faces whose normal is at least `crossing` degrees off the plane's are held or freed:
    where the surface runs nearly parallel to the plane (the sides of a tube lying along it), the plane's
    direction is the turn of a near-zero vector, and holding it there loses that part."""
    on = whole.twin == np.arange(len(whole.twin))
    F = field.faces
    halfedges = np.flatnonzero((field.opposite >= 0) & on[F.reshape(-1)] & on[F[:, [1, 2, 0]].reshape(-1)])
    plates = halfedges[halfedges < field.opposite[halfedges]]
    distance = np.abs(whole.plane.distance(field.vertices))[F].min(axis=1)
    faces = np.flatnonzero(distance <= margin * h)
    across = whole.plane.normal - (field.normals[faces] @ whole.plane.normal)[:, None] * field.normals[faces]
    along = np.cross(field.normals[faces], across)
    sound = np.linalg.norm(along, axis=1) > np.sin(np.radians(crossing))
    faces, along = faces[sound], along[sound]
    angles = np.arctan2(np.einsum("ij,ij->i", along, field.e2[faces]), np.einsum("ij,ij->i", along, field.e1[faces]))
    inner = distance[faces] <= strip * h
    return plates, (faces[inner], angles[inner], faces[~inner], angles[~inner])


def split_cones(field, whole, h, held, reach=1.0, log=print):
    """`field`, on a `Whole` and its own mirror image, with each singularity on the plane of even index -2 or
    less -- a pole of 6 or more -- moved off it: half to a vertex of the half's side between 0.4 and `reach`
    h away, the one farthest from the plane, and half to that vertex's mirror image. The `held` faces keep
    their directions. With the plane held in a strip, the surface's own cones can still put poles there
    -- a strongly negative saddle on the midline can take index -4, a pole of 8 -- where artists put a
    pair of 5s either side of the plane. (A cone of +2, a spike's tip, stays: `merge_doublets` makes two
    3s of it.)"""
    from lcqremesh.field import repair as field_repair
    from lcqremesh.mesh import topology as quadtopo
    on = whole.twin == np.arange(len(whole.twin))
    singular = field.singular_vertices()
    cones = [v for v, index in singular.items() if on[v] and index <= -2 and index % 2 == 0]
    if not cones:
        return field
    V = field.vertices
    here = (np.arange(len(V)) < len(whole.half.vertices)) & ~on & field.interior_vertices()
    here[list(singular)] = False
    distance = np.abs(whole.plane.distance(V))
    targets, regions = dict(singular), []
    for p in cones:
        away = np.linalg.norm(V - V[p], axis=1)
        candidates = np.flatnonzero(here & (away > 0.4 * h) & (away < reach * h))
        if not len(candidates):
            continue
        q = int(candidates[np.argmax(distance[candidates])])
        index = targets.pop(p)
        for v in (q, int(whole.twin[q])):
            targets[v] = index // 2
            here[v] = False
            regions.append((V[p], V[v], 0.75 * h + 0.5 * away[q]))
        log(f"symmetry: index {index:+d} on the plane moved off it, half each to a vertex {away[q] / h:.2f} h "
            "away and its mirror image")
    if not regions:
        return field
    moved = field_repair._prescribe(field, targets, regions, held)
    moved = quadtopo.TriangleField(V, field.faces, whole.symmetric(moved.u))
    return moved if moved.singular_vertices() == targets else field


def twins(points, quads, plane, h, tolerance=1e-7, reach=0.25):
    """Each of `points`' mirror image among them, -1 for none: the point at its mirror image, to within
    `tolerance` h, and then -- where libQEx put a vertex in a fold differently on the two sides -- the
    fourth corner of the quad whose other three corners are the images of a quad's other three, if it lies
    within `reach` h of the mirror image (without that bound, quads that differ on the two sides in a fold
    can pair vertices several h apart)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=np.float64)
    mirrored = plane.reflect(points)
    gap, nearest = cKDTree(points).query(mirrored)
    twin = np.where(gap <= tolerance * h, nearest, -1)
    twin[(twin >= 0) & (twin[np.maximum(twin, 0)] != np.arange(len(twin)))] = -1
    corners = {}
    for q in quads:
        for k in range(4):
            corners.setdefault(frozenset(q[:k] + q[k + 1:]), []).append(q[k])
    changed = True
    while changed:
        changed = False
        for q in quads:
            lone = [v for v in q if twin[v] < 0]
            if len(lone) != 1:
                continue
            v = lone[0]
            found = [u for u in corners.get(frozenset(int(twin[w]) for w in q if w != v), [])
                     if (twin[u] < 0 or u == v) and np.linalg.norm(points[u] - mirrored[v]) <= reach * h]
            if len(found) == 1:
                twin[v], twin[found[0]] = found[0], v
                changed = True
    return twin


def merge_doublets(quads, candidates):
    """Quads with each of the `candidates` that is an interior vertex of valence two removed: its two
    quads (v, a, x, b) and (v, b, y, a) become (a, x, b, y). On the plane -- a cone of index +2 the
    surface puts there, a spike's tip -- the two are each other's mirror image, and so is the quad they
    become: two 3s on the plane with a diagonal between, as artists mesh such tips. Off it, libQEx's
    doublets are left as they are, as when meshing the input as it is."""
    quads = [list(map(int, q)) for q in quads]
    around = {}
    for index, quad in enumerate(quads):
        for vertex in quad:
            if vertex in candidates:
                around.setdefault(vertex, []).append(index)
    taken, gone = set(), set()
    for vertex, owners in around.items():
        if len(owners) != 2 or taken.intersection(owners):
            continue
        q1, q2 = (quads[i] for i in owners)
        r1 = q1[q1.index(vertex):] + q1[:q1.index(vertex)]
        r2 = q2[q2.index(vertex):] + q2[:q2.index(vertex)]
        if r1[1] != r2[3] or r1[3] != r2[1]:
            continue                         # on a boundary, or not a doublet
        quads[owners[0]] = [r1[1], r1[2], r1[3], r2[2]]
        taken.update(owners)
        gone.add(owners[1])
    return np.array([q for i, q in enumerate(quads) if i not in gone], dtype=np.int64).reshape(-1, 4)


def symmetrize(vertices, twin, plane, side):
    """Vertices made each other's exact mirror image in pairs (`twin`; -1 for none), the one on the `side`
    kept, and the ones that are their own mirror image put on the plane."""
    vertices = np.array(vertices, dtype=np.float64)
    index = np.arange(len(twin))
    paired = twin >= 0
    own = paired & (twin == index)
    vertices[own] = plane.project(vertices[own])
    image = vertices[np.where(paired, twin, index)]
    kept = paired & ~own & (side * plane.distance(vertices) > side * plane.distance(image))
    vertices[twin[kept]] = plane.reflect(vertices[kept])
    return vertices


