"""A cross field in, a quad mesh out, with the transverse holonomy of accepted loop families held at zero.

1. cut the surface to a disk and comb the field (`seamless.CutMesh`), and find
   its ring classes (loop families, `rings.discover`) on the continuous seamless
   map (`seamless.SeamlessMap`);
2. solve AutoRemesher's MIQ-style parameterization (`cpp/ring_parameterizer`),
   imposing zero transverse holonomy T(gamma) on the loops that also pass the
   driver's own frame and continuous-drift checks. These equalities survive
   integer rounding; the period along the loop remains free;
3. extract the quads with libQEx (`cpp/qex_extract`). AutoRemesher's own
   extractor treats every boundary as a hole to fill, capping the surface's
   openings and leaving extra irregular vertices round them, so it is only the
   fallback when libQEx fails (`_own_extraction`, which drops the caps).

A constraint supports closed grid lines in the corresponding regular band;
extraction and density determine which loops appear in the output. It does not
force the exact traced curve to become an output edge loop.

The grid density follows the field's conformal scale (`seamless.conformal_scale`,
`grid_density`): a grid whose lines follow a cross field with square cells is
conformal, and the log of its scale is fixed by the field's own turning.
"""
from __future__ import annotations

import collections
import ctypes
import io
import json
import os
import resource
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field as dataclass_field
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from lcqremesh.mesh import metrics as meshreport
from lcqremesh.mesh import topology as quadtopo
from lcqremesh.param import seamless
from lcqremesh import symmetry
from lcqremesh.loops import rings as ringlib

BUILD = Path(os.environ.get("LCQREMESH_BUILD", Path(__file__).resolve().parents[2] / "cpp" / "build"))
QEX = BUILD / "qex_extract"
PARAMETERIZER = BUILD / "ring_parameterizer"
# Each driver run gets this much memory and time: on a folded map libQEx can run
# for a long time and grow without bound, and a worker killed for its memory would
# leave its pool waiting for good. QEx takes under a second on a sound map; one it
# has not finished in a minute is folded past saving.
DRIVER_MEMORY = 4 << 30
DRIVER_SECONDS = 60
PR_SET_PDEATHSIG = 1
# The parameterization holds edges creased past HARD_EDGE_DEGREES to grid lines where they run
# within 10 degrees of a field axis (AutoRemesher's hard edges), but not chains of
# them shorter than MIN_CREASE h: below the grid's resolution, they are held in
# pieces, each to a grid line of its own, and the parameterization folds between
# them -- as along a feature line that decimation left in pieces a quad long.
HARD_EDGE_DEGREES = 90.0
MIN_CREASE = 2.0


def _driver(command):
    """Run a C++ driver under DRIVER_MEMORY and DRIVER_SECONDS; raises if it fails.

    The driver dies with its caller. The timeout is the caller's to enforce, and a
    pool that terminates a worker would otherwise leave the worker's driver
    running -- on a folded map, possibly for good, at a full core.
    """
    caller = os.getpid()

    def limit():
        resource.setrlimit(resource.RLIMIT_AS, (DRIVER_MEMORY, DRIVER_MEMORY))
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != caller:          # the caller died before the line above
            os._exit(1)

    return subprocess.run([str(part) for part in command], check=True, capture_output=True, text=True,
                          timeout=DRIVER_SECONDS, preexec_fn=limit)


def drop_repeated_faces(triangles):
    """The triangles with every repeat of a face -- the same three vertices, either way round -- dropped,
    and the index of each one kept. A face given twice puts four faces on each of its edges, and the
    field and the maps take no edge with more than two."""
    triangles = np.asarray(triangles, dtype=np.int64)
    _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    kept = np.sort(first)
    return triangles[kept], kept


def drop_flaps(triangles):
    """The triangles less every flap -- a face on an edge three or more faces share whose two other
    edges no other face has, a stray face hanging off the surface -- and the index of each one kept."""
    kept = np.arange(len(triangles))
    while True:
        current = triangles[kept]
        sides = np.sort(np.stack([current[:, [0, 1]], current[:, [1, 2]], current[:, [2, 0]]], axis=1), axis=2)
        _, inverse, counts = np.unique(sides.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True)
        faces_on = counts[inverse.reshape(-1)].reshape(-1, 3)
        flap = (faces_on > 2).any(axis=1) & ((faces_on == 1).sum(axis=1) == 2)
        if not flap.any():
            return current, kept
        kept = kept[~flap]


def crowded_edges(triangles):
    """How many edges three or more of the triangles share."""
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    return int((np.unique(edges, axis=0, return_counts=True)[1] > 2).sum())


def drop_crowding_faces(vertices, triangles, piece=0.01):
    """The triangles less the extra faces on every edge three or more of them share, and the index of each one
    kept. Of an edge's faces, the two that continue each other best stay -- running the edge opposite ways (one
    consistently oriented surface) and, among such pairs, with the normals that agree most -- and the rest go.
    Simplified inputs leave such edges where a pinhole is pinched shut, a sliver folded onto its rim, and where
    two sheets meet along one edge; either way what goes is a fraction of a quad, which the quads cover
    regardless. The pieces of a few
    faces that held on only there -- under `piece` of the faces, cut off from the surface by the drop -- go too:
    the maps are solved on one connected surface."""
    kept = np.arange(len(triangles))
    while True:
        current = triangles[kept]
        sides = np.stack([current[:, [0, 1]], current[:, [1, 2]], current[:, [2, 0]]], axis=1)
        _, edge_of, counts = np.unique(np.sort(sides, axis=2).reshape(-1, 2), axis=0, return_inverse=True,
                                       return_counts=True)
        edge_of = edge_of.reshape(-1)
        crowded = np.flatnonzero(counts > 2)
        if not len(crowded):
            order = np.argsort(edge_of, kind="stable")   # every edge has two faces at most now: pair them up
            shared = np.flatnonzero(edge_of[order[1:]] == edge_of[order[:-1]])
            a, b = order[shared] // 3, order[shared + 1] // 3
            adjacency = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(current), len(current)))
            _, piece_of = connected_components(adjacency, directed=False)
            sizes = np.bincount(piece_of)
            whole = sizes[piece_of] >= piece * len(current)
            return current[whole], kept[whole]
        corners = vertices[current]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        forward = (sides[..., 0] < sides[..., 1]).reshape(-1)   # which way each face runs along each of its edges
        drop = np.zeros(len(current), dtype=bool)
        for edge in crowded:
            on = np.flatnonzero(edge_of == edge)
            faces = on // 3
            pair = max(((i, j) for i in range(len(on)) for j in range(i + 1, len(on))),
                       key=lambda p: (forward[on[p[0]]] != forward[on[p[1]]], normals[faces[p[0]]] @ normals[faces[p[1]]]))
            drop[np.delete(faces, pair)] = True
        kept = kept[~drop]


def orient_consistently(triangles):
    """The triangles with every face turned to agree with the faces around it, and how many were turned. Each
    piece is walked from its first face, a neighbour running a shared edge the same way being turned; where
    most of a piece came out turned, the rest is turned instead, so the bulk keeps its winding. A consistently
    wound mesh comes back as it is. (On a patch wound backwards, a walk along the boundary loses its way.)"""
    sides = np.stack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=1).reshape(-1, 2)
    _, edge_of = np.unique(np.sort(sides, axis=1), axis=0, return_inverse=True)
    edge_of = edge_of.reshape(-1)
    order = np.argsort(edge_of, kind="stable")
    shared = np.flatnonzero(edge_of[order[1:]] == edge_of[order[:-1]])
    first, second = order[shared], order[shared + 1]
    same = (sides[first] == sides[second]).all(axis=1)   # both faces run the edge the same way: one must turn
    neighbours = collections.defaultdict(list)
    for f, g, turn in zip(first // 3, second // 3, same):
        neighbours[int(f)].append((int(g), int(turn)))
        neighbours[int(g)].append((int(f), int(turn)))
    turned = np.full(len(triangles), -1)
    for seed in range(len(triangles)):
        if turned[seed] >= 0:
            continue
        turned[seed], piece, queue = 0, [seed], [seed]
        while queue:
            f = queue.pop()
            for g, turn in neighbours[f]:
                if turned[g] < 0:
                    turned[g] = turned[f] ^ turn
                    piece.append(g)
                    queue.append(g)
        if 2 * turned[piece].sum() > len(piece):
            turned[piece] ^= 1
    flip = turned == 1
    oriented = triangles.copy()
    oriented[flip] = oriented[flip][:, ::-1]
    return oriented, int(flip.sum())


def split_bowties(triangles):
    """Triangles with every non-manifold vertex split into one copy per fan; also returns,
    for each new vertex, the vertex it copies.

    Two fans of triangles touching at a single vertex make OpenMesh refuse a
    triangle (libQEx's input) and give the cut and the maps a vertex that is not a
    disk. Faces keep their order, so a per-face field stays valid.
    """
    triangles = np.array(triangles, dtype=np.int64)
    count = int(triangles.max()) + 1
    fans = collections.defaultdict(list)
    for f, triangle in enumerate(triangles):
        for k in range(3):
            fans[int(triangle[k])].append((f, k))
    origin = list(range(count))
    for v, corners in fans.items():
        parent = {f: f for f, _ in corners}

        def find(f):
            while parent[f] != f:
                parent[f] = parent[parent[f]]
                f = parent[f]
            return f

        through = collections.defaultdict(list)
        for f, _ in corners:
            for w in triangles[f]:
                if w != v:
                    through[int(w)].append(f)
        for faces in through.values():
            for a, b in zip(faces, faces[1:]):
                parent[find(a)] = find(b)
        groups = sorted({find(f) for f, _ in corners})
        for group in groups[1:]:
            copy = len(origin)
            origin.append(v)
            for f, k in corners:
                if find(f) == group:
                    triangles[f, k] = copy
    return triangles, np.array(origin, dtype=np.int64)


def grid_density(field, h, floor=None, sign=-1.0, spread=8.0):
    """Relative grid density per face from the field's conformal scale, within `spread` of its median.

    With many singularities the conformal scale can run off by orders of
    magnitude, and the parameterization folds. So it is clamped at `spread` times
    either way of its median and renormalised to the same quad count.

    The conformal scale knows nothing of the shape, though: it can ask for quads
    longer than a thin part such as a leg is thick, which then gets no quads at
    all, or leave an ear to quads that cut its rim. `floor`, per face, is a least
    density, raised by `candidates.cover` only where a remesh lost or flattened
    the surface (raised everywhere, it costs meshes that lost nothing some of
    their loops' variety); the result keeps the quad count without the floor.
    """
    cached = getattr(field, "_grid_density", None)
    if (cached is None or cached[0] != (sign, spread)
            or not np.array_equal(cached[1], field.theta)):
        phi = seamless.conformal_scale(field, sign=sign)
        density = np.exp(phi[field.faces].mean(axis=1))
        points = field.vertices[field.faces]
        area = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
        centre = np.median(density)
        clamped = np.clip(density, centre / spread, centre * spread)
        if not np.array_equal(clamped, density):
            clamped *= np.sqrt(np.sum(area * density ** 2) / np.sum(area * clamped ** 2))
        field._grid_density = ((sign, spread), field.theta.copy(), clamped)
    else:
        clamped = cached[2]
    if floor is None or not np.any(floor):
        return clamped.copy()  # callers may change their requested density
    # The same quad count still: raised where parts were lost, the density is lower
    # everywhere else. Left at the floor's count, the quads can come to twice the target.
    raised = np.maximum(clamped, floor)
    points = field.vertices[field.faces]
    area = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    return raised * np.sqrt(np.sum(area * clamped ** 2) / np.sum(area * raised ** 2))


def feature_density(field, h, passes=8):
    """Relative density that puts one quad round a unit of the surface's turning, per face.

    A part of radius r needs quads no longer than 2 pi r / n to have n round it,
    and 1/r is the rate at which the surface normal turns: the largest turn per
    unit length over each vertex's edges (AutoRemesher's estimate), smoothed over
    `passes` rings. Times n, the least density with n quads round every part.

    The turn at a crease counts too. Left out, flat creased parts no longer come
    out as slivers at the finest density, but much more of the surface is lost.
    """
    V, T = field.vertices, field.faces
    points = V[T]
    doubled = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals = np.zeros_like(V)
    np.add.at(normals, T.reshape(-1), np.repeat(doubled, 3, axis=0))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    edges = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    length = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
    turn = np.arccos(np.clip(np.einsum("ij,ij->i", normals[edges[:, 0]], normals[edges[:, 1]]), -1.0, 1.0))
    bend = np.where(length > 1e-12, turn / np.maximum(length, 1e-12), 0.0)
    curvature = np.zeros(len(V))
    np.maximum.at(curvature, edges[:, 0], bend)
    np.maximum.at(curvature, edges[:, 1], bend)
    both = np.concatenate([edges, edges[:, ::-1]])
    adjacency = sp.coo_matrix((np.ones(len(both)), (both[:, 0], both[:, 1])), shape=(len(V),) * 2).tocsr()
    degree = np.maximum(np.asarray(adjacency.sum(1)).ravel(), 1)
    for _ in range(passes):
        curvature = 0.5 * curvature + 0.5 * (adjacency @ curvature) / degree
    return h * curvature[T].mean(axis=1) / (2 * np.pi)


def gaps(vertices, triangles, quad_vertices, quads):
    """Per input face, the distance from its centre to the quads (inf when there are none)."""
    from trimesh import Trimesh
    from lcqremesh.mesh.proximity import surface_query
    if not len(quads):
        return np.full(len(triangles), np.inf)
    mesh = Trimesh(quad_vertices, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]), process=False)
    query = surface_query(mesh)
    # In chunks: against a coarse remesh, trimesh pairs every point with hundreds of
    # triangles, and one query of all the points can take many GB of memory.
    centres = vertices[triangles].mean(axis=1)
    return np.concatenate([query.on_surface(centres[i:i + 2000])[1] for i in range(0, len(centres), 2000)])


def lost_faces(vertices, triangles, quad_vertices, quads, h, distance=0.75):
    """Input faces farther than `distance` h from the quads: the parts a remesh lost."""
    return gaps(vertices, triangles, quad_vertices, quads) > distance * h


def grow(faces, adjacent, rings):
    """The faces marked in `faces` and those within `rings` steps of them across edges."""
    faces = np.asarray(faces, dtype=bool).copy()
    for _ in range(rings):
        neighbours = adjacent[faces].reshape(-1)
        faces[neighbours[neighbours >= 0]] = True
    return faces


def uncovered_area(vertices, triangles, quad_vertices, quads, h):
    """Share of the input's area that the quads lost (`lost_faces`)."""
    points = vertices[triangles]
    area = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    return float(area[lost_faces(vertices, triangles, quad_vertices, quads, h)].sum() / area.sum())


@dataclass
class Remesh:
    vertices: np.ndarray
    quads: np.ndarray
    stats: dict
    rings: list = dataclass_field(default_factory=list)
    params: object = None          # the final map: `.uv`, per triangle corner
    cut: object = None
    twin: np.ndarray = None        # with `remesh`'s `mirror`: each vertex's mirror image


def extract(vertices, triangles, uv, limit=None, mesh_text=None, mirror=None, h=None):
    """Quads of an integer-grid map by libQEx; returns (vertices, quads, gaps left, gaps filled, each
    vertex's mirror image -- None without `mirror`).

    An output of more than `limit` quads (judged by its file's size) raises OverflowError unread: a folded
    map QEx takes for sound can give it tens of millions of quads, too many to read.

    `uv` is (faces, 3, 2), the map at each triangle's corners in its own chart.
    Only QEx's quads are kept, and of those only a manifold set (`_manifold`). A hole of them whose corners mostly lie on the
    input's boundary is one of the surface's own openings and stays open. Any
    other is a gap where a folded stretch of the map gave QEx no quads -- a
    small polygon near a singularity, a rolled edge thinner than its quads --
    and is filled with quads (`_fill`). An odd gap, or one that cannot
    be split without repeating an edge, stays open and is counted. With `mirror`
    (a `symmetry.Whole` the map is its own mirror image on), the quads are made so
    too (`_mirrored`); `h` is the edge length.
    """
    if not QEX.exists():
        raise FileNotFoundError(f"{QEX}: build it with cpp/build.sh")
    # The solve holds integers to ~1e-14, and QEx's exact predicates see a rim at
    # v = 0.99999999999999 as lying beside its grid line: a boundary can lose its
    # last row of quads that way on one side of the cut and keep it on the other.
    uv = np.asarray(uv, dtype=np.float64)
    nearest = np.rint(uv)
    uv = np.where(np.abs(uv - nearest) < 1e-7, nearest, uv)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        if mesh_text is None:
            quadtopo.write_obj(folder / "mesh.obj", vertices, triangles)
        else:
            (folder / "mesh.obj").write_text(mesh_text)
        np.savetxt(folder / "uv.txt", uv.reshape(len(triangles), 6), fmt="%.12f")
        _driver([QEX, folder / "mesh.obj", folder / "uv.txt", folder / "quads.obj"])
        # About 30 bytes a vertex line and 30 a face line, and a vertex per quad.
        if limit is not None and (folder / "quads.obj").stat().st_size > 60 * limit + 10_000:
            raise OverflowError(f"libQEx wrote {(folder / 'quads.obj').stat().st_size} bytes for ~{limit:.0f} quads")
        points, faces = quadtopo.read_polygons(str(folder / "quads.obj"))
    points = np.asarray(points, dtype=np.float64)
    quads, _ = _manifold([list(map(int, f)) for f in faces if len(f) == 4])
    if mirror is not None:
        return _mirrored(vertices, triangles, points, quads, mirror, h)
    quads, left, filled = _filled(vertices, triangles, points, quads)
    quads, _ = _manifold(quads)
    return points, np.array(quads, dtype=np.int64).reshape(-1, 4), left, filled, None


def _filled(vertices, triangles, points, quads, twin=None):
    """`quads` with their gaps filled (`extract`), and how many were left and filled. With `twin` (each
    point's mirror image), a gap that is its own mirror image is filled with quads that are too
    (`_fill_mirrored`), and one that has another for its image is filled as any gap is and the image
    with the patch's mirror image."""
    quads = [list(map(int, q)) for q in quads]
    on_rim = _on_boundary(vertices, triangles, points)
    edges = {tuple(sorted((q[k], q[(k + 1) % 4]))) for q in quads for k in range(4)}
    holes = _holes(quads)
    by_corners = {} if twin is None else {frozenset(hole): i for i, hole in enumerate(holes)}
    done, filled, left = set(), 0, 0
    for i, hole in enumerate(holes):
        if i in done or on_rim[hole].mean() >= 0.75:
            continue
        done.add(i)
        image = None if twin is None else by_corners.get(frozenset(int(twin[v]) for v in hole))
        if image == i:
            patch = _fill_mirrored(hole, twin, edges, points)
        else:
            patch = _fill(hole, edges, points)
            if patch is not None and image is not None:
                patch = patch + [[int(twin[v]) for v in reversed(q)] for q in patch]
                done.add(image)
        if patch is None:
            left += 1
            continue
        quads.extend(patch)
        edges.update(tuple(sorted((q[k], q[(k + 1) % 4]))) for q in patch for k in range(4))
        filled += 1
    return quads, left, filled


def _fill(hole, edges, points):
    """Quads filling an even hole, split again and again along its shortest diagonal that leaves two
    even holes and is no existing edge (that would repeat a half-edge); None when the hole is odd or
    cannot be split so.

    A long gap -- QEx's, where a rolled edge was thinner than its quads -- gets a
    ladder of quads across it; fanned from one corner instead, as AutoRemesher
    fills its holes, it gets needles meeting at that corner and the corner a very
    high valence.
    """
    n = len(hole)
    if n % 2 or n < 4:
        return None
    hole = [int(v) for v in hole]
    lengths = np.linalg.norm(points[hole][:, None] - points[hole][None], axis=2)

    def split(ring, taken):
        if len(ring) == 4:
            return [[hole[i] for i in ring]]
        m, best = len(ring), None
        for a in range(m):
            for b in range(a + 3, min(m, a + m - 2), 2):
                i, j = ring[a], ring[b]
                if tuple(sorted((hole[i], hole[j]))) in taken:
                    continue
                if best is None or lengths[i, j] < best[0]:
                    best = (lengths[i, j], a, b)
        if best is None:
            return None
        _, a, b = best
        taken = taken | {tuple(sorted((hole[ring[a]], hole[ring[b]])))}
        first = split(ring[a:b + 1], taken)
        if first is None:
            return None
        taken = taken | {tuple(sorted((q[k], q[(k + 1) % 4]))) for q in first for k in range(4)}
        second = split(ring[b:] + ring[:a + 1], taken)
        return None if second is None else first + second

    return split(list(range(n)), set(edges))


def _mirrored(vertices, triangles, points, quads, mirror, h):
    """libQEx's quads (`extract`'s) on a `symmetry.Whole`, made their own mirror image: (points, quads, gaps
    left, gaps filled, each point's mirror image). The map is its own mirror image, and so are QEx's quads
    but in folds, where it builds them a little differently on the two sides. So the quads of the side
    the field came from are kept and mirrored onto the other; a quad across the plane keeps its corners
    there as the images of their mirror images on the first side (`symmetry.twins`). (Keeping, from both
    sides, only the quads with an exact mirror image would drop every fold's lopsided quads and refill
    their gaps, with many more irregular vertices.) A gap left
    is filled alike on both sides (`_filled`), and where the surface puts a cone of +2 on the plane -- a
    spike's tip -- its two quads become one across the plane (`symmetry.merge_doublets`)."""
    plane, side = mirror.plane, mirror.half.side
    offset = side * plane.distance(points) / h
    on, here = np.abs(offset) <= 1e-6, offset > 1e-6
    n, kept_points = len(points), np.flatnonzero(here)
    image = np.full(n, -1, dtype=np.int64)
    image[on] = np.flatnonzero(on)
    image[kept_points] = n + np.arange(len(kept_points))
    points = np.array(points, dtype=np.float64)
    points[on] = plane.project(points[on])
    points = np.concatenate([points, plane.reflect(points[kept_points])])
    twin = np.concatenate([image, kept_points])
    found = symmetry.twins(points[:n], quads, plane, h)
    across = np.full(n, -1, dtype=np.int64)          # a corner on the other side, as its mirror image's image
    other = np.flatnonzero(~on & ~here & (found >= 0))
    other = other[here[found[other]]]
    across[other] = image[found[other]]
    across[here | on] = np.flatnonzero(here | on)
    halfside = []
    for q in quads:
        if not here[q].any() and not on[q].all():
            continue
        q = [int(across[v]) for v in q]
        if min(q) >= 0:
            halfside.append(q)
    both = {tuple(sorted(q)): q for q in halfside + [[int(twin[v]) for v in reversed(q)] for q in halfside]}
    quads, _ = _manifold(list(both.values()), twin)
    quads, left, filled = _filled(vertices, triangles, points, quads, twin)
    quads, _ = _manifold(quads, twin)
    on_plane = set(np.flatnonzero(twin == np.arange(len(twin))).tolist())
    quads = symmetry.merge_doublets(np.array(quads, dtype=np.int64).reshape(-1, 4), on_plane)
    used = np.flatnonzero(twin >= 0)                 # the other side's own points go
    renumber = np.full(len(twin), -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    return points[used], renumber[quads], left, filled, renumber[twin[used]]


def _fill_mirrored(hole, twin, edges, points):
    """Quads filling a hole that is its own mirror image (`twin`, per vertex), their own mirror image
    too; None when the hole is not, or there are none.

    Such a hole meets the plane at two vertices, 0 and k, half its length apart. With k odd it is
    split along the plane between them into two mirror images of an even polygon, the first filled
    as any gap is (`_fill`) and mirrored; with k even a quad across the plane, from 0 to k and two
    vertices j and -j either side, j odd, leaves two even polygons on each side."""
    n = len(hole)
    fixed = [i for i, v in enumerate(hole) if twin[v] == v]
    if n % 2 or len(fixed) != 2 or fixed[1] - fixed[0] != n // 2:
        return None
    hole = [int(v) for v in hole[fixed[0]:] + hole[:fixed[0]]]
    if any(twin[hole[i]] != hole[-i] for i in range(1, n)):
        return None
    k = n // 2
    image = lambda patch: [[int(twin[v]) for v in reversed(q)] for q in patch]  # noqa: E731
    key = lambda a, b: (min(a, b), max(a, b))  # noqa: E731

    def filled(polygon, taken):
        if len(polygon) == 2:
            return []
        if len(polygon) > 2 and key(polygon[0], polygon[-1]) in edges:
            return None              # its closing side would repeat an edge
        return _fill(polygon, taken, points)

    if k % 2:
        first = filled(hole[:k + 1], edges)
        return None if first is None else first + image(first)
    for j in sorted(range(1, k, 2), key=lambda j: abs(2 * j - k)):
        diamond = [hole[0], hole[j], hole[k], hole[n - j]]
        taken = edges | {key(diamond[i], diamond[(i + 1) % 4]) for i in range(4)}
        first, second = filled(hole[:j + 1], taken), filled(hole[j:k + 1], taken)
        if first is not None and second is not None:
            return [diamond] + first + second + image(first + second)
    return None


def _own_extraction(field, h, own):
    """AutoRemesher's extraction as a manifold quad mesh, less the caps it puts over the surface's
    openings -- quads whose every corner lies within half an edge of the input's boundary."""
    if isinstance(own, _DeferredExtraction):
        own = own.load()
        if own is None:
            return None
    points = np.asarray(own[0], dtype=np.float64)
    quads, _ = _manifold([list(map(int, f)) for f in own[1] if len(f) == 4])
    near_rim = _on_boundary(field.vertices, field.faces, points, tolerance=0.5 * h)
    quads = [q for q in quads if not near_rim[q].all()]
    quads, _ = _manifold(quads)
    return points, np.array(quads, dtype=np.int64).reshape(-1, 4), 0, 0


def _mesh_text(field):
    # A TriangleField's geometry stays fixed; changing its theta only changes
    # the directions. Newly repaired fields get their own geometry cache.
    if not hasattr(field, "_obj_text"):
        field._obj_text = quadtopo.obj_text(field.vertices, field.faces)
    return field._obj_text


@dataclass
class _DeferredExtraction:
    """The parameterization's exact output, kept as text so that AutoRemesher's own extraction
    (`--extract-only`) runs only if libQEx fails. `load` returns its polygons, or None past `limit` faces."""
    mesh: str
    uv: str
    singular: str
    limit: float

    def load(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, value in (("mesh.obj", self.mesh), ("uv.txt", self.uv), ("singular.txt", self.singular)):
                (folder / name).write_text(value)
            run = _driver([PARAMETERIZER, "--extract-only", folder / "mesh.obj", folder / "uv.txt", folder / "singular.txt", folder])
            summary = json.loads(run.stdout.strip().splitlines()[-1])
            if summary["faces"] > self.limit:
                return None
            return quadtopo.read_polygons(str(folder / "quads.obj"))


def _manifold(quads, twin=None):
    """The quads with those that break manifoldness removed; returns (quads, removed).

    A strongly folded map gives QEx overlapping quads: a half-edge used twice, an
    edge shared by three quads, two fans of quads at one vertex. All quads on such
    an edge go, and all fans but the largest at such a vertex, until none is left
    -- AutoRemesher's extractor does the same -- and the gaps are filled after.

    With `twin` (each vertex's mirror image: a mesh that is its own), the mirror
    image of every quad that goes goes too. Two fans at a vertex on the plane are
    each other's mirror image, and which of two fans the same size is kept is a
    matter of their order alone.
    """
    quads = [q for q in quads if len(set(q)) == 4]
    removed = 0
    while True:
        directed = collections.Counter((q[k], q[(k + 1) % 4]) for q in quads for k in range(4))
        undirected = collections.Counter(tuple(sorted(e)) for e in directed.elements())
        bad = {i for i, q in enumerate(quads) for k in range(4)
               if directed[(q[k], q[(k + 1) % 4])] > 1 or undirected[tuple(sorted((q[k], q[(k + 1) % 4])))] > 2}
        if not bad:
            bad = _extra_fans(quads)
        if bad and twin is not None:
            images = {tuple(sorted(int(twin[v]) for v in quads[i])) for i in bad}
            bad |= {i for i, q in enumerate(quads) if tuple(sorted(q)) in images}
        if not bad:
            return quads, removed
        removed += len(bad)
        quads = [q for i, q in enumerate(quads) if i not in bad]


def _extra_fans(quads):
    """Quads in every fan but the largest at vertices where several fans meet."""
    around = collections.defaultdict(list)
    for i, q in enumerate(quads):
        for v in q:
            around[v].append(i)
    extra = set()
    for v, incident in around.items():
        parent = {i: i for i in incident}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        through = collections.defaultdict(list)
        for i in incident:
            q = quads[i]
            k = q.index(v)
            for w in (q[(k + 1) % 4], q[(k + 3) % 4]):
                through[w].append(i)
        for group in through.values():
            for a, b in zip(group, group[1:]):
                parent[find(a)] = find(b)
        fans = collections.defaultdict(list)
        for i in incident:
            fans[find(i)].append(i)
        if len(fans) > 1:
            for fan in sorted(fans.values(), key=len)[:-1]:
                extra.update(fan)
    return extra


def _holes(quads):
    """Boundary loops of a quad mesh, each ordered as a face filling it would be."""
    edges = {(q[k], q[(k + 1) % 4]) for q in quads for k in range(4)}
    following = {}
    for a, b in edges:
        if (b, a) not in edges:
            following.setdefault(b, []).append(a)
    loops, used = [], set()
    for start in following:
        if start in used or len(following[start]) != 1:
            continue
        loop, v = [], start
        while v not in used and len(following.get(v, [])) == 1:
            used.add(v)
            loop.append(v)
            v = following[v][0]
        if v == start:
            loops.append(loop)
    return loops


def _on_boundary(vertices, triangles, points, tolerance=1e-6):
    """Which `points` lie on the input's boundary edges."""
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    rim = unique[counts == 1]
    if not len(rim):
        return np.zeros(len(points), dtype=bool)
    a, b = vertices[rim[:, 0]], vertices[rim[:, 1]]
    from scipy.spatial import cKDTree
    reach = float(np.linalg.norm(b - a, axis=1).max())
    tree = cKDTree((a + b) / 2)
    found = np.zeros(len(points), dtype=bool)
    for i, candidates in enumerate(tree.query_ball_point(points, reach + tolerance)):
        if candidates:
            ab = b[candidates] - a[candidates]
            t = np.clip(np.einsum("ij,ij->i", points[i] - a[candidates], ab) / np.einsum("ij,ij->i", ab, ab), 0, 1)
            found[i] = np.min(np.linalg.norm(a[candidates] + t[:, None] * ab - points[i], axis=1)) < tolerance
    return found


def parameterize(field, h, scale, rings, ring_options, mirror=None):
    """AutoRemesher's MIQ-style parameterization of `field` with the transverse holonomy of `rings` held at zero.

    Returns the map at each triangle's corners (faces, 3, 2), the driver's summary,
    and AutoRemesher's fallback extraction, deferred until libQEx fails
    (`_DeferredExtraction`).

    Each ring goes in as its dual cycle and the field line's heading there, with
    the limit on its holonomy past which the driver leaves it free, as `discover`
    computes it from `ring_options`. The quad edge is `h / scale` on each face.
    With `mirror` (a `symmetry.Whole`: `field` is on it and its own mirror image),
    so is the map.
    """
    if not PARAMETERIZER.exists():
        raise FileNotFoundError(f"{PARAMETERIZER}: build it with cpp/build.sh")
    options = ring_options or {}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "mesh.obj").write_text(_mesh_text(field))
        cached = getattr(field, "_rosy_text", None)
        if cached is None or not np.array_equal(cached[0], field.theta):
            text = io.StringIO()
            np.savetxt(text, field.u, fmt="%.12g", header=f"{len(field.faces)}\n4", comments="")
            field._rosy_text = (field.theta.copy(), text.getvalue())
        (folder / "field.rosy").write_text(field._rosy_text[1])
        np.savetxt(folder / "face_scale.txt", 1.0 / np.asarray(scale), fmt="%.12g")
        lines = [str(len(rings))]
        for ring in rings:
            heading = ring.points[1] - ring.points[0]
            limit = min(options.get("max_holonomy", 4.0),
                        options.get("max_relative_holonomy", 0.08) * ring.length / h) + 0.5
            lines.append(" ".join(map(str, [len(ring.cycle), *ring.cycle, *heading, limit])))
        (folder / "rings.txt").write_text("\n".join(lines) + "\n")
        held = []
        if mirror is not None:
            twin = mirror.face_twin
            lines = [" ".join(map(repr, map(float, mirror.plane.normal)))]
            lines += [f"{twin[f]} {' '.join(map(str, mirror.CORNERS))}" for f in range(len(twin))]
            (folder / "mirror.txt").write_text("\n".join(lines) + "\n")
            held += ["--mirror", folder / "mirror.txt"]
        run = _driver([PARAMETERIZER, folder / "mesh.obj", folder / "field.rosy", repr(h), folder / "face_scale.txt",
                       folder / "rings.txt", folder, "--hard-edges", HARD_EDGE_DEGREES, "--min-crease", MIN_CREASE]
                      + held)
        uv = np.loadtxt(folder / "uv.txt").reshape(len(field.faces), 3, 2)
        summary = json.loads(run.stdout.strip().splitlines()[-1])
        # Not read when it has run away (see `extract`).
        points = field.vertices[field.faces]
        surface = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
        wanted = float(np.sum(np.asarray(scale) ** 2 * surface)) / h ** 2
        own = _DeferredExtraction(_mesh_text(field), (folder / "uv.txt").read_text(),
                                  (folder / "singular.txt").read_text(), 4.0 * wanted)
    return uv, summary, own


def remesh(field, h, *, ring_options=None, floor=None, mirror=None, log=print):
    """Quad remesh of `field` at edge length `h`, with the transverse holonomy of every accepted
    ring class (loop family) held at zero; a `Remesh`, without quads when the map or both
    extractions run away.

    `ring_options` go to `rings.discover`; `floor` is `grid_density`'s. With `mirror` (a
    `symmetry.Whole`) the field is on it and its own mirror image, and so are the
    density, the map and the quads (`Remesh.twin`).
    """
    started = time.time()
    scale = grid_density(field, h, floor)
    if mirror is not None:
        scale = 0.5 * (scale + scale[mirror.face_twin])
    prepared = getattr(field, "_remesh_cut", None)
    if prepared is None or not np.array_equal(prepared[0], field.theta):
        cut = seamless.CutMesh(field, field.singular_vertices())
        field._remesh_cut = (field.theta.copy(), cut)
    else:
        cut = prepared[1]
    grid = getattr(cut, "_continuous_remesh_map", None)
    if grid is None:
        grid = cut._continuous_remesh_map = seamless.SeamlessMap(cut, h, scale=scale)
    else:
        grid.set_density(h, scale)
    grid.solve()
    found = ringlib.discover(field, cut, h, grid.solution.reshape(-1).copy(), log=log,
                             **(ring_options or {}))
    uv, summary, own = parameterize(field, h, scale, [r for r in found if r.accepted], ring_options, mirror)
    corners = uv[:, 1:] - uv[:, :1]
    areas = 0.5 * (corners[:, 0, 0] * corners[:, 1, 1] - corners[:, 0, 1] * corners[:, 1, 0])
    folded = int((areas <= 0).sum())
    stats = {"singularities": len(cut.singular), "ring_classes": len(found),
             "rings_constrained": summary["rings_constrained"], "ring_residual": summary["ring_residual_max"],
             "rounding_converged": summary["converged"], "folded_triangles": folded}
    if mirror is not None:
        stats.update(mirror_turns_set=summary["mirror_turns_set"], mirror_residual=summary["mirror_residual"])
    # The parameterization's area in parameter space is about its quad count. One that has
    # run away -- many times the quads the density asks for -- is not extracted.
    points = field.vertices[field.faces]
    surface = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    wanted = float(np.sum(np.asarray(scale) ** 2 * surface)) / h ** 2
    total = float(np.abs(areas).sum())
    if not np.isfinite(total) or total > 3.0 * wanted:
        stats.update(valid=False, runaway_cover=total, seconds=round(time.time() - started, 1))
        log(f"remesh: parameterization area {total:.0f} quads for ~{wanted:.0f} wanted; not extracted")
        return Remesh(np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64), stats, found, None, cut)
    try:
        built, quads, left, filled, twin = extract(field.vertices, field.faces, uv, limit=4.0 * wanted,
                                                   mesh_text=_mesh_text(field), mirror=mirror, h=h)
        stats["extractor"] = "libqex"
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OverflowError) as error:
        # libQEx gives up on a strongly folded parameterization. Only then run the C++
        # fallback, on the exact 17-digit parameterization and singular-vertex ordering.
        fallback = None if own is None else _own_extraction(field, h, own)
        if fallback is None:
            stats.update(valid=False, runaway_extraction=type(error).__name__, seconds=round(time.time() - started, 1))
            log("remesh: both extractions ran away; not extracted")
            return Remesh(np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64), stats, found, None, cut)
        built, quads, left, filled = fallback
        twin = None
        if mirror is not None:
            built, quads, left, filled, twin = _mirrored(field.vertices, field.faces, built,
                                                         [list(map(int, q)) for q in quads], mirror, h)
        stats.update(extractor="autoremesher", libqex_failure=type(error).__name__)
    try:
        quadtopo.QuadTopology(built, quads)
        manifold = True
    except ValueError as error:
        manifold = False
        stats["not_manifold"] = str(error)
    stats.update(gaps_filled=filled, gaps_left=left, seconds=round(time.time() - started, 1))
    stats["valid"] = bool(manifold and summary["ring_residual_max"] < 1e-6)
    log(f"remesh: {len(quads)} quads, {summary['rings_constrained']} of {len(found)} ring classes constrained, "
        f"valid {stats['valid']} ({stats['seconds']} s)")
    return Remesh(built, quads, stats, found, SimpleNamespace(uv=uv), cut, twin)


def edge_loops(vertices, quads):
    """Closed edge loops (straight chains through valence-4 vertices), their edge share and families."""
    topology = quadtopo.QuadTopology(vertices, quads)
    chains = topology.chains()
    closed = [c for c in chains if c["closed"] and not c["boundary"]]
    on_loops = {e for c in closed for e in c["edges"]}
    interior = [v for v in topology.irregular_vertices() if v not in topology.boundary_vertices]
    labels = loop_families(topology, closed)
    sizes = sorted(collections.Counter(labels).values(), reverse=True)
    return {"closed_loops": len(closed), "loop_edge_fraction": len(on_loops) / max(len(topology.edges), 1),
            "irregular_vertices": len(interior),
            "valences": dict(sorted(collections.Counter(len(topology.outgoing[v]) for v in interior).items())),
            "families": sizes, "loops": closed, "family_of_loop": labels}


def loop_families(topology, loops, reach=3):
    """Group closed edge loops into families of parallel loops; a label per loop.

    Two loops are parallel when every vertex of each lies within `reach` edges of
    the other: neighbours in a stack are one edge apart, and a stack a singularity
    pair breaks for a level or two stays one family.
    """
    neighbours = collections.defaultdict(list)
    for a, b in topology.edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    rings = [set(loop["vertices"]) for loop in loops]
    near = []
    for ring in rings:
        seen, frontier = set(ring), list(ring)
        for _ in range(reach):
            frontier = [w for v in frontier for w in neighbours[v] if w not in seen and not seen.add(w)]
        near.append(seen)
    parent = list(range(len(loops)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(loops)):
        for j in range(i + 1, len(loops)):
            if rings[i] <= near[j] and rings[j] <= near[i]:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(loops))]


def variety(family_sizes, cap=5, beyond=0.1):
    """Closed loops, counting each family's first `cap` in full and further parallels at `beyond`.

    More loops are wanted, but a sixth loop stacked on five says little the five
    did not: scored by the loop count alone, long stacks of parallel loops win
    over loops round more features.
    """
    return float(sum(min(size, cap) + beyond * max(size - cap, 0) for size in family_sizes))


def untangle(vertices, quads, project, reach, rounds=10, settle=None):
    """Move the corners of folded quads towards their neighbours' mean, back on the surface.

    A valid map can still fold a quad in 3D where a singularity's corner is nearly
    straight (as in a cluster of singularities). Each round moves every interior
    vertex of a folded quad to the mean of its neighbours and `project`s it onto
    the input, until none is folded -- but no vertex ends farther than `reach`
    from where it started: unbounded, on a strongly folded mesh the averaging
    drags vertices several edges away and uncovers the surface while unfolding
    few quads. Returns the vertices and
    the number moved. `settle`, when given, puts the vertices right after every
    round: a mirrored mesh's back into each other's mirror image
    (`symmetry.symmetrize`) -- a vertex on the plane, projected, leaves it, and
    over the rounds its neighbours either side followed it apart.
    """
    original = vertices
    vertices = vertices.copy()
    edges = np.unique(np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1),
                      axis=0, return_counts=True)
    boundary = set(edges[0][edges[1] == 1].ravel().tolist())
    neighbours = collections.defaultdict(list)
    for a, b in edges[0]:
        neighbours[a].append(b)
        neighbours[b].append(a)
    moved = set()
    for _ in range(rounds):
        folded = np.flatnonzero(meshreport.scaled_jacobians(vertices, quads) <= 0)
        corners = sorted({int(v) for v in quads[folded].ravel()} - boundary)
        if not corners:
            break
        target = project(np.array([vertices[neighbours[v]].mean(axis=0) for v in corners]))
        offset = target - original[corners]
        distance = np.linalg.norm(offset, axis=1)
        shrink = np.minimum(1.0, reach / np.maximum(distance, 1e-300))
        vertices[corners] = project(original[corners] + shrink[:, None] * offset)
        if settle is not None:
            vertices = settle(vertices)
        moved.update(corners)
    return vertices, len(moved)


def relax(vertices, quads, project, rounds=3, step=0.5, settle=None):
    """Even out the quads without changing them: every round moves each interior vertex `step` of the way to
    its neighbours' mean, within the surface (the move's normal part dropped), and `project`s it onto the
    input -- unless that folds a quad that was not folded, in which case that quad's corners stay where they
    were this round. The map's quads keep its parameterization's distortion: skewed beside a collar, where
    the field turns from the rings to the grid. Relaxing raises the scaled Jacobians a little; the
    connectivity, and so every loop, is the map's. `settle` as `untangle`'s."""
    vertices = vertices.copy()
    edges, counts = np.unique(np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1),
                              axis=0, return_counts=True)
    free = np.ones(len(vertices), dtype=bool)
    free[edges[counts == 1].ravel()] = False
    degree = np.bincount(edges.ravel(), minlength=len(vertices)).astype(float)
    for _ in range(rounds):
        mean = np.zeros_like(vertices)
        np.add.at(mean, edges[:, 0], vertices[edges[:, 1]])
        np.add.at(mean, edges[:, 1], vertices[edges[:, 0]])
        mean /= np.maximum(degree, 1.0)[:, None]
        normals = np.zeros_like(vertices)
        for k in range(4):
            corner, after, before = quads[:, k], quads[:, (k + 1) % 4], quads[:, (k + 3) % 4]
            np.add.at(normals, corner, np.cross(vertices[after] - vertices[corner], vertices[before] - vertices[corner]))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
        move = mean - vertices
        move -= np.sum(move * normals, axis=1, keepdims=True) * normals
        moved = vertices.copy()
        moved[free] = project(vertices[free] + step * move[free])
        if settle is not None:
            moved = settle(moved)
        before = meshreport.scaled_jacobians(vertices, quads) > 0
        folded = before & (meshreport.scaled_jacobians(moved, quads) <= 0)
        while folded.any():
            stay = np.unique(quads[folded].ravel())
            moved[stay] = vertices[stay]
            if settle is not None:
                moved = settle(moved)
            folded = before & (meshreport.scaled_jacobians(moved, quads) <= 0)
        vertices = moved
    return vertices


def quality(vertices, quads, reference_field, nearest_face):
    """Scaled Jacobians and edge-to-field angle against the reference (unrepaired) field."""
    q = meshreport.quality(vertices, quads)
    a = meshreport.field_alignment(vertices, quads, reference_field, nearest_face)
    return {**q, **a}


def rings_round(vertices, triangles, rims, quad_vertices, quads, h, reach=6.0):
    """Per rim (input vertex lists, a hole's or a pocket mouth's): the closed edge loops that run round
    it -- every vertex within `reach` h of the rim, and circling its centre with no gap over 30 degrees,
    in the loop's own plane. (A pocket's mouth is not a flat loop: it can spread as deep as it is wide,
    and in the rim's own flattest plane the rings round it would count as none.)"""
    import potpourri3d as pp3d
    from trimesh import Trimesh
    from lcqremesh.mesh.proximity import surface_query
    if not len(rims) or not len(quads):
        return [0] * len(rims)
    solver = pp3d.MeshHeatMethodDistanceSolver(vertices, triangles)
    _, _, face = surface_query(Trimesh(vertices, triangles, process=False)).on_surface(quad_vertices)
    loops = [list(c["vertices"]) for c in quadtopo.QuadTopology(quad_vertices, quads).chains()
             if c["closed"] and not c["boundary"]]
    planes = [np.linalg.svd(quad_vertices[members] - quad_vertices[members].mean(axis=0))[2] for members in loops]
    counts = []
    for rim in rims:
        distance = solver.compute_distance_multisource(sorted(map(int, rim)))[triangles[face]].mean(axis=1)
        centre = vertices[list(rim)].mean(axis=0)
        count = 0
        for members, axes in zip(loops, planes):
            if distance[members].max() > reach * h:
                continue
            offset = quad_vertices[members] - centre
            angles = np.sort(np.arctan2(offset @ axes[1], offset @ axes[0]))
            count += np.diff(np.concatenate([angles, angles[:1] + 2 * np.pi])).max() < np.radians(30)
        counts.append(int(count))
    return counts
