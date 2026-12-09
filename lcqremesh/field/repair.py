"""Local repairs of the guiding cross field before it is integrated into a grid.

Each edit is confined to where it is needed and measured against the field it
started from:

* **Boundary alignment** (`align_to_boundary`). A hole's rim becomes a boundary
  loop of the quad mesh whatever the field does there, so the field has to run
  along it; a field crossing a rim leaves corners on it and pushes index into the
  interior. Collars of concentric rings round openings (`holes`) and protrusion
  tips (`protrusions`) push the displaced singularities a few grid levels out.
* **Dipole cancellation** (`cancel_dipoles`). A +1 and a -1 closer than a couple
  of grid steps are noise the grid cannot represent, and every such pair inside a
  family of rings costs at least two of them: a dipole's Burgers vector is
  (I - R) (q - p), its separation turned by 45 degrees, so either both ring
  levels it spans are lost or the rings become a helix.
* **Rim clearance** (`clear_rims`): singularities too close to a rim are moved to
  a vertex a little further out.

Index moves along edge paths by changing the period jumps
(`singularities.move_index`); the angles are then refitted by one sparse solve
with the period jumps fixed, free near the edit and held elsewhere.
"""
from __future__ import annotations

import collections

import numpy as np
import scipy.sparse as sp

from lcqremesh.field import singularities as fieldclean
from lcqremesh.mesh.linalg import spd_solve
from lcqremesh.mesh import topology as quadtopo


def refit_angles(field, matching, theta0, weight):
    """Angles for fixed period jumps, pulled toward `theta0` with per-face `weight`.

    Minimises sum_edges (theta_f - theta_g - kappa - pi/2 m)^2 + sum_f w_f (theta_f - theta0_f)^2.
    """
    opposite = field.opposite
    half = np.flatnonzero((opposite >= 0) & (np.arange(len(opposite)) < opposite))
    f = half // 3
    g = field.adjacent.reshape(-1)[half]
    target = field.kappa.reshape(-1)[half] + (np.pi / 2) * matching[half]
    edges, faces = len(half), len(field.faces)
    root = np.sqrt(np.broadcast_to(weight, (faces,)))
    A = sp.csr_matrix((np.concatenate([np.ones(edges), -np.ones(edges), root]),
                       (np.concatenate([np.arange(edges), np.arange(edges), edges + np.arange(faces)]),
                        np.concatenate([f, g, np.arange(faces)]))), shape=(edges + faces, faces))
    b = np.concatenate([target, root * theta0])
    return spd_solve(A.T @ A, A.T @ b)


def align_to_boundary(field, h, near=4.0, far_weight=10.0, near_weight=0.01, rim_weight=1e4, collars=(),
                      local=None, collar_weight=100.0, collar_smoothing=1.0, plates=(), held=None, held_turn=15.0):
    """Angles with the field running along every boundary edge (a power-field solve).

    Rim faces are pulled to their boundary edge, faces within `near` edge lengths
    of a rim are nearly free, and the rest is held to the given field. Working on
    z = exp(4 i theta) leaves the singularities free to move, which they must: the
    index a misaligned rim carried has to go somewhere.

    `collars` gives openings rings before any singularity: pairs of (groups of
    source vertices, levels), or the longer forms `_collar` takes. Within `levels`
    grid levels of its source (`local`, the edge length at each vertex) the field
    runs along the level sets of the distance from it -- from a hole's rim
    (`holes`) or a protrusion's tip (`protrusions`). Each face follows the source nearest in its own
    levels; the level sets crease where two fronts meet, which is where the
    displaced singularities settle. `collar_smoothing` is the heat method's time step
    for the distance, in squared mean edge lengths.

    `plates` (half-edges, `plate_edges`) are held like rims, and `held` faces (faces, angles) like rim
    faces, at those angles, before any collar; given as (faces, angles, nearby, angles there), the
    nearby faces whose collar or given field runs more than `held_turn` degrees off those angles are
    left nearly free, to turn into them (`symmetry.hold`).
    """
    prescribed = _rim_directions(field)
    for half in plate_faces(field, plates, halves=True):
        f, k = half // 3, half % 3
        edge = field.vertices[field.faces[f, (k + 1) % 3]] - field.vertices[field.faces[f, k]]
        prescribed[int(f)] += np.exp(4j * np.arctan2(edge @ field.e2[f], edge @ field.e1[f]))
    rims = np.array(sorted(prescribed), dtype=np.int64)
    if held is not None:
        for f, angle in zip(held[0], held[1]):
            prescribed[int(f)] = np.exp(4j * angle)
    collars = [collar for collar in collars if len(collar[0]) and collar[1] > 0]
    if not prescribed and not collars:
        return field.theta.copy()
    theta = field.theta.copy()
    weights = np.full(len(field.faces), far_weight)
    faces = np.array(sorted(prescribed), dtype=np.int64)
    if len(faces):
        theta[faces] = np.angle([prescribed[f] for f in faces]) / 4.0
    if len(rims):      # held faces free nothing round them; only the faces within `near` h of a rim are freed
        from scipy.spatial import cKDTree
        centres = field.vertices[field.faces].mean(1)
        weights[cKDTree(centres[rims]).query(centres)[0] < near * h] = near_weight
    if collars:
        band, direction, margin = _collar(field, collars, local, collar_smoothing)
        theta[band] = direction
        weights[margin] = near_weight
        weights[band] = collar_weight
    if held is not None:
        theta[np.asarray(held[0], dtype=np.int64)] = held[1]
        if len(held) > 2:
            nearby = np.asarray(held[2], dtype=np.int64)
            off = np.abs((theta[nearby] - held[3] + np.pi / 4) % (np.pi / 2) - np.pi / 4)
            weights[nearby[off > np.radians(held_turn)]] = near_weight
    weights[faces] = rim_weight
    return _power_solve(field, theta, weights)


def plate_edges(field, h, degrees=150.0, min_length=8.0):
    """The edges of thin plates: interior edges folded past `degrees`, in chains at least `min_length`
    h long, one half-edge each. Where a thin plate (a wing membrane, say) ends, its two faces meet at
    an edge like this, and each face needs a grid line along it as it would along a rim, or the quads
    fold over it. (A lower threshold catches jagged creases too, which seed many singularities.)"""
    import scipy.sparse.csgraph as csgraph
    T = field.faces
    opposite = field.opposite
    half = np.flatnonzero((opposite >= 0) & (np.arange(len(opposite)) < opposite))
    turn = np.einsum("ij,ij->i", field.normals[half // 3], field.normals[opposite[half] // 3])
    sharp = half[turn < np.cos(np.radians(degrees))]
    a, b = T[sharp // 3, sharp % 3], T[sharp // 3, (sharp % 3 + 1) % 3]
    graph = sp.coo_matrix((np.ones(len(sharp)), (a, b)), shape=(len(field.vertices),) * 2)
    _, label = csgraph.connected_components(graph, directed=False)
    length = np.bincount(label[a], weights=np.linalg.norm(field.vertices[a] - field.vertices[b], axis=1),
                         minlength=len(field.vertices))
    return sharp[length[label[a]] >= min_length * h]


def plate_faces(field, plates, halves=False):
    """Both half-edges of each plate edge in `plates` (`halves`), or the faces on either side."""
    plates = np.asarray(plates, dtype=np.int64)
    both = np.concatenate([plates, field.opposite[plates]])
    return both if halves else np.unique(both // 3)


def collar_reach(field, rim, local, max_levels, agreement=15.0):
    """Levels out from `rim` over which the field runs round it: level by level (`local`, the edge
    length at each vertex), while the field stays within `agreement` degrees of the distance's level
    sets (area-weighted over the level), and no further -- at least one level. The first level, the
    rim's own row, is not tested: the rim alignment turns it anyway.

    A collar much wider than a small hole (a nostril, an ear canal) rings it like a point, imposing
    rings the field does not have round it; so a collar reaches only as far as the field agrees.
    """
    import potpourri3d as pp3d
    V, T = field.vertices, field.faces
    distance = pp3d.MeshHeatMethodDistanceSolver(V, T).compute_distance_multisource(sorted(map(int, rim)))
    level = distance[T].mean(1) / local[T].mean(1)
    points = V[T]
    gradient = sum(distance[T[:, i]][:, None] * np.cross(field.normals, points[:, (i + 2) % 3] - points[:, (i + 1) % 3])
                   for i in range(3))
    along = np.cross(field.normals, gradient)
    direction = np.arctan2(np.einsum("ij,ij->i", along, field.e2), np.einsum("ij,ij->i", along, field.e1))
    off = np.degrees(np.abs((direction - field.theta + np.pi / 4) % (np.pi / 2) - np.pi / 4))
    area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    reach = 1
    for k in range(2, max_levels + 1):
        ring = (level >= k - 1) & (level < k)
        if not ring.any() or (off[ring] * area[ring]).sum() / area[ring].sum() >= agreement:
            break
        reach = k
    return reach


def _rim_directions(field):
    """Rim face -> the sum of exp(4 i angle) over its boundary edges."""
    V, T = field.vertices, field.faces
    prescribed = collections.defaultdict(complex)
    for h_ in np.flatnonzero(field.opposite < 0):
        f, k = h_ // 3, h_ % 3
        edge = V[T[f, (k + 1) % 3]] - V[T[f, k]]
        prescribed[int(f)] += np.exp(4j * np.arctan2(edge @ field.e2[f], edge @ field.e1[f]))
    return prescribed


def _holes(field):
    """Boundary loops as vertex lists, longest first."""
    T = field.faces
    following = {}
    for h_ in np.flatnonzero(field.opposite < 0):
        f, k = h_ // 3, h_ % 3
        following[int(T[f, k])] = int(T[f, (k + 1) % 3])
    loops, seen = [], set()
    for start in following:
        if start in seen:
            continue
        loop, v = [], start
        while v not in seen:
            seen.add(v)
            loop.append(v)
            v = following[v]
        loops.append(loop)
    return sorted(loops, key=len, reverse=True)


def holes(field, cut_ratio=1.4, cut_share=0.3):
    """Rims of every hole but the opening the model is cut off at, as vertex lists.

    The cut is the longest rim when it is at least `cut_ratio` times as long as every
    other and `cut_share` of the bounding box's diagonal -- a neck, not a feature.
    (Always dropping the longest rim would drop one of two equal eyes.)
    """
    loops = _holes(field)
    if not loops:
        return []
    V = field.vertices
    lengths = [float(np.linalg.norm(V[loop] - V[np.roll(loop, -1)], axis=1).sum()) for loop in loops]
    longest = int(np.argmax(lengths))
    others = [length for i, length in enumerate(lengths) if i != longest]
    cut = (lengths[longest] >= cut_share * float(np.linalg.norm(np.ptp(V, axis=0)))
           and all(lengths[longest] >= cut_ratio * length for length in others))
    return [loop for i, loop in enumerate(loops) if not (cut and i == longest)]


def protrusions(field, h, samples=40, spread=12, max_levels=30, growth=np.pi, min_levels=3, max_share=0.05,
                min_roundness=0.6, seed=0):
    """Tips of the surface's protrusions, and the stretch of levels below each where rings go round it.

    A tip is a local maximum (over `spread` rings of vertices) of the mean geodesic
    distance to `samples` random vertices, above its median. From a tip, the
    distance's level sets every `h` are single closed loops while they stay on the
    protrusion, and on a tube they hardly grow -- on a flat disc they would grow by
    2 pi h a level. The longest run of levels growing by less than `growth` h a
    level, at least `min_levels` long and enclosing at most `max_share` of the
    surface (a skull seen from its crown is a tube too), is returned as (tip, first
    level, last level); a level set that splits, opens on a rim or swallows a hole
    ends the search. Only round protrusions count -- toes, fingers, horns, whose
    loops' second principal extent is at least `min_roundness` of their first:
    ringed like a tube, an ear (0.3 to 0.5) loses the concentric rings artists
    put on its face. Levels are counted in `h`, not in the grid's local edge
    length: the conformal density is what goes wrong on protrusions.
    """
    import potpourri3d as pp3d
    from lcqremesh.loops.level_sets import isolines
    V, T = field.vertices, field.faces
    solver = pp3d.MeshHeatMethodDistanceSolver(V, T)
    rng = np.random.default_rng(seed)
    mean = np.mean([solver.compute_distance(int(v)) for v in rng.choice(len(V), min(samples, len(V)), replace=False)],
                   axis=0)
    edges = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    both = np.concatenate([edges, edges[:, ::-1]])
    adjacency = sp.coo_matrix((np.ones(len(both)), (both[:, 0], both[:, 1])), shape=(len(V),) * 2).tocsr()
    adjacency.data[:] = 1
    highest = mean.copy()
    for _ in range(spread):
        highest = np.maximum(highest, adjacency.multiply(highest[None, :]).max(axis=1).toarray().ravel())
    points = V[T]
    area = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    rim = np.array(sorted({v for hole in _holes(field) for v in hole}), dtype=np.int64)
    found = []
    for tip in np.flatnonzero((mean >= highest) & (mean > np.median(mean))):
        distance = solver.compute_distance(int(tip))
        lengths, roundness = [], []
        for level in range(1, max_levels + 1):
            curves = isolines(V, T, distance, level * h)
            if len(curves) != 1 or not curves[0]["closed"] or (len(rim) and distance[rim].min() < level * h):
                break
            lengths.append(curves[0]["arc_length"])
            extents = np.linalg.svd(curves[0]["points"] - curves[0]["points"].mean(0), compute_uv=False)
            roundness.append(extents[1] / max(extents[0], 1e-300))
        slow = np.diff(lengths) < growth * h
        best, run = None, 0
        for i, flat in enumerate(slow):
            run = run + 1 if flat else 0
            if run and (best is None or run > best[1] - best[0]):
                best = (i + 2 - run, i + 2)
        if best is None or best[1] - best[0] < min_levels:
            continue
        if area[distance[T].mean(1) < best[1] * h].sum() > max_share * area.sum():
            continue
        if np.median(roundness[best[0] - 1:best[1]]) < min_roundness:
            continue
        found.append((int(tip), best[0], best[1]))
    return found


def _collar(field, collars, local, smoothing=1.0):
    """Faces within their source's levels, the direction along the level sets there, and the
    faces of the next three levels (left free) -- each face going by the nearest source in levels.
    A collar given as (sources, levels, start, unit) leaves the faces nearer than `start` levels free
    too, and counts its levels in `unit` instead of the local edge length; one given as (sources,
    levels, start, unit, inside) leaves the `inside` faces (a mask) out altogether, to the field they
    are held to: a collar on one side of its source only."""
    import potpourri3d as pp3d
    V, T = field.vertices, field.faces
    solver = pp3d.MeshHeatMethodDistanceSolver(V, T, t_coef=smoothing)
    points = V[T]
    doubled = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    reach = local[T].mean(1)
    best = np.full(len(T), np.inf)
    width = np.ones(len(T))
    inner = np.zeros(len(T))
    gradient = np.zeros((len(T), 3))
    for sources, levels, *extra in collars:
        start, unit = (list(extra) + [0.0, None])[:2] if len(extra) < 2 else extra[:2]
        distance = solver.compute_distance_multisource(sorted({int(v) for group in sources for v in group}))
        level = distance[T].mean(1) / (levels * (reach if unit is None else unit))
        if len(extra) > 2:
            level[extra[2]] = np.inf
        closer = level < best
        best[closer] = level[closer]
        width[closer] = levels
        # (The heat method can come out a hair below zero at a source: no inner edge there.)
        inner[closer] = start / levels if start > 0 else -np.inf
        gradient[closer] = (sum(distance[T[:, i]][:, None] * np.cross(field.normals, points[:, (i + 2) % 3] - points[:, (i + 1) % 3])
                                for i in range(3)) / doubled[:, None])[closer]
    band = np.flatnonzero((best >= inner) & (best < 1.0) & (np.linalg.norm(gradient, axis=1) > 0.5))
    along = np.cross(field.normals[band], gradient[band])
    direction = np.arctan2(np.einsum("ij,ij->i", along, field.e2[band]), np.einsum("ij,ij->i", along, field.e1[band]))
    margin = np.flatnonzero(((best >= 1.0) & (best < 1.0 + 3.0 / width)) | (best < inner))
    return band, direction, margin


def _power_solve(field, theta, weights):
    """Smoothest field in z = exp(4 i theta), pulled to `theta` face by face with `weights`."""
    T = field.faces
    opposite = field.opposite
    half = np.flatnonzero((opposite >= 0) & (np.arange(len(opposite)) < opposite))
    f = half // 3
    g = field.adjacent.reshape(-1)[half]
    edges = len(half)
    D = sp.csr_matrix((np.concatenate([np.ones(edges), -np.exp(4j * field.kappa.reshape(-1)[half])]),
                       (np.concatenate([np.arange(edges), np.arange(edges)]), np.concatenate([f, g]))),
                      shape=(edges, len(T)))
    W = sp.diags(weights)
    z = spd_solve(D.conj().T @ D + W, W @ np.exp(4j * theta))
    return np.angle(z) / 4.0


def local_edge_length(field, h, scale):
    """Target edge length at each vertex: h over the grid's relative density."""
    V, T = field.vertices, field.faces
    total = np.zeros(len(V))
    count = np.zeros(len(V))
    np.add.at(total, T.reshape(-1), np.repeat(scale, 3))
    np.add.at(count, T.reshape(-1), 1)
    return h / np.maximum(total / np.maximum(count, 1), 1e-9)


def _prescribe(field, targets, regions, held=(), free_weight=0.001, held_weight=10.0, fixed_weight=1e4):
    """Field with singularity set `targets`, refitted only inside `regions` (segments) and never on
    the `held` faces."""
    V, T = field.vertices, field.faces
    original = field.matching()
    wanted = np.zeros(len(V), dtype=np.int64)
    for v, i in targets.items():
        wanted[v] = i
    matching, _ = fieldclean.move_index(field, original, field.index(original) - wanted)
    centres = V[T].mean(1)
    weight = np.full(len(T), held_weight)
    for a, b, radius in regions:
        ab = b - a
        t = np.clip(((centres - a) @ ab) / max(ab @ ab, 1e-30), 0, 1)
        weight[np.linalg.norm(centres - (a + t[:, None] * ab), axis=1) < radius] = free_weight
    weight[np.asarray(held, dtype=np.int64)] = fixed_weight
    theta = refit_angles(field, matching, field.theta, weight)
    return quadtopo.TriangleField(V, T, field.directions(theta))


def cancel_dipoles(field, h, scale, max_units=2.0, reach=4.0, held=(), log=print):
    """Cancel +1/-1 pairs closer than `max_units` local edge lengths, closest first, keeping the
    `held` faces (plate edges) as they are."""
    singular = field.singular_vertices()
    V = field.vertices
    local = local_edge_length(field, h, scale)
    pairs = []
    for a, ia in singular.items():
        if ia <= 0:
            continue
        for b, ib in singular.items():
            if ib >= 0:
                continue
            d = np.linalg.norm(V[a] - V[b]) / (0.5 * (local[a] + local[b]))
            if d < max_units:
                pairs.append((d, a, b))
    used = collections.Counter()
    chosen = []
    for d, a, b in sorted(pairs):
        if used[a] < abs(singular[a]) and used[b] < abs(singular[b]):
            used[a] += 1
            used[b] += 1
            chosen.append((a, b))
    if not chosen:
        return field, []
    targets = dict(singular)
    for a, b in chosen:
        targets[a] -= 1
        targets[b] += 1
    targets = {v: i for v, i in targets.items() if i}
    regions = [(V[a], V[b], reach * 0.5 * (local[a] + local[b]) + 0.5 * np.linalg.norm(V[b] - V[a]))
               for a, b in chosen]
    repaired = _prescribe(field, targets, regions, held)
    got = repaired.singular_vertices()
    missed = sum(got.get(v) != i for v, i in targets.items()) + sum(v not in targets for v in got)
    log(f"field: cancelled {len(chosen)} dipoles closer than {max_units:g} steps, "
        f"{len(singular)} -> {len(got)} singularities" + (f" ({missed} off prescription)" if missed else ""))
    return repaired, chosen


def move_singularity(field, cone, target, h, reach=3.0):
    """Field with `cone`'s index moved to vertex `target`, or None if that fails."""
    singular = field.singular_vertices()
    if cone not in singular or target in singular or not field.interior_vertices()[target]:
        return None
    targets = dict(singular)
    targets[target] = targets.pop(cone)
    V = field.vertices
    moved = _prescribe(field, targets, [(V[cone], V[target], reach * h + 0.5 * np.linalg.norm(V[target] - V[cone]))])
    return moved if moved.singular_vertices() == targets else None


def clear_rims(field, h, rims, clearance=1.0, target=1.5, candidates=6, log=print):
    """`field` with every singularity closer than `clearance` h to a rim (`rims`, vertex lists) moved to a
    vertex `target` to `target` + 0.5 h from the rims, the nearest that takes it. A rim lies on a
    grid line and a singularity on a grid point: one half a quad from the rim rounds onto it or a quad away, and
    whether the quads fold round the opening is left to the luck of the rounding."""
    if not len(rims):
        return field
    from scipy.spatial import cKDTree
    V = field.vertices
    distance = cKDTree(np.concatenate([V[np.asarray(rim)] for rim in rims])).query(V)[0] / h
    interior = field.interior_vertices()
    band = np.flatnonzero((distance >= target) & (distance < target + 0.5) & interior)
    moved, failed = 0, 0
    for cone in sorted(field.singular_vertices()):
        singular = field.singular_vertices()
        if cone not in singular or distance[cone] >= clearance or not interior[cone]:
            continue
        free = band[[int(v) not in singular for v in band]]
        for t in free[np.argsort(np.linalg.norm(V[free] - V[cone], axis=1))][:candidates]:
            changed = move_singularity(field, cone, int(t), h)
            if changed is not None:
                field, moved = changed, moved + 1
                break
        else:
            failed += 1
    if moved or failed:
        log(f"rim clearance: {moved} singularities moved {target}-{target + 0.5} h from the rims, {failed} could not be")
    return field
