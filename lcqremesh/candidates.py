"""The field processed with collars of a few sizes round the openings, each result meshed, and the mesh with the
most varied loops kept.

Which loops survive the rounding of the parameterization depends on how far the processing moves the singularities
from the openings, in a way no measure on the field alone (such as the closed field lines it offers before any
meshing) predicts well. So the field is processed with each of `collar_sizes` (grid levels of rings round every
opening; 0 aligns the field with the rims alone), every result is meshed with its coverage refinement (`cover`) in
a worker process of its own, and among those that keep the surface the one with the most varied loops (`variety`:
closed loops per family, the first few counting in full) is kept. Each (collar size, base) pair is a candidate,
called a "start" in the logs and the report. On a mirror-symmetric input every size is meshed on each half welded
to its mirror image (`Base`, `lcqremesh.symmetry`), its field mirrored after every processing step.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import resource
import time
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from lcqremesh.mesh import metrics as meshreport
from lcqremesh.mesh import topology as quadtopo
from lcqremesh import symmetry
from lcqremesh.field import repair as field_repair
from lcqremesh.param import remesh as remeshing

_STATE = {}
WORKER_MEMORY = 10 << 30


@dataclass
class Base:
    """What a candidate is processed and meshed on: the input, or a half of it welded to its mirror image
    (`whole`, a `symmetry.Whole`), meshed its own mirror image. `reference` is the field as given there,
    `shared` `repair`'s inputs there (`remesher.repair_inputs`; `remesher.mirrored`), `blended` the field
    with the surface's curvature directions where the guiding field is least confident
    (`field.curvature.blend`), which the processing starts from when there is one."""
    reference: quadtopo.TriangleField
    shared: dict
    whole: object = None
    blended: quadtopo.TriangleField = None

    @property
    def mirror(self):
        return self.whole

    @property
    def start(self):
        """The field the processing starts from."""
        return self.reference if self.blended is None else self.blended


def repair(reference, h, options, shared, log=print, mirror=None):
    """The processed field under `options` (the parameters, with this candidate's `hole_collar_levels`): run
    along the rims with collars round the holes and, with `protrusion_collars`, round the tips of the
    protrusions in `shared`, close dipoles cancelled, and the singularities within `rim_clearance` h of a rim
    moved off it (`field.repair.clear_rims`). A hole under `hole_collar_min_perimeter` h round gets a collar
    only as far out as the field runs round it (`shared["reach"]`, `field.repair.collar_reach`). With `mirror`
    (a `symmetry.Whole`: `reference` is on it,
    its own mirror image), the field runs along the plane too (`symmetry.hold`, under `options["symmetry"]`), is
    mirrored again after every repair, and has the poles the surface puts on the plane moved off it
    (`symmetry.split_cones`)."""
    def repaired(collars):
        field, plates, held = reference, shared["plates"], None
        if mirror is not None:
            along, held = symmetry.hold(reference, mirror, h, options["symmetry"]["strip"],
                                        options["symmetry"]["margin"])
            plates = np.concatenate([plates, along]).astype(np.int64)
        if options["align_boundary"] or mirror is not None:
            field = quadtopo.TriangleField(field.vertices, field.faces, field.directions(field_repair.align_to_boundary(
                field, h, near=options["boundary_free_steps"], collars=collars, local=shared["local"],
                collar_smoothing=options["collar_smoothing"], plates=plates, held=held,
                **({} if mirror is None else {"held_turn": options["symmetry"]["turn"]}))))
            field = symmetric(field)
        if options["cancel_dipoles_closer_than"] > 0:
            field, _ = field_repair.cancel_dipoles(field, h, remeshing.grid_density(field, h),
                                                   options["cancel_dipoles_closer_than"],
                                                   held=field_repair.plate_faces(field, plates), log=log)
            field = symmetric(field)
        if options["rim_clearance"] > 0:
            field = symmetric(field_repair.clear_rims(field, h, shared["holes"], options["rim_clearance"], log=log))
        if mirror is not None:
            field = symmetry.split_cones(field, mirror, h, field_repair.plate_faces(field, plates), log=log)
        return field

    def symmetric(field):
        if mirror is None:
            return field
        return quadtopo.TriangleField(field.vertices, field.faces, mirror.symmetric(field.u))

    big = [hole for hole, reach in zip(shared["holes"], shared["reach"]) if reach is None]
    collars = [(big, options["hole_collar_levels"])]
    if options["hole_collar_levels"] > 0:
        collars += [([hole], min(reach, options["hole_collar_levels"]))
                    for hole, reach in zip(shared["holes"], shared["reach"]) if reach is not None]
    if options["protrusion_collars"]:
        collars += [([[tip]], last, first, h) for tip, first, last in shared["protrusions"]]
    return repaired(collars)


def cover(field, h, ring_options, coverage, mirror=None, log=print):
    """Remesh until the quads keep the surface: (remesh, density floor or None, share of the surface lost).

    Where input faces lie more than `distance` h from the quads -- parts thinner than the quads, lost -- the
    floor puts `around` quads round the surface there (more at each try), from the normal's turn rate
    (`remesh.feature_density`), at most `finest` times the nominal density. On the first try, a lost region
    under `plate_area` of the surface within `plate_reach` h of a thin plate's edge (`field.repair.plate_edges`)
    is capped at `plate_finest` times it instead: there the turn is the plate folding over, which a grid line
    along the edge keeps at any density, while a much denser grid breaks the plate's corners into folded
    fragments; a part the nominal density still loses is refined as usual on the next try. Where faces lie
    more than `shape` h off -- a small part such as an ear cut flat by quads too large for it -- the density
    there is raised by the next `boost`, while that region is no more than `shape_area` of the surface. Each
    goes on for as long as more than its tolerance of the surface is off. `mirror` is `remesh.remesh`'s; the
    floor is then raised alike on both sides.

    A denser floor can lose more than it wins back -- the coverage is chaotic in the density -- so when the
    last remesh still loses more than the tolerance, the one that lost least is kept.
    """
    V, T = field.vertices, field.faces
    area = 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    floor, counts, boosts = None, list(coverage["around"]), list(coverage["boost"])
    least, first = None, True
    from scipy.spatial import cKDTree
    plates = field_repair.plate_edges(field, h)
    plated = np.zeros(len(T), dtype=bool)
    if len(plates):
        middles = 0.5 * (V[T[plates // 3, plates % 3]] + V[T[plates // 3, (plates % 3 + 1) % 3]])
        plated = cKDTree(middles).query(V[T].mean(1))[0] < coverage["plate_reach"] * h
    while True:
        result = remeshing.remesh(field, h, ring_options=ring_options, floor=floor,
                                  mirror=mirror, log=lambda m: None)
        gap = remeshing.gaps(V, T, result.vertices, result.quads) / h
        lost = gap > coverage["distance"]
        share = float(area[lost].sum() / area.sum())
        if least is None or share < least[0]:
            least = (share, result, None if floor is None else floor.copy())
        coarse = gap > coverage["shape"]
        if share > coverage["tolerance"] and counts:
            count = counts.pop(0)
            region = remeshing.grow(lost, field.adjacent, coverage["rings"])
            target = np.minimum(remeshing.feature_density(field, h) * count, coverage["finest"])
            if first:          # a corner the nominal density does not keep is refined as usual next time
                corners = _small_parts(lost, plated, field.adjacent, area, coverage["plate_area"])
                capped = remeshing.grow(corners, field.adjacent, coverage["rings"])
                target[capped] = np.minimum(target[capped], coverage["plate_finest"])
                first = False
            what = f"{100 * share:.1f}% of the input lost; {count:g} quads round"
        elif (float(area[coarse].sum() / area.sum()) > coverage["shape_tolerance"] and boosts
              and area[region := remeshing.grow(coarse, field.adjacent, coverage["rings"])].sum()
              <= coverage["shape_area"] * area.sum()):
            boost = boosts.pop(0)
            target = remeshing.grid_density(field, h, floor) * boost
            what = f"{100 * area[coarse].sum() / area.sum():.2f}% of the input cut flat; {boost:g} times as dense on"
        else:
            if share > coverage["tolerance"] and least[0] < share:
                log(f"coverage: {100 * share:.1f}% of the input lost; keeping the remesh that lost {100 * least[0]:.1f}%")
                share, result, floor = least
            # The final pass reuses this remesh if neither the field nor the density changes after selection.
            field._coverage_result = (float(h), dict(ring_options), field.theta.copy(),
                                      None if floor is None else floor.copy(), result)
            return result, floor, share
        floor = np.zeros(len(T)) if floor is None else floor
        floor[region] = np.maximum(floor[region], target[region])
        if mirror is not None:
            floor = np.maximum(floor, floor[mirror.face_twin])
        log(f"coverage: {what} {100 * area[region].sum() / area.sum():.1f}% of it")


def _small_parts(lost, near, adjacent, area, share):
    """Faces of the connected `lost` regions under `share` of the surface that touch `near`."""
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph
    faces = len(lost)
    f = np.repeat(np.arange(faces), 3)
    g = adjacent.reshape(-1)
    joined = (g >= 0) & lost[f] & lost[np.maximum(g, 0)]
    graph = sp.coo_matrix((np.ones(joined.sum()), (f[joined], g[joined])), shape=(faces, faces))
    _, label = csgraph.connected_components(graph, directed=False)
    size = np.bincount(label[lost], weights=area[lost], minlength=faces)
    touches = np.bincount(label[lost & near], minlength=faces) > 0
    return lost & (size[label] < share * area.sum()) & touches[label]


def _scored(result, objective):
    """The remesh, its variety, closed loops and family sizes (-1, -1, [] when the map is not valid)."""
    if not result.stats["valid"]:
        return result, -1.0, -1, []
    loops = remeshing.edge_loops(result.vertices, result.quads)
    return result, remeshing.variety(loops["families"], **objective), loops["closed_loops"], loops["families"]


def _worker_setup():
    """Pool initializer: one BLAS thread and one AutoRemesher thread per worker, since the workers already
    share the cores between them, and at most WORKER_MEMORY of address space, so that a worker that runs
    away fails (its candidate is dropped) instead of being killed by the kernel, which would leave the pool
    waiting for it for good."""
    threadpool_limits(1)
    os.environ["AUTOREMESHER_THREADS"] = "1"
    resource.setrlimit(resource.RLIMIT_AS, (WORKER_MEMORY, WORKER_MEMORY))


def _score(index):
    s = _STATE
    base = s["bases"][index % len(s["bases"])]
    try:
        options = s["options"][index // len(s["bases"])]
        field = repair(base.start, s["h"], options, base.shared, log=lambda m: None, mirror=base.mirror)
        result, floor, share = cover(field, s["h"], s["ring_options"], s["coverage"], mirror=base.mirror, log=lambda m: None)
    except Exception as error:           # a candidate that fails is just not kept
        return index, -1.0, None, None, repr(error)
    _, score, loops, families = _scored(result, s["objective"])
    inverted = int((meshreport.scaled_jacobians(result.vertices, result.quads) <= 0).sum()) if len(result.quads) else 0
    turned = float(meshreport.cross_angle(field.u, base.start.u, base.start.normals).mean())
    return index, score, field.u, floor, {"variety": round(score, 3), "closed_loops": loops, "families": families,
                                           "quads": len(result.quads), "inverted": inverted, "lost": round(share, 4),
                                           "field_change": round(turned, 3)}


def _most_varied(table, tolerance):
    """The candidate to keep: of those that lose no more than `tolerance` of the surface (or, when none does, no more
    than `tolerance` beyond the one losing least), the one with the most varied loops."""
    scored = [i for i, row in enumerate(table) if row is not None and "variety" in row]
    least = min(table[i]["lost"] for i in scored)
    bound = tolerance if least <= tolerance else least + tolerance
    return max((i for i in scored if table[i]["lost"] <= bound + 1e-9),
               key=lambda i: (table[i]["variety"], -i))


def best(reference, bases, h, options, shared, *, ring_options, coverage, objective, workers, finish_by, log=print):
    """The best candidate: every one of `options` (the parameters, each with its collar size) on every one of
    `bases` (`Base`) -- candidate i is option i // len(bases) on base i % len(bases) -- processed (`repair`) and
    meshed (`cover`) in parallel worker processes, and the most varied that keeps the surface chosen
    (`_most_varied`). Returns its index, its field (on its base's triangles), its density floor, and every
    candidate's outcome (None for one not scored).

    Candidates still being meshed at `finish_by` (a time.time() value) are dropped; if none is done by then, the
    first is processed and kept."""
    count = len(options) * len(bases)
    if count > 1:
        _STATE.update(reference=reference, bases=bases, h=h, options=options, shared=shared,
                      ring_options=ring_options, coverage=coverage, objective=objective)
        outcomes = {}
        pool = mp.get_context("fork").Pool(min(workers, count), initializer=_worker_setup)
        try:
            pending = pool.imap_unordered(_score, range(count))
            while len(outcomes) < count:
                try:
                    outcome = pending.next(timeout=max(finish_by - time.time(), 0.0))
                except mp.TimeoutError:
                    break
                outcomes[outcome[0]] = outcome
        finally:
            pool.terminate()
        table = [None if i not in outcomes else outcomes[i][4] if outcomes[i][1] >= 0 else {"failed": outcomes[i][4]}
                 for i in range(count)]
        if any(outcomes[i][1] >= 0 for i in outcomes):
            chosen = _most_varied(table, coverage["tolerance"])
            log("starts: " + ", ".join(f"{name(bases, i)}: {'-' if row is None else row.get('variety', 'failed')}"
                                       for i, row in enumerate(table)) + f"; keeping {name(bases, chosen)}")
            _, _, u, floor, _ = outcomes[chosen]
            base = bases[chosen % len(bases)]
            return chosen, quadtopo.TriangleField(base.reference.vertices, base.reference.faces, u), floor, table
        log(f"starts: none scored in time ({table}); keeping 0")
    base = bases[0]
    field = repair(base.start, h, options[0], base.shared, log=log, mirror=base.mirror)
    _, floor, _ = cover(field, h, ring_options, coverage, mirror=base.mirror, log=log)
    return 0, field, floor, []


def name(bases, index):
    """Candidate `index` (`best`'s) as the logs give it: its option's number, and on a mirror-symmetric input,
    the side of the half meshed."""
    base = bases[index % len(bases)]
    side = "" if base.whole is None else "+" if base.whole.half.side > 0 else "-"
    return f"{index // len(bases)}{side}"
