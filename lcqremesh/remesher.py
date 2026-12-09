"""LCQRemesh: a triangle mesh and a guiding cross field in, a quad mesh with closed edge loops out.

The stages, as in the paper:

1. **Field processing** (`candidates.repair`, `lcqremesh.field`). Where the field is least confident
   (`curvature_share` of the faces) it takes the surface's principal curvature directions; it is aligned with every
   boundary, with a collar of concentric rings round each opening and round the tips of protrusions; close +1/-1
   singularity pairs are cancelled; and singularities within `rim_clearance` edge lengths of a boundary are moved
   off it. Which loops survive depends on the collar size in a way the field alone does not predict, so the rest
   of the pipeline runs for each of `collar_sizes` in parallel, and the mesh with the most varied closed edge loops
   (`variety`) is kept among those that keep the surface (`candidates.best`).
2. **Loop extraction** (`lcqremesh.loops.rings`). Closed field lines are traced from seeds on the surface,
   grouped into families by the singularities and boundaries on each side, and filtered by their sideways shift.
3. **Loop-constrained parameterization** (`lcqremesh.param.remesh`). AutoRemesher's MIQ-style parameterization
   (`cpp/ring_parameterizer`) holds the sideways shift of one representative loop per family at zero, and
   libQEx (`cpp/qex_extract`) extracts the quads. Every boundary is a grid line, so every opening's rim is an
   edge loop. Parts the quads lose or flatten get a denser grid (`candidates.cover`), and the quads are relaxed and
   untangled on the surface (`param.remesh.relax`, `param.remesh.untangle`).

With `symmetry` on, a mirror-symmetric input comes out its own mirror image (`lcqremesh.symmetry`): each half is
meshed welded to its mirror image, the field mirrored and the map solved whole with every corner tied to its image.

`remesh_mesh` writes, under its output folder: `quads.obj`, `report.json` (counts, quality, the candidates'
scores) and `field.npz` (the processed per-face directions the quads were built on).
"""
from __future__ import annotations

import json
import time

from pathlib import Path

import numpy as np
from trimesh import Trimesh

from lcqremesh.field.io import orient_field, read_field
from lcqremesh.mesh import metrics as meshreport
from lcqremesh.mesh import topology as quadtopo
from lcqremesh import candidates as starts, symmetry
from lcqremesh.field import curvature
from lcqremesh.field import repair as field_repair
from lcqremesh.mesh import cleanup
from lcqremesh.param import remesh


def load(mesh_path, field_path, clean, log=print, carry=()):
    """Read the input triangles and the per-face cross field at `field_path`, and clean the triangles.

    Repeated faces, flaps (`remesh.drop_flaps`), the extra faces on edges shared by three or more faces
    (`remesh.drop_crowding_faces`) and unused vertices are dropped (an unused vertex would read as a
    singularity of index 4: its angle defect is a whole turn); faces wound against their neighbours are
    turned (`remesh.orient_consistently`) and non-manifold vertices split. The field is brought into the
    mesh's frame (`orient_field`). With `clean`, needles are collapsed and caps flipped (`cleanup.improve`).

    Returns (vertices, triangles, directions, frame), directions and frame None without a field; with
    `carry` (names of other per-face arrays in an `.npz` field) a dict of those follows, face for face
    with the returned triangles (empty for other field formats)."""
    vertices, triangles = quadtopo.read_triangles(str(mesh_path))
    given = len(triangles)
    triangles, kept = remesh.drop_repeated_faces(triangles)
    triangles, unflapped = remesh.drop_flaps(triangles)
    kept = kept[unflapped]
    if len(kept) < given:
        log(f"dropped {given - len(kept)} repeated or stray faces")
    crowded = remesh.crowded_edges(triangles)
    if crowded:
        count = len(triangles)
        triangles, uncrowded = remesh.drop_crowding_faces(vertices, triangles)
        kept = kept[uncrowded]
        log(f"{crowded} edges were shared by three or more faces: dropped {count - len(triangles)} faces")
    triangles, turned = remesh.orient_consistently(triangles)
    if turned:
        log(f"turned {turned} faces to agree with the faces around them")
    used = np.unique(triangles)
    if len(used) < len(vertices):
        log(f"dropped {len(vertices) - len(used)} vertices no face uses")
        renumber = np.full(len(vertices), -1, dtype=np.int64)
        renumber[used] = np.arange(len(used))
        vertices, triangles = vertices[used], renumber[triangles]
    triangles, origin = remesh.split_bowties(triangles)
    if len(origin) > len(vertices):
        log(f"split {len(origin) - len(vertices)} non-manifold vertices")
        vertices = vertices[origin]
    directions, frame, extra = None, None, {}
    if field_path is not None:
        directions, frame = orient_field(read_field(str(field_path), given)[kept], vertices, triangles)
        if carry and str(field_path).endswith(".npz"):   # a .rosy holds the directions alone
            stored = np.load(field_path)
            extra = {name: np.asarray(stored[name])[kept] for name in carry if name in stored.files}
    if clean:
        count = len(triangles)
        vertices, triangles, source = cleanup.improve(vertices, triangles)
        if directions is not None:
            directions = directions[source]
        extra = {name: values[source] for name, values in extra.items()}
        log(f"slivers cleaned: {count} -> {len(triangles)} triangles")
    return (vertices, triangles, directions, frame) + ((extra,) if carry else ())


def face_areas(vertices, triangles):
    return 0.5 * np.linalg.norm(np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
                                         vertices[triangles[:, 2]] - vertices[triangles[:, 0]]), axis=1)


def repair_inputs(reference, h, p, options, log=print, local=None, found=None):
    """What the field processing works from (`candidates.repair`'s `shared`): the local edge length, the
    holes, how far out a small hole's collar may reach, thin plates' edges and, when some candidate
    needs them, the protrusions. `p` are the parameters, `options` the candidates' (one per collar size).
    `local` and `found` (protrusions), when given, are taken as they are."""
    vertices = reference.vertices
    found = found or {}
    if local is None:
        local = field_repair.local_edge_length(reference, h, remesh.grid_density(reference, h))
    holes = field_repair.holes(reference)
    small = lambda hole: (np.linalg.norm(vertices[hole] - vertices[np.roll(hole, -1)], axis=1).sum()  # noqa: E731
                          < p["hole_collar_min_perimeter"] * h)
    shared = {"holes": holes, "local": local, "plates": field_repair.plate_edges(reference, h),
              "reach": [field_repair.collar_reach(reference, hole, local, max(o["hole_collar_levels"] for o in options))
                        if small(hole) else None for hole in holes]}
    if len(shared["plates"]):
        log(f"{len(shared['plates'])} plate edges")
    if any(reach is not None for reach in shared["reach"]):
        log(f"small holes collared {[reach for reach in shared['reach'] if reach is not None]} levels out")
    if any(o["align_boundary"] and o["protrusion_collars"] for o in options):
        shared["protrusions"] = found["protrusions"] if "protrusions" in found else field_repair.protrusions(
            reference, h)
        log(f"{len(shared['protrusions'])} protrusions, rings between levels "
            f"{[(first, last) for _, first, last in shared['protrusions']]}")
    return shared


def mirror_plane(vertices, triangles, h, options, log=print):
    """The plane to mesh the input symmetric in, when `options` (the parameters' `symmetry`) ask for it and the input
    is mirror-symmetric (`symmetry.plane`), else None; and the report's entry on it."""
    if not options["enabled"]:
        return None, {"enabled": False}
    found, measured = symmetry.plane(vertices, triangles, h, options["tolerance"], options["share"],
                                     options["limit"])
    off = (f"{100 * measured['over_tolerance']:.2f}% of the surface over {options['tolerance']:g} h from its mirror "
           f"image, at most {measured['max']:.2f} h")
    if measured["symmetric"]:
        log(f"mirror-symmetric in {found.describe()} ({off}): meshed its own mirror image")
    else:
        log(f"not mirror-symmetric: most nearly in {found.describe()}, with {off} (at most "
            f"{100 * options['share']:g}% over {options['tolerance']:g} h and {options['limit']:g} h allowed); "
            "meshed as it is")
    return (found if measured["symmetric"] else None), {
        "enabled": True, "plane": found.describe(), "normal": found.normal.tolist(), "offset": found.offset,
        **measured}


def mirrored(reference, shared, plane, h, p, options, log=print, blended=None):
    """What a mirror-symmetric input is meshed on (`candidates.Base`, one per side of `plane`): the input's
    half there welded to its mirror image (`symmetry.whole`), with the half's field mirrored and what the
    field processing works from (`repair_inputs`) -- the holes and plates found again there, the rest
    carried over from `shared`, the whole input's: the local edge length, and the protrusions on either
    side of the input, each with its mirror image. `p` are the parameters, `options` the candidates'.
    `blended` (a field on the input, like `reference`) becomes each side's `blended` alike."""
    bases = []
    for side in (1, -1):
        part = symmetry.half(reference.vertices, reference.faces, plane, side)
        whole = symmetry.whole(part)
        field = quadtopo.TriangleField(whole.vertices, whole.faces,
                                       whole.symmetric(np.concatenate([reference.u[part.parent]] * 2)))
        both = lambda vertices: whole.both(part.mirrored_vertices(vertices))  # noqa: E731
        found = {}
        if "protrusions" in shared:
            found["protrusions"] = sorted({(int(tip), first, last) for v, first, last in shared["protrusions"]
                                           for tip in both([v])})
        carried = repair_inputs(field, h, p, options, log=lambda message: None,
                                local=part.values(shared["local"])[whole.source], found=found)
        other = None if blended is None else quadtopo.TriangleField(
            whole.vertices, whole.faces, whole.symmetric(np.concatenate([blended.u[part.parent]] * 2)))
        bases.append(starts.Base(field, carried, whole=whole, blended=other))
    log(f"halves: {[len(base.whole.half.triangles) for base in bases]} triangles, each meshed with its mirror image")
    return bases


def finish(field, base, reference, h, floor, ring_options, p, shared, log=print):
    """The final quads of `field`, on `base` (`candidates.Base`): the candidate's own coverage remesh when
    nothing changed since, else a new one; evened out (`remesh.relax`, under `p["relax"]` when given) and
    folded quads untangled -- on a mirror-symmetric input, the two sides alike, and left each other's exact
    mirror image. Returns (remesh, quad vertices, edge loops, report entries).

    The report measures the quads against `reference`, the whole input's field as given."""
    vertices, triangles = reference.vertices, reference.faces
    covered = getattr(field, "_coverage_result", None)
    if (covered is not None and covered[0] == float(h) and covered[1] == ring_options
            and np.array_equal(covered[2], field.theta)
            and ((covered[3] is None and floor is None)
                 or (covered[3] is not None and floor is not None and np.array_equal(covered[3], floor)))):
        result = covered[4]
        log("reusing the unchanged final coverage remesh")
    else:
        result = remesh.remesh(field, h, ring_options=ring_options, floor=floor, mirror=base.mirror, log=log)
    if not result.stats["valid"]:
        raise RuntimeError(f"the final integer-grid map is not valid: {result.stats}")
    loops = remesh.edge_loops(result.vertices, result.quads)
    from lcqremesh.mesh.proximity import surface_query
    query = surface_query(Trimesh(vertices, triangles, process=False))
    nearest = lambda points: query.on_surface(points)[2]  # noqa: E731
    project = lambda points: query.on_surface(points)[0]  # noqa: E731
    settle = None
    if base.whole is not None:
        part = base.whole.half
        project = part.through(project)
        settle = lambda moved: symmetry.symmetrize(moved, result.twin, part.plane, part.side)  # noqa: E731
    quad_vertices = result.vertices
    if p.get("relax"):
        quad_vertices = remesh.relax(quad_vertices, result.quads, project, settle=settle, **p["relax"])
    quad_vertices, untangled = remesh.untangle(quad_vertices, result.quads, project, reach=0.5 * h, settle=settle)
    face_area = face_areas(base.reference.vertices, base.reference.faces)        # the floor's faces
    report = {
        "edge_length": h, "quads": int(len(result.quads)), "vertices": int(len(quad_vertices)),
        "closed_edge_loops": loops["closed_loops"], "loop_edge_fraction": loops["loop_edge_fraction"],
        "loop_families": loops["families"], "variety": remesh.variety(loops["families"], **p["variety"]),
        "irregular_vertices": loops["irregular_vertices"], "valences": loops["valences"],
        "quality": remesh.quality(quad_vertices, result.quads, reference, nearest),
        "uncovered_area": remesh.uncovered_area(vertices, triangles, quad_vertices, result.quads, h),
        "rings_round_holes": remesh.rings_round(vertices, triangles, shared["holes"], quad_vertices, result.quads, h),
        "refined_area": 0.0 if floor is None else float(face_area[floor > 0].sum() / face_area.sum()),
        "untangled_vertices": untangled,
        "field_change_mean_degrees": float(meshreport.cross_angle(field.u, base.reference.u,
                                                                  base.reference.normals).mean()),
        "singularities": {"input": len(reference.singular_vertices()), "used": len(field.singular_vertices())},
        "rings": [{"singularities_inside": len(r.key[0]), "boundaries_inside": list(r.key[1]),
                   "length": float(r.length), "holonomy": float(r.holonomy), "traces": int(r.count),
                   "accepted": bool(r.accepted)} for r in result.rings],
        "map": result.stats,
    }
    return result, quad_vertices, loops, report


def write(out, result, quad_vertices, loops, field, floor, report, log=print):
    """`quads.obj`, `field.npz` (the directions the quads were built on, their singularities, the
    triangles -- on a mirror-symmetric input, a half's and their mirror image -- and the density floor)
    and `report.json` under `out`."""
    out.mkdir(parents=True, exist_ok=True)
    quadtopo.write_obj(out / "quads.obj", quad_vertices, result.quads,
                       f"LCQRemesh: {len(result.quads)} quads, {loops['closed_loops']} closed edge loops")
    np.savez_compressed(out / "field.npz", direction_u=field.u, singular_vertices=np.array(
        sorted(field.singular_vertices())), vertices=field.vertices, faces=field.faces,
        floor=np.zeros(0) if floor is None else floor)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    log(f"{len(result.quads)} quads, {loops['closed_loops']} closed edge loops "
        f"({100 * loops['loop_edge_fraction']:.1f}% of edges) in families {loops['families']} "
        f"(variety {report['variety']:.1f}), {loops['irregular_vertices']} singularities, "
        f"{report['quality']['inverted_quads']} inverted, {100 * report['uncovered_area']:.1f}% of the input "
        f"uncovered, rings round the holes {report['rings_round_holes']}, "
        + f"edge-field angle "
        f"{report['quality']['edge_field_angle_degrees_mean']:.2f} deg")


def remesh_mesh(mesh_path, field_path, out, parameters, log=None):
    """Remesh the triangle mesh at `mesh_path` along the cross field at `field_path` into `out`: `quads.obj`,
    `report.json` and `field.npz` (see the module's docstring). `parameters` are `default.yaml`'s."""
    p = parameters
    started = time.time()
    if log is None:
        log = lambda message: print(f"[{time.time() - started:6.1f}s] {message}", flush=True)  # noqa: E731
    vertices, triangles, directions, frame, stored = load(mesh_path, field_path, p["clean_triangles"], log=log,
                                                          carry=("confidence",))
    reference = quadtopo.TriangleField(vertices, triangles, directions)
    h = float(np.sqrt(face_areas(vertices, triangles).sum() / p["target_quads"]))
    log(f"{len(reference.singular_vertices())} singularities in the field; edge length {h:.4f} "
        f"for ~{p['target_quads']} quads")
    plane, symmetric = mirror_plane(vertices, triangles, h, p["symmetry"], log=log)

    ring_options = dict(p["rings"])
    options = [{**p, "hole_collar_levels": size} for size in p["collar_sizes"]]
    shared = repair_inputs(reference, h, p, options, log=log)
    blended = None
    if p["curvature_share"] > 0 and "confidence" in stored:
        blended, taken = curvature.blend(reference, stored["confidence"], p["curvature_share"])
        log(f"blended field: {100 * taken.mean():.0f}% of the faces along the curvature, where the field is least sure")
    bases = ([starts.Base(reference, shared, blended=blended)] if plane is None
             else mirrored(reference, shared, plane, h, p, options, log=log, blended=blended))
    chosen, field, floor, start_table = starts.best(
        reference, bases, h, options, shared, ring_options=ring_options, coverage=p["coverage"],
        objective=p["variety"], workers=p["workers"],
        finish_by=time.time() + 0.9 * (started + p["time_limit"] - time.time()), log=log)
    base = bases[chosen % len(bases)]
    size = p["collar_sizes"][chosen // len(bases)]
    log(f"start {starts.name(bases, chosen)} (collars {size} levels): {len(field.singular_vertices())} singularities")

    result, quad_vertices, loops, measured = finish(field, base, reference, h, floor, ring_options, p, shared, log=log)
    report = {
        "mesh": str(mesh_path), "field": str(field_path), "field_frame": frame, **measured,
        "symmetry": symmetric if base.whole is None else {**symmetric, "side": base.whole.half.side},
        "start": chosen, "collar_size": size, "starts": start_table, "seconds": round(time.time() - started, 1),
    }
    out = Path(out)
    write(out, result, quad_vertices, loops, field, floor, report, log=log)
    return report
