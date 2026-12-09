"""Build one mesh's benchmark OBJs from its original asset, with Blender as a Python module (bpy).

Each stage runs in a fresh process, as the paper's preprocessing did:

    python build_mesh.py extract    recipe.json source.fbx input.obj
    python build_mesh.py preprocess recipe.json input.obj out_dir/
    python build_mesh.py openmesh   in.obj out.obj TARGET HAUSDORFF NORMAL_DEVIATION ASPECT_RATIO

`extract` writes the recipe's connected components of the asset, in world coordinates, as one OBJ.
`preprocess` writes `scaled_ground_truth_source.obj` (the artist's polygons, longest bounding-box side scaled to 2,
centred) and `preprocessed_source.obj` (triangulated, subdivided, then decimated to about 20k vertices).
"""

import json
import os
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path


def extract(recipe, source, output):
    import bpy

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for name in ("meshes", "materials", "armatures", "actions", "images", "textures", "cameras", "lights"):
        for item in list(getattr(bpy.data, name)):
            if item.users == 0:
                getattr(bpy.data, name).remove(item)
    kind = recipe["source"]["format"]
    if kind == "fbx":
        bpy.ops.import_scene.fbx(filepath=str(source), use_anim=False, use_image_search=False)
    elif kind == "blend":
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    else:
        raise ValueError(f"unsupported source format: {kind}")
    bpy.context.scene.frame_set(1)

    lines, offset = [], 0
    for selected in recipe["components"]:
        obj = bpy.context.scene.objects.get(selected["object"])
        if obj is None or obj.type != "MESH":
            raise ValueError(f"{source.name} has no mesh object {selected['object']!r}")
        vertices, faces = object_faces(bpy, obj)
        found = []
        for face_indices in connected_components(faces):
            if len(face_indices) != selected["faces"]:
                continue
            points, polygons = component_mesh(vertices, faces, face_indices)
            lower = [min(v[k] for v in points) for k in range(3)]
            upper = [max(v[k] for v in points) for k in range(3)]
            tolerance = max(1e-6, max(u - l for l, u in zip(lower, upper)) * 1e-5)
            if len(points) == selected["vertices"] and max(abs(a - b) for a, b in zip(
                    lower + upper, selected["bounds_min"] + selected["bounds_max"])) <= tolerance:
                found.append((points, polygons))
        if len(found) != 1:
            raise ValueError(f"{source.name}: expected one matching component of {selected['object']!r}, "
                             f"found {len(found)}")
        points, polygons = found[0]
        lines.append(f"o {selected['object']}")
        lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in points]
        lines += ["f " + " ".join(str(i + 1 + offset) for i in face) for face in polygons]
        offset += len(points)

    transform = recipe["transform"]
    if transform != {"axes": [0, 1, 2], "signs": [1, 1, 1], "reverse_winding": False}:
        for i, line in enumerate(lines):
            if line.startswith("v "):
                point = [float(x) for x in line.split()[1:4]]
                point = [point[k] * s for k, s in zip(transform["axes"], transform["signs"])]
                lines[i] = "v " + " ".join(format(v, ".9g") for v in point)
            elif line.startswith("f ") and transform["reverse_winding"]:
                lines[i] = "f " + " ".join(reversed(line.split()[1:]))
    Path(output).write_text("\n".join(lines) + "\n")


def object_faces(bpy, obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
    try:
        matrix = evaluated.matrix_world
        vertices = [tuple(matrix @ vertex.co) for vertex in mesh.vertices]
        faces = [tuple(poly.vertices) for poly in mesh.polygons if len(poly.vertices) >= 3]
        return vertices, faces
    finally:
        evaluated.to_mesh_clear()


def connected_components(faces):
    """Faces grouped by shared edges, each group in breadth-first order from its lowest face."""
    edge_faces = defaultdict(list)
    for f, face in enumerate(faces):
        for i, a in enumerate(face):
            b = face[(i + 1) % len(face)]
            if a != b:
                edge_faces[(a, b) if a < b else (b, a)].append(f)
    neighbors = [set() for _ in faces]
    for linked in edge_faces.values():
        if len(linked) > 1:
            for f in linked:
                neighbors[f].update(linked)
    visited = [False] * len(faces)
    for start in range(len(faces)):
        if visited[start]:
            continue
        visited[start] = True
        queue, component = deque([start]), []
        while queue:
            current = queue.popleft()
            component.append(current)
            for nxt in neighbors[current]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
        yield component


def component_mesh(vertices, faces, face_indices):
    remap, points, polygons = {}, [], []
    for f in face_indices:
        polygon = []
        for v in faces[f]:
            if v not in remap:
                remap[v] = len(points)
                points.append(vertices[v])
            polygon.append(remap[v])
        polygons.append(polygon)
    return points, polygons


def write_scaled_copy(source, output, target_extent):
    """The artist's polygons as they are, centred and scaled so the longest bounding-box side is target_extent."""
    lines = Path(source).read_text().splitlines()
    vertices = [[float(x) for x in line.split()[1:4]] for line in lines if line.startswith("v ")]
    lower = [min(v[k] for v in vertices) for k in range(3)]
    upper = [max(v[k] for v in vertices) for k in range(3)]
    center = [(l + u) * 0.5 for l, u in zip(lower, upper)]
    scale = target_extent / max(u - l for l, u in zip(lower, upper))
    out = []
    for line in lines:
        if line.startswith("v "):
            values = line.split()
            p = [(float(values[1 + k]) - center[k]) * scale for k in range(3)]
            suffix = " " + " ".join(values[4:]) if len(values) > 4 else ""
            line = f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}{suffix}"
        out.append(line)
    Path(output).write_text("\n".join(out) + "\n")


def preprocess(recipe, source, out_dir):
    import bpy
    from mathutils import Vector

    settings = recipe["preprocessing"]
    target, tolerance, extent = settings["target_vertices"], settings["vertex_tolerance"], settings["target_extent"]
    write_scaled_copy(source, out_dir / "scaled_ground_truth_source.obj", extent)
    output = out_dir / "preprocessed_source.obj"

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.wm.obj_import(filepath=str(source))
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = "preprocessed_source"

    def apply(obj, kind, name, **properties):
        modifier = obj.modifiers.new(name=name, type=kind)
        for key, value in properties.items():
            setattr(modifier, key, value)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.modifier_apply(modifier=modifier.name)

    apply(obj, "TRIANGULATE", "Triangulate")

    # centre, and scale the longest bounding-box side to `extent`
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lower = Vector([min(c[k] for c in corners) for k in range(3)])
    upper = Vector([max(c[k] for c in corners) for k in range(3)])
    center, scale = (lower + upper) * 0.5, extent / max(upper - lower)
    inverse = obj.matrix_world.inverted()
    for vertex in obj.data.vertices:
        vertex.co = inverse @ ((obj.matrix_world @ vertex.co - center) * scale)
    obj.data.update()
    bpy.context.view_layer.update()

    levels = 0
    while len(obj.data.vertices) < target:
        if levels >= settings["max_subdivisions"]:
            raise RuntimeError(f"{levels} subdivisions give only {len(obj.data.vertices)} vertices")
        levels += 1
        apply(obj, "SUBSURF", f"SimpleSubdivision{levels}", subdivision_type="SIMPLE", levels=1, render_levels=1)

    def export(obj, path):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True, export_materials=False,
                              export_uv=False, export_normals=False, export_triangulated_mesh=True)

    if settings["decimator"] == "openmesh" and len(obj.data.vertices) > target + tolerance:
        subdivided = out_dir / "subdivided.obj"
        export(obj, subdivided)
        try:
            subprocess.run(list(map(str, [sys.executable, __file__, "openmesh", subdivided, output, target,
                                          extent * settings["decimation_hausdorff_fraction"],
                                          settings["decimation_normal_deviation"],
                                          settings["decimation_aspect_ratio"]])), check=True)
            return
        except subprocess.CalledProcessError:
            # OpenMesh rejects non-manifold edges and coincident seam vertices (e.g. a Mixamo mouth bag touching
            # the lips); Blender's collapse decimator does not
            print("OpenMesh decimation failed; decimating with Blender instead", flush=True)
        finally:
            subdivided.unlink(missing_ok=True)

    count = len(obj.data.vertices)
    if not target - tolerance <= count <= target + tolerance:
        obj = blender_decimate(bpy, obj, target, tolerance)
    export(obj, output)


def blender_decimate(bpy, obj, target, tolerance):
    """Binary search over the collapse decimator's ratio for a vertex count within target ± tolerance."""
    source_mesh = obj.data.copy()
    ratios = [min(1.0, target / max(len(obj.data.vertices), 1))]
    low, high, best, best_error = 0.0, 1.0, None, float("inf")
    for _ in range(11):
        ratio = ratios.pop(0) if ratios else (low + high) * 0.5
        candidate = obj.copy()
        candidate.data = source_mesh.copy()
        bpy.context.collection.objects.link(candidate)
        bpy.context.view_layer.objects.active = candidate
        candidate.select_set(True)
        modifier = candidate.modifiers.new(name="TargetVertexDecimation", type="DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = max(0.0, min(1.0, ratio))
        modifier.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        count = len(candidate.data.vertices)
        if abs(count - target) < best_error:
            if best is not None:
                bpy.data.objects.remove(best, do_unlink=True)
            best, best_error = candidate, abs(count - target)
        else:
            bpy.data.objects.remove(candidate, do_unlink=True)
        if target - tolerance <= count <= target + tolerance:
            break
        if count > target:
            low = ratio
        else:
            high = ratio
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(source_mesh)
    best.name = "preprocessed_source"
    return best


def openmesh_decimate(source, output, target, hausdorff, normal_deviation, aspect_ratio):
    """Quadric edge collapses down to `target` vertices, bounded by Hausdorff distance, normal change and shape."""
    import numpy as np
    import openmesh as om

    def invalid(mesh, check_duplicates):
        points = np.asarray(mesh.points(), dtype=np.float64)
        faces = np.asarray(mesh.fv_indices(), dtype=np.int64)
        repeated = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
        areas = np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]],
                                        points[faces[:, 2]] - points[faces[:, 0]]), axis=1)
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        edge_counts = np.unique(edges, axis=0, return_counts=True)[1]
        duplicates = check_duplicates and (np.unique(points, axis=0, return_counts=True)[1] > 1).any()
        return repeated.any() or (areas == 0).any() or (edge_counts > 2).any() or duplicates

    mesh = om.read_trimesh(str(source))
    if invalid(mesh, False):
        sys.exit("OpenMesh decimator input has degenerate or non-manifold faces")
    decimater = om.TriMeshDecimater(mesh)
    for handle, setup in ((om.TriMeshModQuadricHandle(), None),
                          (om.TriMeshModHausdorffHandle(), lambda m: m.set_tolerance(hausdorff)),
                          (om.TriMeshModNormalDeviationHandle(), lambda m: m.set_normal_deviation(normal_deviation)),
                          (om.TriMeshModAspectRatioHandle(), lambda m: m.set_aspect_ratio(aspect_ratio))):
        decimater.add(handle)
        if setup:
            setup(decimater.module(handle))
    decimater.initialize()
    decimater.decimate_to(target)
    mesh.garbage_collection()
    if mesh.n_vertices() > target or invalid(mesh, True):
        sys.exit("OpenMesh decimation stopped early or produced degenerate faces")
    om.write_mesh(str(output), mesh)


def main():
    stage, *args = sys.argv[1:]
    if stage == "openmesh":
        openmesh_decimate(args[0], args[1], int(args[2]), *map(float, args[3:6]))
        return
    recipe = json.loads(Path(args[0]).read_text())
    if stage == "extract":
        extract(recipe, Path(args[1]), Path(args[2]))
    elif stage == "preprocess":
        preprocess(recipe, Path(args[1]), Path(args[2]))
    else:
        sys.exit(f"unknown stage {stage}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
