"""Render a quad mesh with its closed edge loops (red), separatrices (dark) and singularities.

A closed edge loop is a straight edge chain that returns to its start through valence-4 vertices only; a
separatrix is a chain ending at a singularity. Blue dots are valence-5 (and higher) vertices, red dots valence 3.
Faces that are not quads, or that the mesh's edges cannot hold consistently, are drawn yellow.

Polyscope needs a display; without one it renders through EGL and, where EGL fails, under xvfb-run.

    python -m lcqremesh.render QUADS.obj OUT_STEM [--views front back left right]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TURNS = {"front": 0.0, "left": -90.0, "back": 180.0, "right": 90.0}
PLAIN = (0.80, 0.82, 0.84)
NOT_QUAD = (0.95, 0.75, 0.10)
LOOP = (0.85, 0.08, 0.08)
VALENCE = {3: (0.86, 0.15, 0.15), 5: (0.13, 0.35, 0.85)}


def render_loops(mesh_path, stem, views=("front", "back", "left", "right"), resolution=900):
    """Write `<stem>_<view>.png` per view and `<stem>_all.png`, the views side by side; runs in a subprocess."""
    command = [sys.executable, "-m", "lcqremesh.render", str(mesh_path), str(stem),
               "--views", *views, "--resolution", str(resolution)]
    if os.environ.get("DISPLAY"):
        subprocess.run([*command, "--backend", "openGL3_glfw"], check=True, stdout=subprocess.DEVNULL)
        return
    try:
        subprocess.run([*command, "--backend", "openGL3_egl"], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        return
    except subprocess.CalledProcessError:
        pass
    if shutil.which("xvfb-run") is None:
        raise RuntimeError("no DISPLAY, no EGL and no xvfb-run to provide one")
    screen = resolution + 128
    subprocess.run(["xvfb-run", "-a", "-s", f"-screen 0 {screen}x{screen}x24", *command, "--backend", "openGL3_glfw"],
                   check=True, stdout=subprocess.DEVNULL)


def consistent_faces(polygons):
    """The faces an oriented-manifold mesh can hold: a face given twice is kept once, and faces that still share
    a directed edge are all left out."""
    unique = list({tuple(sorted(face)): list(face) for face in polygons}.values())
    owners = defaultdict(list)
    for index, face in enumerate(unique):
        for corner in range(len(face)):
            owners[(face[corner], face[(corner + 1) % len(face)])].append(index)
    clashing = {index for faces in owners.values() if len(faces) > 1 for index in faces}
    return [face for index, face in enumerate(unique) if index not in clashing]


def _draw(mesh_path, stem, views, resolution, backend):
    import polyscope as ps
    from PIL import Image

    from lcqremesh.mesh import topology as quadtopo

    vertices, polygons = quadtopo.read_polygons(str(mesh_path))
    kept = consistent_faces(polygons)
    quads = np.asarray([f for f in kept if len(f) == 4], dtype=np.int64).reshape(-1, 4)
    counted = {tuple(sorted(f)) for f in quads.tolist()}
    others = list({tuple(sorted(f)): f for f in polygons if tuple(sorted(f)) not in counted}.values())
    faces = [*quads.tolist(), *others] if others else quads
    topology = quadtopo.QuadTopology(vertices, quads)
    chains = topology.chains()
    loop_edges = np.array([e for c in chains if c["closed"] and not c["boundary"] for e in c["edges"]]).reshape(-1, 2)
    separatrix_edges = np.array([e for c in chains if not c["closed"] and c["irregular_ends"] and not c["boundary"]
                                 for e in c["edges"]]).reshape(-1, 2)
    irregular = {v: len(topology.outgoing[v]) for v in topology.irregular_vertices()
                 if v not in topology.boundary_vertices}
    edge = float(np.median([np.linalg.norm(vertices[a] - vertices[b]) for a, b in list(topology.edges)[:5000]]))
    # Curves are drawn a little off the surface: a tube centred on the surface's
    # own edges renders dashed where the faces cut it.
    normals = np.zeros_like(vertices)
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        np.add.at(normals, quads[:, [a, b, c]].reshape(-1), np.repeat(np.cross(
            vertices[quads[:, b]] - vertices[quads[:, a]], vertices[quads[:, c]] - vertices[quads[:, a]]), 3, axis=0))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    lifted = vertices + 0.12 * edge * normals
    ps.set_allow_headless_backends(True)
    ps.init(backend=backend)
    ps.set_window_size(resolution, resolution)
    ps.set_ground_plane_mode("none")
    ps.set_SSAA_factor(2)
    ps.set_up_dir("z_up")
    middle = (vertices.min(0) + vertices.max(0)) / 2
    size = vertices.max(0) - vertices.min(0)
    wide = max(size[0], size[1])
    distance = 1.25 * max(wide, size[2]) / (2 * np.tan(np.radians(22.5))) + wide
    images = []
    for view in views:
        angle = np.radians(TURNS[view])
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        placed = (vertices - middle) @ turn.T + middle
        placed_curves = (lifted - middle) @ turn.T + middle
        ps.remove_all_structures()
        mesh = ps.register_surface_mesh("mesh", placed, faces, smooth_shade=False, color=PLAIN,
                                        edge_width=0.6, edge_color=(0.35, 0.35, 0.35))
        mesh.set_material("clay")
        if others:
            mesh.add_color_quantity("not quads", np.array([PLAIN] * len(quads) + [NOT_QUAD] * len(others)),
                                    defined_on="faces", enabled=True)
        if len(separatrix_edges):
            used, local = np.unique(separatrix_edges, return_inverse=True)
            ps.register_curve_network("separatrices", placed_curves[used], local.reshape(-1, 2),
                                      color=(0.1, 0.1, 0.1)).set_radius(0.10 * edge, relative=False)
        if len(loop_edges):
            used, local = np.unique(loop_edges, return_inverse=True)
            ps.register_curve_network("loops", placed_curves[used], local.reshape(-1, 2),
                                      color=LOOP).set_radius(0.16 * edge, relative=False)
        if irregular:
            ids = np.array(sorted(irregular))
            cloud = ps.register_point_cloud("singularities", placed_curves[ids])
            cloud.set_radius(0.4 * edge, relative=False)
            cloud.add_color_quantity("valence", np.array([VALENCE.get(3 if irregular[v] == 3 else 5)
                                                          for v in ids]), enabled=True)
        ps.look_at_dir(tuple(middle + distance * np.array([0, -1.0, 0])), tuple(middle), (0, 0, 1))
        path = Path(f"{stem}_{view}.png")
        ps.screenshot(str(path), transparent_bg=False)
        image = Image.open(path).convert("RGB")
        pixels = np.asarray(image)
        ys, xs = np.nonzero((pixels != pixels[0, 0]).any(axis=2))
        if len(xs):
            image = image.crop((max(xs.min() - 8, 0), max(ys.min() - 8, 0),
                                min(xs.max() + 8, image.width), min(ys.max() + 8, image.height)))
        image.save(path)
        images.append(image)
    height = max(i.height for i in images)
    sheet = Image.new("RGB", (sum(i.width for i in images), height), (255, 255, 255))
    x = 0
    for image in images:
        sheet.paste(image, (x, 0))
        x += image.width
    sheet.save(f"{stem}_all.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mesh")
    parser.add_argument("stem")
    parser.add_argument("--views", nargs="+", default=["front", "back", "left", "right"], choices=list(TURNS))
    parser.add_argument("--resolution", type=int, default=900)
    parser.add_argument("--backend", help="polyscope backend (default: a window, or EGL then xvfb without a display)")
    args = parser.parse_args()
    if args.backend is None:
        render_loops(args.mesh, args.stem, args.views, args.resolution)
    else:
        _draw(args.mesh, args.stem, args.views, args.resolution, args.backend)


if __name__ == "__main__":
    main()
