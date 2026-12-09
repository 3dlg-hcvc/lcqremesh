"""AutoRemesher's own cross field as the guiding field (`lcqremesh --field autoremesher`; the paper's field ablation).

The `autoremesher_field` driver runs AutoRemesher (https://github.com/huxingyi/autoremesher) as released and writes the
field it meshes, on its isotropic resample of the input. Each input triangle takes the field at the nearest resampled
face centre, turned into its own plane. The field has no confidence, so the curvature blend is skipped.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from lcqremesh.field.io import read_field
from lcqremesh.mesh import topology as quadtopo
from lcqremesh.param.remesh import BUILD

DRIVER = BUILD / "autoremesher_field"
# AutoRemesher's quad target per quad wanted: its quads come out about this many times fewer than its target asks for
TARGET_PER_QUAD = 3.27


def field_from_autoremesher(mesh_path, folder, quads):
    """AutoRemesher's field for about `quads` quads on the triangles of `mesh_path`: written to `folder/field.npz`
    (reused when it is there) and returned as that path."""
    if not DRIVER.exists():
        raise FileNotFoundError(f"{DRIVER}: build it with cpp/build.sh")
    folder = Path(folder)
    field_path = folder / "field.npz"
    if field_path.exists():
        return field_path
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "autoremesher.log", "w") as log:     # AutoRemesher reports every step it takes
        done = subprocess.run([str(DRIVER), str(mesh_path), str(int(round(TARGET_PER_QUAD * quads))), str(folder)],
                              stdout=log, stderr=subprocess.STDOUT)
    if done.returncode:
        raise RuntimeError(f"AutoRemesher failed on {mesh_path}; see {folder / 'autoremesher.log'}")
    points, faces = quadtopo.read_triangles(str(folder / "isotropic.obj"))
    directions = read_field(folder / "field.rosy", len(faces))
    vertices, triangles = quadtopo.read_triangles(str(mesh_path))
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    taken = directions[cKDTree(points[faces].mean(axis=1)).query(corners.mean(axis=1))[1]]
    tangent = taken - np.einsum("nd,nd->n", taken, normals)[:, None] * normals
    length = np.linalg.norm(tangent, axis=1, keepdims=True)
    np.savez_compressed(field_path, direction_u=np.where(length > 1e-9, tangent / np.maximum(length, 1e-300), taken))
    return field_path
