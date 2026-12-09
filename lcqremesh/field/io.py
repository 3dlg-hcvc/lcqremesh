"""Read and orient per-triangle cross fields."""
import itertools
from pathlib import Path

import numpy as np


def read_field(path, faces):
    """Per-face cross directions from an NPZ `direction_u`, a Directional .rawfield or a QuadWild .rosy."""
    path = Path(path)
    if path.suffix == ".npz":
        directions = np.asarray(np.load(path)["direction_u"], dtype=np.float64)
    elif path.suffix == ".rawfield":
        from lcqremesh.crosslift import read_rawfield
        directions = read_rawfield(path)
    else:
        lines = path.read_text().split("\n")
        count = int(lines[0].split()[0])
        directions = np.array([[float(x) for x in line.split()] for line in lines[1:count + 1]])
    if len(directions) != faces:
        raise SystemExit(f"{path}: {len(directions)} directions for {faces} faces")
    return directions


def orient_field(directions, vertices, triangles):
    """Bring a field solved in another frame into the mesh's own coordinates.

    A field computed on a re-exported copy of the mesh (say, a Y-up GLB) has the
    right directions in the wrong axes. A field tangent to the triangles as it is
    is kept. Of the 48 signed axis
    permutations exactly one pair -- a rotation and its negation, which describe
    the same cross -- makes the directions tangent to the triangles; that one is
    applied. Returns the directions, the permutation, and how tangent they are.
    """
    points = vertices[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    unit = directions / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-300)
    leak = float(np.mean(np.abs(np.sum(unit * normals, axis=1))))
    if leak < 1e-3:                      # already in the mesh's frame
        return directions, {"axes": [0, 1, 2], "signs": [1.0, 1.0, 1.0], "mean_normal_component": leak}
    ranked = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            if signs[0] < 0:
                continue                 # a frame and its negation give the same cross
            candidate = directions[:, order] * np.array(signs)
            leak = float(np.mean(np.abs(np.sum(candidate * normals, axis=1))))
            ranked.append((leak, order, signs, candidate))
    ranked.sort(key=lambda entry: entry[0])
    (leak, order, signs, candidate), runner_up = ranked[0], ranked[1][0]
    if runner_up < 10 * leak + 1e-6:
        raise SystemExit(f"field frame is ambiguous: two frames are equally tangent "
                         f"({leak:.2e} and {runner_up:.2e}); convert the field explicitly")
    return candidate, {"axes": list(order), "signs": list(signs),
                       "mean_normal_component": leak, "next_best": runner_up}
