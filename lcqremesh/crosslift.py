"""The guiding cross field from CrossLift (Decatur et al. 2026, https://github.com/threedle/crosslift).

CrossLift renders the mesh from six views, has a VLM draw quad topology over each render, and lifts the drawn
directions onto the mesh. Its command line writes the field as a Directional `.rawfield`; run with
`--solve.normalize false`, each face's vectors keep the magnitude of the final solve, |x|^(1/4), which is how
strongly the views agree there. `field_from_crosslift` runs it and stores the field as LCQRemesh reads it: the
per-face direction (`direction_u`) and that agreement (`confidence`), which the curvature blend ranks faces by.

CrossLift lives in its own environment: install.sh sets it up in the `third_party/crosslift` submodule
(`uv sync --extra gemini`), and it reads `GOOGLE_API_KEY` from the environment or from its `.env`. `command` is how to
start its command line, e.g. `third_party/crosslift/.venv/bin/crosslift`.
"""
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import numpy as np


def read_rawfield(path):
    """The first vector of every face of a Directional `.rawfield`: an (F, 3) array."""
    with open(path) as handle:
        n, faces = map(int, handle.readline().split())
        values = np.loadtxt(handle, dtype=np.float64, ndmin=2)
    if values.shape != (faces, 3 * n):
        raise ValueError(f"{path}: expected {faces} rows of {3 * n} values, got {values.shape}")
    return values[:, :3]


def field_from_crosslift(mesh_path, folder, command="crosslift", extra=()):
    """Run CrossLift on `mesh_path` in `folder` and write `folder/field.npz`; returns its path.

    An existing `field.npz` is reused. `extra` are further CrossLift options (e.g. `--guidance.method flux`)."""
    mesh_path, folder = Path(mesh_path).resolve(), Path(folder).resolve()
    field_path = folder / "field.npz"
    if field_path.exists():
        return field_path
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([*shlex.split(command), "--path", str(mesh_path), "--run_name", str(folder),
                    "--solve.normalize", "false", "--quad.extract", "false", *extra], check=True)
    vectors = read_rawfield(folder / f"{mesh_path.name.split('.')[0]}.rawfield")
    magnitude = np.linalg.norm(vectors, axis=1)
    np.savez_compressed(field_path, direction_u=vectors / np.maximum(magnitude, 1e-300)[:, None],
                        confidence=magnitude ** 4)
    return field_path
