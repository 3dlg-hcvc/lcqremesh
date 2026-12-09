"""Command line: remesh a triangle mesh into quads with closed edge loops.

    lcqremesh MESH.obj -o OUT/                       # the field from CrossLift (run for you)
    lcqremesh MESH.obj --field autoremesher -o OUT/  # AutoRemesher's own field
    lcqremesh MESH.obj --field FIELD.npz -o OUT/     # a field you already have
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("default.yaml")
# CrossLift as install.sh sets it up: the submodule with its own environment
BUNDLED_CROSSLIFT = Path(__file__).resolve().parents[1] / "third_party" / "crosslift" / ".venv" / "bin" / "crosslift"


def default_crosslift():
    """$LCQREMESH_CROSSLIFT, else the bundled CrossLift when it is installed, else `crosslift` on the PATH."""
    if "LCQREMESH_CROSSLIFT" in os.environ:
        return os.environ["LCQREMESH_CROSSLIFT"]
    return str(BUNDLED_CROSSLIFT) if BUNDLED_CROSSLIFT.exists() else "crosslift"


def load_config(path=None, overrides=()):
    """The parameters of `default.yaml`, updated from the YAML at `path` and from `key.sub=value` overrides."""
    parameters = yaml.safe_load(DEFAULT_CONFIG.read_text())
    if path is not None:
        _update(parameters, yaml.safe_load(Path(path).read_text()) or {})
    for override in overrides:
        key, _, value = override.partition("=")
        *parents, leaf = key.split(".")
        node = parameters
        for parent in parents:
            node = node[parent]
        if leaf not in node:
            raise SystemExit(f"unknown parameter {key!r}")
        node[leaf] = yaml.safe_load(value)
    return parameters


def _update(into, values):
    for key, value in values.items():
        if key not in into:
            raise SystemExit(f"unknown parameter {key!r}")
        if isinstance(value, dict):
            _update(into[key], value)
        else:
            into[key] = copy.deepcopy(value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lcqremesh", description="Loop-constrained quad remeshing of a triangle mesh.")
    parser.add_argument("mesh", type=Path, help="input triangle mesh (.obj or .ply)")
    parser.add_argument("-o", "--output", type=Path, help="output folder (default: <mesh name>_lcq next to the mesh)")
    parser.add_argument("--field", default="crosslift",
                        help="the guiding cross field: 'crosslift' (default: run CrossLift), 'autoremesher' "
                             "(AutoRemesher's own field), or a per-face field file: .npz (direction_u, optional "
                             "confidence), .rawfield or .rosy")
    parser.add_argument("--quads", type=int, help="target number of quads (default: target_quads of the config)")
    parser.add_argument("--no-symmetry", action="store_true", help="do not mesh mirror-symmetric inputs symmetric")
    parser.add_argument("--config", type=Path, help="YAML file overriding parameters of lcqremesh/default.yaml")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="override single parameters, e.g. --set workers=4 rings.cell=2.0")
    parser.add_argument("--crosslift", default=default_crosslift(),
                        help="command starting CrossLift's command line (default: $LCQREMESH_CROSSLIFT, else "
                             "third_party/crosslift as install.sh sets it up, else 'crosslift' on the PATH)")
    parser.add_argument("--render", action="store_true", help="also render the quads with their edge loops (polyscope)")
    args = parser.parse_args(argv)

    parameters = load_config(args.config, args.set)
    if args.quads is not None:
        parameters["target_quads"] = args.quads
    if args.no_symmetry:
        parameters["symmetry"]["enabled"] = False
    out = args.output or args.mesh.with_name(f"{args.mesh.stem}_lcq")
    if args.field == "crosslift":
        from lcqremesh.crosslift import field_from_crosslift
        field = field_from_crosslift(args.mesh, out / "crosslift", args.crosslift)
    elif args.field == "autoremesher":
        from lcqremesh.field.autoremesher import field_from_autoremesher
        field = field_from_autoremesher(args.mesh, out / "autoremesher", parameters["target_quads"])
    else:
        field = Path(args.field)
        if not field.exists():
            raise SystemExit(f"{field}: no such field file (or use 'crosslift' or 'autoremesher')")

    from lcqremesh.remesher import remesh_mesh
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    report = remesh_mesh(args.mesh, field, out, parameters)
    if args.render:
        from lcqremesh.render import render_loops
        render_loops(out / "quads.obj", out / "loops")
    print(json.dumps({key: report[key] for key in ("quads", "closed_edge_loops", "irregular_vertices", "seconds")}))


if __name__ == "__main__":
    main()
