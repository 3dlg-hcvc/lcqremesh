"""Download the LCQRemesh dataset and build the Mixamo meshes from your own Mixamo downloads.

    python data/prepare.py --mixamo ~/Downloads/mixamo [--out data/lcqremesh] [--workers 4]

Every mesh gets a folder `<out>/<asset_id>/` with `source.fbx` or `source.blend`, `preprocessed_source.obj` (the
remeshing input) and `scaled_ground_truth_source.obj` (the artist's mesh), and `recipe.json`. The Mixamo folders come
without the first three, which are built here from the FBX in the `--mixamo` folder, matched by character name.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "3dlg-hcvc/lcqremesh"
FILES = ("source.fbx", "preprocessed_source.obj", "scaled_ground_truth_source.obj")


def key(name):
    """'Girlscout T Masuyama.fbx' and 'Girlscout_T_Masuyama.fbx' both match the recipe's name."""
    return re.sub(r"[^a-z0-9]", "", Path(name).stem.lower())


def geometry_hash(path):
    """Hash of the OBJ's vertices and faces in order, ignoring comments, names and number spelling."""
    digest = hashlib.sha256()
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == "v":
            point = [float(v) or 0.0 for v in fields[1:4]]
            assert all(math.isfinite(v) for v in point)
            digest.update(b"v" + struct.pack("<3d", *point))
        elif fields and fields[0] == "f":
            face = [int(token.split("/", 1)[0]) for token in fields[1:]]
            digest.update(b"f" + struct.pack("<I", len(face)) + struct.pack(f"<{len(face)}q", *face))
    return digest.hexdigest()


def build(folder, fbx):
    """Build one Mixamo folder; returns None if it matches the paper's meshes exactly, else what differs."""
    recipe = folder / "recipe.json"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix=folder.name + "_") as work:
        work = Path(work)
        for stage, args in (("extract", [fbx, work / "input.obj"]), ("preprocess", [work / "input.obj", work])):
            log = work / f"{stage}.log"
            with log.open("w") as stream:
                done = subprocess.run([sys.executable, HERE / "build_mesh.py", stage, recipe, *args],
                                      stdout=stream, stderr=subprocess.STDOUT, env=env)
            if done.returncode:
                raise RuntimeError(f"{stage} failed:\n" + "\n".join(log.read_text().splitlines()[-15:]))
        expected = json.loads(recipe.read_text())["expected"]   # a hash, or a list of the hashes that match
        differs = [name for name, accepted in expected.items()
                   if geometry_hash(work / name) not in ([accepted] if isinstance(accepted, str) else accepted)]
        for name in FILES[1:]:
            shutil.move(work / name, folder / name)
    shutil.copyfile(fbx, folder / "source.fbx")
    return differs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mixamo", type=Path, required=True,
                        help="folder with the Mixamo characters as FBX (searched recursively)")
    parser.add_argument("--out", type=Path, default=HERE / "lcqremesh", help="dataset folder (default: data/lcqremesh)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--no-download", action="store_true", help="use what is already in --out")
    parser.add_argument("--force", action="store_true", help="rebuild Mixamo folders that are already complete")
    args = parser.parse_args()

    if not args.no_download:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
        print(f"Downloading {REPO} into {args.out}", flush=True)
        try:
            snapshot_download(REPO, repo_type="dataset", local_dir=args.out)
        except (GatedRepoError, RepositoryNotFoundError):
            sys.exit(f"No access to https://huggingface.co/datasets/{REPO}: request access there, then run "
                     "`hf auth login`")

    fbxs = {key(p.name): p for p in args.mixamo.expanduser().rglob("*") if p.suffix.lower() == ".fbx"}
    todo, missing = [], []
    for folder in sorted(args.out.glob("Mixamo_*")):
        if not args.force and all((folder / name).is_file() for name in FILES):
            continue
        filename = json.loads((folder / "recipe.json").read_text())["source"]["filename"]
        fbx = fbxs.get(key(filename))
        (todo.append((folder, fbx)) if fbx else missing.append(filename))
    print(f"Building {len(todo)} Mixamo meshes with {args.workers} workers", flush=True)

    def task(item):
        folder, fbx = item
        try:
            differs = build(folder, fbx)
            status = "ok" if not differs else "differs from the paper's mesh: " + ", ".join(differs)
        except Exception as error:
            status = f"FAILED: {error}"
        print(f"  {folder.name}: {status}", flush=True)
        return status

    with ThreadPoolExecutor(args.workers) as pool:
        statuses = list(pool.map(task, todo))

    failed = sum(s.startswith("FAILED") for s in statuses)
    differ = sum(s.startswith("differs") for s in statuses)
    print(f"\n{len(statuses) - failed - differ} built, {differ} differ from the paper's meshes, {failed} failed")
    if differ:
        print("A mesh that differs was built from an FBX that is not the one the paper used (e.g. re-exported by "
              "Mixamo since); its files are written anyway.")
    if missing:
        print(f"{len(missing)} Mixamo FBXs not found in {args.mixamo}: " + ", ".join(sorted(missing)))
        print("Download them from https://www.mixamo.com (Characters, Download: FBX Binary, T-pose) and rerun.")
    sys.exit(1 if failed or missing else 0)


if __name__ == "__main__":
    main()
