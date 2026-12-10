# LCQRemesh: Loop-Constrained Quad Remeshing for Animation

[![Project Page](https://img.shields.io/badge/Project%20Page-84C0B8?style=for-the-badge)](https://3dlg-hcvc.github.io/lcqremesh)
[![arXiv](https://img.shields.io/badge/arXiv-2612.14255-b31b1b.svg?style=for-the-badge)](https://arxiv.org/abs/2612.14255)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/datasets/3dlg-hcvc/lcqremesh)

![Teaser](docs/visuals/teaser.png)

LCQRemesh turns a triangle mesh into an animation-ready quad mesh whose edges form closed edge loops around
features such as eyes, mouths and limbs. It 

1. **processes the field**: replaces low-confidence directions with principal curvature directions, aligns it
   with boundaries using collars of concentric rings, cancels close singularity pairs and moves singularities off
   boundaries;
2. **extracts loops**: traces closed field lines and groups them into families;
3. **enforces the loops** as linear constraints in a mixed-integer global parameterization (based on MIQ, as
   implemented in AutoRemesher), and extracts the quads with libQEx.

Mirror-symmetric inputs are meshed exactly symmetric.

## Installation

Linux with conda (or mamba) and git. For CrossLift, also an NVIDIA GPU with the CUDA 12 toolkit.

```sh
git clone https://github.com/3dlg-hcvc/lcqremesh.git && cd lcqremesh
export GOOGLE_API_KEY=...   # optional: CrossLift's Gemini key, stored in third_party/crosslift/.env
./install.sh                # or ./install.sh --no-crosslift
```

`install.sh` fetches the submodules, creates the conda environment `lcqremesh` (`--env NAME` for another name) with
the package installed, builds the C++ drivers into `cpp/build/`, sets up
[CrossLift](https://github.com/threedle/crosslift) in `third_party/crosslift` with its own environment (installing
[uv](https://docs.astral.sh/uv/) if needed). With `--no-crosslift` it skips CrossLift, and you pass your own cross
field to `lcqremesh`.

## Usage

```sh
conda activate lcqremesh
lcqremesh mesh.obj -o out/ --quads 5000
```

This runs CrossLift on `mesh.obj` (renders, VLM drawings, field solve; written to `out/crosslift/`), then
remeshes. Without CrossLift (no GPU or Gemini key), use AutoRemesher's own cross field instead, or pass a field you
already have:

```sh
lcqremesh mesh.obj --field autoremesher -o out/ --quads 5000
lcqremesh mesh.obj --field field.npz -o out/ --quads 5000
```

The input is a triangle mesh (`.obj` or `.ply`); open boundaries are allowed. The field is per face, as
`.npz` with `direction_u` (F×3) and optionally `confidence` (F), as a Directional `.rawfield`, or as a QuadWild
`.rosy`. Without a confidence, the curvature blend is skipped.

Outputs in `out/`:

| file | contents |
| --- | --- |
| `quads.obj` | the quad mesh |
| `report.json` | quad count, closed edge loops and their families, irregular vertices, quality, the scores of every collar size tried |
| `field.npz` | the processed per-face field the quads follow |
| `config.yaml` | the parameters used |
| `loops_*.png` | with `--render`: the quads with their closed edge loops in red |

Useful options: `--no-symmetry`, `--render`, `--set workers=4` (one process per candidate collar size, 8 in total
on a symmetric input), and `--config my.yaml` / `--set key=value` for any parameter in
[`lcqremesh/default.yaml`](lcqremesh/default.yaml). A mesh of a few thousand quads takes about one to three
minutes on 10 cores.

## Data preparation

The [dataset](https://huggingface.co/datasets/3dlg-hcvc/lcqremesh) has one folder per mesh, with `source.fbx` or
`source.blend` (the original asset), `preprocessed_source.obj` (the remeshing input),
`scaled_ground_truth_source.obj` (the artist's mesh) and `recipe.json`. Mixamo's license does not allow sharing its
meshes, so you download those 80 characters yourself and the script below builds their files:

1. Run `./install.sh` and `conda activate lcqremesh` (Blender itself is not needed).
2. Request access on the dataset page, then `hf auth login`.
3. Download the Mixamo characters listed in the dataset's `metadata.csv` from [Mixamo](https://www.mixamo.com)
   (Characters → Download, format FBX Binary, pose T-pose) into one folder, and run:

```sh
python data/prepare.py --mixamo /path/to/mixamo_fbx_folder    # writes data/lcqremesh/ (--out for another folder)
```

## Repository layout

```
lcqremesh/
  cli.py            the `lcqremesh` command
  remesher.py       the pipeline: load, process the field, mesh every candidate, keep the best, write
  candidates.py     field processing per collar size, coverage refinement, choosing the most varied loops
  symmetry.py       mirror planes, halves welded to their mirror image, symmetric fields and quads
  crosslift.py      running CrossLift and reading its field
  render.py         renders of the quads and their edge loops (polyscope)
  default.yaml      parameters
  field/            field I/O, curvature directions, boundary alignment and collars, singularity moves
  loops/            field-line tracing and loop families
  mesh/             mesh I/O and topology, triangle clean-up, closest-point queries, quality measures
  param/            seamless map, calls to the C++ parameterizer and extractor, relaxation, untangling
data/                   prepare.py: downloads the dataset and builds its Mixamo meshes
cpp/
  ring_parameterizer/   AutoRemesher's MIQ-style parameterization with the loop constraints
  qex_extract/          libQEx quad extraction
  third_party/          AutoRemesher, libQEx, OpenMesh (git submodules)
third_party/crosslift/  CrossLift (git submodule)
docs/                   project page (GitHub Pages)
install.sh              installs everything
```
## Citation

```bibtex
@article{fokin2026lcqremesh,
  title   = {{LCQRemesh}: Loop-Constrained Quad Remeshing for Animation},
  author  = {Fokin, Egor and Faghihy, Arya and Tam, Hou In Ivan and Savva, Manolis},
  journal = {arXiv preprint arXiv:2612.14255},
  year    = {2026}
}
```

## Acknowledgements

LCQRemesh builds on [CrossLift](https://github.com/threedle/crosslift),
[AutoRemesher](https://github.com/huxingyi/autoremesher), [libQEx](https://github.com/hcebke/libQEx),
[OpenMesh](https://www.graphics.rwth-aachen.de/software/openmesh/) and
[potpourri3d](https://github.com/nmwsharp/potpourri3d).
