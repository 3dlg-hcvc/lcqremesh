#!/usr/bin/env bash
# Install LCQRemesh and CrossLift:
#
#   1. fetch the git submodules (AutoRemesher, libQEx, OpenMesh; CrossLift)
#   2. create (or update) the conda environment `lcqremesh` from environment.yml, with the package installed
#   3. build the C++ drivers into cpp/build/
#   4. set up CrossLift in third_party/crosslift with its own uv environment (installing uv if needed)
#
#   ./install.sh [--no-crosslift] [--env NAME]
#
# --no-crosslift skips CrossLift: you then pass a cross field to `lcqremesh --field`.
# Needs conda (or mamba) and git. CrossLift also needs an NVIDIA GPU with a CUDA 12 toolkit (nvcc), found on the
# PATH, in $CUDA_HOME or in /usr/local/cuda; its renders are sent to Gemini, with the key in $GOOGLE_API_KEY.
set -euo pipefail

ENV_NAME=lcqremesh
CROSSLIFT=1
while [[ $# -gt 0 ]]; do
  case $1 in
    --no-crosslift) CROSSLIFT=0 ;;
    --env) ENV_NAME=$2; shift ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
  esac
  shift
done

ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# --- 1. submodules -------------------------------------------------------------------------------
step "Fetching submodules"
git submodule update --init --recursive cpp/third_party
if [[ $CROSSLIFT == 1 ]]; then
  git submodule update --init --recursive third_party/crosslift
fi

# --- 2. conda environment ------------------------------------------------------------------------
CONDA=$(command -v mamba || command -v conda || true)
[[ -n $CONDA ]] || fail "conda not found: install Miniforge (https://github.com/conda-forge/miniforge) and rerun"
if "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  step "Updating conda environment '$ENV_NAME'"
  "$CONDA" env update -n "$ENV_NAME" -f environment.yml
else
  step "Creating conda environment '$ENV_NAME'"
  "$CONDA" env create -n "$ENV_NAME" -f environment.yml
fi
in_env() { "$CONDA" run -n "$ENV_NAME" --no-capture-output "$@"; }

# --- 3. C++ drivers ------------------------------------------------------------------------------
step "Building the C++ drivers"
in_env bash cpp/build.sh

# --- 4. CrossLift --------------------------------------------------------------------------------
if [[ $CROSSLIFT == 1 ]]; then
  step "Setting up CrossLift"
  if ! command -v uv > /dev/null; then
    echo "installing uv (https://docs.astral.sh/uv/) into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=$HOME/.local/bin:$PATH
  fi
  # nvdiffrast compiles its CUDA extension against the local toolkit, which has to be CUDA 12 (CrossLift's torch is
  # built for CUDA 12.1)
  if ! command -v nvcc > /dev/null; then
    for home in "${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-12; do
      if [[ -n $home && -x $home/bin/nvcc ]]; then export CUDA_HOME=$home PATH=$home/bin:$PATH; break; fi
    done
  fi
  command -v nvcc > /dev/null || fail "CrossLift needs the CUDA 12 toolkit (nvcc): install it or set CUDA_HOME; \
or rerun with --no-crosslift"
  export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
  version=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
  [[ $version == 12 ]] || fail "CrossLift needs CUDA 12, found nvcc for CUDA $version (set CUDA_HOME to a CUDA 12 toolkit)"
  (cd third_party/crosslift && uv sync --extra gemini)
  if [[ -n ${GOOGLE_API_KEY:-} && ! -f third_party/crosslift/.env ]]; then
    echo "GOOGLE_API_KEY=$GOOGLE_API_KEY" > third_party/crosslift/.env
    echo "wrote GOOGLE_API_KEY into third_party/crosslift/.env"
  fi
fi

step "Done"
echo "  conda activate $ENV_NAME"
if [[ $CROSSLIFT == 1 ]]; then
  echo "  lcqremesh mesh.obj -o out/ --quads 5000"
  [[ -n ${GOOGLE_API_KEY:-} || -f third_party/crosslift/.env ]] || echo "  (CrossLift asks Gemini: export GOOGLE_API_KEY=... first)"
else
  echo "  lcqremesh mesh.obj --field field.npz -o out/ --quads 5000"
fi
