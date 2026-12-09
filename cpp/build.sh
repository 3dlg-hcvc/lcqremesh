#!/usr/bin/env bash
# Build the C++ drivers into cpp/build/:
#
#   ring_parameterizer  AutoRemesher's MIQ-style parameterization, with closed loops held as linear constraints
#   qex_extract         libQEx quad extraction on the resulting integer-grid map
#   autoremesher_field  AutoRemesher's own cross field (`lcqremesh --field autoremesher`)
#
# Sources of OpenMesh, libQEx and AutoRemesher are git submodules under cpp/third_party/.
# Needs CMake >= 3.20, a C++17 compiler, TBB and zlib.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=$HERE/build
JOBS=${JOBS:-$(nproc)}
mkdir -p "$BUILD"

# OpenMesh 8.1 and libQEx ask for a CMake older than 3.5, which CMake 4 refuses unless told what
# policy level to assume; older CMakes ignore the setting.
OLD_CMAKE=-DCMAKE_POLICY_VERSION_MINIMUM=3.5
if [[ ! -f $BUILD/openmesh-install/lib/libOpenMeshCore.a ]]; then
  cmake -S "$HERE/third_party/OpenMesh" -B "$BUILD/OpenMesh" -DCMAKE_BUILD_TYPE=Release $OLD_CMAKE \
    -DBUILD_APPS=OFF -DOPENMESH_DOCS=OFF -DOPENMESH_BUILD_UNIT_TESTS=OFF \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_PREFIX="$BUILD/openmesh-install"
  cmake --build "$BUILD/OpenMesh" -j "$JOBS" --target install
fi
if [[ ! -f $BUILD/libQEx/libQExStatic.a ]]; then
  cmake -S "$HERE/third_party/libQEx" -B "$BUILD/libQEx" -DCMAKE_BUILD_TYPE=Release $OLD_CMAKE \
    -DOPENMESH_INCLUDE_DIR="$BUILD/openmesh-install/include" \
    -DOPENMESH_LIBRARY_DIR="$BUILD/openmesh-install/lib"
  cmake --build "$BUILD/libQEx" -j "$JOBS" --target QExStatic
fi

cmake -S "$HERE" -B "$BUILD/drivers" -DCMAKE_BUILD_TYPE=Release \
  -DOPENMESH_DIR="$BUILD/openmesh-install" -DLIBQEX_BUILD="$BUILD/libQEx" \
  -DCMAKE_PREFIX_PATH="${CONDA_PREFIX:-}"
cmake --build "$BUILD/drivers" -j "$JOBS"
for target in ring_parameterizer qex_extract autoremesher_field; do
  cp "$BUILD/drivers/$target" "$BUILD/$target"
done
echo "built: $BUILD/ring_parameterizer $BUILD/qex_extract $BUILD/autoremesher_field"
