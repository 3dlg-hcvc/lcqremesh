# The C++ drivers LCQRemesh calls. Configure through build.sh, which first builds OpenMesh and libQEx.
cmake_minimum_required(VERSION 3.20)
project(lcqremesh_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
set(OPENMESH_DIR "" CACHE PATH "OpenMesh 8.1 install prefix")
set(LIBQEX_BUILD "" CACHE PATH "libQEx build directory holding libQExStatic.a")

# libQEx on an integer-grid map computed in Python (per-corner UVs).
add_executable(qex_extract qex_extract/main.cpp)
target_include_directories(qex_extract PRIVATE common ${THIRD_PARTY}/libQEx/interfaces/c ${OPENMESH_DIR}/include)
target_link_libraries(qex_extract PRIVATE ${LIBQEX_BUILD}/libQExStatic.a ${OPENMESH_DIR}/lib/libOpenMeshCore.a)

# AutoRemesher's MIQ-style parameterization with the loop constraints, on AutoRemesher's core sources.
set(AR ${THIRD_PARTY}/autoremesher)
add_executable(ring_parameterizer ring_parameterizer/main.cpp ring_parameterizer/ring_parameterizer.cpp
  ${AR}/src/AutoRemesher/surfacemesh.cpp
  ${AR}/src/AutoRemesher/constrainedleastsquares.cpp
  ${AR}/src/AutoRemesher/mixedintegerleastsquares.cpp
  ${AR}/src/AutoRemesher/quadextractor.cpp
  ${AR}/src/AutoRemesher/positionkey.cpp
  ${AR}/src/AutoRemesher/meshseparator.cpp
  ${AR}/thirdparty/isotropicremesher/axisalignedboundingboxtree.cpp)
target_include_directories(ring_parameterizer PRIVATE common ring_parameterizer ${AR}/include ${AR}/thirdparty/eigen
  ${AR}/thirdparty/isotropicremesher)
target_compile_definitions(ring_parameterizer PRIVATE NDEBUG _USE_MATH_DEFINES)
target_compile_options(ring_parameterizer PRIVATE -O3 -funroll-loops -w)
target_link_libraries(ring_parameterizer PRIVATE tbb pthread z dl)

# AutoRemesher as released (its isotropic resample and frame field), for `lcqremesh --field autoremesher`.
add_executable(autoremesher_field autoremesher_field/main.cpp
  ${AR}/src/AutoRemesher/autoremesher.cpp
  ${AR}/src/AutoRemesher/isotropicremesher.cpp
  ${AR}/src/AutoRemesher/parameterizer.cpp
  ${AR}/src/AutoRemesher/surfacemesh.cpp
  ${AR}/src/AutoRemesher/singularitysimplifier.cpp
  ${AR}/src/AutoRemesher/constrainedleastsquares.cpp
  ${AR}/src/AutoRemesher/mixedintegerleastsquares.cpp
  ${AR}/src/AutoRemesher/framefield.cpp
  ${AR}/src/AutoRemesher/quadparameterizer.cpp
  ${AR}/src/AutoRemesher/quadextractor.cpp
  ${AR}/src/AutoRemesher/positionkey.cpp
  ${AR}/src/AutoRemesher/meshseparator.cpp
  ${AR}/thirdparty/isotropicremesher/isotropicremesher.cpp
  ${AR}/thirdparty/isotropicremesher/isotropichalfedgemesh.cpp
  ${AR}/thirdparty/isotropicremesher/axisalignedboundingboxtree.cpp
  ${AR}/thirdparty/meshoptimizer/src/simplifier.cpp
  ${AR}/thirdparty/meshoptimizer/src/indexgenerator.cpp)
target_include_directories(autoremesher_field PRIVATE common ${AR}/include ${AR}/thirdparty/eigen
  ${AR}/thirdparty/isotropicremesher ${AR}/thirdparty/meshoptimizer/src)
target_compile_definitions(autoremesher_field PRIVATE NDEBUG _USE_MATH_DEFINES)
target_compile_options(autoremesher_field PRIVATE -O3 -funroll-loops -w)
target_link_libraries(autoremesher_field PRIVATE tbb pthread z dl)
