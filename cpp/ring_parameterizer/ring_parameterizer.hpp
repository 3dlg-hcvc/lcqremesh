// MIQ-style integer-grid parameterization on a supplied cross field, with closed rings.
//
// A modified copy of AutoRemesher's QuadParameterizer (commit 3cb2012, MIT licence; see
// ring_parameterizer.cpp): the same brushed field, corner rotations, hard-edge constraints,
// curl correction and mixed-integer rounding, plus one linear constraint per ring -- its
// transverse translational period is zero, while its circumferential period stays free. A
// ring held this way is a closed iso-line of the map, so the extracted quads can carry it as
// an edge loop.
//
// A ring is constrained only if the field's axis, carried round it, returns unchanged and its
// transverse period on the continuous (unrounded) map is within `maxHolonomy`: beyond that it
// is a spiral the field does not close. Triangles the rounding folds are left to the
// extractor, as upstream leaves them.
//
// With a mirror (Options::mirrorFace) the mesh is its own mirror image and so is the map: each
// face's corners are its image's, reflected by a symmetry of the grid. Along the plane this
// makes the map a grid line -- or, where the field crosses the plane at 45 degrees, a diagonal
// through grid points. The whole mesh is solved at once, so the plane is not a boundary: the
// quads run across it as across any other line.
#pragma once
#include <AutoRemesher/QuadParameterizer>
#include <AutoRemesher/Vector3>
#include <array>
#include <cstddef>
#include <vector>

namespace ring_parameterizer {

struct Ring {
    std::vector<size_t> faces;          // a closed dual cycle
    AutoRemesher::Vector3 direction;    // the field line's heading in faces[0]
    double maxHolonomy;                 // in quads
};

struct Options {
    double minimumCrease = 0.0;         // in quad edges: shorter hard-edge chains are left free
    // A mirror-symmetric mesh: per face, its mirror image, and per corner, the corner of that
    // face at the mirror image of its vertex; and the plane's normal. Empty: no mirror.
    std::vector<size_t> mirrorFace;
    std::vector<std::array<size_t, 3>> mirrorCorner;
    AutoRemesher::Vector3 mirrorNormal;
};

struct Result {
    AutoRemesher::QuadParameterizer::Result parameterization;  // corner UVs and singular vertices
    std::vector<double> ringHolonomy;   // transverse period on the continuous parameterization
    std::vector<bool> ringConstrained;
    std::vector<double> ringResidual;   // transverse period after rounding
    size_t mirrorTurnsSet = 0;          // mirror-side edge turns that differed from their image's, set to it
    double mirrorResidual = 0.0;        // largest gap between a corner and its image's reflection, in quads
    bool converged = false;             // the mixed-integer rounding converged
};

// `guidance` holds one field direction per triangle; `scale` is the quad edge length where
// faceScaling is 1 (an empty faceScaling means 1 everywhere). Edges creased past
// `hardEdgeDegrees`, and boundary edges, are held to grid lines.
bool parameterize(const std::vector<AutoRemesher::Vector3>& vertices,
    const std::vector<std::vector<size_t>>& triangles,
    const std::vector<AutoRemesher::Vector3>& guidance, double scale, double hardEdgeDegrees,
    const std::vector<double>& faceScaling, const std::vector<Ring>& rings, const Options& options,
    Result* result);

}
