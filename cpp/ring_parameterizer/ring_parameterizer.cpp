/*
 *  Modified copy of AutoRemesher's src/AutoRemesher/quadparameterizer.cpp at commit 3cb2012
 *  (https://github.com/huxingyi/autoremesher, MIT licence): the MIQ-style parameterizer takes
 *  the cross field as given and also closes supplied rings (see ring_parameterizer.hpp),
 *  optionally on a mirror-symmetric mesh. The main changes are commented in place. Original
 *  notice follows.
 *
 *  Copyright (c) 2026 Jeremy HU <jeremy-at-dust3d dot org>. All rights reserved.
 *
 *  Permission is hereby granted, free of charge, to any person obtaining a copy
 *  of this software and associated documentation files (the "Software"), to deal
 *  in the Software without restriction, including without limitation the rights
 *  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *  copies of the Software, and to permit persons to whom the Software is
 *  furnished to do so, subject to the following conditions:
 *
 *  The above copyright notice and this permission notice shall be included in all
 *  copies or substantial portions of the Software.
 *
 *  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *  SOFTWARE.
 */
#include <AutoRemesher/ConstrainedLeastSquares>
#include <AutoRemesher/MixedIntegerLeastSquares>
#include "ring_parameterizer.hpp"
#include <AutoRemesher/SurfaceMesh>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <queue>
#include <utility>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

namespace ring_parameterizer {
using namespace AutoRemesher;
namespace {
    Vector3 unit(const Vector3& v, const Vector3& fallback)
    {
        return v.length() < 1e-12 ? fallback.normalized() : v.normalized();
    }

    int edgeQuarterTurn(const SurfaceMesh& mesh, size_t corner,
        const std::vector<Vector3>& field, const std::vector<Vector3>& normals)
    {
        const size_t opposite = mesh.oppositeCorner(corner);
        if (opposite == SurfaceMesh::npos)
            return 0;
        const size_t f = mesh.cornerFace(corner), g = mesh.cornerFace(opposite);
        if (f > g) {
            const int r = edgeQuarterTurn(mesh, opposite, field, normals);
            return (4 - r) % 4;
        }
        size_t v0 = mesh.cornerVertex(corner), v1 = mesh.cornerVertex(mesh.nextCorner(corner));
        if (v1 < v0)
            std::swap(v0, v1);
        const Vector3 e = unit(mesh.position(v1) - mesh.position(v0), Vector3(1, 0, 0));
        const Vector3 y0 = unit(Vector3::crossProduct(normals[f], e), Vector3(0, 1, 0));
        const Vector3 yg = unit(Vector3::crossProduct(normals[g], e), Vector3(0, 1, 0));
        const double a0 = std::atan2(Vector3::dotProduct(field[f], y0), Vector3::dotProduct(field[f], e));
        int best = 0;
        double bestError = 1e100;
        Vector3 candidate = field[g];
        for (int r = 0; r < 4; ++r) {
            const double ag = std::atan2(Vector3::dotProduct(candidate, yg), Vector3::dotProduct(candidate, e));
            double d = std::fabs(a0 - ag);
            while (d > M_PI)
                d = std::fabs(d - 2.0 * M_PI);
            if (d < bestError) {
                bestError = d;
                best = r;
            }
            candidate = Vector3::crossProduct(normals[g], candidate);
        }
        return best;
    }

    enum EdgeConstraint { ConstraintNone = 0,
        ConstraintU = 1,
        ConstraintV = 2 };
    int edgeConstraint(const SurfaceMesh& mesh, size_t c, const std::vector<Vector3>& field,
        const std::vector<Vector3>& normals, double hardEdgeDegrees)
    {
        if (mesh.oppositeCorner(c) != SurfaceMesh::npos && std::fabs(mesh.normalAngle(c)) * 180.0 / M_PI < hardEdgeDegrees)
            return ConstraintNone;
        const size_t f = mesh.cornerFace(c);
        const Vector3 edge = unit(mesh.edgeVector(c), Vector3(1, 0, 0));
        const Vector3 b = unit(field[f], edge);
        const Vector3 br = unit(Vector3::crossProduct(normals[f], b), Vector3(0, 1, 0));
        // Changed from upstream: a boundary edge always follows the nearer axis. The field
        // is expected to run along boundaries already, but a boundary's triangle edges can
        // zigzag past upstream's 10-degree tolerance, and boundary edges left free make the
        // extractor patch the boundary with valence-3 vertices.
        if (mesh.oppositeCorner(c) == SurfaceMesh::npos)
            return std::fabs(Vector3::dotProduct(edge, b)) >= std::fabs(Vector3::dotProduct(edge, br)) ? ConstraintV : ConstraintU;
        const bool alongB = std::acos(std::max(-1.0, std::min(1.0, std::fabs(Vector3::dotProduct(edge, b))))) < 10.0 * M_PI / 180.0;
        const bool alongBr = std::acos(std::max(-1.0, std::min(1.0, std::fabs(Vector3::dotProduct(edge, br))))) < 10.0 * M_PI / 180.0;
        if (alongB == alongBr)
            return ConstraintNone;
        return alongB ? ConstraintV : ConstraintU;
    }

    // Options::mirrorFace, checked. A face numbered below its image is a primary: the map's equations
    // tie each primary's corners to its image's.
    struct Mirror {
        std::vector<size_t> face;
        std::vector<std::array<size_t, 3>> corner;
        bool enabled() const { return !face.empty(); }
    };

    struct ParameterizationContext {
        const SurfaceMesh& mesh;
        const std::vector<Vector3>& field;
        const std::vector<Vector3>& normals;
        const std::vector<int>& rotation;
        const std::vector<char>& seam;
        const std::vector<signed char>& cornerConstraints;
        const std::vector<double>& scalingU;
        const std::vector<double>& scalingV;
        const std::vector<double>* faceScaling;
        double scale;
        const Mirror& mirror;
    };

    // Changed from upstream: the guidance field is always supplied (one direction per face),
    // so upstream's fallback to an arbitrary tangent axis is gone.
    void initializeFieldAndNormals(const SurfaceMesh& mesh, const std::vector<Vector3>& guidance,
        std::vector<Vector3>* normals, std::vector<Vector3>* field)
    {
        normals->assign(mesh.faceCount(), Vector3());
        field->resize(mesh.faceCount());
        tbb::parallel_for(tbb::blocked_range<size_t>(0, mesh.faceCount()), [&](const tbb::blocked_range<size_t>& range) {
            for (size_t faceIndex = range.begin(); faceIndex != range.end(); ++faceIndex) {
                (*normals)[faceIndex] = unit(mesh.faceNormal(faceIndex), Vector3(0, 0, 1));
                (*field)[faceIndex] = unit(guidance[faceIndex], mesh.edgeVector(3 * faceIndex));
            }
        });
    }

    void brushFieldAlongSpanningTree(const SurfaceMesh& mesh, const std::vector<Vector3>& normals,
        std::vector<Vector3>* field)
    {
        std::vector<char> seen(mesh.faceCount(), 0);
        if (mesh.faceCount() != 0) {
            std::queue<size_t> q;
            q.push(0);
            seen[0] = 1;
            while (!q.empty()) {
                size_t f = q.front();
                q.pop();
                for (size_t l = 0; l < 3; ++l) {
                    size_t c = 3 * f + l, oc = mesh.oppositeCorner(c);
                    if (oc == SurfaceMesh::npos)
                        continue;
                    size_t g = mesh.cornerFace(oc);
                    if (!seen[g]) {
                        int turns = edgeQuarterTurn(mesh, c, *field, normals);
                        Vector3 brushed = (*field)[g];
                        for (int k = 0; k < turns; ++k)
                            brushed = Vector3::crossProduct(normals[g], brushed);
                        (*field)[g] = unit(brushed, mesh.edgeVector(3 * g));
                        seen[g] = 1;
                        q.push(g);
                    }
                }
            }
        }
    }

    std::vector<int> computeCornerRotations(const SurfaceMesh& mesh,
        const std::vector<Vector3>& field, const std::vector<Vector3>& normals)
    {
        const size_t corners = mesh.cornerCount();
        std::vector<int> rotation(corners, 0);
        for (size_t c = 0; c < corners; ++c) {
            const size_t oc = mesh.oppositeCorner(c);
            if (oc == SurfaceMesh::npos)
                continue;
            rotation[c] = edgeQuarterTurn(mesh, c, field, normals);
        }
        return rotation;
    }

    std::vector<signed char> computeCornerConstraints(const SurfaceMesh& mesh,
        const std::vector<Vector3>& field, const std::vector<Vector3>& normals, double hardEdgeDegrees)
    {
        const size_t corners = mesh.cornerCount();
        std::vector<signed char> cornerConstraints(corners, ConstraintNone);
        tbb::parallel_for(tbb::blocked_range<size_t>(0, corners), [&](const tbb::blocked_range<size_t>& range) {
            for (size_t c = range.begin(); c != range.end(); ++c)
                cornerConstraints[c] = static_cast<signed char>(edgeConstraint(mesh, c, field, normals, hardEdgeDegrees));
        });
        return cornerConstraints;
    }

    // Changed from upstream: a crease -- a connected chain of edges creased past `hardEdgeDegrees` --
    // shorter than `minimumLength` (in units of the quad edge where faceScaling is 1) is
    // not held to a grid line. Such a crease is below the grid's resolution: short pieces
    // held to grid lines of their own fold the parameterization between them.
    void releaseShortCreases(const SurfaceMesh& mesh, double hardEdgeDegrees, double scale,
        double minimumLength, std::vector<signed char>* cornerConstraints)
    {
        std::vector<size_t> parent(mesh.vertexCount());
        for (size_t v = 0; v < parent.size(); ++v)
            parent[v] = v;
        const auto find = [&](size_t v) {
            while (parent[v] != v)
                v = parent[v] = parent[parent[v]];
            return v;
        };
        std::vector<char> creased(mesh.cornerCount(), 0);
        for (size_t c = 0; c < mesh.cornerCount(); ++c) {
            if (mesh.oppositeCorner(c) == SurfaceMesh::npos
                || std::fabs(mesh.normalAngle(c)) * 180.0 / M_PI < hardEdgeDegrees)
                continue;
            creased[c] = 1;
            parent[find(mesh.cornerVertex(c))] = find(mesh.cornerVertex(mesh.nextCorner(c)));
        }
        std::vector<double> length(mesh.vertexCount(), 0.0);
        for (size_t c = 0; c < mesh.cornerCount(); ++c)
            if (creased[c] && mesh.oppositeCorner(c) > c)
                length[find(mesh.cornerVertex(c))] += mesh.edgeVector(c).length() / scale;
        for (size_t c = 0; c < mesh.cornerCount(); ++c)
            if (creased[c] && length[find(mesh.cornerVertex(c))] < minimumLength)
                (*cornerConstraints)[c] = ConstraintNone;
    }


    const double quarterTurn[4][2][2] = {
        { { 1, 0 }, { 0, 1 } },
        { { 0, 1 }, { -1, 0 } },
        { { -1, 0 }, { 0, -1 } },
        { { 0, -1 }, { 1, 0 } }
    };

    // Mirror symmetry (added; also brushMirrored, mirrorTurns, computeMirroredSeam).
    // The mirror's faces, checked: each the image of its image, and each corner's image a corner of
    // the image face. False when not.
    bool checkMirror(const SurfaceMesh& mesh, const Options& options, Mirror* mirror)
    {
        const size_t faces = mesh.faceCount();
        if (options.mirrorFace.size() != faces || options.mirrorCorner.size() != faces) {
            std::cerr << "mirror: one entry per face wanted\n";
            return false;
        }
        mirror->face = options.mirrorFace;
        mirror->corner = options.mirrorCorner;
        for (size_t f = 0; f < faces; ++f) {
            const size_t image = mirror->face[f];
            if (image >= faces || image == f || mirror->face[image] != f) {
                std::cerr << "mirror: face " << f << " has no mirror image\n";
                return false;
            }
            for (size_t l = 0; l < 3; ++l) {
                const size_t k = mirror->corner[f][l];
                if (k > 2 || mirror->corner[image][k] != l) {
                    std::cerr << "mirror: corner " << l << " of face " << f << " has no image\n";
                    return false;
                }
            }
        }
        return true;
    }

    // The field brushed as brushFieldAlongSpanningTree does, over the primaries alone -- from each
    // primary not yet reached, so every piece of a side is one tree -- and each image face's field
    // the mirror image of its primary's, axis for axis. Brushed over the whole mesh instead, the
    // tree crosses the plane and a side's own edges of zero turn leave it in pieces, each a seam
    // apart, across which the map slides freely and rings fail to close. Mirrored axis for axis,
    // the reflection taking a primary's coordinates to its image's is the same everywhere -- u
    // kept, v reversed, for v = n x u with the image's normal the mirror image of its primary's.
    void brushMirrored(const SurfaceMesh& mesh, const std::vector<Vector3>& normals, const Mirror& mirror,
        const Vector3& planeNormal, std::vector<Vector3>* field)
    {
        const auto primary = [&](size_t f) { return mirror.face[f] > f; };
        std::vector<char> seen(mesh.faceCount(), 0);
        for (size_t seed = 0; seed < mesh.faceCount(); ++seed) {
            if (!primary(seed) || seen[seed])
                continue;
            std::queue<size_t> q;
            q.push(seed);
            seen[seed] = 1;
            while (!q.empty()) {
                const size_t f = q.front();
                q.pop();
                for (size_t l = 0; l < 3; ++l) {
                    const size_t c = 3 * f + l, oc = mesh.oppositeCorner(c);
                    if (oc == SurfaceMesh::npos)
                        continue;
                    const size_t g = mesh.cornerFace(oc);
                    if (!primary(g) || seen[g])
                        continue;
                    const int turns = edgeQuarterTurn(mesh, c, *field, normals);
                    Vector3 brushed = (*field)[g];
                    for (int k = 0; k < turns; ++k)
                        brushed = Vector3::crossProduct(normals[g], brushed);
                    (*field)[g] = unit(brushed, mesh.edgeVector(3 * g));
                    seen[g] = 1;
                    q.push(g);
                }
            }
        }
        const Vector3 normal = planeNormal.normalized();
        for (size_t f = 0; f < mesh.faceCount(); ++f)
            if (primary(f)) {
                const Vector3& u = (*field)[f];
                (*field)[mirror.face[f]] = unit(u - normal * (2.0 * Vector3::dotProduct(u, normal)), u);
            }
    }

    // The corner of a primary face's image along the image of corner c's edge, run the other way:
    // the mirror reverses the faces' order.
    size_t mirrorEdge(const Mirror& mirror, size_t c)
    {
        const size_t f = c / 3, l = c % 3;
        return 3 * mirror.face[f] + mirror.corner[f][(l + 1) % 3];
    }

    // The image side's edge turns and held grid lines made its primaries': the turn mirrored, the
    // line the same axis. Worked out apart, a turn near 45 degrees can round one way on one side and
    // the other way on the other, and no map is then its own mirror image. Returns how many turns
    // that changed.
    size_t mirrorTurns(const SurfaceMesh& mesh, const Mirror& mirror, std::vector<int>* rotation,
        std::vector<signed char>* constraints)
    {
        size_t changed = 0;
        for (size_t c = 0; c < mesh.cornerCount(); ++c) {
            if (mirror.face[c / 3] < c / 3)
                continue;
            const size_t k = mirrorEdge(mirror, c);
            (*constraints)[k] = (*constraints)[c];
            const size_t oc = mesh.oppositeCorner(c), ok = mesh.oppositeCorner(k);
            if (oc == SurfaceMesh::npos || ok == SurfaceMesh::npos)
                continue;
            const int turned = (4 - ((*rotation)[c] % 4 + 4) % 4) % 4;
            changed += ((*rotation)[k] % 4 + 4) % 4 != turned;
            (*rotation)[k] = turned;
            (*rotation)[ok] = (4 - turned) % 4;
        }
        return changed;
    }

    // Curl correction: small per-face field rotations and anisotropic scalings, solved in least
    // squares, that make the scaled frame field closer to integrable across each edge.
    void applyCurlCorrection(const SurfaceMesh& mesh, const std::vector<Vector3>& normals,
        const std::vector<int>& rotation, const std::vector<signed char>& cornerConstraints,
        const std::vector<double>* faceScaling, double scale, double regularization,
        std::vector<double>* scalingU, std::vector<double>* scalingV,
        std::vector<Vector3>* field)
    {
        const size_t faceCount = mesh.faceCount();
        const bool hasFaceScaling = faceScaling && faceScaling->size() == faceCount;
        std::vector<double> su(faceCount), sv(faceCount);
        std::vector<Vector3> perpendicular(faceCount);
        for (size_t f = 0; f < faceCount; ++f) {
            const double faceScale = hasFaceScaling ? std::max(1e-12, (*faceScaling)[f]) : 1.0;
            su[f] = scale * faceScale * std::max(1e-12, (*scalingU)[f]);
            sv[f] = scale * faceScale * std::max(1e-12, (*scalingV)[f]);
            perpendicular[f] = unit(Vector3::crossProduct(normals[f], (*field)[f]),
                mesh.edgeVector(3 * f));
        }

        std::vector<char> anchored(faceCount, 0);
        for (size_t c = 0; c < mesh.cornerCount(); ++c)
            if (cornerConstraints[c] != ConstraintNone)
                anchored[mesh.cornerFace(c)] = 1;

        const auto request = [&](size_t corner, size_t face, double* constant,
                                 double* turnGradient, double* alongGradient, double* acrossGradient) {
            const Vector3 e = mesh.edgeVector(corner);
            const double along = Vector3::dotProduct((*field)[face], e);
            const double across = Vector3::dotProduct(perpendicular[face], e);
            constant[0] = along / su[face];
            constant[1] = across / sv[face];
            turnGradient[0] = across / su[face];
            turnGradient[1] = -along / sv[face];
            alongGradient[0] = -along / su[face];
            alongGradient[1] = 0.0;
            acrossGradient[0] = 0.0;
            acrossGradient[1] = -across / sv[face];
        };

        ConstrainedLeastSquares system(3 * faceCount);
        size_t edgeCount = 0;
        for (size_t c = 0; c < mesh.cornerCount(); ++c) {
            const size_t oc = mesh.oppositeCorner(c);
            if (oc == SurfaceMesh::npos || oc < c)
                continue;
            const size_t f = mesh.cornerFace(c), g = mesh.cornerFace(oc);
            const int r = (rotation[c] % 4 + 4) % 4;
            double here[2], hereTurn[2], hereAlong[2], hereAcross[2];
            double across[2], acrossTurn[2], acrossAlong[2], acrossAcross[2];
            request(c, f, here, hereTurn, hereAlong, hereAcross);
            request(oc, g, across, acrossTurn, acrossAlong, acrossAcross);
            const auto turned = [&](const double* value, size_t k) {
                return quarterTurn[r][k][0] * value[0] + quarterTurn[r][k][1] * value[1];
            };
            for (size_t k = 0; k < 2; ++k) {
                const double residual = here[k] + turned(across, k);
                system.addEnergy({ { 3 * f, hereTurn[k] },
                                     { 3 * f + 1, hereAlong[k] },
                                     { 3 * f + 2, hereAcross[k] },
                                     { 3 * g, turned(acrossTurn, k) },
                                     { 3 * g + 1, turned(acrossAlong, k) },
                                     { 3 * g + 2, turned(acrossAcross, k) } },
                    -residual, 1.0);
            }
            ++edgeCount;
        }
        if (0 == edgeCount)
            return;
        for (size_t f = 0; f < faceCount; ++f) {
            if (anchored[f])
                system.addConstraint({ { 3 * f, 1.0 } }, 0.0);
            else
                system.addEnergy({ { 3 * f, 1.0 } }, 0.0, regularization);
            system.addEnergy({ { 3 * f + 1, 1.0 } }, 0.0, regularization);
            system.addEnergy({ { 3 * f + 2, 1.0 } }, 0.0, regularization);
        }

        std::vector<double> correction;
        if (!system.solve(&correction) || correction.size() != 3 * faceCount)
            return;

        const double limit = .3, scaleLimit = std::log(1.5);
        for (size_t f = 0; f < faceCount; ++f) {
            const double angle = std::max(-limit, std::min(limit, correction[3 * f]));
            (*field)[f] = unit(std::cos(angle) * (*field)[f] + std::sin(angle) * perpendicular[f],
                (*field)[f]);
            (*scalingU)[f] *= std::exp(std::max(-scaleLimit, std::min(scaleLimit, correction[3 * f + 1])));
            (*scalingV)[f] *= std::exp(std::max(-scaleLimit, std::min(scaleLimit, correction[3 * f + 2])));
        }
        double areaBefore = 0.0, areaAfter = 0.0;
        for (size_t f = 0; f < faceCount; ++f) {
            const double faceScale = hasFaceScaling ? std::max(1e-12, (*faceScaling)[f]) : 1.0;
            const double area = Vector3::crossProduct(mesh.edgeVector(3 * f),
                -mesh.edgeVector(3 * f + 2))
                                    .length();
            areaBefore += area / (su[f] * sv[f]);
            su[f] = scale * faceScale * std::max(1e-12, (*scalingU)[f]);
            sv[f] = scale * faceScale * std::max(1e-12, (*scalingV)[f]);
            areaAfter += area / (su[f] * sv[f]);
        }
        if (areaBefore > 0.0 && areaAfter > 0.0) {
            const double factor = std::sqrt(areaAfter / areaBefore);
            for (size_t f = 0; f < faceCount; ++f) {
                (*scalingU)[f] *= factor;
                (*scalingV)[f] *= factor;
            }
        }
    }

    std::vector<char> computeSeam(const SurfaceMesh& mesh, const std::vector<int>& rotation)
    {
        const size_t corners = mesh.cornerCount();
        std::vector<char> insideBall(corners, 0), ballSeen(mesh.faceCount(), 0);
        if (mesh.faceCount() != 0) {
            std::queue<size_t> q;
            q.push(0);
            ballSeen[0] = 1;
            while (!q.empty()) {
                const size_t f = q.front();
                q.pop();
                for (size_t l = 0; l < 3; ++l) {
                    const size_t c = 3 * f + l, oc = mesh.oppositeCorner(c);
                    if (oc == SurfaceMesh::npos || rotation[c] != 0)
                        continue;
                    const size_t g = mesh.cornerFace(oc);
                    if (!ballSeen[g]) {
                        ballSeen[g] = 1;
                        q.push(g);
                        insideBall[c] = insideBall[oc] = 1;
                    }
                }
            }
        }
        std::vector<char> seam(corners, 0);
        for (size_t c = 0; c < corners; ++c)
            seam[c] = (mesh.oppositeCorner(c) == SurfaceMesh::npos || !insideBall[c]);
        std::vector<size_t> borderDegree(mesh.vertexCount(), 0);
        for (size_t c = 0; c < corners; ++c)
            if (seam[c])
                ++borderDegree[mesh.cornerVertex(c)];
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t c = 0; c < corners; ++c) {
                const size_t oc = mesh.oppositeCorner(c);
                if (oc == SurfaceMesh::npos || !seam[c] || rotation[c] != 0)
                    continue;
                const size_t v0 = mesh.cornerVertex(c);
                if (borderDegree[v0] != 1)
                    continue;
                const size_t v1 = mesh.cornerVertex(mesh.nextCorner(c));
                seam[c] = seam[oc] = 0;
                insideBall[c] = insideBall[oc] = 1;
                if (borderDegree[v0] > 0)
                    --borderDegree[v0];
                if (borderDegree[v1] > 0)
                    --borderDegree[v1];
                changed = true;
            }
        }
        return seam;
    }

    // computeSeam for a mirror: the ball grows over the primaries alone, from each not yet reached,
    // its seam is mirrored onto the images, and every edge on the plane is a seam. The two sides'
    // seams then tie each other's charts edge for edge.
    std::vector<char> computeMirroredSeam(const SurfaceMesh& mesh, const Mirror& mirror, const std::vector<int>& rotation)
    {
        const size_t corners = mesh.cornerCount();
        const auto primary = [&](size_t f) { return mirror.face[f] > f; };
        std::vector<char> insideBall(corners, 0), ballSeen(mesh.faceCount(), 0);
        for (size_t seed = 0; seed < mesh.faceCount(); ++seed) {
            if (!primary(seed) || ballSeen[seed])
                continue;
            std::queue<size_t> q;
            q.push(seed);
            ballSeen[seed] = 1;
            while (!q.empty()) {
                const size_t f = q.front();
                q.pop();
                for (size_t l = 0; l < 3; ++l) {
                    const size_t c = 3 * f + l, oc = mesh.oppositeCorner(c);
                    if (oc == SurfaceMesh::npos || rotation[c] != 0)
                        continue;
                    const size_t g = mesh.cornerFace(oc);
                    if (primary(g) && !ballSeen[g]) {
                        ballSeen[g] = 1;
                        q.push(g);
                        insideBall[c] = insideBall[oc] = 1;
                    }
                }
            }
        }
        std::vector<char> seam(corners, 0);
        for (size_t c = 0; c < corners; ++c)
            seam[c] = (mesh.oppositeCorner(c) == SurfaceMesh::npos || !insideBall[c]);
        std::vector<size_t> borderDegree(mesh.vertexCount(), 0);
        for (size_t c = 0; c < corners; ++c)
            if (seam[c] && primary(c / 3))
                ++borderDegree[mesh.cornerVertex(c)];
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t c = 0; c < corners; ++c) {
                const size_t oc = mesh.oppositeCorner(c);
                if (oc == SurfaceMesh::npos || !seam[c] || rotation[c] != 0 || !primary(c / 3) || !primary(oc / 3))
                    continue;
                const size_t v0 = mesh.cornerVertex(c);
                if (borderDegree[v0] != 1)
                    continue;
                const size_t v1 = mesh.cornerVertex(mesh.nextCorner(c));
                seam[c] = seam[oc] = 0;
                if (borderDegree[v0] > 0)
                    --borderDegree[v0];
                if (borderDegree[v1] > 0)
                    --borderDegree[v1];
                changed = true;
            }
        }
        for (size_t c = 0; c < corners; ++c)
            if (primary(c / 3)) {
                const size_t k = mirrorEdge(mirror, c);
                seam[k] = seam[c];
                if (mesh.oppositeCorner(k) != SurfaceMesh::npos)
                    seam[mesh.oppositeCorner(k)] = seam[c];
            }
        return seam;
    }

    void addRotationConstraints(MixedIntegerLeastSquares& s, size_t ax, size_t bx, int r, double sign)
    {
        r = (r % 4 + 4) % 4;
        if (r == 0) {
            s.addConstraint(ax, 1, bx, sign);
            s.addConstraint(ax + 1, 1, bx + 1, sign);
        } else if (r == 1) {
            s.addConstraint(ax, 1, bx + 1, sign);
            s.addConstraint(ax + 1, 1, bx, -sign);
        } else if (r == 2) {
            s.addConstraint(ax, 1, bx, -sign);
            s.addConstraint(ax + 1, 1, bx + 1, -sign);
        } else {
            s.addConstraint(ax, 1, bx + 1, -sign);
            s.addConstraint(ax + 1, 1, bx, sign);
        }
    }

    // Added: the perpendicular translational holonomy of a closed dual cycle as a row over
    // the corner uvs: sum over its faces of e_i . (x_i(exit) - x_i(entry)), with x_i
    // the face's chart at the midpoints of the edges the cycle crosses and e_i the
    // chart axis across the cycle, carried face to face through the rotations
    // (x_f = R x_g + t, so e_g = R^T e_f). Empty when the axis comes back turned.
    std::vector<std::pair<size_t, double>> ringRow(const SurfaceMesh& mesh, const std::vector<Vector3>& field,
        const std::vector<Vector3>& normals, const std::vector<int>& rotation, const Ring& ring)
    {
        const size_t n = ring.faces.size();
        if (n < 3)
            return {};
        const auto shared = [&](size_t f, size_t g) -> size_t {
            for (size_t l = 0; l < 3; ++l) {
                const size_t c = 3 * f + l, oc = mesh.oppositeCorner(c);
                if (oc != SurfaceMesh::npos && mesh.cornerFace(oc) == g)
                    return c;
            }
            return SurfaceMesh::npos;
        };
        const size_t f0 = ring.faces[0];
        const Vector3 left = Vector3::crossProduct(normals[f0], ring.direction);
        const Vector3 u = field[f0], v = Vector3::crossProduct(normals[f0], u);
        const double du = Vector3::dotProduct(left, u), dv = Vector3::dotProduct(left, v);
        double axis[2] = { 0, 0 };
        if (std::fabs(du) >= std::fabs(dv))
            axis[0] = du > 0 ? 1 : -1;
        else
            axis[1] = dv > 0 ? 1 : -1;
        const double first[2] = { axis[0], axis[1] };
        std::map<size_t, double> coefficients;
        for (size_t i = 0; i < n; ++i) {
            const size_t f = ring.faces[i], previous = ring.faces[(i + n - 1) % n], next = ring.faces[(i + 1) % n];
            const size_t entry = shared(f, previous), exit = shared(f, next);
            if (entry == SurfaceMesh::npos || exit == SurfaceMesh::npos)
                return {};
            for (size_t k = 0; k < 2; ++k) {
                if (axis[k] == 0)
                    continue;
                for (size_t c : { exit, mesh.nextCorner(exit) })
                    coefficients[2 * c + k] += .5 * axis[k];
                for (size_t c : { entry, mesh.nextCorner(entry) })
                    coefficients[2 * c + k] -= .5 * axis[k];
            }
            const int r = (rotation[exit] % 4 + 4) % 4;
            const double carried[2] = { quarterTurn[r][0][0] * axis[0] + quarterTurn[r][1][0] * axis[1],
                quarterTurn[r][0][1] * axis[0] + quarterTurn[r][1][1] * axis[1] };
            axis[0] = carried[0];
            axis[1] = carried[1];
        }
        if (axis[0] != first[0] || axis[1] != first[1])
            return {};
        std::vector<std::pair<size_t, double>> row;
        for (const auto& item : coefficients)
            if (std::fabs(item.second) > 1e-12)
                row.push_back(item);
        return row;
    }

    double rowValue(const std::vector<std::pair<size_t, double>>& row, const std::vector<double>& values)
    {
        double total = 0.0;
        for (const auto& item : row)
            total += item.second * values[item.first];
        return total;
    }

    // The MIQ system with the rings' rows added. continuousOnly: one solve, nothing rounded.
    bool solveMiqParameterization(const ParameterizationContext& ctx, std::vector<double>* values,
        const std::vector<std::vector<std::pair<size_t, double>>>& ringRows, bool continuousOnly)
    {
        const SurfaceMesh& mesh = ctx.mesh;
        const std::vector<Vector3>& field = ctx.field;
        const std::vector<Vector3>& normals = ctx.normals;
        const std::vector<int>& rotation = ctx.rotation;
        const std::vector<char>& seam = ctx.seam;
        const std::vector<signed char>& cornerConstraints = ctx.cornerConstraints;
        const std::vector<double>& activeScalingU = ctx.scalingU;
        const std::vector<double>& activeScalingV = ctx.scalingV;
        const std::vector<double>* faceScaling = ctx.faceScaling;
        const double scale = ctx.scale;
        const size_t corners = mesh.cornerCount();
        const size_t uvVariables = 2 * corners;
        const size_t variables = 2 * uvVariables;
        MixedIntegerLeastSquares s(variables);
        for (size_t t = 0; t < 2 * corners; ++t)
            s.setVariablePeriod(uvVariables + t, 2);
        for (size_t f = 0; f < mesh.faceCount(); ++f) {
            const Vector3 u = field[f], v = unit(Vector3::crossProduct(normals[f], u), mesh.edgeVector(3 * f));
            const double faceScale = faceScaling && faceScaling->size() == mesh.faceCount()
                ? std::max(1e-12, (*faceScaling)[f])
                : 1.0;
            const double directionalU = std::max(1e-12, activeScalingU[f]);
            const double directionalV = std::max(1e-12, activeScalingV[f]);
            const double su = scale * faceScale * directionalU;
            const double sv = scale * faceScale * directionalV;
            for (size_t l = 0; l < 3; ++l) {
                size_t c = 3 * f + l, n = mesh.nextCorner(c);
                Vector3 e = mesh.edgeVector(c);
                const double weight = su * sv;
                s.addEnergy(2 * n, 1, 2 * c, -1, Vector3::dotProduct(u, e) / su, weight);
                s.addEnergy(2 * n + 1, 1, 2 * c + 1, -1, Vector3::dotProduct(v, e) / sv, weight);
            }
        }
        // The mirror: each corner of a primary face, reflected -- u kept, v reversed (brushMirrored) --
        // is its image's. Two terms each, these are merged before anything is eliminated, and the image
        // side's own equations, the primaries' mirrored, reduce to nothing. No shift between the two is
        // needed: the seams along the plane leave its grid line free to lie on any even level, or
        // a diagonal through grid points. (A shift variable of its own makes the elimination far
        // denser.)
        if (ctx.mirror.enabled())
            for (size_t c = 0; c < corners; ++c) {
                const size_t f = c / 3;
                if (ctx.mirror.face[f] < f)
                    continue;
                const size_t image = 3 * ctx.mirror.face[f] + ctx.mirror.corner[f][c % 3];
                s.addConstraint(2 * image, 1.0, 2 * c, -1.0);
                s.addConstraint(2 * image + 1, 1.0, 2 * c + 1, 1.0);
            }
        s.addConstraint(0, 1);
        s.addConstraint(1, 1);
        for (size_t c = 0; c < corners; ++c) {
            size_t oc = mesh.oppositeCorner(c);
            if (oc == SurfaceMesh::npos)
                continue;
            const size_t tc = uvVariables + 2 * c;
            const size_t toc = uvVariables + 2 * oc;
            int r = rotation[c];
            if (seam[c]) {
                addRotationConstraints(s, tc, toc, r, 1.0);
            } else {
                s.addConstraint(tc, 1);
                s.addConstraint(tc + 1, 1);
            }
        }
        for (size_t c = 0; c < corners; ++c) {
            const size_t oc = mesh.oppositeCorner(c);
            if (oc == SurfaceMesh::npos)
                continue;
            const size_t other = mesh.nextCorner(oc);
            const size_t tc = uvVariables + 2 * c;
            const int r = (rotation[c] % 4 + 4) % 4;
            if (r == 0) {
                s.addConstraint(2 * c, 1, 2 * other, -1, tc, -1);
                s.addConstraint(2 * c + 1, 1, 2 * other + 1, -1, tc + 1, -1);
            } else if (r == 1) {
                s.addConstraint(2 * c, 1, 2 * other + 1, -1, tc, -1);
                s.addConstraint(2 * c + 1, 1, 2 * other, 1, tc + 1, -1);
            } else if (r == 2) {
                s.addConstraint(2 * c, 1, 2 * other, 1, tc, -1);
                s.addConstraint(2 * c + 1, 1, 2 * other + 1, 1, tc + 1, -1);
            } else {
                s.addConstraint(2 * c, 1, 2 * other + 1, 1, tc, -1);
                s.addConstraint(2 * c + 1, 1, 2 * other, -1, tc + 1, -1);
            }
        }
        for (size_t vertex = 0; vertex < mesh.vertexCount(); ++vertex) {
            const auto& incident = mesh.cornersAroundVertex(vertex);
            if (incident.empty())
                continue;
            size_t start = incident.front(), c = start;
            int accumulated = 0;
            bool closed = true;
            std::vector<std::pair<size_t, int>> wheel;
            do {
                if (mesh.oppositeCorner(c) == SurfaceMesh::npos) {
                    closed = false;
                    break;
                }
                wheel.push_back({ c, accumulated });
                accumulated = (accumulated + rotation[c]) % 4;
                c = mesh.nextCorner(mesh.oppositeCorner(c));
            } while (c != start && wheel.size() <= incident.size() + 1);
            if (!closed || c != start || accumulated != 0)
                continue;
            for (int coord = 0; coord < 2; ++coord) {
                std::vector<std::pair<size_t, double>> row;
                for (const auto& item : wheel) {
                    const size_t t = uvVariables + 2 * item.first;
                    const int r = item.second;
                    if (coord == 0) {
                        if (r == 0)
                            row.push_back({ t, 1 });
                        else if (r == 1)
                            row.push_back({ t + 1, 1 });
                        else if (r == 2)
                            row.push_back({ t, -1 });
                        else
                            row.push_back({ t + 1, -1 });
                    } else {
                        if (r == 0)
                            row.push_back({ t + 1, 1 });
                        else if (r == 1)
                            row.push_back({ t, -1 });
                        else if (r == 2)
                            row.push_back({ t + 1, -1 });
                        else
                            row.push_back({ t, 1 });
                    }
                }
                s.addConstraint(row);
            }
        }
        for (size_t c = 0; c < corners; ++c) {
            const size_t n = mesh.nextCorner(c);
            const int constraint = cornerConstraints[c];
            if (constraint == ConstraintV) {
                s.setVariablePeriod(2 * c + 1, 1);
                s.setVariablePeriod(2 * n + 1, 1);
                s.addConstraint(2 * c + 1, 1, 2 * n + 1, -1);
            } else if (constraint == ConstraintU) {
                s.setVariablePeriod(2 * c, 1);
                s.setVariablePeriod(2 * n, 1);
                s.addConstraint(2 * c, 1, 2 * n, -1);
            }
        }
        for (const auto& row : ringRows)
            s.addConstraint(row);
        s.finalizeConstraints();
        if (continuousOnly) {
            if (!s.solveIteration())
                return false;
            values->resize(variables);
            for (size_t i = 0; i < variables; ++i)
                (*values)[i] = s.value(i);
            return true;
        }
        const size_t maximumIterations = 100;
        for (size_t iteration = 0; iteration < maximumIterations; ++iteration) {
            if (!s.solveIteration())
                return false;
            if (s.converged())
                break;
        }
        values->resize(variables);
        for (size_t i = 0; i < variables; ++i)
            (*values)[i] = s.value(i);
        return s.converged();
    }

    void buildResultUv(const SurfaceMesh& mesh, const std::vector<int>& rotation,
        const std::vector<double>& allValues,
        size_t uvVariables, QuadParameterizer::Result* result)
    {
        std::vector<double> uv(allValues.begin(), allValues.begin() + uvVariables);
        for (double& coordinate : uv) {
            const double integer = std::round(coordinate);
            if (std::fabs(coordinate - integer) < 0.01)
                coordinate = integer;
        }
        result->singularVertices.clear();
        for (size_t vertex = 0; vertex < mesh.vertexCount(); ++vertex) {
            const auto& fan = mesh.cornersAroundVertex(vertex);
            int sum = 0;
            bool boundary = false;
            for (size_t c : fan) {
                sum = (sum + rotation[c]) % 4;
                if (mesh.oppositeCorner(c) == SurfaceMesh::npos)
                    boundary = true;
            }
            if (!boundary && sum != 0)
                result->singularVertices.push_back(vertex);
        }
        result->triangleUvs.assign(mesh.faceCount(), std::vector<Vector2>(3));
        for (size_t f = 0; f < mesh.faceCount(); ++f)
            for (size_t l = 0; l < 3; ++l) {
                size_t c = 3 * f + l;
                result->triangleUvs[f][l] = Vector2(uv[2 * c], uv[2 * c + 1]);
            }
    }

}

bool parameterize(const std::vector<Vector3>& vertices, const std::vector<std::vector<size_t>>& triangles,
    const std::vector<Vector3>& guidance, double scale, double hardEdgeDegrees,
    const std::vector<double>& faceScaling, const std::vector<Ring>& rings, const Options& options, Result* result)
{
    if (vertices.empty() || triangles.empty() || scale <= 0.0)
        return false;
    SurfaceMesh mesh(vertices, triangles);
    if (mesh.faceCount() != triangles.size() || guidance.size() != mesh.faceCount())
        return false;
    const size_t corners = mesh.cornerCount();
    const size_t uvVariables = 2 * corners;

    std::vector<Vector3> normals, field;
    initializeFieldAndNormals(mesh, guidance, &normals, &field);
    Mirror mirror;
    if (!options.mirrorFace.empty()) {
        if (!checkMirror(mesh, options, &mirror))
            return false;
        brushMirrored(mesh, normals, mirror, options.mirrorNormal, &field);
    } else
        brushFieldAlongSpanningTree(mesh, normals, &field);
    std::vector<int> rotation = computeCornerRotations(mesh, field, normals);
    std::vector<signed char> cornerConstraints = computeCornerConstraints(mesh, field, normals, hardEdgeDegrees);
    std::vector<double> scalingU(mesh.faceCount(), 1.0), scalingV(mesh.faceCount(), 1.0);
    const std::vector<double>* faceScale = faceScaling.size() == mesh.faceCount() ? &faceScaling : nullptr;
    if (options.minimumCrease > 0.0)
        releaseShortCreases(mesh, hardEdgeDegrees, scale, options.minimumCrease, &cornerConstraints);
    if (mirror.enabled())
        result->mirrorTurnsSet = mirrorTurns(mesh, mirror, &rotation, &cornerConstraints);
    applyCurlCorrection(mesh, normals, rotation, cornerConstraints,
        faceScale, scale, 1e-4, &scalingU, &scalingV, &field);
    const std::vector<char> seam = mirror.enabled() ? computeMirroredSeam(mesh, mirror, rotation) : computeSeam(mesh, rotation);
    const ParameterizationContext ctx { mesh, field, normals, rotation, seam, cornerConstraints,
        scalingU, scalingV, faceScale, scale, mirror };

    // Rows for the rings whose axis comes back unturned on this parameterization.
    std::vector<std::vector<std::pair<size_t, double>>> rows(rings.size());
    for (size_t i = 0; i < rings.size(); ++i)
        rows[i] = ringRow(mesh, field, normals, rotation, rings[i]);

    // First the continuous parameterization without rings: a ring whose translation there is
    // far from zero is a spiral the field does not close, and is left free.
    std::vector<double> continuous;
    if (!solveMiqParameterization(ctx, &continuous, {}, true))
        return false;
    result->ringHolonomy.assign(rings.size(), 0.0);
    result->ringConstrained.assign(rings.size(), false);
    std::vector<std::vector<std::pair<size_t, double>>> kept;
    for (size_t i = 0; i < rings.size(); ++i) {
        if (rows[i].empty())
            continue;
        const double holonomy = rowValue(rows[i], continuous);
        result->ringHolonomy[i] = holonomy;
        if (std::fabs(holonomy) <= rings[i].maxHolonomy) {
            kept.push_back(rows[i]);
            result->ringConstrained[i] = true;
        }
    }
    std::vector<double> allValues;
    result->converged = solveMiqParameterization(ctx, &allValues, kept, false);
    if (allValues.size() != 2 * uvVariables)
        return false;
    if (mirror.enabled())
        for (size_t c = 0; c < corners; ++c)
            if (mirror.face[c / 3] > c / 3) {
                const size_t image = 3 * mirror.face[c / 3] + mirror.corner[c / 3][c % 3];
                result->mirrorResidual = std::max({ result->mirrorResidual,
                    std::fabs(allValues[2 * image] - allValues[2 * c]),
                    std::fabs(allValues[2 * image + 1] + allValues[2 * c + 1]) });
            }
    result->ringResidual.assign(rings.size(), 0.0);
    for (size_t i = 0; i < rings.size(); ++i)
        if (!rows[i].empty())
            result->ringResidual[i] = rowValue(rows[i], allValues);
    buildResultUv(mesh, rotation, allValues, uvVariables, &result->parameterization);
    return true;
}
}
