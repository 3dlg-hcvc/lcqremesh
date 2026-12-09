// ring_parameterizer: MIQ-style integer-grid parameterization on a supplied cross field,
// holding supplied rings closed (ring_parameterizer.hpp), and AutoRemesher's quad extractor
// as a fallback extraction step.
//
//   ring_parameterizer mesh.obj field.rosy scale face_scale.txt rings.txt out_dir
//                      [--hard-edges DEGREES] [--min-crease QUADS] [--mirror FILE]
//   ring_parameterizer --extract-only mesh.obj uv.txt singular.txt out_dir
//
// The first form solves the parameterization and writes out_dir/uv.txt (the rounded map, one
// line per triangle: u0 v0 u1 v1 u2 v2, as qex_extract reads it) and out_dir/singular.txt
// (the map's singular vertices, one per line), then prints a JSON summary, per ring included.
// Singularity simplification and the curvature-adaptive and anisotropic scaling that
// AutoRemesher::remesh() adds are left out: the field and its density arrive final.
//
// field.rosy: the face count, then 4, then one direction per triangle.
// face_scale.txt: one factor per triangle (the quad edge there is scale x factor), or "-"
//   for none.
// rings.txt: a count, then per ring its face count, its faces (a closed dual cycle), the
//   field line's heading in the first face and the largest continuous transverse holonomy
//   (in quads) at which it is still constrained.
// --hard-edges: edges creased past this many degrees are held to grid lines (default 90),
//   except those in chains shorter than --min-crease quad edges (default 0).
// --mirror: the mirror plane's normal, then a line per triangle: its mirror image and, per
//   corner, the image's corner at the mirror image of its vertex. The map then comes out
//   its own mirror image.
//
// The second form extracts quads from a uv.txt/singular.txt pair with AutoRemesher's
// QuadExtractor, writing out_dir/quads.obj and printing the face counts as JSON.
//
// AUTOREMESHER_THREADS, if set, caps the number of TBB threads (useful when many instances
// run in parallel).
#include "field_io.hpp"
#include "ring_parameterizer.hpp"
#include <AutoRemesher/QuadExtractor>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <tbb/global_control.h>

using AutoRemesher::Vector3;
using AutoRemesher::Vector2;

namespace {

std::vector<double> readScaling(const std::string& path, size_t faces)
{
    if (path == "-")
        return {};
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::vector<double> scaling(faces);
    for (double& value : scaling)
        if (!(in >> value))
            throw std::runtime_error("face scaling needs one value per face: " + path);
    return scaling;
}

std::vector<ring_parameterizer::Ring> readRings(const std::string& path, size_t faces)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    size_t count = 0;
    in >> count;
    std::vector<ring_parameterizer::Ring> rings(count);
    for (auto& ring : rings) {
        size_t length = 0;
        in >> length;
        ring.faces.resize(length);
        for (size_t& f : ring.faces) {
            in >> f;
            if (f >= faces)
                throw std::runtime_error("ring face out of range in " + path);
        }
        double x, y, z;
        in >> x >> y >> z >> ring.maxHolonomy;
        ring.direction = Vector3(x, y, z);
        if (!in)
            throw std::runtime_error("truncated rings file " + path);
    }
    return rings;
}

std::pair<size_t, size_t> extract(const std::vector<Vector3>& vertices,
    const std::vector<std::vector<size_t>>& triangles,
    const std::vector<std::vector<Vector2>>& originalUvs,
    const std::vector<size_t>& singular, const std::string& output)
{
    auto uvs = originalUvs;
    AutoRemesher::QuadExtractor extractor(&vertices, &triangles, &uvs);
    extractor.setOriginalTriangleUvs(&originalUvs);
    extractor.setSingularVertices(&singular);
    if (!extractor.extract())
        throw std::runtime_error("quad extraction failed");
    std::vector<std::array<double, 3>> outVertices;
    for (const auto& p : extractor.remeshedVertices())
        outVertices.push_back({ p.x(), p.y(), p.z() });
    const auto& faces = extractor.remeshedQuads();
    size_t quads = 0;
    for (const auto& face : faces)
        quads += face.size() == 4;
    field_io::writeQuads(output + "/quads.obj", "AutoRemesher MIQ-style parameterization closing supplied rings", outVertices, faces);
    return { faces.size(), quads };
}

} // namespace

int main(int argc, char* argv[])
{
    const bool extractOnly = argc == 6 && std::string(argv[1]) == "--extract-only";
    if (!extractOnly && argc < 7) {
        std::cerr << "usage: ring_parameterizer mesh.obj field.rosy scale face_scale.txt rings.txt out_dir\n"
                  << "                          [--hard-edges DEGREES] [--min-crease QUADS] [--mirror FILE]\n"
                  << "       ring_parameterizer --extract-only mesh.obj uv.txt singular.txt out_dir\n";
        return 1;
    }
    // AUTOREMESHER_THREADS caps TBB, so that parallel instances do not each start a thread per core.
    std::unique_ptr<tbb::global_control> threads;
    if (const char* cap = std::getenv("AUTOREMESHER_THREADS"))
        threads = std::make_unique<tbb::global_control>(tbb::global_control::max_allowed_parallelism,
            std::max(1, std::atoi(cap)));
    try {
        const auto start = std::chrono::steady_clock::now();
        const field_io::TriangleMesh mesh = field_io::readObj(argv[extractOnly ? 2 : 1]);
        std::vector<Vector3> vertices;
        std::vector<std::vector<size_t>> triangles;
        for (const auto& p : mesh.vertices)
            vertices.emplace_back(p[0], p[1], p[2]);
        for (const auto& t : mesh.triangles)
            triangles.push_back({ size_t(t[0]), size_t(t[1]), size_t(t[2]) });
        if (extractOnly) {
            std::ifstream in(argv[3]), singularIn(argv[4]);
            if (!in || !singularIn)
                throw std::runtime_error("cannot open deferred extraction inputs");
            std::vector<std::vector<Vector2>> uvs(triangles.size());
            for (auto& corners : uvs)
                for (size_t k = 0; k < 3; ++k) {
                    double u, v;
                    if (!(in >> u >> v))
                        throw std::runtime_error("truncated uv file");
                    corners.emplace_back(u, v);
                }
            std::vector<size_t> singular;
            size_t vertex;
            while (singularIn >> vertex) {
                if (vertex >= vertices.size())
                    throw std::runtime_error("singular vertex out of range");
                singular.push_back(vertex);
            }
            const auto counts = extract(vertices, triangles, uvs, singular, argv[5]);
            std::cout << "{\"faces\": " << counts.first << ", \"quads\": " << counts.second << "}\n";
            return 0;
        }
        const auto field = field_io::readRosy(argv[2], mesh.triangles.size());
        const double scale = std::stod(argv[3]);
        const auto scaling = readScaling(argv[4], mesh.triangles.size());
        const auto rings = readRings(argv[5], mesh.triangles.size());
        const std::string output = argv[6];
        ring_parameterizer::Options options;
        // Edges creased past this many degrees are held to grid lines (AutoRemesher's
        // hard edges), those in chains shorter than --min-crease quad edges excepted.
        double hardEdgeDegrees = 90.0;
        for (int i = 7; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--hard-edges" && i + 1 < argc)
                hardEdgeDegrees = std::stod(argv[++i]);
            else if (flag == "--min-crease" && i + 1 < argc)
                options.minimumCrease = std::stod(argv[++i]);
            else if (flag == "--mirror" && i + 1 < argc) {
                std::ifstream in(argv[++i]);
                if (!in)
                    throw std::runtime_error(std::string("cannot open ") + argv[i]);
                double x, y, z;
                if (!(in >> x >> y >> z))
                    throw std::runtime_error("mirror file needs the plane's normal first");
                options.mirrorNormal = Vector3(x, y, z);
                options.mirrorFace.resize(triangles.size());
                options.mirrorCorner.resize(triangles.size());
                for (size_t f = 0; f < triangles.size(); ++f)
                    if (!(in >> options.mirrorFace[f] >> options.mirrorCorner[f][0] >> options.mirrorCorner[f][1]
                            >> options.mirrorCorner[f][2]))
                        throw std::runtime_error("mirror file needs a line per face");
            }
            else
                throw std::runtime_error("unknown option: " + flag);
        }
        std::vector<Vector3> guidance;
        for (const auto& d : field)
            guidance.emplace_back(d[0], d[1], d[2]);

        ring_parameterizer::Result result;
        if (!ring_parameterizer::parameterize(vertices, triangles, guidance, scale, hardEdgeDegrees, scaling, rings, options, &result))
            throw std::runtime_error("MIQ-style parameterization failed");
        {
            // The rounded parameterization, one line per triangle (u0 v0 u1 v1 u2 v2), as qex_extract reads it.
            std::ofstream uvOut(output + "/uv.txt");
            uvOut.precision(17);
            for (const auto& corners : result.parameterization.triangleUvs) {
                for (size_t k = 0; k < 3; ++k)
                    uvOut << (k ? " " : "") << corners[k].x() << ' ' << corners[k].y();
                uvOut << '\n';
            }
        }
        // The singular vertices, for a later --extract-only run.
        const auto& singular = result.parameterization.singularVertices;
        {
            std::ofstream out(output + "/singular.txt");
            for (size_t vertex : singular)
                out << vertex << '\n';
        }

        double worst = 0.0;
        size_t constrained = 0;
        for (size_t i = 0; i < rings.size(); ++i)
            if (result.ringConstrained[i]) {
                ++constrained;
                worst = std::max(worst, std::fabs(result.ringResidual[i]));
            }
        std::cout << "{\"rings\": " << rings.size() << ", \"rings_constrained\": " << constrained
                  << ", \"ring_residual_max\": " << worst << ", \"converged\": " << (result.converged ? "true" : "false")
                  << ", \"mirror_turns_set\": " << result.mirrorTurnsSet
                  << ", \"mirror_residual\": " << result.mirrorResidual
                  << ", \"parameterization_singularities\": " << singular.size()
                  << ", \"seconds\": "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << ", \"ring_holonomy\": [";
        for (size_t i = 0; i < rings.size(); ++i)
            std::cout << (i ? ", " : "") << result.ringHolonomy[i];
        std::cout << "], \"ring_constrained\": [";
        for (size_t i = 0; i < rings.size(); ++i)
            std::cout << (i ? ", " : "") << (result.ringConstrained[i] ? "true" : "false");
        std::cout << "], \"ring_residual\": [";
        for (size_t i = 0; i < rings.size(); ++i)
            std::cout << (i ? ", " : "") << result.ringResidual[i];
        std::cout << "]}\n";
    } catch (const std::exception& error) {
        std::cerr << "ring_parameterizer: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
