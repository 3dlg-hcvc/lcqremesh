// AutoRemesher's own cross field, for `lcqremesh --field autoremesher`.
//
// Runs AutoRemesher's remesh() (https://github.com/huxingyi/autoremesher) with the settings of its application's
// headless mode -- a target triangle count of twice the target quads, edge scaling 1, the organic model, adaptivity
// 1, anisotropy 1, sharp edges at 90 degrees, no normal smoothing -- and writes the cross field it meshes: on each
// edge-connected island of its isotropic resample of the input (`isotropic.obj`, as remesh() keeps them), the field
// its Parameterizer solves there (FrameField::create at the same sharp-edge angle, then SingularitySimplifier with
// the Parameterizer's defaults: on, six face hops), one vector per triangle (`field.rosy`). The solve is
// deterministic, so this is the field AutoRemesher's own quads follow.
//
//   autoremesher_field mesh.obj target_quads out_dir
#include "field_io.hpp"
#include <AutoRemesher/AutoRemesher>
#include <AutoRemesher/FrameField>
#include <AutoRemesher/SingularitySimplifier>
#include <AutoRemesher/SurfaceMesh>
#include <AutoRemesher/Vector3>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>

using AutoRemesher::Vector3;

namespace {

const double kSharpEdgeDegrees = 90.0;

// The field of every island of the resampled mesh (its edge-connected components), solved as the Parameterizer
// solves it, with the merged mesh beside it.
void writeField(const std::vector<Vector3>& vertices, const std::vector<std::vector<size_t>>& triangles,
    const std::string& output)
{
    std::vector<size_t> parent(triangles.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto find = [&](size_t f) {
        while (parent[f] != f)
            f = parent[f] = parent[parent[f]];
        return f;
    };
    std::map<std::pair<size_t, size_t>, size_t> firstFace;
    for (size_t f = 0; f < triangles.size(); ++f)
        for (int k = 0; k < 3; ++k) {
            size_t a = triangles[f][k], b = triangles[f][(k + 1) % 3];
            const auto key = std::make_pair(std::min(a, b), std::max(a, b));
            const auto found = firstFace.emplace(key, f);
            if (!found.second)
                parent[find(f)] = find(found.first->second);
        }
    std::map<size_t, std::vector<size_t>> islands;
    for (size_t f = 0; f < triangles.size(); ++f)
        islands[find(f)].push_back(f);

    std::vector<Vector3> field(triangles.size());
    for (const auto& island : islands) {
        std::map<size_t, size_t> local;
        std::vector<Vector3> positions;
        std::vector<std::vector<size_t>> faces;
        for (size_t f : island.second) {
            std::vector<size_t> face;
            for (size_t v : triangles[f]) {
                const auto found = local.emplace(v, positions.size());
                if (found.second)
                    positions.push_back(vertices[v]);
                face.push_back(found.first->second);
            }
            faces.push_back(face);
        }
        AutoRemesher::SurfaceMesh topology(positions, faces);
        std::vector<Vector3> islandField;
        if (!AutoRemesher::FrameField::create(topology, kSharpEdgeDegrees, &islandField))
            throw std::runtime_error("frame field solve failed");
        AutoRemesher::SingularitySimplifier simplifier(topology, &islandField);
        simplifier.setSharpEdgeDegrees(kSharpEdgeDegrees);
        simplifier.setMaximumPairDistance(6);
        simplifier.simplify();
        for (size_t i = 0; i < island.second.size(); ++i)
            field[island.second[i]] = islandField[i];
    }

    std::vector<std::array<double, 3>> points;
    for (const auto& p : vertices)
        points.push_back({ p.x(), p.y(), p.z() });
    field_io::writeQuads(output + "/isotropic.obj", "AutoRemesher's resampled islands, merged", points, triangles);
    std::ofstream out(output + "/field.rosy");
    out.precision(12);
    out << field.size() << " 4\n";
    for (const auto& d : field)
        out << d.x() << ' ' << d.y() << ' ' << d.z() << '\n';
    if (!out)
        throw std::runtime_error("cannot write " + output + "/field.rosy");
}

}

int main(int argc, char* argv[])
{
    if (argc != 4) {
        std::cerr << "usage: autoremesher_field mesh.obj target_quads out_dir\n";
        return 1;
    }
    try {
        const field_io::TriangleMesh mesh = field_io::readObj(argv[1]);
        const size_t targetQuads = std::stoul(argv[2]);
        const std::string output = argv[3];

        std::vector<Vector3> vertices;
        for (const auto& p : mesh.vertices)
            vertices.emplace_back(p[0], p[1], p[2]);
        std::vector<std::vector<size_t>> triangles;
        for (const auto& t : mesh.triangles)
            triangles.push_back({ (size_t)t[0], (size_t)t[1], (size_t)t[2] });

        AutoRemesher::AutoRemesher remesher(vertices, triangles);
        remesher.setTargetTriangleCount(targetQuads * 2);
        remesher.setScaling(1.0);
        remesher.setModelType(AutoRemesher::ModelType::Organic);
        remesher.setGradientAdaptivity(1.0);
        remesher.setAnisotropy(1.0);
        remesher.setSharpEdgeDegrees(kSharpEdgeDegrees);
        remesher.setSmoothNormalDegrees(0.0);
        if (!remesher.remesh())
            throw std::runtime_error("remesh() failed");
        writeField(remesher.isotropicVertices(), remesher.isotropicTriangles(), output);
    } catch (const std::exception& error) {
        std::cerr << "autoremesher_field: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
