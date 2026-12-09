// Mesh and cross-field I/O shared by the C++ drivers: a triangle mesh in OBJ, one
// cross-field direction per triangle in a QuadWild-style .rosy file, and polygon output.
#pragma once
#include <array>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace field_io {

struct TriangleMesh {
    std::vector<std::array<double, 3>> vertices;
    std::vector<std::array<int, 3>> triangles;
};

inline TriangleMesh readObj(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open mesh " + path);
    TriangleMesh mesh;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("v ", 0) == 0) {
            std::istringstream row(line.substr(2));
            std::array<double, 3> p {};
            row >> p[0] >> p[1] >> p[2];
            mesh.vertices.push_back(p);
        } else if (line.rfind("f ", 0) == 0) {
            std::istringstream row(line.substr(2));
            std::vector<int> face;
            std::string token;
            while (row >> token)
                face.push_back(std::stoi(token.substr(0, token.find('/'))) - 1);
            if (face.size() != 3)
                throw std::runtime_error("mesh is not a triangle mesh: " + path);
            mesh.triangles.push_back({ face[0], face[1], face[2] });
        }
    }
    if (mesh.triangles.empty())
        throw std::runtime_error("mesh has no triangles: " + path);
    return mesh;
}

// One direction per triangle; the other cross axis is implied by the face normal.
inline std::vector<std::array<double, 3>> readRosy(const std::string& path, size_t faces)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open field " + path);
    size_t count = 0;
    int symmetry = 0;
    in >> count >> symmetry;
    if (count != faces)
        throw std::runtime_error("field has " + std::to_string(count) + " rows for "
            + std::to_string(faces) + " faces");
    if (symmetry != 4)
        throw std::runtime_error("field is not a 4-RoSy field");
    std::vector<std::array<double, 3>> field(count);
    for (auto& d : field)
        if (!(in >> d[0] >> d[1] >> d[2]))
            throw std::runtime_error("truncated field " + path);
    return field;
}

inline void writeQuads(const std::string& path, const std::string& header,
    const std::vector<std::array<double, 3>>& vertices, const std::vector<std::vector<size_t>>& faces)
{
    std::ofstream out(path);
    out << "# " << header << "\n";
    out.precision(10);
    for (const auto& p : vertices)
        out << "v " << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
    for (const auto& face : faces) {
        out << 'f';
        for (size_t v : face)
            out << ' ' << v + 1;
        out << '\n';
    }
    if (!out)
        throw std::runtime_error("cannot write " + path);
}

} // namespace field_io
