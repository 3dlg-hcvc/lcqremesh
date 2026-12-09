// qex_extract: quad extraction from an integer-grid map computed elsewhere, with libQEx
// (Ebke, Bommes, Campen, Kobbelt 2013; GPL-3). Unlike patch-based meshers, QEx does not need
// every region between separatrices to be a four-sided disk, so a closed band of quads that
// no separatrix crosses (an annulus) is extracted fine. The map must be a true integer-grid
// map: integer transitions, singularities on integer points, no flipped triangles.
//
//   qex_extract mesh.obj uv.txt out.obj
//
// uv.txt holds one line per triangle of mesh.obj: u0 v0 u1 v1 u2 v2, the map at
// the triangle's corners (in the OBJ's vertex order) in the triangle's own chart.
// Writes every extracted face to out.obj -- a face that is not a quad is kept, so
// the caller sees it -- and prints a JSON line with the counts.
#include "field_io.hpp"
#include <qex.h>
#include <chrono>
#include <fstream>
#include <iostream>

int main(int argc, char* argv[])
{
    if (argc != 4) {
        std::cerr << "usage: qex_extract mesh.obj uv.txt out.obj\n";
        return 1;
    }
    try {
        const field_io::TriangleMesh mesh = field_io::readObj(argv[1]);
        std::ifstream in(argv[2]);
        if (!in)
            throw std::runtime_error(std::string("cannot open ") + argv[2]);
        // The C++ entry point, not qex_extractQuadMesh: that wrapper skips any
        // non-quad face without writing it but still advances its output, so the
        // quad array it returns ends in uninitialised entries.
        QEx::TriMesh triMesh;
        for (const auto& p : mesh.vertices)
            triMesh.add_vertex(QEx::TriMesh::Point(p[0], p[1], p[2]));
        for (const auto& t : mesh.triangles)
            if (!triMesh.add_face(triMesh.vertex_handle(t[0]), triMesh.vertex_handle(t[1]),
                                  triMesh.vertex_handle(t[2])).is_valid())
                throw std::runtime_error("mesh is not an oriented 2-manifold");
        std::vector<OpenMesh::Vec2d> uvs(triMesh.n_halfedges());
        for (auto f : triMesh.faces()) {
            // Corners in the order the OBJ gives them, starting at the first vertex.
            const auto& t = mesh.triangles[f.idx()];
            std::array<OpenMesh::Vec2d, 3> corner;
            for (int k = 0; k < 3; ++k)
                if (!(in >> corner[k][0] >> corner[k][1]))
                    throw std::runtime_error("uv file ends before triangle " + std::to_string(f.idx()));
            for (auto h : triMesh.fh_range(f)) {
                const int to = triMesh.to_vertex_handle(h).idx();
                for (int k = 0; k < 3; ++k)
                    if (t[k] == to)
                        uvs[h.idx()] = corner[k];
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        QEx::QuadMesh quadMesh;
        QEx::extractQuadMeshOM(&triMesh, &uvs, nullptr, &quadMesh);
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<std::array<double, 3>> vertices;
        for (auto v : quadMesh.vertices()) {
            const auto p = quadMesh.point(v);
            vertices.push_back({ p[0], p[1], p[2] });
        }
        std::vector<std::vector<size_t>> faces;
        size_t others = 0;
        for (auto f : quadMesh.faces()) {
            std::vector<size_t> face;
            for (auto v : quadMesh.fv_range(f))
                face.push_back(v.idx());
            others += face.size() != 4;
            faces.push_back(face);
        }
        field_io::writeQuads(argv[3], "libQEx extraction of a supplied integer-grid map", vertices, faces);
        std::cout << "{\"qex_seconds\": " << std::chrono::duration<double>(t1 - t0).count()
                  << ", \"faces\": " << faces.size() << ", \"non_quads\": " << others
                  << ", \"vertices\": " << vertices.size() << "}\n";
    } catch (const std::exception& error) {
        std::cerr << "qex_extract: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
