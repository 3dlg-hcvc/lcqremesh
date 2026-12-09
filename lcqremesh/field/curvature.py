"""A cross field from the surface alone, run along its principal curvature, and the guiding field blended with it
where the guiding field is least confident.

`curvature_field` follows AutoRemesher's frame field (`FrameField::create`, Hu et al. 2021): per vertex the
curvature tensor sum_e |e| beta_e e e^T over its edges (beta_e the signed dihedral angle across the edge), per face
the sum over its corners; the direction of the tensor's eigenvalue largest in magnitude, trusted as far as it
stands out from the next (over the mesh's most certain face, squared); and the smoothest power field
(z = exp(4 i theta)) pulled to those, five times over, each time towards the last solve's unit crosses, with
every rim face held to its rim edge. (AutoRemesher then cancels close singularity pairs; `repair.cancel_dipoles`
does that here, after the blend.)

A guiding field read off views of the surface is surest where those views agree; `blend` keeps it there and takes
the curvature's directions on the faces it is least sure of (its per-face confidence) -- typically hidden or
grazing regions -- where artists run their loops round and along the surface as it curves.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from lcqremesh.mesh import topology as quadtopo
from lcqremesh.mesh.linalg import spd_solve


def curvature_field(field, iterations=5, held=1e6):
    """Angles, in `field`'s face frames, of the curvature-aligned cross field on its triangles."""
    V, T = field.vertices, field.faces
    count = len(T)
    halves = np.arange(3 * count)
    opposite = field.opposite
    inner = opposite >= 0
    tail, head = T.reshape(-1), np.roll(T, -1, axis=1).reshape(-1)
    edge = V[head] - V[tail]
    length = np.linalg.norm(edge, axis=1)
    along = edge / np.maximum(length, 1e-300)[:, None]
    face, other = halves // 3, np.where(inner, opposite // 3, 0)
    normals = field.normals
    dihedral = np.where(inner, np.arctan2(np.einsum("ij,ij->i", np.cross(normals[face], normals[other]), along),
                                          np.clip(np.einsum("ij,ij->i", normals[face], normals[other]), -1, 1)), 0.0)
    once = inner & (halves < opposite)
    outer = (length * dihedral)[once][:, None, None] * along[once][:, :, None] * along[once][:, None, :]
    tensor = np.zeros((len(V), 3, 3))
    np.add.at(tensor, tail[once], outer)
    np.add.at(tensor, head[once], outer)
    tensor = tensor[T].sum(axis=1)
    trace = np.trace(tensor, axis1=1, axis2=2)
    tensor += np.where(trace == 0, 1e-6, 1e-6 * trace)[:, None, None] * np.eye(3)
    values, vectors = np.linalg.eigh(tensor)
    order = np.argsort(-np.abs(values), axis=1)
    rows = np.arange(count)
    principal = vectors[rows, :, order[:, 0]]
    certainty = np.abs(values[rows, order[:, 0]] - values[rows, order[:, 1]])
    certainty /= max(float(certainty.max()), 1e-300)
    target = np.exp(4j * np.arctan2(np.einsum("ij,ij->i", principal, field.e2), np.einsum("ij,ij->i", principal, field.e1)))
    rim = np.flatnonzero(~inner)
    on_rim = np.zeros(count, dtype=bool)
    on_rim[rim // 3] = True
    rim_target = np.zeros(count, dtype=complex)
    rim_target[rim // 3] = np.exp(4j * np.arctan2(np.einsum("ij,ij->i", edge[rim], field.e2[rim // 3]),
                                                  np.einsum("ij,ij->i", edge[rim], field.e1[rim // 3])))
    pairs = np.flatnonzero(once)
    rows_ = np.arange(len(pairs))
    smooth = sp.csr_matrix((np.concatenate([np.ones(len(pairs)), -np.exp(4j * field.kappa.reshape(-1)[pairs])]),
                            (np.concatenate([rows_, rows_]), np.concatenate([pairs // 3, opposite[pairs] // 3]))),
                           shape=(len(pairs), count))
    weight = sp.diags(np.where(on_rim, held, certainty ** 2))
    system = smooth.conj().T @ smooth + weight
    z = target
    for _ in range(iterations):
        z = spd_solve(system, weight @ np.where(on_rim, rim_target, z))
        z = z / np.maximum(np.abs(z), 1e-300)
    return np.angle(z) / 4.0


def blend(field, confidence, share):
    """`field` with `curvature_field`'s directions on the faces whose `confidence` is in its lowest `share`, and
    those faces."""
    taken = confidence <= np.quantile(confidence, share)
    theta = field.theta.copy()
    theta[taken] = curvature_field(field)[taken]
    return quadtopo.TriangleField(field.vertices, field.faces, field.directions(theta)), taken
