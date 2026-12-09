#!/usr/bin/env python3
"""Measurements of a quad mesh: do its edges run the way the field says, and is it usable geometry
on the input surface (not inverted, not floating off it)."""
from __future__ import annotations


import numpy as np

from lcqremesh.mesh import topology as quadtopo

def cross_angle(directions, references, normals):
    """Angle between two crosses, in degrees, so 0 to 45."""
    def flatten(values):
        values = values - normals * np.sum(values * normals, axis=1, keepdims=True)
        return quadtopo._unit(values)
    cosine = np.abs(np.sum(flatten(directions) * flatten(references), axis=1))
    angle = np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))
    return np.minimum(angle, 90.0 - angle)


def summarize(values, name):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {name: None}
    return {f"{name}_mean": float(values.mean()),
            f"{name}_median": float(np.median(values)),
            f"{name}_p95": float(np.percentile(values, 95)),
            f"{name}_max": float(values.max())}


def field_alignment(vertices, faces, field, nearest_face):
    """How far each quad edge sits from the cross field it was built for."""
    faces = np.asarray(faces)
    starts = vertices[faces]
    ends = vertices[faces[:, [1, 2, 3, 0]]]
    middles = ((starts + ends) / 2).reshape(-1, 3)
    tangents = (ends - starts).reshape(-1, 3)
    keep = np.linalg.norm(tangents, axis=1) > 1e-12
    owner = nearest_face(middles[keep])
    angles = cross_angle(tangents[keep], field.u[owner], field.normals[owner])
    return summarize(angles, "edge_field_angle_degrees")


def scaled_jacobians(vertices, faces):
    """Each quad's worst corner-wise scaled Jacobian: negative means it folds over."""
    points = vertices[np.asarray(faces)]
    normals = np.cross(points[:, 2] - points[:, 0], points[:, 3] - points[:, 1])
    normals = quadtopo._unit(normals)
    scaled = []
    for k in range(4):
        a = points[:, (k + 1) % 4] - points[:, k]
        b = points[:, (k + 3) % 4] - points[:, k]
        lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        scaled.append(np.sum(np.cross(a, b) * normals, axis=1) / np.maximum(lengths, 1e-300))
    return np.stack(scaled, axis=1).min(axis=1)


def quality(vertices, faces):
    """Corner-wise scaled Jacobians: negative means the quad folds over."""
    worst = scaled_jacobians(vertices, faces)
    return {"inverted_quads": int((worst <= 0).sum()),
            **summarize(worst, "scaled_jacobian")}
