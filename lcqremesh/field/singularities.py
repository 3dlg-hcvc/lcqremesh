#!/usr/bin/env python3
"""Move a cross field's singularities by changing its matching, not its directions.

A cross field's index lives in its per-edge branch matching, so raising the
matching on a half-edge and lowering it on its twin moves a quarter turn of index
from one end of that edge to the other; along a path it moves index between two
vertices and leaves the ones between alone. Dipole cancellation and rim
clearance (`repair`) are made this way, and the directions are then refitted to
the new matching.
"""
from __future__ import annotations

import collections
import heapq

import numpy as np

def _interior_edge_graph(field):
    """Vertex adjacency over edges with a face on both sides, with the half-edge."""
    graph = collections.defaultdict(list)
    faces = field.faces
    for h, opposite in enumerate(field.opposite):
        if opposite < 0:
            continue
        f, k = h // 3, h % 3
        a, b = int(faces[f, k]), int(faces[f, (k + 1) % 3])
        length = float(np.linalg.norm(field.vertices[a] - field.vertices[b]))
        graph[a].append((b, length, h))
    return graph


def _shortest_path(graph, start, goals):
    """Dijkstra from one vertex to the nearest of `goals`; returns the half-edges."""
    seen = {}
    order = 0
    queue = [(0.0, order, start, None)]
    while queue:
        cost, _, at, came = heapq.heappop(queue)
        if at in seen:
            continue
        seen[at] = came
        if at in goals and at != start:
            path, node = [], at
            while seen[node] is not None:
                halfedge, previous = seen[node]
                path.append(halfedge)
                node = previous
            return at, path[::-1]
        for other, length, halfedge in graph[at]:
            if other not in seen:
                order += 1
                heapq.heappush(queue, (cost + length, order, other, (halfedge, at)))
    return None, None


def move_index(field, matching, delta):
    """Adjust `matching` so each vertex's index changes by `-delta[v]`.

    `delta` is the index a vertex has in excess of what it should, in quarter
    turns. Each unit travels along a shortest interior edge path to a vertex
    short by one; only the two ends of a path change.
    """
    matching = np.array(matching, dtype=np.int64)
    graph = _interior_edge_graph(field)
    surplus = collections.Counter()
    for v in np.flatnonzero(delta):
        surplus[int(v)] = int(delta[v])
    if sum(surplus.values()) != 0:
        raise ValueError(f"index surplus does not cancel: {sum(surplus.values())}")
    moves = []
    while surplus:
        start = max(surplus, key=lambda v: abs(surplus[v]))
        step = 1 if surplus[start] > 0 else -1
        goals = {v for v, d in surplus.items() if d * step < 0}
        target, path = _shortest_path(graph, start, goals)
        if target is None:
            raise ValueError(f"vertex {start} cannot reach a vertex to trade with")
        for halfedge in path:
            twin = int(field.opposite[halfedge])
            matching[halfedge] += step
            matching[twin] -= step
        moves.append({"from": start, "to": target, "quarters": step, "edges": len(path)})
        for v in (start, target):
            surplus[v] -= step if v == start else -step
            if surplus[v] == 0:
                del surplus[v]
    return matching, moves
