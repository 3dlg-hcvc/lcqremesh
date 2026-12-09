"""Sparse symmetric positive definite solves, by CHOLMOD.

SuperLU (`scipy.sparse.linalg.spsolve`) orders for a general matrix; a Cholesky
with CHOLMOD's fill-reducing ordering solves the power-field and refit systems
much faster, to the same accuracy.
"""
from __future__ import annotations

import scipy.sparse as sp
from sksparse.cholmod import cho_factor


def spd_solve(matrix, rhs):
    """Solve `matrix x = rhs` for a sparse symmetric (or Hermitian) positive definite matrix."""
    return cho_factor(sp.csc_matrix(matrix)).solve(rhs)
