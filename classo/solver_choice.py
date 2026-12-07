"""Optional choice of the convex solver of the C-Lasso step.

The results of the paper were computed with MOSEK, which ``empirical_core.PNL_est`` names in
its calls ``prob.solve(solver=cp.MOSEK)``.  MOSEK needs a licence (free for academic use).

With the environment variable ``CLASSO_SOLVER`` unset, or set to ``MOSEK``, this module does
nothing and the code path of the paper is untouched.  With ``CLASSO_SOLVER=CLARABEL`` (or any
other solver installed with cvxpy that handles exponential and second-order cones, such as
``SCS``), every solve that asks for MOSEK is sent to that solver instead, with cvxpy's default
settings.  The numerical core is not edited; the request is redirected when cvxpy is called.

The solver enters only through the C-Lasso estimates that are used to classify the groups.
The post-classification estimates, the information criterion, the bootstrap and the average
partial effects are computed without cvxpy.  Hence two solvers give identical results whenever
they give the same classification.  The README reports what an open-source solver reproduces.
"""
from __future__ import annotations

import os

import cvxpy as cp

NAME = os.environ.get("CLASSO_SOLVER", "MOSEK").strip().upper()

if NAME != "MOSEK":
    if NAME not in cp.installed_solvers():
        raise ImportError(f"CLASSO_SOLVER={NAME}: not among the installed cvxpy solvers "
                          f"{cp.installed_solvers()}")
    _solve = cp.Problem.solve

    def _solve_with_other_solver(self, *args, **kwargs):
        if kwargs.get("solver") == cp.MOSEK:
            kwargs["solver"] = NAME
        return _solve(self, *args, **kwargs)

    cp.Problem.solve = _solve_with_other_solver
