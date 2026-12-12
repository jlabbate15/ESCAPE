"""Public entry point: the Saarelma-Connor model class.

The implementation is split across three modules by topic --

    escape.saarelma_connor.saarelma_connor_base
        SaarelmaConnorBase    -- equilibrium loading, geometry, atomic rates,
        the EPED-NN interface, the shared __init__, and the
        `solve_scmodel()` dispatcher
    escape.saarelma_connor.solver_coupled
        CoupledSolverMixin    -- the coupled three-equation (n_e, n_FC, n_CX)
        model
    escape.saarelma_connor.solver_uncoupled
        UncoupledSolverMixin  -- the original single-equation (n_e only)
        Saarelma-Connor model

-- but they are one class, assembled here.  Both models are solved in
non-dimensional form with scipy (solve_bvp / solve_ivp).

Because there is one class and one constructor, the physics model is chosen
per solve rather than per instantiation::

    from escape.saarelma_connor.saarelma_connor_api import saarelma_connor

    model = saarelma_connor(P_tot_e=5e6, mhd_fp=..., kprof_fp=..., ...)
    res_c = model.solve_scmodel(model='coupled', x_res=40)
    res_u = model.solve_scmodel(model='uncoupled', x_res=200)

Both calls return the same dictionary schema (see
:meth:`escape.saarelma_connor.saarelma_connor_base.SaarelmaConnorBase._build_result_dict`), so downstream
code parses one structure regardless of which solver ran.
"""

from escape.saarelma_connor.saarelma_connor_base import SaarelmaConnorBase
from escape.saarelma_connor.solver_coupled import CoupledSolverMixin
from escape.saarelma_connor.solver_uncoupled import UncoupledSolverMixin


class saarelma_connor(UncoupledSolverMixin, CoupledSolverMixin, SaarelmaConnorBase):
    """Equilibrium setup plus the uncoupled and coupled solvers.

    Built once through the shared ``__init__`` of
    :class:`~escape.saarelma_connor.saarelma_connor_base.SaarelmaConnorBase`; the physics model is selected
    per call via :meth:`~escape.saarelma_connor.saarelma_connor_base.SaarelmaConnorBase.solve_scmodel`.

    The mixin order is arbitrary -- the three classes share no attribute
    names, so the MRO never has to choose between them.
    """


__all__ = ['saarelma_connor']
