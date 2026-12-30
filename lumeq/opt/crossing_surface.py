"""Minimum-energy crossings of two real potential energy surfaces.

Use MECP for uncoupled surfaces (for example, two spin multiplicities
without spin-orbit coupling) and MECI for an ordinary conical intersection.
A missing or singular coupling never changes the type of optimization.

    result = MECP(spin_pair).kernel(x0)  # spin_pair(x) -> energies, gradients
    result = MECI(ci_pair).kernel(x0)    # ci_pair(x) -> energies, gradients, d12

Alternatively, optimize_mecp and optimize_meci take separate callables.
Use bohr and hartree. Supply total energies and gradients, following the
same pair at every point. No translations or rotations are removed implicitly.

The approach step uses the smoothed gap penalty of Levine, Coe & Martinez
(2008). Near the seam we use gradient projection (Bearpark, Robb & Schlegel,
1994) with a minimum-norm gap correction and a tangent quasi-Newton step.
Convergence tests degeneracy and first-order stationarity along the seam.
Confirm positive seam curvature separately to establish a minimum.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = [
    "CrossingOptimizer", "CrossingResult", "MECP", "MECI",
    "optimize_mecp", "optimize_meci", "pyscf_evaluator", "pyscf_spin_evaluator",
]


@dataclass
class CrossingResult:
    """Final accepted geometry, electronic data and optimization diagnostics.

    coupling is None for MECP and retains the raw or scaled input
    convention for MECI. The rows of branching_space
    hold orthonormal directions with the same trailing shape as x. Only
    their span is unique. nfev counts rejected trials as well as accepted ones.
    """

    x: np.ndarray
    energies: np.ndarray
    gradients: np.ndarray
    coupling: Optional[np.ndarray]
    branching_space: np.ndarray
    projected_gradient: np.ndarray
    converged: bool
    message: str
    niter: int
    nfev: int
    history: list

    @property
    def branching_plane(self):
        """Compatibility name for the MECI branching-space basis."""
        return self.branching_space

    @property
    def gap(self):
        return abs(self.energies[1] - self.energies[0])


def _array(value, name, shape=None):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    a = np.array(value, dtype=float, copy=True)
    if shape is not None and a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"nonfinite {name}")
    return a


@dataclass
class _Point:
    energies: np.ndarray
    gradients: np.ndarray
    coupling: Optional[np.ndarray]
    mean_grad: np.ndarray
    gap_grad: np.ndarray
    plane: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray

    @property
    def gap(self):
        return abs(self.energies[1] - self.energies[0])

    @property
    def projected(self):
        return self.tangent @ (self.tangent.T @ self.mean_grad)


def _limit(step, radius):
    length = np.linalg.norm(step)
    return step if length <= radius else step * (radius / length)


def _update_hessian(b, step, y):
    """Powell-damped BFGS, preserving positive definiteness."""
    bs = b @ step
    curvature = step @ bs
    if curvature <= 1e-16:
        return b
    if step @ y < 0.2 * curvature:
        theta = 0.8 * curvature / (curvature - step @ y)
        y = theta * y + (1 - theta) * bs
    return b + np.outer(y, y) / (step @ y) - np.outer(bs, bs) / curvature


class CrossingOptimizer(ABC):
    """Shared trust-limited optimizer for MECP and MECI.

    Coordinates have shape (N, 3) or (D,). The two energies have shape (2,)
    and their gradients have shape (2,) + x.shape. Callbacks must be
    deterministic, including on rejected trial steps.

    switch_gap, gap_tol and penalty_width are in hartree. grad_tol bounds
    the norm of the projected mean gradient (hartree/bohr). trust_radius
    bounds the Euclidean displacement in bohr. Set switch_gap=np.inf
    to start immediately with the projected step.
    """

    n_constraints: int
    _normal_fraction = 1.

    def __init__(self, evaluate=None, *, gap_tol=1e-6,
                 grad_tol=1e-4, switch_gap=0.02, trust_radius=0.2,
                 penalty=3.5, penalty_width=0.025, max_cycle=80):
        controls = [gap_tol, grad_tol, trust_radius, penalty, penalty_width]
        if not np.all(np.isfinite(controls)) or min(controls) <= 0:
            raise ValueError("tolerances, trust radius and penalty parameters must be positive")
        if not switch_gap >= gap_tol or not isinstance(max_cycle, int) or max_cycle < 0:
            raise ValueError("require switch_gap >= gap_tol and a nonnegative integer max_cycle")
        self.evaluate = evaluate
        self.gap_tol = gap_tol
        self.grad_tol = grad_tol
        self.switch_gap = switch_gap
        self.trust_radius = trust_radius
        self.penalty = penalty
        self.penalty_width = penalty_width
        self.max_cycle = max_cycle

    @abstractmethod
    def _constraints(self, delta, diff, extra, shape):
        """Return the constraint Jacobian and the supplied coupling, if any."""

    def _point(self, energies, gradients, *extra, shape):
        e = _array(energies, "energies", (2,))
        g = _array(gradients, "gradients", (2,) + shape)
        delta = e[1] - e[0]
        diff = (g[1] - g[0]).ravel()
        a, coupling = self._constraints(delta, diff, extra, shape)
        # Solve A @ normal = (-delta, 0, ...) with minimum norm. The
        # remaining right singular vectors span the local seam tangent.
        u, s, vt = np.linalg.svd(a, full_matrices=True)
        rank = np.count_nonzero(s > max(1e-12, 1e-9 * s[0]))
        normal = vt[:rank].T @ (-delta * u[0, :rank] / s[:rank])
        gap_grad = diff if delta >= 0 else -diff
        return _Point(e, g, coupling, g.mean(axis=0).ravel(), gap_grad,
                      vt[:rank], vt[rank:].T, normal)

    def _penalty_gradient(self, p):
        w = self.penalty_width
        return p.mean_grad + self.penalty * (1 - (w / (p.gap + w))**2) * p.gap_grad

    def _step(self, p, b, radius):
        if p.gap > self.switch_gap:
            grad = self._penalty_gradient(p)
            if np.linalg.norm(grad) > self.grad_tol or len(p.plane) < self.n_constraints:
                return _limit(np.linalg.solve(b, -grad), radius), "penalty"

        if len(p.plane) != self.n_constraints:
            raise ValueError(f"Rank-deficient branching space for {type(self).__name__}: "
                             f"expected {self.n_constraints} independent directions, "
                             f"found {len(p.plane)}")
        normal = _limit(self._normal_fraction * p.normal, radius)
        z = p.tangent
        rhs = z.T @ (p.mean_grad + b @ normal)
        tangent = -z @ np.linalg.solve(z.T @ b @ z, rhs)
        remaining = np.sqrt(max(0., radius**2 - normal @ normal))
        return normal + _limit(tangent, remaining), "projection"

    def _array_step(self, energies, gradients, *extra, hessian):
        shape = np.shape(gradients)[1:]
        if np.prod(shape) < self.n_constraints:
            raise ValueError("Too few coordinates for the crossing constraints")
        p = self._point(energies, gradients, *extra, shape=shape)
        n = p.mean_grad.size
        b = np.eye(n) if hessian is None else _array(hessian, "hessian", (n, n))
        if hessian is not None:
            if not np.allclose(b, b.T) or np.linalg.eigvalsh(b)[0] <= 0:
                raise ValueError("expected a symmetric positive definite Hessian")
        step, _ = self._step(p, b, self.trust_radius)
        return step.reshape(shape)

    def _merit(self, p, step, mode):
        """Return the merit function and its directional derivative at p."""
        if mode == "penalty":
            def merit(q):
                return (q.energies.mean() + self.penalty * q.gap**2 /
                        (q.gap + self.penalty_width))
            return merit, self._penalty_gradient(p) @ step

        # Exact penalty for globalization only. The seam step itself has no
        # penalty parameter. Allow increases in mean energy during gap closure.
        slope = p.mean_grad @ step
        decrease = max(0., -p.gap_grad @ step)
        weight = self.penalty
        if decrease > 1e-15:
            weight += max(0., slope / decrease)

        def merit(q):
            return q.energies.mean() + weight * q.gap

        return merit, slope - weight * decrease

    def kernel(self, x0):
        """Optimize from x0, returning a CrossingResult even on iteration exhaustion."""
        if not callable(self.evaluate):
            raise TypeError("kernel requires an evaluate(x) callable")
        x = _array(x0, "coordinates")
        if x.size < self.n_constraints or not (x.ndim == 1 or (x.ndim == 2 and x.shape[1] == 3)):
            raise ValueError("expected a coordinate vector or an (N, 3) array")

        def evaluate(coords):
            return self._point(*self.evaluate(coords.copy()), shape=x.shape)

        p = evaluate(x)
        nfev = 1
        b = np.eye(x.size)
        radius = self.trust_radius
        history = []
        converged = False
        for cycle in range(self.max_cycle + 1):
            norm = np.linalg.norm(p.projected)
            history.append(dict(energy=p.energies.mean(), gap=p.gap,
                                projected_norm=norm, radius=radius))
            if (len(p.plane) == self.n_constraints and
                    p.gap <= self.gap_tol and norm <= self.grad_tol):
                converged = True
                message = "Gap and projected gradient converged"
                break
            if cycle == self.max_cycle:
                message = "Maximum iterations reached"
                break

            step, mode = self._step(p, b, radius)
            merit, slope = self._merit(p, step, mode)
            history[-1]["mode"] = mode
            alpha = 1.
            while alpha * np.linalg.norm(step) > 1e-11 and alpha >= 2**-16:
                trial = x + alpha * step.reshape(x.shape)
                q = evaluate(trial)
                nfev += 1
                if merit(q) <= merit(p) + 1e-4 * alpha * slope:
                    break
                alpha *= 0.5
            else:
                message = "No acceptable step found"
                break

            step *= alpha
            history[-1]["step_norm"] = np.linalg.norm(step)
            if mode == "penalty":
                if q.gap <= self.switch_gap:
                    b = np.eye(x.size)
                else:
                    y = self._penalty_gradient(q) - self._penalty_gradient(p)
                    b = _update_hessian(b, step, y)
            elif len(q.plane) == self.n_constraints:
                # Update curvature only in the new seam tangent space.
                z = q.tangent
                b = _update_hessian(b, z @ (z.T @ step), z @ (z.T @ (q.projected - p.projected)))
            radius = min(self.trust_radius, radius * (1.5 if alpha == 1 else 0.5))
            x, p = trial, q

        return CrossingResult(
            x, p.energies, p.gradients, p.coupling,
            p.plane.reshape((len(p.plane),) + x.shape),
            p.projected.reshape(x.shape), converged, message,
            cycle, nfev, history,
        )


class MECP(CrossingOptimizer):
    """Minimum energy crossing point of two uncoupled surfaces.

    There is 1 independent crossing constraint, E2 - E1 = 0. The branching
    space has dimension 1 and is spanned by the nonzero gradient difference.
    The crossing seam has dimension D - 1 for D free coordinates. For an
    isolated nonlinear N-atom molecule with D = 3N - 6 internal coordinates
    the seam dimension is 3N - 7.

    Use spin-free energies and gradients for a spin crossing. evaluate(x)
    returns (energies, gradients). No derivative coupling is required.
    See samples/mecp_rks_uks.py for an RKS/UKS example.
    """

    n_constraints = 1

    def _constraints(self, delta, diff, extra, shape):
        if extra:
            raise ValueError("MECP expects only energies and gradients")
        return diff[None, :], None

    def step(self, energies, gradients, *, hessian=None):
        """Compute one displacement from two energies and two gradients."""
        return self._array_step(energies, gradients, hessian=hessian)


class MECI(CrossingOptimizer):
    """Minimum energy conical intersection of two coupled real states.

    A regular two-state CI has 2 independent crossing constraints, equal
    diabatic diagonal energies and vanishing diabatic interstate coupling.
    The branching space has dimension 2 and is spanned by the gradient
    difference and gap-scaled derivative coupling. The seam has dimension
    D - 2 for D free coordinates, or 3N - 8 for an isolated nonlinear
    N-atom molecule with D = 3N - 6 internal coordinates.

    evaluate(x) returns (energies, gradients, coupling). Supply a vector of
    shape x.shape, either d12 = <1|grad 2> or, with coupling_scaled=True,
    h = (E2 - E1) * d12. At degeneracy supply h evaluated directly.
    See samples/meci_tdrks.py for a singlet RKS/TDDFT example.
    """

    n_constraints = 2

    def __init__(self, evaluate=None, *, coupling_scaled=False, **options):
        super().__init__(evaluate, **options)
        self.coupling_scaled = coupling_scaled
        # Avoid the 1/gap singularity of a raw NAC on an exact Newton step.
        self._normal_fraction = 1. if coupling_scaled else 0.99

    def _constraints(self, delta, diff, extra, shape):
        if len(extra) != 1 or extra[0] is None:
            raise ValueError("MECI requires a derivative coupling or gap-scaled h")
        d = _array(extra[0], "coupling", shape)
        h = d.ravel() if self.coupling_scaled else delta * d.ravel()
        # In the linear model the gap is norm([delta, 0] + A @ step).
        return np.stack((diff, 2 * h)), d

    def step(self, energies, gradients, coupling, hessian=None):
        """Compute one displacement from arrays. Use kernel for Hessian updates."""
        return self._array_step(energies, gradients, coupling, hessian=hessian)


def optimize_mecp(x0, energies, gradients, **options):
    """Search for an MECP with two functions of coordinates."""
    def evaluate(x):
        return energies(x), gradients(x)

    return MECP(evaluate, **options).kernel(x0)


def optimize_meci(x0, energies, gradients, derivative_coupling, **options):
    """Run with three functions of x. For one shared solve use MECI(evaluate)."""
    def evaluate(x):
        return energies(x), gradients(x), derivative_coupling(x)

    return MECI(evaluate, **options).kernel(x0)


def pyscf_evaluator(mol, make_td, coupling, states=(1, 2)):
    """Build a two-root evaluator from PySCF molecular RKS/TDRKS solvers.

    make_td(mol_at_x) must run SCF and return a configured, unrun TDA or
    TDDFT object. coupling(td, i, j) receives the solved object and one-based
    root numbers and returns d or h consistently with MECI.coupling_scaled.
    Excited roots are energy ordered. Use a custom evaluator for root tracking.
    The input Mole is unchanged. Use symmetry=False for general displacements.
    """
    i, j = states
    if not 1 <= i < j:
        raise ValueError("expected two distinct increasing one-based excited states")
    if mol.symmetry:
        raise ValueError("disable molecular symmetry for unconstrained displacements")

    def evaluate(x):
        coords = _array(x, "PySCF coordinates", (mol.natm, 3))
        moved = mol.set_geom_(coords, unit="Bohr", inplace=False)
        td = make_td(moved)
        if not td._scf.converged:
            raise RuntimeError("RKS did not converge")
        td.kernel(nstates=max(j, td.nstates))
        if len(td.e) < j or np.size(td.converged) < j or not np.all(td.converged):
            raise RuntimeError("Insufficient or unconverged response roots")
        e = td._scf.e_tot + np.asarray(td.e)[[i-1, j-1]]
        grad = td.nuc_grad_method()
        g = np.stack([grad.kernel(state=k) for k in states])
        return e, g, coupling(td, i, j)

    return evaluate


def pyscf_spin_evaluator(mol, make_scf, spins=(0, 2)):
    """Build a spin-free MECP evaluator for independent PySCF SCF calculations.

    spins contains two distinct nonnegative PySCF spins (N_alpha - N_beta).
    make_scf(moved_mol) receives a fresh geometry with the requested spin
    and returns a configured, unrun SCF object. Keep charge and atom order
    fixed. Check spin contamination and state identity separately.
    """
    spins = tuple(spins)
    if len(spins) != 2 or spins[0] == spins[1]:
        raise ValueError("expected two different PySCF spin values")
    for spin in spins:
        if (not isinstance(spin, (int, np.integer)) or not 0 <= spin <= mol.nelectron
                or (mol.nelectron - spin) % 2):
            raise ValueError(f"invalid spin={spin} for {mol.nelectron} electrons")
    if mol.symmetry:
        raise ValueError("disable molecular symmetry for unconstrained displacements")

    def evaluate(x):
        coords = _array(x, "PySCF coordinates", (mol.natm, 3))
        energies, gradients = [], []
        for spin in spins:
            moved = mol.set_geom_(coords, unit="Bohr", inplace=False)
            moved.spin = spin
            mf = make_scf(moved)
            mf.kernel()
            if not mf.converged:
                raise RuntimeError(f"SCF did not converge for spin={spin}")
            grad = mf.nuc_grad_method()
            if hasattr(grad, "grid_response"):
                grad.grid_response = True
            energies.append(mf.e_tot)
            gradients.append(grad.kernel())
        return np.asarray(energies), np.stack(gradients)

    return evaluate
