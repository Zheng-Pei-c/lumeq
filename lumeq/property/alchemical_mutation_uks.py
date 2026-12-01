from lumeq import np, itertools
from lumeq.utils import print_matrix

from pyscf import lib, gto, dft
from pyscf.lib import logger
from pyscf.scf import ucphf, cphf
from pyscf.dft import uks

from lumeq.property.alchemical_mutation import (
    _as_atom_list,
    _parse_solvent_options,
    nuclear_charge_gradient,
    nuclear_charge_hessian,
    nuclear_mixed_hessian,
    nuclear_potential_on_surface,
    surface_charges_from_potential,
    fractional_charge_mol,
)


class SpinPair(tuple):
    r"""Tuple-like alpha/beta container with optional metadata."""
    def __new__(cls, alpha, beta, **kwargs):
        obj = tuple.__new__(cls, (alpha, beta))
        obj.__dict__.update(kwargs)
        return obj

    @property
    def alpha(self):
        return self[0]

    @property
    def beta(self):
        return self[1]


def _is_spin_pair(value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return True
    value = np.asarray(value)
    return value.ndim > 0 and value.shape[0] == 2


def _as_spin_pair(value, name):
    if not _is_spin_pair(value):
        raise ValueError(f'{name} must be an alpha/beta pair')
    return SpinPair(np.asarray(value[0]), np.asarray(value[1]))


def _copy_spin_pair(value, **kwargs):
    value = _as_spin_pair(value, 'spin pair')
    return SpinPair(value[0].copy(), value[1].copy(), **kwargs)


def _add_spin_pair(a, b, **kwargs):
    a = _as_spin_pair(a, 'a')
    b = _as_spin_pair(b, 'b')
    return SpinPair(a[0] + b[0], a[1] + b[1], **kwargs)


def _spin_sum_dm(dm):
    dm = np.asarray(dm)
    if dm.ndim >= 3 and dm.shape[0] == 2:
        return dm[0] + dm[1]
    return dm


def _check_supported_reference(mf, mo_coeff, mo_occ):
    if mo_coeff is None or mo_occ is None or getattr(mf, 'mo_energy', None) is None:
        raise RuntimeError('SCF object is not initialized')
    if not _is_spin_pair(mo_coeff):
        raise NotImplementedError('only unrestricted alpha/beta references are supported')
    if not _is_spin_pair(mo_occ):
        raise NotImplementedError('only unrestricted alpha/beta occupations are supported')
    if any(np.iscomplexobj(c) for c in mo_coeff):
        raise NotImplementedError('complex orbitals are not supported')
    if any(np.any((occ != 0) & (occ != 1)) for occ in mo_occ):
        raise NotImplementedError('only unrestricted references with occupations 0 or 1 are supported')
    mol = mf.mol
    if mol.has_ecp() or bool(mol._pseudo):
        raise NotImplementedError('ECP and pseudopotential charge derivatives are not implemented')
    if getattr(mf, 'converged', True) is False:
        logger.warn(mf, 'SCF object is not converged')


def _occupied_virtual(mo_coeff, mo_occ):
    occidx = mo_occ > 0
    viridx = mo_occ == 0
    return mo_coeff[:, occidx], mo_coeff[:, viridx]


def _ao_to_vo_spin(mat, mo_coeff, mo_occ):
    r"""Transform AO matrices to alpha/beta virtual-occupied blocks."""
    mat = np.asarray(mat)
    if mat.ndim == 2:
        mat = mat[np.newaxis]
    h1vo = []
    for spin in range(2):
        orbo, orbv = _occupied_virtual(mo_coeff[spin], mo_occ[spin])
        h1vo.append(np.einsum('xpq,pa,qi->xai', mat, orbv, orbo))
    return SpinPair(h1vo[0], h1vo[1])


def electronic_potential(mol, atmlst, mo_coeff=None, mo_occ=None):
    r"""AO, spin-MO, or spin-VO matrix for electronic potential on nuclei.

    The perturbation is ``dhcore/dZ_A = -1/r_A`` and is the same operator in
    both spin channels.  If ``mo_occ`` is supplied, the returned MO blocks are
    alpha/beta virtual-occupied blocks suitable for :mod:`pyscf.scf.ucphf`.
    """
    atmlst = _as_atom_list(mol, atmlst)
    potential_ao = []
    for ia in atmlst:
        with mol.with_rinv_at_nucleus(int(ia)):
            potential_ao.append(-mol.intor('int1e_rinv'))
    potential_ao = np.asarray(potential_ao)

    if mo_coeff is None:
        return potential_ao

    if not _is_spin_pair(mo_coeff):
        raise ValueError('mo_coeff must be an alpha/beta pair for UKS')

    if mo_occ is None:
        potential_mo = SpinPair(
            np.einsum('pi,xpq,qj->xij', mo_coeff[0], potential_ao, mo_coeff[0]),
            np.einsum('pi,xpq,qj->xij', mo_coeff[1], potential_ao, mo_coeff[1]),
            atmlst=atmlst,
        )
        return potential_ao, potential_mo

    if not _is_spin_pair(mo_occ):
        raise ValueError('mo_occ must be an alpha/beta pair for UKS')

    potential_mo = _ao_to_vo_spin(potential_ao, mo_coeff, mo_occ)
    potential_mo.atmlst = atmlst
    return potential_ao, potential_mo


def _response_density(theta, mo_coeff, mo_occ, symmetric=True):
    r"""Spin-resolved density response from alpha/beta orbital rotations."""
    theta = _as_spin_pair(theta, 'theta')
    dm = []
    for spin in range(2):
        orbo, orbv = _occupied_virtual(mo_coeff[spin], mo_occ[spin])
        theta_s = np.asarray(theta[spin])
        if theta_s.ndim == 2:
            theta_s = theta_s[np.newaxis]
        nao = mo_coeff[spin].shape[0]
        if theta_s.size == 0:
            dm_s = np.zeros((theta_s.shape[0], nao, nao))
        else:
            dm_s = np.einsum('pa,xai,qi->xpq', orbv, theta_s, orbo)
        if symmetric:
            dm_s = dm_s + dm_s.transpose(0, 2, 1)
        dm.append(dm_s)
    return np.asarray(dm)


def solve_coordinate_response(mf, atmlst=None, max_cycle=50, tol=None,
                              level_shift=0.0, verbose=None):
    r"""Coordinate response using PySCF's unrestricted Hessian and UCPHF.

    Returns an alpha/beta SpinPair of AO occupied-orbital derivatives, each
    shaped (ncoord, 3, nao, nocc_spin).  Moving-basis overlap response is
    included.  Density-induced solvent response follows the existing
    with_solvent.equilibrium_solvation setting, as in solve_charge_response.
    Coordinate perturbations are solved separately, as in the RKS version.
    """
    _check_supported_reference(mf, mf.mo_coeff, mf.mo_occ)
    atmlst = _as_atom_list(mf.mol, atmlst)
    if tol is None:
        tol = getattr(mf, 'conv_tol_cpscf', 1e-9)
    if max_cycle < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError('max_cycle and tol must be positive')
    if verbose is None:
        verbose = mf.verbose
    h1ao = None
    if len(atmlst):
        # Build all atoms to avoid subset-indexing issues in PCM/SMD helpers.
        h1ao = mf.Hessian().make_h1(mf.mo_coeff, mf.mo_occ, verbose=verbose)
    mo1, _ = _solve_coordinate_response(
        mf, mf.mo_energy, mf.mo_coeff, mf.mo_occ, h1ao, atmlst,
        max_cycle=max_cycle, tol=tol, level_shift=level_shift, verbose=verbose)
    return mo1


def _solve_coordinate_response(mf, mo_energy, mo_coeff, mo_occ, h1ao, atmlst,
                               fx=None, max_cycle=50, tol=None, level_shift=0.,
                               verbose=None):
    r"""Coordinate UCPHF coefficients and occupied-energy derivatives.

    Used by both the public coordinate response and the PySCF Hessian object,
    so K and b use the same one-coordinate-at-a-time response equations.
    Explicit dimensions also support an empty alpha or beta occupied space.
    """
    from pyscf.hessian.uhf import gen_vind

    if tol is None:
        tol = mf.conv_tol_cpscf
    mol = mf.mol
    occupied = [mo_coeff[s][:, mo_occ[s] > 0] for s in range(2)]
    nocc = [c.shape[1] for c in occupied]
    mo1 = SpinPair(*(np.empty((len(atmlst), 3, mol.nao, n)) for n in nocc))
    mo_e1 = SpinPair(*(np.empty((len(atmlst), 3, n, n)) for n in nocc))
    if not len(atmlst) or not sum(nocc):
        return mo1, mo_e1
    if fx is None:
        fx = gen_vind(mf, mo_coeff, mo_occ)
    s1a = -mol.intor('int1e_ipovlp', comp=3)
    aoslices = mol.aoslice_by_atom()
    for ib0, ib in enumerate(atmlst):
        p0, p1 = aoslices[ib, 2:]
        s1ao = np.zeros_like(s1a)
        s1ao[:, p0:p1] += s1a[:, p0:p1]
        s1ao[:, :, p0:p1] += s1a[:, p0:p1].transpose(0, 2, 1)
        h1mo = [np.einsum('pi,xpq,qj->xij', mo_coeff[s], h1ao[s][ib],
                          occupied[s]) for s in range(2)]
        s1mo = [np.einsum('pi,xpq,qj->xij', mo_coeff[s], s1ao,
                          occupied[s]) for s in range(2)]
        for xyz in range(3):
            response, energy = ucphf.solve(
                fx, mo_energy, mo_occ, (h1mo[0][xyz], h1mo[1][xyz]),
                (s1mo[0][xyz], s1mo[1][xyz]), max_cycle=max_cycle,
                tol=tol, level_shift=level_shift, verbose=verbose)
            for spin in range(2):
                mo1[spin][ib0, xyz] = np.dot(mo_coeff[spin], response[spin])
                mo_e1[spin][ib0, xyz] = energy[spin]
    return mo1, mo_e1


def _coordinate_response_density(mo1, mo_coeff, mo_occ):
    r"""Spin-resolved AO density derivative, with unit spin occupation."""
    mo1 = _as_spin_pair(mo1, 'mo1')
    dm1 = []
    for spin in range(2):
        occupied = mo_coeff[spin][:, mo_occ[spin] > 0]
        dm = np.einsum('Bxpi,qi->Bxpq', mo1[spin], occupied)
        dm1.append(dm + dm.transpose(0, 1, 3, 2))
    return np.asarray(dm1)


def _gen_response_vind(mf, mo_coeff, mo_occ):
    r"""Orbital Hessian matrix-vector product for unrestricted CPKS."""
    orboa, orbva = _occupied_virtual(mo_coeff[0], mo_occ[0])
    orbob, orbvb = _occupied_virtual(mo_coeff[1], mo_occ[1])
    nvira, nocca = orbva.shape[1], orboa.shape[1]
    nvirb, noccb = orbvb.shape[1], orbob.shape[1]
    nova = nvira * nocca
    novb = nvirb * noccb
    nov = nova + novb
    vresp = mf.gen_response(mo_coeff, mo_occ, hermi=1)

    def fvind(mo1):
        mo1 = np.asarray(mo1).reshape(-1, nov)
        nset = mo1.shape[0]
        mo1a = mo1[:, :nova].reshape(nset, nvira, nocca)
        mo1b = mo1[:, nova:].reshape(nset, nvirb, noccb)

        dm1 = _response_density(SpinPair(mo1a, mo1b), mo_coeff, mo_occ)
        v1ao = vresp(dm1)
        v1a = np.einsum('pa,xpq,qi->xai', orbva, v1ao[0], orboa)
        v1b = np.einsum('pa,xpq,qi->xai', orbvb, v1ao[1], orbob)
        return np.hstack((v1a.reshape(nset, -1), v1b.reshape(nset, -1)))

    return fvind


def _xc_kernel(mf, dmvo, max_memory=2000):
    r"""Third derivative XC-kernel contribution for unrestricted references."""
    mem_now = lib.current_memory()[0]
    max_memory = max(2000, getattr(mf, 'max_memory', 4000) * .8 - mem_now)

    mol = mf.mol
    grids = mf.grids
    xc_code = mf.xc
    ni = mf._numint
    xctype = ni._xc_type(xc_code)

    nset = dmvo.shape[1]
    k1 = np.zeros((nset, nset, nset))
    if xctype == 'HF':
        return k1
    elif xctype == 'LDA':
        ao_deriv = 1
    elif xctype == 'GGA':
        ao_deriv = 2
    elif xctype == 'MGGA':
        ao_deriv = 2
        logger.warn(mf, 'MGGA is not tested and may be inaccurate due to grids response')
    else:
        raise NotImplementedError(f'Third response for functional {xc_code}')

    if mf.do_nlc():
        raise NotImplementedError('NLC contribution is not supported yet')

    nao = mf.mo_coeff[0].shape[0]
    mo_coeff = mf.mo_coeff
    mo_occ = mf.mo_occ
    deriv = 3
    for ao, mask, weight, coords in ni.block_loop(mol, grids, nao, ao_deriv, max_memory):
        if xctype == 'LDA':
            ao0 = ao[0]
        else:
            ao0 = ao
        rho = (
            ni.eval_rho2(mol, ao0, mo_coeff[0], mo_occ[0], mask, xctype, with_lapl=False),
            ni.eval_rho2(mol, ao0, mo_coeff[1], mo_occ[1], mask, xctype, with_lapl=False),
        )
        kxc = ni.eval_xc_eff(xc_code, rho, deriv, xctype=xctype)[-1]

        rho1 = []
        for idm in range(nset):
            rho1.append((
                ni.eval_rho(mol, ao0, dmvo[0, idm], mask, xctype, hermi=1, with_lapl=False),
                ni.eval_rho(mol, ao0, dmvo[1, idm], mask, xctype, hermi=1, with_lapl=False),
            ))
        rho1 = np.asarray(rho1)
        if xctype == 'LDA':
            rho1 = rho1[:, :, np.newaxis]

        k1 += np.einsum('asxg,btyg,cuzg,sxtyuzg,g->abc',
                        rho1, rho1, rho1, kxc, weight)
    return k1


def solve_charge_response(mf, atmlst=None, h1vo=None, max_cycle=50, tol=None,
                          level_shift=0.0, verbose=None):
    r"""Solve UCPKS response to nuclear-charge perturbations.

    The implementation follows PySCF's unrestricted response conventions used
    in ``pyscf.hessian.uhf.gen_vind`` and ``pyscf.grad.tduks``.  The right-hand
    side is a pair of alpha/beta virtual-occupied blocks
    ``(h1vo_alpha, h1vo_beta)`` with each block ordered as
    ``[perturbation, virtual, occupied]``.
    """
    mo_energy = mf.mo_energy
    mo_coeff = mf.mo_coeff
    mo_occ = mf.mo_occ
    _check_supported_reference(mf, mo_coeff, mo_occ)

    mol = mf.mol
    atmlst = _as_atom_list(mol, atmlst)
    if h1vo is None:
        h1vo = electronic_potential(mol, atmlst, mo_coeff, mo_occ)[1]
    else:
        h1vo = _as_spin_pair(h1vo, 'h1vo')

    if tol is None:
        tol = getattr(mf, 'conv_tol_cpscf', 1e-9)
    if verbose is None:
        verbose = getattr(mf, 'verbose', logger.WARN)

    fvind = _gen_response_vind(mf, mo_coeff, mo_occ)
    nocc = [np.count_nonzero(occ > 0) for occ in mo_occ]
    if not all(nocc):
        # An empty spin channel leaves a single active response channel.
        mo1 = [np.zeros_like(h1vo[0]), np.zeros_like(h1vo[1])]
        if any(nocc):
            spin = 0 if nocc[0] else 1
            mo1[spin], _ = cphf.solve(
                fvind, mo_energy[spin], mo_occ[spin], h1vo[spin], s1=None,
                max_cycle=max_cycle, tol=tol, hermi=False, verbose=verbose,
                level_shift=level_shift)
    else:
        mo1, _ = ucphf.solve(
            fvind, mo_energy, mo_occ, h1vo, s1=None, max_cycle=max_cycle,
            tol=tol, hermi=False, verbose=verbose, level_shift=level_shift)

    return SpinPair(mo1[0], mo1[1], h1vo=h1vo, atmlst=atmlst)


class Alchem(uks.UKS):
    r"""
    UKS alchemical derivatives with respect to nuclear charges.

    This class is the unrestricted analogue of
    :mod:`lumeq.property.alchemical_mutation`.  Orbital response is solved with
    PySCF's UCPHF/UCPKS solver in alpha/beta virtual-occupied blocks.
    """
    def __init__(self, mol, *args, **kwargs):
        super().__init__(mol, *args, **kwargs)
        # Low-density DFT grid screening is non-smooth with respect to
        # fractional nuclear charges and pollutes finite-difference checks.
        self.small_rho_cutoff = 0.0

    def set_alchem_atmlst(self, atmlst=None):
        self.alchem_atmlst = _as_atom_list(self.mol, atmlst)
        return self.alchem_atmlst

    def electronic_potential(self, atmlst=None):
        r"""AO and alpha/beta MO representations of electronic potential."""
        if atmlst is None:
            atmlst = self.alchem_atmlst

        potential = electronic_potential(self.mol, atmlst, self.mo_coeff,
                                         self.mo_occ)
        self.potential_ao = potential[0]
        self.potential_mo = potential[1]
        return potential

    def electronic_charge_gradient(self, atmlst=None):
        r"""Electronic potential on nuclei."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        if not hasattr(self, 'potential_ao'):
            self.electronic_potential(atmlst=atmlst)
        dm0 = _spin_sum_dm(self.make_rdm1())
        return np.einsum('xpq,pq->x', self.potential_ao, dm0).real

    def electronic_charge_hessian(self, atmlst=None, response=None):
        r"""Second derivative of electronic energy with respect to nuclear charges."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        if not hasattr(self, 'potential_mo'):
            self.electronic_potential(atmlst=atmlst)
        if response is None:
            if not hasattr(self, 'response'):
                self.solve_charge_response(atmlst=atmlst)
            response = self.response

        h1vo = self.potential_mo
        electronic = 2.0 * (
            np.einsum('xai,yai->xy', h1vo[0], response[0]) +
            np.einsum('xai,yai->xy', h1vo[1], response[1]))
        return electronic.real

    def solvent_charge_gradient(self, atmlst=None):
        r"""Gradient of solvent contribution to energy with respect to nuclear charges."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        if not hasattr(self, 'with_solvent'):
            return np.zeros(len(atmlst))

        pcmobj = self.with_solvent
        if not getattr(pcmobj, '_intermediates', None):
            pcmobj.build()
        if 'q_sym' not in pcmobj._intermediates:
            pcmobj.kernel(self.make_rdm1())
        q = pcmobj._intermediates.get('q_sym', pcmobj._intermediates.get('q'))

        if not hasattr(self, 'v_nuc_surface'):
            self.v_nuc_surface = nuclear_potential_on_surface(
                pcmobj, self.mol, atmlst)
        v_nuc = self.v_nuc_surface
        return np.einsum('g,xg->x', q, v_nuc).real

    def solvent_charge_hessian(self, atmlst=None, dmvo=None):
        r"""Hessian of solvent contribution to energy with respect to nuclear charges."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        if not hasattr(self, 'with_solvent'):
            return np.zeros((len(atmlst), len(atmlst)))

        if dmvo is None:
            if not hasattr(self, 'dmvo'):
                self.solve_charge_response(atmlst=atmlst)
            dmvo = self.dmvo

        pcmobj = self.with_solvent
        v_ele = pcmobj._get_v(_spin_sum_dm(dmvo))
        if not hasattr(self, 'v_nuc_surface'):
            self.v_nuc_surface = nuclear_potential_on_surface(
                pcmobj, self.mol, atmlst)
        v_nuc = self.v_nuc_surface
        qind = surface_charges_from_potential(pcmobj, v_nuc - v_ele)
        return np.einsum('xg,yg->xy', qind, v_nuc).real

    def nuclear_charge_gradient(self, atmlst=None):
        r"""Gradient of nuclear repulsion energy with respect to nuclear charges."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        return nuclear_charge_gradient(self.mol, atmlst)

    def nuclear_charge_hessian(self, atmlst=None):
        r"""Hessian of nuclear repulsion energy with respect to nuclear charges."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        return nuclear_charge_hessian(self.mol, atmlst)

    def solve_charge_response(self, atmlst=None, h1vo=None, max_cycle=50,
                              tol=None, level_shift=0.0, verbose=None):
        r"""Solve UCPKS response to nuclear-charge perturbations."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        if h1vo is None:
            if not hasattr(self, 'potential_mo'):
                self.electronic_potential(atmlst=atmlst)
            h1vo = _copy_spin_pair(self.potential_mo)

            if hasattr(self, 'with_solvent') and self.with_solvent.equilibrium_solvation:
                pcmobj = self.with_solvent
                if not hasattr(self, 'v_nuc_surface'):
                    self.v_nuc_surface = nuclear_potential_on_surface(
                        pcmobj, self.mol, atmlst)
                v_nuc = self.v_nuc_surface
                qind = surface_charges_from_potential(pcmobj, v_nuc)
                vmat = pcmobj._get_vmat(qind)
                solvent_h1vo = _ao_to_vo_spin(vmat, self.mo_coeff, self.mo_occ)
                h1vo = _add_spin_pair(h1vo, solvent_h1vo)

                self.solvent_h1ao = vmat
                self.solvent_h1vo = solvent_h1vo

        self.response = solve_charge_response(
            self, atmlst=atmlst, h1vo=h1vo, max_cycle=max_cycle, tol=tol,
            level_shift=level_shift, verbose=verbose)

        self.dmvo = _response_density(self.response, self.mo_coeff, self.mo_occ)
        return self.response

    def alchemical_gradient(self, atmlst=None):
        r"""Gradient of total energy with respect to nuclear charges."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        electronic = self.electronic_charge_gradient(atmlst=atmlst)
        nuclear = self.nuclear_charge_gradient(atmlst=atmlst)
        solvent = self.solvent_charge_gradient(atmlst=atmlst)
        total = electronic + nuclear + solvent

        self.z_grad = lib.tag_array(total, electronic=electronic,
                                    nuclear=nuclear, solvent=solvent)
        return self.z_grad

    def alchemical_hessian(self, atmlst=None, symmetrize=True,
                           max_cycle=50, tol=None, level_shift=0.0,
                           verbose=None):
        r"""Hessian of total energy with respect to nuclear charges."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        if not hasattr(self, 'response'):
            self.solve_charge_response(atmlst=atmlst, max_cycle=max_cycle,
                                       tol=tol, level_shift=level_shift,
                                       verbose=verbose)

        electronic = self.electronic_charge_hessian(atmlst=atmlst)
        nuclear = self.nuclear_charge_hessian(atmlst=atmlst)
        solvent = self.solvent_charge_hessian(atmlst=atmlst)

        if symmetrize:
            electronic = 0.5 * (electronic + electronic.T)
            nuclear = 0.5 * (nuclear + nuclear.T)
            solvent = 0.5 * (solvent + solvent.T)

        total = electronic + nuclear + solvent
        self.z_hess = lib.tag_array(total, electronic=electronic,
                                    nuclear=nuclear, solvent=solvent)
        return self.z_hess

    def solve_coordinate_response(self, atmlst=None, max_cycle=50, tol=None,
                                  level_shift=0.0, verbose=None):
        r"""Return alpha/beta mo1 and retain the spin density derivatives.

        coordinate_dm1 has shape (2, ncoord, 3, nao, nao).
        """
        self.coordinate_response = solve_coordinate_response(
            self, atmlst=atmlst, max_cycle=max_cycle, tol=tol,
            level_shift=level_shift, verbose=verbose)
        self.coordinate_dm1 = _coordinate_response_density(
            self.coordinate_response, self.mo_coeff, self.mo_occ)
        return self.coordinate_response

    def electronic_mixed_hessian(self, atmlst=None, coord_atmlst=None,
                                  dm1=None):
        r"""Coordinate derivative of the electronic charge gradient.

        Includes density response, moving AO centers, and motion of the
        nucleus defining the charge-perturbation potential -1/r_A.
        """
        if atmlst is None:
            atmlst = getattr(self, 'alchem_atmlst', None)
        atmlst = _as_atom_list(self.mol, atmlst)
        coord_atmlst = _as_atom_list(self.mol, coord_atmlst)

        if dm1 is None:
            self.solve_coordinate_response(coord_atmlst)
            dm1 = self.coordinate_dm1
        dm1 = np.asarray(dm1)
        if dm1.shape != (2, len(coord_atmlst), 3, self.mol.nao, self.mol.nao):
            raise ValueError('dm1 must have shape (2, ncoord, 3, nao, nao)')
        dm1 = dm1.sum(axis=0)

        mol = self.mol
        if not len(atmlst) or not len(coord_atmlst):
            return np.zeros((len(atmlst), len(coord_atmlst), 3))
        dm0 = _spin_sum_dm(self.make_rdm1())
        potential = electronic_potential(mol, atmlst)
        out = np.einsum('Bxpq,Apq->ABx', dm1, potential).real

        aoslices = mol.aoslice_by_atom()
        for ia0, ia in enumerate(atmlst):
            with mol.with_rinv_at_nucleus(int(ia)):
                iprinv = mol.intor('int1e_iprinv', comp=3)
            for ib0, ib in enumerate(coord_atmlst):
                p0, p1 = aoslices[ib, 2:]
                out[ia0, ib0] += 2.0 * np.einsum(
                    'xpq,pq->x', iprinv[:, p0:p1], dm0[p0:p1]).real
                if ia == ib:
                    out[ia0, ib0] -= 2.0 * np.einsum(
                        'xpq,pq->x', iprinv, dm0).real
        return out

    def solvent_mixed_hessian(self, atmlst=None, coord_atmlst=None,
                               dm1=None):
        r"""Coordinate derivative of q_sym . d(v_nuc)/dZ_A for PCM/SMD.

        Includes cavity/solver and surface-integral motion, plus the
        reaction-field response to the coordinate density derivative.
        SMD CDS has no charge derivative at fixed element labels/radii.
        """
        if atmlst is None:
            atmlst = getattr(self, 'alchem_atmlst', None)
        mol = self.mol
        atmlst = _as_atom_list(mol, atmlst)
        coord_atmlst = _as_atom_list(mol, coord_atmlst)
        pcmobj = getattr(self, 'with_solvent', None)
        if pcmobj is None or not len(atmlst) or not len(coord_atmlst):
            return np.zeros((len(atmlst), len(coord_atmlst), 3))
        if pcmobj.frozen:
            raise NotImplementedError('mixed derivatives require a relaxed solvent')

        if dm1 is None:
            self.solve_coordinate_response(coord_atmlst)
            dm1 = self.coordinate_dm1
        dm1 = np.asarray(dm1)
        if dm1.shape != (2, len(coord_atmlst), 3, mol.nao, mol.nao):
            raise ValueError('dm1 must have shape (2, ncoord, 3, nao, nao)')
        dm1 = dm1.sum(axis=0)

        from pyscf.solvent.hessian.pcm import get_dqsym_dx

        dm0 = _spin_sum_dm(self.make_rdm1())
        pcmobj._get_vind(dm0)
        q = pcmobj._intermediates['q_sym']
        v_nuc = nuclear_potential_on_surface(pcmobj, mol, atmlst)

        # PySCF's get_dqsym_dx uses the opposite sign to a center derivative.
        # Solve all cavity atoms before selecting/reordering coordinate atoms.
        dq = -get_dqsym_dx(pcmobj, dm0, list(range(mol.natm)))[coord_atmlst]
        v_ele = pcmobj._get_v(dm1.reshape(-1, mol.nao, mol.nao))
        dq -= surface_charges_from_potential(pcmobj, v_ele).reshape(dq.shape)
        out = np.einsum('Ag,Bxg->ABx', v_nuc, dq).real

        surface = pcmobj.surface
        fakemol = gto.fakemol_for_charges(
            surface['grid_coords'], expnt=surface['charge_exp']**2)
        fakemol_nuc = gto.fakemol_for_charges(mol.atom_coords()[atmlst])
        intor = mol._add_suffix('int2c2e_ip1')
        ip_nuc = gto.mole.intor_cross(intor, fakemol_nuc, fakemol)
        ip_grid = gto.mole.intor_cross(intor, fakemol, fakemol_nuc)

        for ia0, ia in enumerate(atmlst):
            for ib0, ib in enumerate(coord_atmlst):
                g0, g1 = surface['gslice_by_atom'][ib]
                out[ia0, ib0] -= np.einsum(
                    'xg,g->x', ip_grid[:, g0:g1, ia0], q[g0:g1]).real
                if ia == ib:
                    out[ia0, ib0] -= np.einsum(
                        'xg,g->x', ip_nuc[:, ia0], q).real
        return out

    def nuclear_mixed_hessian(self, atmlst=None, coord_atmlst=None):
        r"""Nuclear contribution to d2E / dZ_A dR_B."""
        if atmlst is None:
            atmlst = getattr(self, 'alchem_atmlst', None)
        return nuclear_mixed_hessian(
            self.mol, _as_atom_list(self.mol, atmlst),
            _as_atom_list(self.mol, coord_atmlst))

    def alchemical_mixed_hessian(self, atmlst=None, coord_atmlst=None,
                                  max_cycle=50, tol=None, level_shift=0.0,
                                  verbose=None):
        r"""Mixed charge-coordinate energy derivative, not a force derivative.

        Returns ``d2E / dZ_A dR_Bx`` in Hartree/Bohr with shape
        ``(len(atmlst), len(coord_atmlst), 3)``.  Atom indices are zero-based;
        charge atoms default to ``alchem_atmlst`` (or all atoms), coordinate
        atoms default to all atoms.  The coordinate axis follows the requested
        order independently of the charge axis.  Components are coordinate
        derivatives of the corresponding charge-gradient contributions, using
        the same coordinate response.  Equilibrium solvent response requires
        with_solvent.equilibrium_solvation=True (set by apply_solvent).
        No displaced geometries or fractional charges are used.  Electron
        number, element-specific basis functions and cavity
        radii remain fixed with respect to the nuclear-charge perturbation.
        DFT uses the fixed-grid quadrature response in PySCF's coordinate
        Hessian; moving-grid integration corrections are not included.
        Alpha/beta responses are read from scf_mo1/alpha and scf_mo1/beta
        in self.chkfile when all requested atoms have the expected AO/occupied
        dimensions; otherwise they are solved here.  The checkpoint must match
        the current reference and response settings.
        """
        _check_supported_reference(self, self.mo_coeff, self.mo_occ)
        if atmlst is None:
            atmlst = getattr(self, 'alchem_atmlst', None)
        atmlst = _as_atom_list(self.mol, atmlst)
        coord_atmlst = _as_atom_list(self.mol, coord_atmlst)

        mo1 = None
        if self.chkfile:
            try:
                checkpoint = lib.chkfile.load(self.chkfile, 'scf_mo1')
            except OSError:
                checkpoint = None
            if isinstance(checkpoint, dict):
                cached = []
                for spin, label in enumerate(('alpha', 'beta')):
                    data = checkpoint.get(label, {})
                    if not isinstance(data, dict):
                        break
                    entries = [data.get(str(ib)) for ib in coord_atmlst]
                    shape = (3, self.mol.nao,
                             np.count_nonzero(self.mo_occ[spin] > 0))
                    if not all(entry is not None and np.shape(entry) == shape
                               for entry in entries):
                        break
                    response = np.asarray(entries).reshape((len(coord_atmlst),) + shape)
                    if not np.isfinite(response).all():
                        break
                    cached.append(response)
                if len(cached) == 2:
                    mo1 = SpinPair(cached[0], cached[1])

        if mo1 is None:
            mo1 = self.solve_coordinate_response(
                coord_atmlst, max_cycle=max_cycle, tol=tol,
                level_shift=level_shift, verbose=verbose)
        else:
            self.coordinate_response = mo1
            self.coordinate_dm1 = _coordinate_response_density(
                mo1, self.mo_coeff, self.mo_occ)
        dm1 = self.coordinate_dm1

        electronic = self.electronic_mixed_hessian(atmlst, coord_atmlst, dm1)
        nuclear = self.nuclear_mixed_hessian(atmlst, coord_atmlst)
        solvent = self.solvent_mixed_hessian(atmlst, coord_atmlst, dm1)
        total = electronic + nuclear + solvent

        self.z_r_hess = lib.tag_array(
            total, electronic=electronic, nuclear=nuclear, solvent=solvent,
            atmlst=atmlst, coord_atmlst=coord_atmlst)
        return self.z_r_hess

    def alchemical_hessian_correction(self, atmlst=None, max_cycle=50, tol=None,
                                      level_shift=0.0, verbose=None, rcond=1e-8):
        r"""Geometry-relaxation correction to the nuclear-charge Hessian.

        For a stationary reference, the quadratic geometry terms are
        dZ.T b q + 1/2 q.T K q.  Stationarity gives q = -K^+ b.T dZ,
        and the charge-Hessian correction is -b K^+ b.T (no factor 1/2).
        Here b has charge atoms as rows, as in alchemical_mixed_hessian;
        K is the full Cartesian energy Hessian from PySCF, including nuclear
        repulsion, electronic and, when attached, solvent contributions.
        K is computed first so its checkpointed coordinate response can be
        reused when constructing the mixed Hessian.

        PySCF harmonic analysis with unit masses removes translations and
        rotations without mass-weighting the Cartesian coordinates.  The
        inverse is taken over vibrational modes with absolute curvature above
        rcond times the largest absolute vibrational curvature.  Negative
        curvatures are retained; a relaxation minimum requires a stable
        reference geometry.

        Returns a (ncharge, ncharge) correction in Hartree, tagged with the
        mixed_hessian, coordinate_hessian, atmlst and displacement.  The latter
        has shape (ncharge, natm, 3) in Bohr per unit nuclear charge; multiply
        by the actual charge changes to obtain Cartesian displacements.
        """
        from pyscf.hessian import thermo

        if not np.isfinite(rcond) or not 0 <= rcond < 1:
            raise ValueError('rcond must satisfy 0 <= rcond < 1')
        if atmlst is None:
            atmlst = getattr(self, 'alchem_atmlst', None)
        atmlst = _as_atom_list(self.mol, atmlst)
        hessobj = self.Hessian()
        hessobj.max_cycle = max_cycle
        hessobj.level_shift = level_shift
        if verbose is not None:
            hessobj.verbose = verbose

        # Use the same response equations for K and b and retain the result.
        # PySCF's unrestricted Hessian does not write mo1 itself.
        def solve_and_save(mo_energy, mo_coeff, mo_occ, h1ao, fx=None,
                           atmlst=None, max_memory=4000, verbose=None):
            atoms = _as_atom_list(self.mol, atmlst)
            response, energy = _solve_coordinate_response(
                self, mo_energy, mo_coeff, mo_occ, h1ao, atoms, fx=fx,
                max_cycle=max_cycle, tol=tol, level_shift=level_shift,
                verbose=verbose)
            mo1 = ([None] * self.mol.natm, [None] * self.mol.natm)
            mo_e1 = ([None] * self.mol.natm, [None] * self.mol.natm)
            for spin in range(2):
                for i0, ia in enumerate(atoms):
                    mo1[spin][ia] = response[spin][i0]
                    mo_e1[spin][ia] = energy[spin][i0]
            if self.chkfile:
                checkpoint = {}
                for spin, label in enumerate(('alpha', 'beta')):
                    checkpoint[label] = {
                        str(ia): value for ia, value in enumerate(mo1[spin])
                        if value is not None}
                lib.chkfile.save(self.chkfile, 'scf_mo1', checkpoint)
            return mo1, mo_e1

        hessobj.solve_mo1 = solve_and_save

        coordinate_hessian = hessobj.kernel()
        modes = thermo.harmonic_analysis(
            self.mol, coordinate_hessian, mass=np.ones(self.mol.natm))
        curvature = modes['force_const_au']
        cutoff = rcond * max(np.abs(curvature), default=0.0)
        keep = np.abs(curvature) > cutoff
        curvature = curvature[keep]
        vectors = modes['norm_mode'][keep]

        mixed = self.alchemical_mixed_hessian(
            atmlst=atmlst, max_cycle=max_cycle, tol=tol,
            level_shift=level_shift, verbose=verbose)

        coupling = np.einsum('Aix,mix->Am', mixed, vectors)
        displacement = -np.einsum('Am,mix->Aix', coupling / curvature, vectors)
        correction = np.einsum('Aix,Bix->AB', mixed, displacement)
        correction = 0.5 * (correction + correction.T)

        self.z_hess_correction = lib.tag_array(
            correction, mixed_hessian=mixed, coordinate_hessian=coordinate_hessian,
            displacement=displacement, atmlst=atmlst)
        return self.z_hess_correction

    def alchemical_third_order(self, atmlst=None, max_cycle=50, tol=None,
                               level_shift=0.0, verbose=None):
        r"""Third derivative of total energy with respect to nuclear charges."""
        if atmlst is None:
            atmlst = self.alchem_atmlst
        if not hasattr(self, 'potential_ao') or not hasattr(self, 'potential_mo'):
            self.electronic_potential(atmlst=atmlst)

        if not hasattr(self, 'solvent_h1ao') or not hasattr(self, 'solvent_h1vo'):
            if hasattr(self, 'with_solvent') and self.with_solvent.equilibrium_solvation:
                pcmobj = self.with_solvent
                if not hasattr(self, 'v_nuc_surface'):
                    self.v_nuc_surface = nuclear_potential_on_surface(
                        pcmobj, self.mol, atmlst)
                v_nuc = self.v_nuc_surface
                qind = surface_charges_from_potential(pcmobj, v_nuc)
                vmat = pcmobj._get_vmat(qind)
                self.solvent_h1ao = vmat
                self.solvent_h1vo = _ao_to_vo_spin(vmat, self.mo_coeff, self.mo_occ)
            else:
                self.solvent_h1ao = np.zeros_like(self.potential_ao)
                self.solvent_h1vo = SpinPair(
                    np.zeros_like(self.potential_mo[0]),
                    np.zeros_like(self.potential_mo[1]))

        h1ao = self.potential_ao + self.solvent_h1ao
        if not hasattr(self, 'response') or not hasattr(self, 'dmvo'):
            self.solve_charge_response(atmlst=atmlst, max_cycle=max_cycle,
                                       tol=tol, level_shift=level_shift,
                                       verbose=verbose)

        mo_coeff = self.mo_coeff
        mo_occ = self.mo_occ
        dmvo = self.dmvo
        response = self.response
        vresp = self.gen_response(mo_coeff, mo_occ, hermi=1)
        v1ao = vresp(dmvo) + h1ao

        electronic = np.zeros((len(atmlst), len(atmlst), len(atmlst)))
        for spin in range(2):
            orbo, orbv = _occupied_virtual(mo_coeff[spin], mo_occ[spin])
            v1oo = np.einsum('xpq,pi,qj->xij', v1ao[spin], orbo, orbo)
            v1vv = np.einsum('xpq,pa,qb->xab', v1ao[spin], orbv, orbv)
            u = response[spin]
            electronic += np.einsum('xab,yai,zbi->xyz', v1vv, u, u)
            electronic -= np.einsum('xji,yai,zaj->xyz', v1oo, u, u)

        electronic = (electronic
                      + electronic.transpose(0, 2, 1)
                      + electronic.transpose(1, 0, 2)
                      + electronic.transpose(1, 2, 0)
                      + electronic.transpose(2, 0, 1)
                      + electronic.transpose(2, 1, 0))
        electronic += _xc_kernel(self, dmvo)

        nuclear = np.zeros_like(electronic)
        total = electronic + nuclear
        return lib.tag_array(total, electronic=electronic, nuclear=nuclear)

    def alchemical_derivatives(self, atmlst=None, max_cycle=50, tol=None,
                               level_shift=0.0, verbose=None, third_order=True,
                               solvent_response=True, geom_relax=False):
        r"""Compute first, second, and optionally third nuclear-charge derivatives.

        geom_relax adds the coordinate-relaxation correction to the second
        derivative, also tagged as geom_relax.  Electronic, nuclear and solvent
        tags retain their fixed-geometry contributions.  The third derivative
        remains at fixed geometry.
        """
        if atmlst is None:
            if not hasattr(self, 'alchem_atmlst'):
                self.set_alchem_atmlst()
            atmlst = self.alchem_atmlst

        if solvent_response and hasattr(self, 'with_solvent'):
            self.with_solvent.equilibrium_solvation = True

        if not hasattr(self, 'response'):
            self.solve_charge_response(atmlst=atmlst, max_cycle=max_cycle,
                                       tol=tol, level_shift=level_shift,
                                       verbose=verbose)

        first = self.alchemical_gradient(atmlst=atmlst)
        second = self.alchemical_hessian(atmlst=atmlst, max_cycle=max_cycle,
                                         tol=tol, level_shift=level_shift,
                                         verbose=verbose)

        if geom_relax:
            correction = self.alchemical_hessian_correction(
                atmlst=atmlst, max_cycle=max_cycle, tol=tol,
                level_shift=level_shift, verbose=verbose)
            second = lib.tag_array(
                second + correction, electronic=second.electronic,
                nuclear=second.nuclear, solvent=second.solvent,
                geom_relax=correction)
            self.z_hess = second

        if not third_order:
            return first, second, None

        third = self.alchemical_third_order(
            atmlst=atmlst, max_cycle=max_cycle, tol=tol,
            level_shift=level_shift, verbose=verbose)
        return first, second, third


def apply_solvent(mf, solvent_options=None):
    model, options = _parse_solvent_options(solvent_options)
    if model is None:
        return mf

    if model == 'pcm':
        mf = mf.PCM()
    elif model == 'smd':
        mf = mf.SMD()
    else:
        raise ValueError("solvent model must be None, 'pcm', or 'smd'")

    for key, value in options.items():
        setattr(mf.with_solvent, key, value)
    mf.with_solvent.equilibrium_solvation = True
    return mf


def make_uks(mol, functional, solvent_options=None):
    mf = dft.UKS(mol)
    mf.xc = functional
    mf.small_rho_cutoff = 0.0
    return apply_solvent(mf, solvent_options)


def _fd_cache_energy(entry):
    if isinstance(entry, dict):
        return entry['energy']
    return entry


def _fd_cache_dm(entry):
    if isinstance(entry, dict):
        return entry.get('dm')
    return None


def _nearest_cached_dm(cache, charges):
    if not cache:
        return None

    charges = np.asarray(charges, dtype=float)
    best_dm = None
    best_dist = None
    for key, entry in cache.items():
        dm = _fd_cache_dm(entry)
        if dm is None:
            continue
        dist = np.linalg.norm(np.asarray(key, dtype=float) - charges)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_dm = dm
    return best_dm


def _finite_difference_defaults(functional, step, step3, scf_tol):
    xctype = dft.libxc.xc_type(functional)
    if step is None:
        step = 1e-2
    if step3 is None:
        step3 = 1e-2
    if scf_tol is None:
        scf_tol = 1e-12 if xctype in ('HF', 'LDA') else 1e-10
    return step, step3, scf_tol


def energy_with_charges(mol0, charges, cache, functional,
                        solvent_options=None, scf_tol=None,
                        scf_max_cycle=200, init_guess='1e'):
    key = tuple(np.round(charges, 12))
    if key not in cache:
        mol1 = fractional_charge_mol(mol0, charges)
        mf1 = make_uks(mol1, functional, solvent_options=solvent_options)
        mf1.init_guess = init_guess
        mf1.conv_tol = _finite_difference_defaults(
            functional, None, None, scf_tol)[2]
        mf1.max_cycle = scf_max_cycle
        dm0 = _nearest_cached_dm(cache, key)
        if dm0 is None:
            mf1.kernel()
        else:
            mf1.kernel(dm0=dm0)
        if not mf1.converged:
            raise RuntimeError(
                'finite-difference SCF did not converge for charges '
                f'{np.asarray(charges)} with functional {functional!r}')
        cache[key] = {'energy': mf1.e_tot, 'dm': mf1.make_rdm1()}
    return _fd_cache_energy(cache[key])


def finite_difference_derivatives(mol0, functional, solvent_options=None,
                                  atmlst=None, step=None, step3=None,
                                  third_order=False, scf_tol=None,
                                  scf_max_cycle=200, init_guess='1e'):
    step, step3, scf_tol = _finite_difference_defaults(
        functional, step, step3, scf_tol)
    charges = mol0.atom_charges().astype(float)
    atmlst = _as_atom_list(mol0, atmlst)
    nsel = len(atmlst)
    cache = {}
    e0 = energy_with_charges(
        mol0, charges, cache, functional, solvent_options=solvent_options,
        scf_tol=scf_tol, scf_max_cycle=scf_max_cycle,
        init_guess=init_guess)
    fd1 = np.zeros(nsel)
    fd2 = np.zeros((nsel, nsel))
    fd3 = np.zeros((nsel, nsel, nsel))

    for xa, ia in enumerate(atmlst):
        zp = charges.copy()
        zm = charges.copy()
        zp[ia] += step
        zm[ia] -= step
        ep = energy_with_charges(
            mol0, zp, cache, functional, solvent_options=solvent_options,
            scf_tol=scf_tol, scf_max_cycle=scf_max_cycle,
            init_guess=init_guess)
        em = energy_with_charges(
            mol0, zm, cache, functional, solvent_options=solvent_options,
            scf_tol=scf_tol, scf_max_cycle=scf_max_cycle,
            init_guess=init_guess)
        fd1[xa] = (ep - em) / (2.0 * step)
        fd2[xa, xa] = (ep - 2.0 * e0 + em) / step ** 2

    for xa, ia in enumerate(atmlst):
        for xb, ib in enumerate(atmlst[:xa]):
            zpp = charges.copy()
            zpm = charges.copy()
            zmp = charges.copy()
            zmm = charges.copy()
            zpp[[ia, ib]] += step
            zpm[ia] += step
            zpm[ib] -= step
            zmp[ia] -= step
            zmp[ib] += step
            zmm[[ia, ib]] -= step
            epp = energy_with_charges(
                mol0, zpp, cache, functional, solvent_options=solvent_options,
                scf_tol=scf_tol, scf_max_cycle=scf_max_cycle,
                init_guess=init_guess)
            epm = energy_with_charges(
                mol0, zpm, cache, functional, solvent_options=solvent_options,
                scf_tol=scf_tol, scf_max_cycle=scf_max_cycle,
                init_guess=init_guess)
            emp = energy_with_charges(
                mol0, zmp, cache, functional, solvent_options=solvent_options,
                scf_tol=scf_tol, scf_max_cycle=scf_max_cycle,
                init_guess=init_guess)
            emm = energy_with_charges(
                mol0, zmm, cache, functional, solvent_options=solvent_options,
                scf_tol=scf_tol, scf_max_cycle=scf_max_cycle,
                init_guess=init_guess)
            fd2[xa, xb] = fd2[xb, xa] = (
                epp - epm - emp + emm) / (4.0 * step ** 2)

    if not third_order:
        return fd1, fd2, fd3

    for xa, xb, xc in itertools.product(range(nsel), repeat=3):
        ia, ib, ic = atmlst[[xa, xb, xc]]
        value = 0.0
        for sa, sb, sc in itertools.product((-1, 1), repeat=3):
            z = charges.copy()
            z[ia] += sa * step3
            z[ib] += sb * step3
            z[ic] += sc * step3
            value += (
                sa * sb * sc
                * energy_with_charges(
                    mol0, z, cache, functional,
                    solvent_options=solvent_options, scf_tol=scf_tol,
                    scf_max_cycle=scf_max_cycle,
                    init_guess=init_guess))
        fd3[xa, xb, xc] = value / (8.0 * step3 ** 3)

    return fd1, fd2, fd3


if __name__ == '__main__':
    atom = '''
    O  0.000000  0.000000  0.000000
    H  0.000000  0.000000  0.970000
    '''
    functional = 'lda,vwn'
    basis = 'sto-3g'
    solvent_options = None
    third_order = True

    mol = gto.M(
        atom=atom,
        basis=basis,
        unit='Angstrom',
        spin=1,
        verbose=0,
    )
    mf = Alchem(mol)
    mf.xc = functional
    mf = apply_solvent(mf, solvent_options)
    mf.run(conv_tol=1e-12)
    print('SCF energy:', mf.e_tot)

    d1, d2, d3 = mf.alchemical_derivatives(
        tol=1e-12, third_order=third_order)

    print_matrix('dE/dZ:', d1)
    print_matrix('dE/dZ electronic:', d1.electronic)
    print_matrix('dE/dZ nuclear:', d1.nuclear)
    print_matrix('d2E/dZdZ:', d2)
    print_matrix('d2E/dZdZ electronic:', d2.electronic)
    print_matrix('d2E/dZdZ nuclear:', d2.nuclear)

    fd1, fd2, fd3 = finite_difference_derivatives(
        mol, functional, solvent_options=solvent_options,
        third_order=third_order)
    print('max |analytic - finite-difference| dE/dZ:',
          np.max(np.abs(d1 - fd1)))
    print('max |analytic - finite-difference| d2E/dZdZ:',
          np.max(np.abs(d2 - fd2)))
    if third_order:
        print('max |analytic - finite-difference| d3E/dZdZdZ:',
              np.max(np.abs(d3 - fd3)))
