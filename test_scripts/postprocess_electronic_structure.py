"""Reusable electronic-structure properties from a closed-shell AO density matrix."""

import numpy as np

__all__ = [
    "build_molecule",
    "compute_electronic_structure",
    "occupied_subspace_overlap",
    "recover_molecular_orbitals",
]


def _as_scalar(value):
    if hasattr(value, "get"):
        value = value.get()
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    return float(np.asarray(value).real)


def _to_numpy(value):
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def _to_backend_dm(dm, backend):
    if backend != "gpu":
        return dm
    import cupy

    return cupy.asarray(dm)


def _build_ecp(rec):
    ecp_name = rec["ecp"]
    if ecp_name is None:
        return None
    if ecp_name.lower() == "auto":
        ecp_name = rec["basis"]
    return {
        element: ecp_name
        for element in sorted(set(rec["ecp_elements"]))
        if element in rec["symbols"]
    } or None


def build_molecule(rec):
    """Rebuild the PySCF molecule with the dataset basis, charge, and ECP."""
    from pyscf import gto

    mol = gto.M(
        atom=rec["atom_string"],
        basis=rec["basis"],
        charge=rec["charge"],
        spin=rec["spin"],
        unit=rec["unit"],
        ecp=_build_ecp(rec),
        cart=rec["cartesian"],
    )
    if mol.nao_nr() != rec["nao"]:
        raise ValueError(f"nao mismatch: h5={rec['nao']} rebuilt={mol.nao_nr()}")
    if mol.nelectron != rec["nelec"]:
        raise ValueError(
            f"electron-count mismatch: h5={rec['nelec']} rebuilt={mol.nelectron}"
        )
    return mol


def _make_mean_field(rec, mol, backend_override=None):
    from pyscf import dft

    backend = backend_override or rec["backend"]
    if backend == "gpu":
        from gpu4pyscf.dft import rks as gpu_rks

        mf = gpu_rks.RKS(mol)
    else:
        mf = dft.RKS(mol)
    mf.xc = rec["xc"]
    if rec["auxbasis"]:
        mf = mf.density_fit(auxbasis=rec["auxbasis"])
    else:
        mf = mf.density_fit()
    mf.grids.level = rec["grids_level"]
    return mf, backend


def recover_molecular_orbitals(rec, dm, mol=None, backend_override=None):
    """Recover the complete Kohn-Sham spectrum from an AO density matrix.

    The stored spin-summed density matrix is used to evaluate
    ``H_core + V_eff[dm]`` once, without an SCF cycle.  The returned tuple is
    ``(orbital_energies, mo_coefficients)`` in Hartree and the PySCF AO basis.
    """
    from pyscf import scf

    dm = np.asarray(dm, dtype=np.float64)
    nao = int(rec["nao"])
    if dm.shape != (nao, nao):
        raise ValueError(f"DM shape mismatch: got={dm.shape} expected={(nao, nao)}")
    dm = 0.5 * (dm + dm.T)

    mol = build_molecule(rec) if mol is None else mol
    mf, backend = _make_mean_field(rec, mol, backend_override)
    dm_backend = _to_backend_dm(dm, backend)
    fock = _to_numpy(mf.get_hcore()).real + _to_numpy(
        mf.get_veff(dm=dm_backend)
    ).real
    overlap = np.asarray(
        mol.intor_symmetric("int1e_ovlp"), dtype=np.float64
    )
    orbital_energies, mo_coefficients = scf.hf.eig(fock, overlap)
    return (
        np.asarray(_to_numpy(orbital_energies), dtype=np.float64).real,
        np.asarray(_to_numpy(mo_coefficients), dtype=np.float64).real,
    )


def occupied_subspace_overlap(mol, dm_model, dm_reference):
    """Closed-shell occupied-subspace overlap from two spin-summed AO DMs."""
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    dm_model = np.asarray(dm_model, dtype=np.float64)
    dm_reference = np.asarray(dm_reference, dtype=np.float64)
    numerator = np.einsum(
        "ij,jk,kl,li->", dm_model, overlap, dm_reference, overlap, optimize=True
    )
    return float(numerator.real / (2.0 * mol.nelectron))


def compute_electronic_structure(
    rec,
    dm,
    mol=None,
    backend_override=None,
    electron_tol=1e-5,
    dm_symmetry_tol=1e-7,
    check_electron_count=True,
    compute_orbitals=True,
    compute_multipoles=True,
):
    """Compute energies, orbitals, and multipoles without an SCF iteration."""
    dm = np.asarray(dm, dtype=np.float64)
    nao = rec["nao"]
    if dm.shape != (nao, nao):
        raise ValueError(f"DM shape mismatch: got={dm.shape} expected={(nao, nao)}")
    dm_symmetry_error = float(np.max(np.abs(dm - dm.T)))
    if dm_symmetry_error > dm_symmetry_tol:
        raise ValueError(
            f"DM symmetry error {dm_symmetry_error:.3e} exceeds "
            f"tolerance {dm_symmetry_tol:.3e}"
        )
    dm = 0.5 * (dm + dm.T)

    mol = build_molecule(rec) if mol is None else mol
    mf, backend = _make_mean_field(rec, mol, backend_override)
    dm_backend = _to_backend_dm(dm, backend)

    overlap = None
    if check_electron_count or compute_orbitals:
        overlap = mol.intor_symmetric("int1e_ovlp")
    if check_electron_count:
        nelec_from_dm = float(np.einsum("ij,ji->", dm, overlap).real)
        electron_error = nelec_from_dm - float(mol.nelectron)
        if abs(electron_error) > electron_tol:
            raise ValueError(
                f"electron-count error {electron_error:+.3e} exceeds "
                f"tolerance {electron_tol:.3e}"
            )
    else:
        nelec_from_dm = None
        electron_error = None

    hcore_raw = mf.get_hcore()
    veff_raw = mf.get_veff(dm=dm_backend)
    hcore = _to_numpy(hcore_raw).real
    veff = _to_numpy(veff_raw).real

    kinetic = np.asarray(mol.intor("int1e_kin"), dtype=np.float64)
    E_kin = float(np.einsum("ij,ji->", dm, kinetic).real)
    E_ne = float(np.einsum("ij,ji->", dm, hcore - kinetic).real)

    E_J = getattr(veff_raw, "ecoul", None)
    if E_J is None:
        vj_raw = getattr(veff_raw, "vj", None)
        if vj_raw is None:
            vj_raw = mf.get_j(dm=dm_backend)
        E_J = 0.5 * np.einsum("ij,ji->", dm, _to_numpy(vj_raw)).real
    E_J = _as_scalar(E_J)

    E_xc = getattr(veff_raw, "exc", None)
    if E_xc is None:
        _, E_xc, _ = mf._numint.nr_rks(mol, mf.grids, mf.xc, dm_backend)
    E_xc = _as_scalar(E_xc)

    E_disp = 0.0
    if hasattr(mf, "do_disp") and mf.do_disp():
        E_disp = _as_scalar(mf.get_dispersion())
    energy = float(mol.energy_nuc() + E_kin + E_ne + E_J + E_xc + E_disp)

    if compute_orbitals:
        from pyscf import scf

        orbital_energies, _ = scf.hf.eig(hcore + veff, overlap)
        orbital_energies = np.asarray(
            _to_numpy(orbital_energies), dtype=np.float64
        ).real
        nocc = mol.nelectron // 2
        homo = float(orbital_energies[nocc - 1])
        lumo = float(orbital_energies[nocc])
        gap = float(lumo - homo)
    else:
        homo = lumo = gap = None

    if compute_multipoles:
        origin = np.zeros(3, dtype=np.float64)
        charges = np.asarray(mol.atom_charges(), dtype=np.float64)
        coords = np.asarray(mol.atom_coords(), dtype=np.float64)
        with mol.with_common_orig(origin):
            r = np.asarray(
                mol.intor_symmetric("int1e_r", comp=3), dtype=np.float64
            )
            rr = np.asarray(
                mol.intor_symmetric("int1e_rr", comp=9), dtype=np.float64
            ).reshape(3, 3, nao, nao)
        dipole = (
            np.einsum("i,ix->x", charges, coords)
            - np.einsum("xij,ji->x", r, dm)
        ).real
        second_moment = (
            np.einsum("i,ia,ib->ab", charges, coords, coords)
            - np.einsum("abij,ji->ab", rr, dm)
        ).real
        quadrupole_tensor = (
            1.5 * second_moment
            - 0.5 * np.trace(second_moment) * np.eye(3, dtype=np.float64)
        )
        quadrupole = [
            quadrupole_tensor[0, 0],
            quadrupole_tensor[1, 1],
            quadrupole_tensor[2, 2],
            quadrupole_tensor[0, 1],
            quadrupole_tensor[0, 2],
            quadrupole_tensor[1, 2],
        ]
    else:
        dipole = quadrupole = None

    return {
        "energy": energy,
        "E_kin": E_kin,
        "E_ne": E_ne,
        "E_J": E_J,
        "E_xc": E_xc,
        "homo": homo,
        "lumo": lumo,
        "homo_lumo_gap": gap,
        "dipole": None if dipole is None else [float(x) for x in dipole],
        "quadrupole": (
            None if quadrupole is None else [float(x) for x in quadrupole]
        ),
        "nelec_from_dm": nelec_from_dm,
        "electron_error": electron_error,
        "dm_symmetry_error": dm_symmetry_error,
    }
