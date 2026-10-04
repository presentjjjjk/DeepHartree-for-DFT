"""Sparse PaiNN field evaluation for the standalone wall-clock benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.special import erfc

from painn_model import DeepHartree, build_model_from_state_dict, normalize_state_dict


ATOMIC_NUMBERS = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9,
    "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35,
}
DENSITY_SCREEN_EPS = 1.0e-9
POTENTIAL_SCREEN_EPS = 1.0e-9
FMM_SHELL_THRESHOLD = 400
FMM_NEAR_RADIUS_BOHR = 1.0e-2
DEFAULT_AD_RADIAL_EPSILON_BOHR = 0.03
GAUSSIAN_TARGET_BLOCK = 10_000
NEIGHBOR_MARGIN_BOHR = 1.0e-5


_GAUSSIAN_CUDA_SOURCE = r"""
extern "C" __global__
void gaussian_density_gradient_csr(
    const double* targets,
    const int number_targets,
    const double* atom_coords,
    const int* atom_shell_offsets,
    const double* density_prefactors,
    const double* inverse_sigma_sq,
    const double* density_cutoff_sq,
    const int* target_atom_offsets,
    const int* candidate_atoms,
    double* density,
    double* gradient)
{
    const int target = blockDim.x * blockIdx.x + threadIdx.x;
    if (target >= number_targets) return;

    const double x = targets[3 * target];
    const double y = targets[3 * target + 1];
    const double z = targets[3 * target + 2];
    double rho = 0.0;
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;

    for (int pair = target_atom_offsets[target];
         pair < target_atom_offsets[target + 1]; ++pair) {
        const int atom = candidate_atoms[pair];
        const double dx = x - atom_coords[3 * atom];
        const double dy = y - atom_coords[3 * atom + 1];
        const double dz = z - atom_coords[3 * atom + 2];
        const double distance_sq = dx * dx + dy * dy + dz * dz;

        double atom_rho = 0.0;
        double atom_gradient_scale = 0.0;
        for (int shell = atom_shell_offsets[atom];
             shell < atom_shell_offsets[atom + 1]; ++shell) {
            if (distance_sq > density_cutoff_sq[shell]) continue;
            const double value = density_prefactors[shell]
                * exp(-distance_sq * inverse_sigma_sq[shell]);
            atom_rho += value;
            atom_gradient_scale += -2.0 * inverse_sigma_sq[shell] * value;
        }
        rho += atom_rho;
        gx += atom_gradient_scale * dx;
        gy += atom_gradient_scale * dy;
        gz += atom_gradient_scale * dz;
    }
    density[target] = rho;
    gradient[3 * target] = gx;
    gradient[3 * target + 1] = gy;
    gradient[3 * target + 2] = gz;
}

extern "C" __global__
void gaussian_all_fields(
    const double* targets,
    const int number_targets,
    const double* atom_coords,
    const int number_atoms,
    const int* atom_shell_offsets,
    const double* atom_charges,
    const double* shell_charges,
    const double* sigmas,
    const double* density_prefactors,
    const double* inverse_sigma_sq,
    const double* density_cutoff_sq,
    const double* potential_cutoff_sq,
    const double* finite_potential,
    double* density,
    double* gradient,
    double* potential)
{
    const int target = blockDim.x * blockIdx.x + threadIdx.x;
    if (target >= number_targets) return;

    const double x = targets[3 * target];
    const double y = targets[3 * target + 1];
    const double z = targets[3 * target + 2];
    double rho = 0.0;
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;
    double v = 0.0;

    for (int atom = 0; atom < number_atoms; ++atom) {
        const double dx = x - atom_coords[3 * atom];
        const double dy = y - atom_coords[3 * atom + 1];
        const double dz = z - atom_coords[3 * atom + 2];
        const double distance_sq = dx * dx + dy * dy + dz * dz;
        const int shell_start = atom_shell_offsets[atom];
        const int shell_stop = atom_shell_offsets[atom + 1];
        double atom_rho = 0.0;
        double atom_gradient_scale = 0.0;

        if (distance_sq < 1.0e-24) {
            for (int shell = shell_start; shell < shell_stop; ++shell) {
                atom_rho += density_prefactors[shell];
                v += finite_potential[shell];
            }
        } else {
            const double distance = sqrt(distance_sq);
            const double inverse_distance = 1.0 / distance;
            v += atom_charges[atom] * inverse_distance;
            for (int shell = shell_start; shell < shell_stop; ++shell) {
                if (distance_sq <= density_cutoff_sq[shell]) {
                    const double value = density_prefactors[shell]
                        * exp(-distance_sq * inverse_sigma_sq[shell]);
                    atom_rho += value;
                    atom_gradient_scale +=
                        -2.0 * inverse_sigma_sq[shell] * value;
                }
                if (distance_sq <= potential_cutoff_sq[shell]) {
                    v -= shell_charges[shell]
                        * erfc(distance / sigmas[shell]) * inverse_distance;
                }
            }
        }
        rho += atom_rho;
        gx += atom_gradient_scale * dx;
        gy += atom_gradient_scale * dy;
        gz += atom_gradient_scale * dz;
    }
    density[target] = rho;
    gradient[3 * target] = gx;
    gradient[3 * target + 1] = gy;
    gradient[3 * target + 2] = gz;
    potential[target] = v;
}

extern "C" __global__
void gaussian_local_correction_csr(
    const double* targets,
    const int number_targets,
    const double* atom_coords,
    const int* atom_shell_offsets,
    const double* shell_charges,
    const double* sigmas,
    const double* potential_cutoff_sq,
    const double* finite_potential,
    const int* target_atom_offsets,
    const int* candidate_atoms,
    double* correction)
{
    const int target = blockDim.x * blockIdx.x + threadIdx.x;
    if (target >= number_targets) return;

    const double x = targets[3 * target];
    const double y = targets[3 * target + 1];
    const double z = targets[3 * target + 2];
    double value = 0.0;
    for (int pair = target_atom_offsets[target];
         pair < target_atom_offsets[target + 1]; ++pair) {
        const int atom = candidate_atoms[pair];
        const double dx = x - atom_coords[3 * atom];
        const double dy = y - atom_coords[3 * atom + 1];
        const double dz = z - atom_coords[3 * atom + 2];
        const double distance_sq = dx * dx + dy * dy + dz * dz;
        const int shell_start = atom_shell_offsets[atom];
        const int shell_stop = atom_shell_offsets[atom + 1];
        if (distance_sq < 1.0e-24) {
            for (int shell = shell_start; shell < shell_stop; ++shell) {
                value += finite_potential[shell];
            }
        } else {
            const double distance = sqrt(distance_sq);
            const double inverse_distance = 1.0 / distance;
            for (int shell = shell_start; shell < shell_stop; ++shell) {
                if (distance_sq <= potential_cutoff_sq[shell]) {
                    value -= shell_charges[shell]
                        * erfc(distance / sigmas[shell]) * inverse_distance;
                }
            }
        }
    }
    correction[target] = value;
}
"""


_GAUSSIAN_CUDA_KERNEL_CACHE: tuple[Any, Any, Any] | None = None


def _gaussian_cuda_kernels() -> tuple[Any, Any, Any]:
    """Compile the fused Gaussian kernels once per process."""
    global _GAUSSIAN_CUDA_KERNEL_CACHE
    if _GAUSSIAN_CUDA_KERNEL_CACHE is None:
        import cupy as cp

        module = cp.RawModule(
            code=_GAUSSIAN_CUDA_SOURCE,
            options=("--std=c++11",),
            name_expressions=(
                "gaussian_density_gradient_csr",
                "gaussian_all_fields",
                "gaussian_local_correction_csr",
            ),
        )
        _GAUSSIAN_CUDA_KERNEL_CACHE = (
            module.get_function("gaussian_density_gradient_csr"),
            module.get_function("gaussian_all_fields"),
            module.get_function("gaussian_local_correction_csr"),
        )
    return _GAUSSIAN_CUDA_KERNEL_CACHE


def load_fixed_parameters(parameter_dir: Path) -> dict[int, dict[str, list[float]]]:
    parameters: dict[int, dict[str, list[float]]] = {}
    for path in sorted(parameter_dir.glob("gaussian_params_*.json")):
        symbol = path.stem.removeprefix("gaussian_params_")
        atomic_number = ATOMIC_NUMBERS.get(symbol)
        if atomic_number is None:
            continue
        values = json.loads(path.read_text(encoding="utf-8"))
        charges = np.asarray(values.get("Q"), dtype=np.float64)
        sigmas = np.asarray(values.get("sigma"), dtype=np.float64)
        if (
            charges.ndim != 1 or charges.size == 0
            or charges.shape != sigmas.shape
            or not np.isfinite(charges).all()
            or not np.isfinite(sigmas).all()
            or np.any(sigmas <= 0.0)
        ):
            raise ValueError(f"Invalid fixed Gaussian parameters: {path}")
        parameters[atomic_number] = {
            "Q": charges.tolist(), "sigma": sigmas.tolist()
        }
    if not parameters:
        raise FileNotFoundError(f"No gaussian_params_*.json under {parameter_dir}")
    return parameters


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {value}")
    return device


def load_model(
    checkpoint_path: Path,
    fixed_parameters: Mapping[int, Mapping[str, Any]],
    device: torch.device,
) -> DeepHartree:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_model_from_state_dict(
        normalize_state_dict(checkpoint), fixed_parameters
    )
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class SpatialNeighborIndex:
    """CPU KD-tree that creates sparse target-to-atom candidate pairs."""

    def __init__(self, atom_coords: np.ndarray) -> None:
        self.atom_coords = np.ascontiguousarray(atom_coords, dtype=np.float64)
        if self.atom_coords.ndim != 2 or self.atom_coords.shape[1] != 3:
            raise ValueError("atom_coords must have shape (n_atoms, 3)")
        self.tree = cKDTree(self.atom_coords)

    def query(
        self, target_coords: np.ndarray, radius: float
    ) -> tuple[np.ndarray, np.ndarray]:
        targets = np.ascontiguousarray(target_coords, dtype=np.float64)
        if len(targets) == 0 or len(self.atom_coords) == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        target_tree = cKDTree(targets)
        pairs = target_tree.sparse_distance_matrix(
            self.tree, float(radius), output_type="coo_matrix"
        )
        grid_index = np.asarray(pairs.row, dtype=np.int64)
        atom_index = np.asarray(pairs.col, dtype=np.int64)
        order = np.lexsort((atom_index, grid_index))
        return grid_index[order], atom_index[order]

    def atom_edges(self, radius: float, device: torch.device) -> torch.Tensor:
        pairs = self.tree.query_pairs(float(radius), output_type="ndarray")
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if not len(pairs):
            return torch.empty((2, 0), dtype=torch.long, device=device)
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        pairs = pairs[order]
        edges = np.concatenate((pairs, pairs[:, [1, 0]]), axis=0).T
        return torch.as_tensor(edges, dtype=torch.long, device=device)

    def grid_edges(
        self,
        target_coords: np.ndarray,
        radius: float,
        device: torch.device,
    ) -> torch.Tensor:
        grid_index, atom_index = self.query(target_coords, radius)
        if not grid_index.size:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        edges = np.stack((grid_index, atom_index), axis=0)
        return torch.as_tensor(edges, dtype=torch.long, device=device)

    def hybrid7_edges(
        self,
        center_coords: np.ndarray,
        expanded_coords: torch.Tensor,
        atom_coords: torch.Tensor,
        radius: float,
        step: float,
    ) -> torch.Tensor:
        grid_index, atom_index = self.query(
            center_coords, radius + abs(step) + NEIGHBOR_MARGIN_BOHR
        )
        device = expanded_coords.device
        if not grid_index.size:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        stencil = np.arange(7, dtype=np.int64)
        expanded_index = (
            np.repeat(grid_index, 7) * 7
            + np.tile(stencil, len(grid_index))
        )
        expanded_atom = np.repeat(atom_index, 7)
        order = np.lexsort((expanded_atom, expanded_index))
        expanded_index = expanded_index[order]
        expanded_atom = expanded_atom[order]
        candidate = torch.as_tensor(
            np.stack((expanded_index, expanded_atom), axis=0),
            dtype=torch.long,
            device=device,
        )
        candidate_grid, candidate_atom = candidate
        distance_sq = (
            expanded_coords[candidate_grid] - atom_coords[candidate_atom]
        ).square().sum(dim=-1)
        return candidate[:, distance_sq < radius * radius].contiguous()


def _gaussian_screen_radii(
    charges: np.ndarray,
    sigmas: np.ndarray,
    epsilon: float,
    *,
    include_potential: bool,
) -> np.ndarray:
    """Per-shell radius at which every requested Gaussian tail is below epsilon."""
    absolute_charge = np.abs(charges)
    amplitude = absolute_charge / (math.pi ** 1.5 * sigmas**3)

    def maximum_bound(x: np.ndarray) -> np.ndarray:
        exponential = np.exp(-(x * x))
        density_bound = amplitude * exponential
        gradient_bound = 2.0 * x / sigmas * density_bound
        maximum = np.maximum(density_bound, gradient_bound)
        if include_potential:
            potential_bound = absolute_charge * erfc(x) / (
                sigmas * np.maximum(x, 1.0e-300)
            )
            maximum = np.maximum(maximum, potential_bound)
        return maximum

    low = np.zeros_like(sigmas)
    high = np.ones_like(sigmas)
    active = absolute_charge > 0.0
    while np.any(active & (maximum_bound(high) > epsilon)):
        high[active & (maximum_bound(high) > epsilon)] *= 2.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        too_large = maximum_bound(middle) > epsilon
        low = np.where(too_large, middle, low)
        high = np.where(too_large, high, middle)
    return np.where(active, sigmas * high, 0.0)


class GaussianFieldEvaluator:
    """Atom-grouped, screened Gaussian fields evaluated by fused CUDA kernels."""

    def __init__(
        self,
        parameters: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        atom_coords: np.ndarray,
        atom_electron_charges: np.ndarray,
        density_epsilon: float = DENSITY_SCREEN_EPS,
        potential_epsilon: float = POTENTIAL_SCREEN_EPS,
        fmm_shell_threshold: int = FMM_SHELL_THRESHOLD,
        enable_fmm: bool = True,
    ) -> None:
        import cupy as cp

        charges, sigmas, centers = parameters
        if not charges.is_cuda or not sigmas.is_cuda or not centers.is_cuda:
            raise RuntimeError("Gaussian CUDA evaluation requires GPU parameters")
        charges_cpu = charges.detach().cpu().numpy().astype(np.float64)
        sigmas_cpu = sigmas.detach().cpu().numpy().astype(np.float64)
        self.atom_coords = np.ascontiguousarray(atom_coords, dtype=np.float64)
        raw_centers = centers.detach().cpu().numpy().astype(np.float64)
        supplied_atom_charges = np.ascontiguousarray(
            atom_electron_charges, dtype=np.float64
        )
        if len(supplied_atom_charges) != len(self.atom_coords):
            raise ValueError("atom_electron_charges must contain one value per atom")
        # Gaussian centers are atom positions expanded in float32 by the model.
        # Canonicalize them to the corresponding float64 PySCF coordinates and
        # group all shells belonging to one atom contiguously.
        atom_tree = cKDTree(self.atom_coords)
        center_distance, center_atom = atom_tree.query(raw_centers, k=1)
        if np.max(center_distance, initial=0.0) > 1.0e-4:
            raise ValueError("Gaussian center is not located on an atom")
        center_atom = np.asarray(center_atom, dtype=np.int32)
        order = np.argsort(center_atom, kind="stable")
        center_atom = center_atom[order]
        self.charges = np.ascontiguousarray(charges_cpu[order])
        self.sigmas = np.ascontiguousarray(sigmas_cpu[order])
        self.centers = np.ascontiguousarray(
            self.atom_coords[center_atom]
        )
        number_atoms = len(self.atom_coords)
        shell_counts = np.bincount(center_atom, minlength=number_atoms).astype(
            np.int32, copy=False
        )
        self.atom_shell_offsets = np.empty(number_atoms + 1, dtype=np.int32)
        self.atom_shell_offsets[0] = 0
        np.cumsum(shell_counts, out=self.atom_shell_offsets[1:])
        self.atom_charges = np.bincount(
            center_atom,
            weights=self.charges,
            minlength=number_atoms,
        ).astype(np.float64, copy=False)
        if not np.allclose(
            self.atom_charges, supplied_atom_charges, rtol=2.0e-6, atol=2.0e-6
        ):
            raise ValueError("Flattened Gaussian charges do not match atom charges")
        self.density_epsilon = float(density_epsilon)
        self.potential_epsilon = float(potential_epsilon)
        if self.density_epsilon <= 0.0 or self.potential_epsilon <= 0.0:
            raise ValueError("Gaussian screening tolerances must be positive")
        self.fmm_shell_threshold = int(fmm_shell_threshold)
        if self.fmm_shell_threshold < 0:
            raise ValueError("fmm_shell_threshold must be non-negative")
        # The threshold is deliberately strict: exactly 400 shells still use
        # the direct CUDA path, while shell 401 switches the AD Coulomb field.
        self.uses_fmm = bool(enable_fmm) and (
            len(self.charges) > self.fmm_shell_threshold
        )
        self._fmm3dpy = None
        if self.uses_fmm:
            try:
                import fmm3dpy
            except ImportError as error:
                raise RuntimeError(
                    f"An AD molecule with more than {self.fmm_shell_threshold} "
                    "Gaussian shells requires fmm3dpy for its Coulomb field"
                ) from error
            self._fmm3dpy = fmm3dpy

        self.density_screen_radii = _gaussian_screen_radii(
            self.charges,
            self.sigmas,
            self.density_epsilon,
            include_potential=False,
        )
        self.potential_screen_radii = _gaussian_screen_radii(
            self.charges,
            self.sigmas,
            self.potential_epsilon,
            include_potential=True,
        )
        density_atom_radii = np.maximum.reduceat(
            self.density_screen_radii, self.atom_shell_offsets[:-1]
        )
        self._density_atom_radii = density_atom_radii
        self._density_radius_buckets = self._make_radius_buckets(
            density_atom_radii
        )
        potential_atom_radii = np.maximum.reduceat(
            self.potential_screen_radii, self.atom_shell_offsets[:-1]
        )
        self._potential_atom_radii = potential_atom_radii
        self._potential_radius_buckets = self._make_radius_buckets(
            potential_atom_radii
        )

        inverse_sigma_sq = self.sigmas**-2
        density_prefactors = self.charges * (
            inverse_sigma_sq / math.pi
        ) ** 1.5
        finite_potential = 2.0 * self.charges / (
            math.sqrt(math.pi) * self.sigmas
        )
        self.device_id = int(charges.device.index or 0)
        with cp.cuda.Device(self.device_id):
            self._atom_coords_gpu = cp.asarray(self.atom_coords)
            self._atom_shell_offsets_gpu = cp.asarray(self.atom_shell_offsets)
            self._atom_charges_gpu = cp.asarray(self.atom_charges)
            self._charges_gpu = cp.asarray(self.charges)
            self._sigmas_gpu = cp.asarray(self.sigmas)
            self._inverse_sigma_sq_gpu = cp.asarray(inverse_sigma_sq)
            self._density_prefactors_gpu = cp.asarray(density_prefactors)
            self._density_cutoff_sq_gpu = cp.asarray(
                self.density_screen_radii**2
            )
            self._potential_cutoff_sq_gpu = cp.asarray(
                self.potential_screen_radii**2
            )
            self._finite_potential_gpu = cp.asarray(finite_potential)
            (
                self._density_gradient_kernel,
                self._all_fields_kernel,
                self._local_correction_kernel,
            ) = _gaussian_cuda_kernels()

    def _make_radius_buckets(
        self, atom_radii: np.ndarray
    ) -> tuple[tuple[float, np.ndarray, cKDTree], ...]:
        """Group atoms by powers-of-two cutoff radii for bounded KD-tree queries."""
        positive = atom_radii > 0.0
        if not np.any(positive):
            return ()
        exponents = np.ceil(np.log2(atom_radii[positive])).astype(np.int32)
        atom_indices = np.flatnonzero(positive).astype(np.int32)
        buckets = []
        for exponent in np.unique(exponents):
            members = atom_indices[exponents == exponent]
            upper_radius = float(2.0 ** int(exponent))
            buckets.append(
                (upper_radius, members, cKDTree(self.atom_coords[members]))
            )
        return tuple(buckets)

    def _candidate_csr(
        self,
        targets: np.ndarray,
        atom_radii: np.ndarray,
        radius_buckets: tuple[tuple[float, np.ndarray, cKDTree], ...],
    ) -> tuple[Any, Any]:
        """Build target-to-atom CSR candidates using atom radius buckets."""
        import cupy as cp

        count = len(targets)
        target_parts: list[np.ndarray] = []
        atom_parts: list[np.ndarray] = []
        if count and radius_buckets:
            target_tree = cKDTree(targets)
            for upper_radius, members, atom_tree in radius_buckets:
                pairs = target_tree.sparse_distance_matrix(
                    atom_tree, upper_radius, output_type="coo_matrix"
                )
                if not pairs.nnz:
                    continue
                target_index = np.asarray(pairs.row, dtype=np.int32)
                atom_index = members[np.asarray(pairs.col, dtype=np.int32)]
                distance = np.asarray(pairs.data, dtype=np.float64)
                keep = distance <= atom_radii[atom_index]
                target_parts.append(target_index[keep])
                atom_parts.append(atom_index[keep])

        if target_parts:
            target_index = np.concatenate(target_parts)
            atom_index = np.concatenate(atom_parts)
            order = np.lexsort((atom_index, target_index))
            target_index = target_index[order]
            atom_index = atom_index[order]
            counts = np.bincount(target_index, minlength=count).astype(
                np.int32, copy=False
            )
        else:
            atom_index = np.empty(0, dtype=np.int32)
            counts = np.zeros(count, dtype=np.int32)
        offsets = np.empty(count + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        with cp.cuda.Device(self.device_id):
            return cp.asarray(offsets), cp.asarray(atom_index)

    def _targets_gpu(self, targets: np.ndarray, device_targets: Any | None) -> Any:
        import cupy as cp

        source = targets if device_targets is None else device_targets
        with cp.cuda.Device(self.device_id):
            return cp.ascontiguousarray(cp.asarray(source, dtype=cp.float64))

    def evaluate_density_gradient_gpu(
        self,
        target_coords: np.ndarray,
        *,
        device_coords: Any | None = None,
    ) -> tuple[Any, Any]:
        """Evaluate screened density and gradient on GPU and keep results there."""
        import cupy as cp

        targets = np.ascontiguousarray(target_coords, dtype=np.float64)
        count = len(targets)
        with cp.cuda.Device(self.device_id):
            targets_gpu = self._targets_gpu(targets, device_coords)
            density = cp.empty(count, dtype=cp.float64)
            gradient = cp.empty((count, 3), dtype=cp.float64)
            offsets, candidate_atoms = self._candidate_csr(
                targets,
                self._density_atom_radii,
                self._density_radius_buckets,
            )
            threads = 128
            blocks = (count + threads - 1) // threads
            if blocks:
                self._density_gradient_kernel(
                    (blocks,),
                    (threads,),
                    (
                        targets_gpu,
                        np.int32(count),
                        self._atom_coords_gpu,
                        self._atom_shell_offsets_gpu,
                        self._density_prefactors_gpu,
                        self._inverse_sigma_sq_gpu,
                        self._density_cutoff_sq_gpu,
                        offsets,
                        candidate_atoms,
                        density,
                        gradient,
                    ),
                )
        return density, gradient

    def evaluate_density_gradient(
        self, target_coords: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compatibility wrapper returning CUDA-evaluated fields as NumPy arrays."""
        import cupy as cp

        density, gradient = self.evaluate_density_gradient_gpu(target_coords)
        return cp.asnumpy(density), cp.asnumpy(gradient)

    def _fmm_point_potential(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate sum_A Q_A/|r-R_A| with FMM3D and repair its near field."""
        if self._fmm3dpy is None:
            raise RuntimeError(
                "FMM point potential requested below its shell threshold"
            )
        result = self._fmm3dpy.lfmm3d(
            eps=self.potential_epsilon,
            sources=self.atom_coords.T,
            charges=self.atom_charges,
            targets=targets.T,
            pg=0,
            pgt=1,
        )
        # FMM3D's Laplace Green's function is 1/(4*pi*r), whereas the model
        # Coulomb potential uses 1/r.
        potential = 4.0 * math.pi * np.asarray(
            result.pottarg, dtype=np.float64
        ).reshape(-1)

        # The short-range erfc correction cancels most of the point potential.
        # Recompute this small near set directly to avoid magnifying FMM error.
        nearest_distance, _ = cKDTree(self.atom_coords).query(targets, k=1)
        near = np.asarray(nearest_distance) < FMM_NEAR_RADIUS_BOHR
        if np.any(near):
            displacement = targets[near, None, :] - self.atom_coords[None, :, :]
            distance = np.linalg.norm(displacement, axis=-1)
            inverse_distance = np.zeros_like(distance)
            np.divide(1.0, distance, out=inverse_distance, where=distance > 1.0e-12)
            potential[near] = inverse_distance @ self.atom_charges
        return potential

    def _local_coulomb_correction(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate screened shell-wise -Q*erfc(r/sigma)/r on CUDA."""
        import cupy as cp

        count = len(targets)
        with cp.cuda.Device(self.device_id):
            targets_gpu = self._targets_gpu(targets, None)
            correction = cp.empty(count, dtype=cp.float64)
            offsets, candidate_atoms = self._candidate_csr(
                targets,
                self._potential_atom_radii,
                self._potential_radius_buckets,
            )
            threads = 128
            blocks = (count + threads - 1) // threads
            if blocks:
                self._local_correction_kernel(
                    (blocks,),
                    (threads,),
                    (
                        targets_gpu,
                        np.int32(count),
                        self._atom_coords_gpu,
                        self._atom_shell_offsets_gpu,
                        self._charges_gpu,
                        self._sigmas_gpu,
                        self._potential_cutoff_sq_gpu,
                        self._finite_potential_gpu,
                        offsets,
                        candidate_atoms,
                        correction,
                    ),
                )
            return cp.asnumpy(correction)

    def evaluate(
        self, target_coords: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate Gaussian fields, switching AD Coulomb to FMM above 400 shells."""
        import cupy as cp

        targets = np.ascontiguousarray(target_coords, dtype=np.float64)
        count = len(targets)
        if count == 0:
            return (
                np.zeros(0, dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        if self.uses_fmm:
            density, gradient = self.evaluate_density_gradient(targets)
            potential = self._fmm_point_potential(targets)
            potential += self._local_coulomb_correction(targets)
            return density, gradient, potential
        with cp.cuda.Device(self.device_id):
            targets_gpu = self._targets_gpu(targets, None)
            density = cp.empty(count, dtype=cp.float64)
            gradient = cp.empty((count, 3), dtype=cp.float64)
            potential = cp.empty(count, dtype=cp.float64)
            threads = 128
            blocks = (count + threads - 1) // threads
            self._all_fields_kernel(
                (blocks,),
                (threads,),
                (
                    targets_gpu,
                    np.int32(count),
                    self._atom_coords_gpu,
                    np.int32(len(self.atom_coords)),
                    self._atom_shell_offsets_gpu,
                    self._atom_charges_gpu,
                    self._charges_gpu,
                    self._sigmas_gpu,
                    self._density_prefactors_gpu,
                    self._inverse_sigma_sq_gpu,
                    self._density_cutoff_sq_gpu,
                    self._potential_cutoff_sq_gpu,
                    self._finite_potential_gpu,
                    density,
                    gradient,
                    potential,
                ),
            )
            return (
                cp.asnumpy(density),
                cp.asnumpy(gradient),
                cp.asnumpy(potential),
            )


def encode_molecule(
    model: DeepHartree,
    mol: Any,
    device: torch.device,
    density_epsilon: float = DENSITY_SCREEN_EPS,
    enable_fmm: bool = True,
) -> tuple[
    torch.Tensor,
    Mapping[str, object],
    GaussianFieldEvaluator,
    np.ndarray,
    SpatialNeighborIndex,
]:
    atom_coords_np = np.asarray(mol.atom_coords(), dtype=np.float64)
    neighbor_index = SpatialNeighborIndex(atom_coords_np)
    atom_coords = torch.as_tensor(
        atom_coords_np, dtype=torch.float32, device=device
    )
    atom_features = torch.as_tensor(
        np.asarray(mol.atom_charges()), dtype=torch.float32, device=device
    ).unsqueeze(1)
    edges = neighbor_index.atom_edges(model.r_cut, device)
    node_batch = torch.zeros(atom_coords.shape[0], dtype=torch.long, device=device)
    with torch.inference_mode():
        cache = model.encode_atoms(atom_features, atom_coords, edges, node_batch)
        gaussian_parameters = model.get_gaussian_params(cache, atom_coords)

        atomic_numbers = cache["atomic_numbers"]
        learned = cache["learned_charges"]
        atom_electron_charges = []
        for atom_index, atomic_number in enumerate(atomic_numbers.tolist()):
            shell_count = model.num_shells[atomic_number]
            fixed_q, _ = model._get_fixed_params(atomic_number)
            total = learned[atom_index, :shell_count].sum() + fixed_q.sum()
            atom_electron_charges.append(float(total.detach().cpu()))
    atom_electron_charges_array = np.asarray(
        atom_electron_charges, dtype=np.float64
    )
    gaussian_evaluator = GaussianFieldEvaluator(
        gaussian_parameters,
        atom_coords_np,
        atom_electron_charges_array,
        density_epsilon,
        enable_fmm=enable_fmm,
    )
    return (
        atom_coords,
        cache,
        gaussian_evaluator,
        atom_electron_charges_array,
        neighbor_index,
    )


def ad_chunk(
    model: DeepHartree,
    atom_coords: torch.Tensor,
    cache: Mapping[str, object],
    neighbor_index: SpatialNeighborIndex,
    coords: np.ndarray,
    device: torch.device,
    radial_epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = torch.as_tensor(coords, dtype=torch.float32, device=device).requires_grad_(
        True
    )
    edges = neighbor_index.grid_edges(coords, model.r_cut, device)
    if edges.shape[1] == 0:
        local_potential = torch.zeros(grid.shape[0], dtype=grid.dtype, device=device)
        local_density = torch.zeros_like(local_potential)
        local_gradient = torch.zeros_like(grid)
    else:
        local_potential = model.evaluate_local_potential(
            cache,
            atom_coords,
            grid,
            edges,
            radial_epsilon=radial_epsilon,
        )
        first = torch.autograd.grad(
            local_potential, grid,
            grad_outputs=torch.ones_like(local_potential),
            create_graph=True, retain_graph=True,
        )[0]
        laplacian = torch.zeros_like(local_potential)
        for axis in range(3):
            second = torch.autograd.grad(
                first[:, axis], grid,
                grad_outputs=torch.ones_like(first[:, axis]),
                create_graph=True, retain_graph=True,
            )[0]
            laplacian = laplacian + second[:, axis]
        local_density = -laplacian / (4.0 * math.pi)
        local_gradient = torch.autograd.grad(
            local_density, grid,
            grad_outputs=torch.ones_like(local_density),
            create_graph=False, retain_graph=False,
        )[0]
    if not all(
        torch.isfinite(value).all().item()
        for value in (local_density, local_gradient, local_potential)
    ):
        raise FloatingPointError(
            "AD local fields contain NaN or infinity; reduce the inference "
            "chunk only for OOM, not for a numerical failure"
        )
    return tuple(
        value.detach().cpu().numpy().astype(np.float64, copy=False)
        for value in (local_density, local_gradient, local_potential)
    )


def hybrid7_chunk(
    model: DeepHartree,
    atom_coords: torch.Tensor,
    cache: Mapping[str, object],
    neighbor_index: SpatialNeighborIndex,
    coords: np.ndarray,
    device: torch.device,
    step: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = torch.as_tensor(coords, dtype=torch.float32, device=device).requires_grad_(
        True
    )
    offsets = grid.new_tensor(
        ((0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0),
         (0, 1, 0), (0, 0, -1), (0, 0, 1))
    )
    expanded = (grid[:, None, :] + step * offsets[None, :, :]).reshape(-1, 3)
    edges = neighbor_index.hybrid7_edges(
        coords, expanded, atom_coords, model.r_cut, step
    )
    values = model.evaluate_local_potential(
        cache, atom_coords, expanded, edges
    ).reshape(grid.shape[0], 7)
    local_potential = values[:, 0]
    laplacian = (values[:, 1:].sum(dim=1) - 6.0 * local_potential) / step**2
    local_density = -laplacian / (4.0 * math.pi)
    if edges.shape[1] == 0:
        local_gradient = torch.zeros_like(grid)
    else:
        local_gradient = torch.autograd.grad(
            local_density, grid,
            grad_outputs=torch.ones_like(local_density),
            create_graph=False, retain_graph=False,
        )[0]
    return tuple(
        value.detach().cpu().numpy().astype(np.float64, copy=False)
        for value in (local_density, local_gradient, local_potential)
    )


def is_cuda_oom(error: RuntimeError) -> bool:
    return "out of memory" in str(error).lower() and "cuda" in str(error).lower()


class FieldEvaluator:
    """Reusable encoded molecule for streamed grid-block evaluation."""

    def __init__(
        self,
        model: DeepHartree,
        mol: Any,
        method: str,
        device: torch.device,
        fd_step: float,
        density_epsilon: float = DENSITY_SCREEN_EPS,
        ad_radial_epsilon: float = DEFAULT_AD_RADIAL_EPSILON_BOHR,
    ) -> None:
        if method not in ("ad", "hybrid7"):
            raise ValueError(f"Unknown field method: {method}")
        self.model = model
        self.device = device
        self.method = method
        self.fd_step = float(fd_step)
        self.ad_radial_epsilon = float(ad_radial_epsilon)
        if self.method == "ad" and self.ad_radial_epsilon <= 0.0:
            raise ValueError(
                "ad_radial_epsilon must be positive for stable third-order AD"
            )
        (
            self.atom_coords,
            self.cache,
            self.gaussian_evaluator,
            self.atom_electron_charges,
            self.neighbor_index,
        ) = encode_molecule(
            model,
            mol,
            device,
            density_epsilon,
            enable_fmm=self.method == "ad",
        )

    def evaluate_local(
        self, grid_coords: np.ndarray, chunk_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(grid_coords) == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        density = np.empty(len(grid_coords), dtype=np.float64)
        gradient = np.empty((len(grid_coords), 3), dtype=np.float64)
        potential = np.empty(len(grid_coords), dtype=np.float64)
        requested_chunk = int(chunk_size)
        if requested_chunk <= 0:
            raise ValueError("chunk_size must be positive")
        active_chunk = min(requested_chunk, len(grid_coords))
        start = 0
        while start < len(grid_coords):
            stop = min(start + active_chunk, len(grid_coords))
            coords = grid_coords[start:stop]
            try:
                if self.method == "ad":
                    values = ad_chunk(
                        self.model, self.atom_coords, self.cache,
                        self.neighbor_index, coords, self.device,
                        self.ad_radial_epsilon,
                    )
                else:
                    values = hybrid7_chunk(
                        self.model, self.atom_coords, self.cache,
                        self.neighbor_index, coords, self.device, self.fd_step,
                    )
            except FloatingPointError as error:
                raise FloatingPointError(
                    f"Non-finite {self.method} fields in grid rows "
                    f"{start}:{stop}: {error}"
                ) from error
            except RuntimeError as error:
                if not is_cuda_oom(error) or active_chunk <= 1:
                    raise
                active_chunk = max(1, active_chunk // 2)
                torch.cuda.empty_cache()
                print(f"  CUDA OOM: retrying with chunk={active_chunk}", flush=True)
                continue
            if not all(np.isfinite(value).all() for value in values):
                raise FloatingPointError(
                    f"Non-finite {self.method} fields in grid rows {start}:{stop}"
                )
            density[start:stop], gradient[start:stop], potential[start:stop] = values
            start = stop
        return density, gradient, potential

    def evaluate(
        self, grid_coords: np.ndarray, chunk_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        density, gradient, potential = self.evaluate_local(
            grid_coords, chunk_size
        )
        for gaussian_start in range(0, len(grid_coords), GAUSSIAN_TARGET_BLOCK):
            gaussian_stop = min(
                gaussian_start + GAUSSIAN_TARGET_BLOCK, len(grid_coords)
            )
            gaussian_values = self.gaussian_evaluator.evaluate(
                grid_coords[gaussian_start:gaussian_stop]
            )
            density[gaussian_start:gaussian_stop] += gaussian_values[0]
            gradient[gaussian_start:gaussian_stop] += gaussian_values[1]
            potential[gaussian_start:gaussian_stop] += gaussian_values[2]
        if not all(
            np.isfinite(value).all()
            for value in (density, gradient, potential)
        ):
            raise FloatingPointError("Model fields contain NaN or infinity")
        return density, gradient, potential
