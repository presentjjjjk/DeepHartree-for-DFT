"""Self-contained PaiNN model used by the level-3 density evaluation.

The evaluator intentionally does not import a training project or another file
under ``DeepHartree/scripts``.  The architecture below retains the checkpoint
key layout of the trained DeepHartree PaiNN model, while inferring the element
set and Gaussian shell counts from the checkpoint at load time.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn


DEFAULT_R_CUT_BOHR = 9.448630623


class ShiftedSoftplus(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(value) - np.log(2.0)


def scatter_add(
    source: torch.Tensor,
    index: torch.Tensor,
    dim_size: int,
) -> torch.Tensor:
    output = source.new_zeros((dim_size, *source.shape[1:]))
    if index.numel():
        output.index_add_(0, index, source)
    return output


def compute_rbf(
    distance: torch.Tensor,
    rbf_dim: int,
    r_cut: float,
    *,
    grid: bool = False,
) -> torch.Tensor:
    if grid:
        distance = distance + 0.5
    basis = torch.arange(
        1, rbf_dim + 1, dtype=distance.dtype, device=distance.device
    ).unsqueeze(0)
    argument = basis * torch.pi * distance / r_cut
    near_zero = argument.abs() < 1.0e-8
    safe_argument = torch.where(near_zero, 1.0e-8, argument)
    sinc = torch.where(
        near_zero,
        1.0 - argument.square() / 6.0 + argument.pow(4) / 120.0,
        torch.sin(safe_argument) / safe_argument,
    )
    return math.sqrt(2.0 / r_cut) * (basis * torch.pi / r_cut) * sinc


def cutoff(distance: torch.Tensor, r_cut: float) -> torch.Tensor:
    scaled = distance / r_cut
    denominator = 1.0 - scaled.square()
    # The envelope has already underflowed to zero beyond this point.  Cutting
    # the tail explicitly prevents third-order AD from forming 0 * inf near
    # r_cut through derivatives of inverse powers of ``denominator``.
    exponent_limit = -math.log(torch.finfo(distance.dtype).tiny)
    mask = denominator > 1.0 / exponent_limit
    output = torch.zeros_like(distance)
    if mask.any():
        output[mask] = torch.exp(-1.0 / denominator[mask]) * math.e
    return output


class EquivariantLayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1.0e-8) -> None:
        super().__init__()
        self.scalar_norm = nn.LayerNorm(channels, eps=eps)
        self.eps = float(eps)
        self.vector_scale = nn.Parameter(torch.ones(channels))

    def forward(
        self, scalar: torch.Tensor, vector: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scalar = self.scalar_norm(scalar)
        vector_rms = torch.sqrt(
            torch.mean(vector.square(), dim=(1, 2), keepdim=True) + self.eps
        )
        vector = vector / vector_rms * self.vector_scale.view(1, -1, 1)
        return scalar, vector


class PaiNNMessage(nn.Module):
    def __init__(self, channels: int, rbf_dim: int, r_cut: float) -> None:
        super().__init__()
        self.channels = channels
        self.r_cut = float(r_cut)
        self.scalar_net = nn.Sequential(
            nn.Linear(channels, channels),
            ShiftedSoftplus(),
            nn.Linear(channels, channels * 3),
        )
        self.filter_net = nn.Linear(rbf_dim, channels * 3)

    def forward(
        self,
        scalar: torch.Tensor,
        vector: torch.Tensor,
        edge_index: torch.Tensor,
        rbf: torch.Tensor,
        cutoff_weight: torch.Tensor,
        unit_difference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source, destination = edge_index
        weights = self.filter_net(rbf) * cutoff_weight
        messages = self.scalar_net(scalar[source]) * weights
        scalar_1, scalar_2, scalar_3 = torch.split(
            messages, self.channels, dim=-1
        )
        delta_scalar = scatter_add(scalar_1, destination, scalar.shape[0])
        vector_edge = (
            vector[source] * scalar_2.unsqueeze(-1)
            + unit_difference.unsqueeze(1) * scalar_3.unsqueeze(-1)
        )
        delta_vector = scatter_add(vector_edge, destination, scalar.shape[0])
        return delta_scalar, delta_vector


class PaiNNUpdate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.V = nn.Linear(channels, channels, bias=False)
        self.U = nn.Linear(channels, channels, bias=False)
        self.update_s = nn.Sequential(
            nn.Linear(channels * 2, channels),
            ShiftedSoftplus(),
            nn.Linear(channels, channels * 3),
        )
        self.proj = nn.Linear(channels, channels * 3, bias=False)

    def forward(
        self, scalar: torch.Tensor, vector: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vector_v = self.V(vector.transpose(1, 2)).transpose(1, 2)
        vector_u = self.U(vector.transpose(1, 2)).transpose(1, 2)
        vector_norm = torch.sqrt(vector_v.square().sum(dim=-1) + 1.0e-8)
        updates = self.update_s(torch.cat((scalar, vector_norm), dim=-1))
        updates = updates * torch.tanh(self.proj(scalar))
        update_ss, update_sv, update_vv = torch.split(
            updates, self.channels, dim=-1
        )
        inner_product = (vector_v * vector_u).sum(dim=-1)
        return (
            update_ss + update_sv * inner_product,
            update_vv.unsqueeze(-1) * vector_u,
        )


class PaiNNNodeToGrid(nn.Module):
    def __init__(self, channels: int, rbf_dim: int, r_cut: float) -> None:
        super().__init__()
        self.in_channels = channels
        self.r_cut = float(r_cut)
        self.filter_net = nn.Linear(rbf_dim, channels * 3)
        self.scalar_net = nn.Sequential(
            nn.Linear(channels, channels),
            ShiftedSoftplus(),
            nn.Linear(channels, channels * 3),
        )

    def forward(
        self,
        node_messages: torch.Tensor,
        node_vector: torch.Tensor,
        grid_scalar: torch.Tensor,
        grid_vector: torch.Tensor,
        grid_edge_index: torch.Tensor,
        rbf: torch.Tensor,
        cutoff_weight: torch.Tensor,
        unit_difference: torch.Tensor,
        num_grids: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grid_index, node_index = grid_edge_index
        weights = self.filter_net(rbf) * cutoff_weight
        messages = node_messages[node_index] * weights
        scalar_1, scalar_2, scalar_3 = torch.split(
            messages, self.in_channels, dim=-1
        )
        delta_scalar = scatter_add(scalar_1, grid_index, num_grids)
        vector_edge = (
            node_vector[node_index] * scalar_2.unsqueeze(-1)
            + unit_difference.unsqueeze(1) * scalar_3.unsqueeze(-1)
        )
        delta_vector = scatter_add(vector_edge, grid_index, num_grids)
        return delta_scalar, delta_vector


class PaiNNLayer(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, rbf_dim: int, r_cut: float
    ) -> None:
        super().__init__()
        self.message = PaiNNMessage(in_channels, rbf_dim, r_cut)
        self.update = PaiNNUpdate(in_channels)
        self.node_grid = PaiNNNodeToGrid(in_channels, rbf_dim, r_cut)
        self.grid_update = PaiNNUpdate(in_channels)
        self.s_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.v_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.grid_s_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.grid_v_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.node_norm = EquivariantLayerNorm(out_channels)

    def forward_nodes(
        self,
        scalar: torch.Tensor,
        vector: torch.Tensor,
        edge_index: torch.Tensor,
        rbf: torch.Tensor,
        cutoff_weight: torch.Tensor,
        unit_difference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        delta_scalar, delta_vector = self.message(
            scalar, vector, edge_index, rbf, cutoff_weight, unit_difference
        )
        scalar, vector = scalar + delta_scalar, vector + delta_vector
        delta_scalar, delta_vector = self.update(scalar, vector)
        scalar, vector = scalar + delta_scalar, vector + delta_vector
        grid_node_scalar, grid_node_vector = scalar, vector
        scalar = self.s_proj(scalar)
        vector = self.v_proj(vector.transpose(1, 2)).transpose(1, 2)
        scalar, vector = self.node_norm(scalar, vector)
        return scalar, vector, grid_node_scalar, grid_node_vector

    def forward_grid(
        self,
        node_messages: torch.Tensor,
        node_vector: torch.Tensor,
        grid_scalar: torch.Tensor,
        grid_vector: torch.Tensor,
        grid_edge_index: torch.Tensor,
        rbf: torch.Tensor,
        cutoff_weight: torch.Tensor,
        unit_difference: torch.Tensor,
        num_grids: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta_scalar, delta_vector_1 = self.node_grid(
            node_messages,
            node_vector,
            grid_scalar,
            grid_vector,
            grid_edge_index,
            rbf,
            cutoff_weight,
            unit_difference,
            num_grids,
        )
        grid_scalar = grid_scalar + delta_scalar
        delta_scalar, delta_vector_2 = self.grid_update(grid_scalar, grid_vector)
        grid_scalar = grid_scalar + delta_scalar
        grid_vector = grid_vector + delta_vector_1 + delta_vector_2
        return (
            self.grid_s_proj(grid_scalar),
            self.grid_v_proj(grid_vector.transpose(1, 2)).transpose(1, 2),
        )


class DeepHartree(nn.Module):
    def __init__(
        self,
        channels_config: list[tuple[int, int]],
        fixed_parameters: Mapping[int, Mapping[str, torch.Tensor]],
        num_shells: Mapping[int, int],
        encoding_dim: int = 8,
        r_cut: float = DEFAULT_R_CUT_BOHR,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            PaiNNLayer(in_channels, out_channels, encoding_dim, r_cut)
            for in_channels, out_channels in channels_config
        )
        self.in_channels = int(channels_config[0][0])
        self.out_channels = int(channels_config[-1][1])
        self.rbf_dim = int(encoding_dim)
        self.r_cut = float(r_cut)
        self.elem_embedding = nn.Embedding(64, self.in_channels)
        self.predict = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels, bias=False),
            ShiftedSoftplus(),
            nn.Linear(self.out_channels, 1, bias=False),
        )

        self.num_shells = {int(key): int(value) for key, value in num_shells.items()}
        self.num_learnable = max(self.num_shells.values())
        self.sigma_min = 1.0e-3
        self.charge_nets = nn.ModuleDict()
        self.sigma_nets = nn.ModuleDict()
        for atomic_number, shell_count in self.num_shells.items():
            key = str(atomic_number)
            self.charge_nets[key] = nn.Sequential(
                nn.Linear(self.out_channels, self.out_channels),
                ShiftedSoftplus(),
                nn.Linear(self.out_channels, shell_count),
            )
            self.sigma_nets[key] = nn.Sequential(
                nn.Linear(self.out_channels, self.out_channels),
                ShiftedSoftplus(),
                nn.Linear(self.out_channels, shell_count),
                nn.Softplus(),
            )

        self._fixed_param_names: dict[int, tuple[str, str]] = {}
        for atomic_number, values in fixed_parameters.items():
            q_name = f"fixed_q_{atomic_number}"
            sigma_name = f"fixed_sigma_{atomic_number}"
            self.register_buffer(q_name, torch.as_tensor(values["Q"]).float())
            self.register_buffer(
                sigma_name, torch.as_tensor(values["sigma"]).float()
            )
            self._fixed_param_names[int(atomic_number)] = (q_name, sigma_name)
        self.supported_atomic_numbers = tuple(sorted(self._fixed_param_names))
        missing_networks = set(self.supported_atomic_numbers) - set(self.num_shells)
        if missing_networks:
            raise ValueError(
                "Fixed Gaussian parameters have no matching learned network for "
                f"atomic numbers {sorted(missing_networks)}"
            )

    def _get_fixed_params(
        self, atomic_number: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            q_name, sigma_name = self._fixed_param_names[int(atomic_number)]
        except KeyError as error:
            raise ValueError(
                f"Unsupported atomic number {atomic_number}; checkpoint supports "
                f"{self.supported_atomic_numbers}"
            ) from error
        return getattr(self, q_name), getattr(self, sigma_name)

    def _predict_learnable_params(
        self, node_features: torch.Tensor, atomic_numbers: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_nodes = node_features.shape[0]
        charges = node_features.new_zeros((num_nodes, self.num_learnable))
        sigmas = node_features.new_full(
            (num_nodes, self.num_learnable), self.sigma_min
        )
        active = torch.zeros(
            (num_nodes, self.num_learnable),
            dtype=torch.bool,
            device=node_features.device,
        )
        for atomic_number, shell_count in self.num_shells.items():
            atom_mask = atomic_numbers == atomic_number
            if atom_mask.any():
                key = str(atomic_number)
                charges[atom_mask, :shell_count] = self.charge_nets[key](
                    node_features[atom_mask]
                )
                sigmas[atom_mask, :shell_count] = (
                    self.sigma_nets[key](node_features[atom_mask]) + self.sigma_min
                )
                active[atom_mask, :shell_count] = True
        unsupported = torch.unique(atomic_numbers[~active.any(dim=1)])
        if unsupported.numel():
            raise ValueError(
                f"Unsupported atomic numbers {unsupported.tolist()}; checkpoint "
                f"supports {tuple(sorted(self.num_shells))}"
            )
        return charges, sigmas, active

    def encode_atoms(
        self,
        atom_features: torch.Tensor,
        atom_coords: torch.Tensor,
        edge_index: torch.Tensor,
        node_batch: torch.Tensor,
    ) -> dict[str, object]:
        atomic_numbers = atom_features[:, 0].long()
        unsupported = sorted(
            set(atomic_numbers.detach().cpu().tolist())
            - set(self.supported_atomic_numbers)
        )
        if unsupported:
            raise ValueError(
                f"Dataset-specific fixed density parameters are missing for "
                f"atomic numbers {unsupported}; available values are "
                f"{self.supported_atomic_numbers}"
            )
        scalar = self.elem_embedding(atomic_numbers)
        vector = atom_coords.new_zeros((scalar.shape[0], scalar.shape[1], 3))
        source, destination = edge_index
        difference = atom_coords[destination] - atom_coords[source]
        distance = difference.norm(dim=-1, keepdim=True)
        unit_difference = difference / (distance + 1.0e-8)
        rbf = compute_rbf(distance, self.rbf_dim, self.r_cut)
        cutoff_weight = cutoff(distance, self.r_cut)

        grid_node_states = []
        for layer in self.layers:
            scalar, vector, node_scalar, node_vector = layer.forward_nodes(
                scalar,
                vector,
                edge_index,
                rbf,
                cutoff_weight,
                unit_difference,
            )
            # This MLP depends only on atom states.  Evaluate it once per atom
            # and layer instead of once for every atom-grid edge (and every
            # hybrid7 stencil point).
            node_messages = layer.node_grid.scalar_net(node_scalar)
            grid_node_states.append((node_messages, node_vector))

        charges, sigmas, active = self._predict_learnable_params(
            scalar, atomic_numbers
        )
        num_graphs = int(node_batch.max().item()) + 1
        expected_electrons = atom_coords.new_zeros(num_graphs).scatter_add_(
            0, node_batch, atomic_numbers.float()
        )
        fixed_charge_per_atom = atom_coords.new_zeros(atomic_numbers.shape[0])
        for atomic_number in torch.unique(atomic_numbers).tolist():
            fixed_q, _ = self._get_fixed_params(atomic_number)
            fixed_charge_per_atom[atomic_numbers == atomic_number] = fixed_q.sum()
        fixed_charge = atom_coords.new_zeros(num_graphs).scatter_add_(
            0, node_batch, fixed_charge_per_atom
        )
        learned_charge = atom_coords.new_zeros(num_graphs).scatter_add_(
            0, node_batch, charges.sum(dim=-1)
        )
        shell_count = atom_coords.new_zeros(num_graphs).scatter_add_(
            0, node_batch, active.sum(dim=-1).to(atom_coords.dtype)
        )
        shift = (expected_electrons - fixed_charge - learned_charge) / shell_count
        charges = charges + active.to(atom_coords.dtype) * shift[node_batch, None]
        return {
            "atomic_numbers": atomic_numbers,
            "grid_node_states": tuple(grid_node_states),
            "learned_charges": charges,
            "learned_sigmas": sigmas,
        }

    def get_gaussian_params(
        self, atom_cache: Mapping[str, object], atom_coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        atomic_numbers = atom_cache["atomic_numbers"]
        learned_charges = atom_cache["learned_charges"]
        learned_sigmas = atom_cache["learned_sigmas"]
        charge_parts, sigma_parts, center_parts = [], [], []
        for atom_index, atomic_number in enumerate(atomic_numbers.tolist()):
            shell_count = self.num_shells[atomic_number]
            charge_parts.append(learned_charges[atom_index, :shell_count])
            sigma_parts.append(learned_sigmas[atom_index, :shell_count])
            center_parts.append(atom_coords[atom_index].expand(shell_count, -1))
            fixed_q, fixed_sigma = self._get_fixed_params(atomic_number)
            charge_parts.append(fixed_q.to(atom_coords))
            sigma_parts.append(fixed_sigma.to(atom_coords))
            center_parts.append(atom_coords[atom_index].expand(fixed_q.numel(), -1))
        return (
            torch.cat(charge_parts),
            torch.cat(sigma_parts),
            torch.cat(center_parts),
        )

    def evaluate_local_potential(
        self,
        atom_cache: Mapping[str, object],
        atom_coords: torch.Tensor,
        grid_coords: torch.Tensor,
        grid_edge_index: torch.Tensor,
        radial_epsilon: float = 0.0,
    ) -> torch.Tensor:
        grid_index, node_index = grid_edge_index
        difference = grid_coords[grid_index] - atom_coords[node_index]
        if radial_epsilon < 0.0:
            raise ValueError("radial_epsilon must be non-negative")
        if radial_epsilon:
            distance = torch.sqrt(
                difference.square().sum(dim=-1, keepdim=True)
                + radial_epsilon * radial_epsilon
            )
            unit_difference = difference / distance
        else:
            distance = difference.norm(dim=-1, keepdim=True)
            unit_difference = difference / (distance + 1.0e-8)
        rbf = compute_rbf(distance, self.rbf_dim, self.r_cut, grid=True)
        cutoff_weight = cutoff(distance, self.r_cut)
        grid_scalar = grid_coords.new_zeros(grid_coords.shape[0], self.in_channels)
        grid_vector = grid_coords.new_zeros(
            grid_coords.shape[0], self.in_channels, 3
        )
        for layer, (node_messages, node_vector) in zip(
            self.layers, atom_cache["grid_node_states"]
        ):
            grid_scalar, grid_vector = layer.forward_grid(
                node_messages,
                node_vector,
                grid_scalar,
                grid_vector,
                grid_edge_index,
                rbf,
                cutoff_weight,
                unit_difference,
                grid_coords.shape[0],
            )
        return self.predict(grid_scalar).squeeze(-1)


def normalize_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    """Extract a plain, non-DDP state dict from common checkpoint layouts."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Checkpoint must contain a mapping")
    for key in ("model_state_dict", "state_dict", "best_model_state_dict"):
        nested = checkpoint.get(key)
        if isinstance(nested, Mapping):
            checkpoint = nested
            break
    state_dict = {
        str(key).removeprefix("module."): value
        for key, value in checkpoint.items()
        if isinstance(value, torch.Tensor)
    }
    if not state_dict:
        raise ValueError("Checkpoint contains no tensor state_dict entries")
    return state_dict


def build_model_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    fixed_parameters: Mapping[int, Mapping[str, torch.Tensor]],
) -> DeepHartree:
    """Infer architectural dimensions and instantiate an exact checkpoint model."""
    layer_pattern = re.compile(r"^layers\.(\d+)\.s_proj\.weight$")
    layers: dict[int, tuple[int, int]] = {}
    for key, value in state_dict.items():
        match = layer_pattern.match(key)
        if match:
            layers[int(match.group(1))] = (int(value.shape[1]), int(value.shape[0]))
    if not layers or sorted(layers) != list(range(len(layers))):
        raise ValueError("Cannot infer a contiguous PaiNN layer configuration")

    shell_pattern = re.compile(r"^charge_nets\.(\d+)\.2\.weight$")
    num_shells = {
        int(match.group(1)): int(value.shape[0])
        for key, value in state_dict.items()
        if (match := shell_pattern.match(key))
    }
    first_filter = state_dict.get("layers.0.message.filter_net.weight")
    if first_filter is None:
        raise ValueError("Cannot infer PaiNN radial-basis dimension")
    rbf_dim = int(first_filter.shape[1])
    model = DeepHartree(
        [layers[index] for index in sorted(layers)],
        fixed_parameters,
        num_shells,
        encoding_dim=rbf_dim,
    )
    # Fixed-density buffers in a checkpoint belong to the project that wrote
    # that checkpoint.  Evaluation deliberately replaces them with the JSON
    # files selected by --dataset, even when element symbols overlap.
    learned_state = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith("fixed_q_") and not key.startswith("fixed_sigma_")
    }
    incompatible = model.load_state_dict(learned_state, strict=False)
    expected_missing = {
        name
        for names in model._fixed_param_names.values()
        for name in names
    }
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint architecture mismatch: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return model
