import math
import numpy as np
import torch
import torch.nn as nn

DEFAULT_R_CUT_BOHR = 9.448630623  # 5 Angstrom

class ShiftedSoftplus(nn.Module):
    def shifted_softplus(self, x):
        return nn.functional.softplus(x) - np.log(2.0)

    def forward(self, x):
        return self.shifted_softplus(x)

def scatter_add(src, index, dim=0, dim_size=None):
    if dim != 0:
        raise NotImplementedError("scatter_add fallback only supports dim=0")
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    out_shape = list(src.shape)
    out_shape[0] = dim_size
    out = src.new_zeros(out_shape)
    if index.numel() > 0 and src.numel() > 0:
        out.index_add_(0, index, src)
    return out

def compute_rbf(dist, rbf_dim, r_cut, grid=False):
    if grid is True:
        dist = dist + 0.5
    r_c = r_cut
    b = torch.arange(1, rbf_dim + 1, dtype=dist.dtype, device=dist.device).unsqueeze(0)
    x = b * torch.pi * dist / r_c
    mask = x.abs() < 1e-8
    x_safe = torch.where(mask, 1e-8, x)
    sinc = torch.where(mask, 1 - (x**2) / 6 + (x**4) / 120, torch.sin(x_safe) / x_safe)
    return math.sqrt(2.0 / r_c) * (b * torch.pi / r_c) * sinc

def cutoff(dist, cutoff=DEFAULT_R_CUT_BOHR):
    mask = dist < cutoff
    out = torch.zeros_like(dist)
    if mask.any():
        s = dist[mask] / cutoff
        den = 1.0 - s * s
        out[mask] = torch.exp(-1.0 / den) * math.e
    return out

class EquivariantLayerNorm(nn.Module):
    """Normalize scalar and vector channels while preserving O(3) equivariance."""

    def __init__(self, channels, eps=1e-8):
        super().__init__()
        self.scalar_norm = nn.LayerNorm(channels, eps=eps)
        self.eps = float(eps)
        self.vector_scale = nn.Parameter(torch.ones(channels))

    def forward(self, s, v):
        s = self.scalar_norm(s)
        vector_rms = torch.sqrt(
            torch.mean(v.square(), dim=(1, 2), keepdim=True) + self.eps
        )
        v = v / vector_rms * self.vector_scale.view(1, -1, 1)
        return s, v

class PaiNNMessage(nn.Module):
    def __init__(self, channels, rbf_dim, r_cut):
        super().__init__()
        self.channels = channels
        self.r_cut = float(r_cut)
        self.scalar_net = nn.Sequential(
            nn.Linear(channels, channels),
            ShiftedSoftplus(),
            nn.Linear(channels, channels * 3),
        )
        self.filter_net = nn.Linear(rbf_dim, channels * 3)

    def forward(self, s, v, edge_index, rbf, dist, unit_diff):
        src, dst = edge_index
        num_nodes = s.shape[0]

        s_src = s[src]
        w = self.filter_net(rbf)
        w = w * cutoff(dist, self.r_cut)

        sw = self.scalar_net(s_src) * w
        sw1, sw2, sw3 = torch.split(sw, self.channels, dim=-1)

        ds = scatter_add(sw1, dst, dim=0, dim_size=num_nodes)
        v_src = v[src]
        dv_edge = v_src * sw2.unsqueeze(-1) + unit_diff.unsqueeze(1) * sw3.unsqueeze(-1)
        dv = scatter_add(dv_edge, dst, dim=0, dim_size=num_nodes)
        return ds, dv

class PaiNNUpdate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.V = nn.Linear(channels, channels, bias=False)
        self.U = nn.Linear(channels, channels, bias=False)
        self.update_s = nn.Sequential(
            nn.Linear(channels * 2, channels),
            ShiftedSoftplus(),
            nn.Linear(channels, channels * 3),
        )
        self.proj = nn.Linear(channels, channels*3, bias=False)

    def forward(self, s, v):
        # v shape: [N, channels, 3]
        # Apply two independent linear transforms to vector-feature channels.
        Vv = self.V(v.transpose(1, 2)).transpose(1, 2)
        Uv = self.U(v.transpose(1, 2)).transpose(1, 2)

        # Use the norm of Vv as an input to the scalar update.
        # Stabilize the norm near zero to prevent exploding gradients.
        Vv_norm = torch.sqrt(torch.sum(Vv * Vv, dim=-1) + 1e-8)
        
        s_combined = torch.cat([s, Vv_norm], dim=-1)
        sw = self.update_s(s_combined)*torch.nn.functional.tanh(self.proj(s)) # Keep outputs close to zero when inputs are close to zero.
        ass, asv, avv = torch.split(sw, self.channels, dim=-1)

        # Compute the channel-wise inner product of Vv and Uv.
        # inner shape: [N, channels]
        inner = torch.sum(Vv * Uv, dim=-1)

        # Update scalar features using ass and asv * inner.
        ds = ass + asv * inner
        # Update vector features using avv * Uv.
        dv = avv.unsqueeze(-1) * Uv
        return ds, dv

class PaiNNNodeToGrid(nn.Module):
    def __init__(self, in_channels, rbf_dim, r_cut):
        super().__init__()
        self.in_channels = in_channels
        self.r_cut = float(r_cut)
        self.filter_net = nn.Linear(rbf_dim, in_channels * 3)
        self.scalar_net = nn.Sequential(
            nn.Linear(in_channels, in_channels),
            ShiftedSoftplus(),
            nn.Linear(in_channels, in_channels * 3),
        )

    def forward(self, s_node, v_node, grid_s, grid_v, grid_edge_index, rbf, dist, unit_diff, num_grids):
        grid_idx, node_idx = grid_edge_index            
        s_src = s_node[node_idx]
        
        w = self.filter_net(rbf)
        w = w * cutoff(dist, self.r_cut)
        
        sw = self.scalar_net(s_src) * w
        sw1, sw2, sw3 = torch.split(sw, self.in_channels, dim=-1) #[num_edges,in_channels]
        
        ds = scatter_add(sw1, grid_idx, dim=0, dim_size=num_grids)
        v_src = v_node[node_idx] #[num_edges,in_channels,3]
        dv_edge = v_src * sw2.unsqueeze(-1) + unit_diff.unsqueeze(1) * sw3.unsqueeze(-1)
        dv = scatter_add(dv_edge, grid_idx, dim=0, dim_size=num_grids)
        return ds, dv

class PaiNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, rbf_dim, r_cut):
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

    def forward_nodes(self, s, v, edge_index, rbf_edges, dist_edges, unit_edges):
        """Update atoms once and retain the pre-projection state used by grids."""
        ds1, dv1 = self.message(s, v, edge_index, rbf_edges, dist_edges, unit_edges)
        s = s + ds1
        v = v + dv1
        ds2, dv2 = self.update(s, v)
        s = s + ds2
        v = v + dv2

        grid_node_s, grid_node_v = s, v
        s = self.s_proj(s)
        v = self.v_proj(v.transpose(1, 2)).transpose(1, 2)
        s, v = self.node_norm(s, v)
        return s, v, grid_node_s, grid_node_v

    def forward_grid(
        self, grid_node_s, grid_node_v, grid_s, grid_v, grid_edge_index,
        rbf_grid, dist_grid, unit_grid, num_grids,
    ):
        """Update only grid features from a cached atom state."""
        ds_g1, dv_g1 = self.node_grid(
            grid_node_s, grid_node_v, grid_s, grid_v, grid_edge_index,
            rbf_grid, dist_grid, unit_grid, num_grids,
        )
        grid_s = grid_s + ds_g1
        ds_g2, dv_g2 = self.grid_update(grid_s, grid_v)
        grid_s = grid_s + ds_g2
        grid_v = grid_v + dv_g1 + dv_g2

        grid_s = self.grid_s_proj(grid_s)
        grid_v = self.grid_v_proj(grid_v.transpose(1, 2)).transpose(1, 2)
        return grid_s, grid_v

    def forward(self, s, v, edge_index, rbf_edges, dist_edges, unit_edges,
                grid_s, grid_v, grid_edge_index, rbf_grid, dist_grid, unit_grid, num_grids):
        s, v, grid_node_s, grid_node_v = self.forward_nodes(
            s, v, edge_index, rbf_edges, dist_edges, unit_edges
        )
        grid_s, grid_v = self.forward_grid(
            grid_node_s, grid_node_v, grid_s, grid_v, grid_edge_index,
            rbf_grid, dist_grid, unit_grid, num_grids,
        )
        return s, v, grid_s, grid_v

class DeepHartree(nn.Module):
    def __init__(self, channels_config, param, encoding_dim=8, r_cut=DEFAULT_R_CUT_BOHR):
        super().__init__()
        self.layers = nn.ModuleList()
        self.in_channels = int(channels_config[0][0])
        self.out_channels = int(channels_config[-1][1])
        self.rbf_dim = int(encoding_dim)
        self.r_cut = float(r_cut)

        for in_ch, out_ch in channels_config:
            self.layers.append(
                PaiNNLayer(int(in_ch), int(out_ch), self.rbf_dim, self.r_cut)
            )

        self.elem_embedding = nn.Embedding(64, self.in_channels)

        self.predict = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels, bias=False),
            ShiftedSoftplus(),
            nn.Linear(self.out_channels, 1, bias=False),
        )

        self.num_shells = {
            1: 4,
            6: 16,
            7: 16,
            8: 16,
            9: 16,
            14: 24,
            15: 24,
            16: 24,
            17: 24,
            35: 32,
        }
        self.num_learnable = max(self.num_shells.values())
        self.sigma_min = 1e-3
        self.charge_nets = nn.ModuleDict()
        self.sigma_nets = nn.ModuleDict()
        for atomic_number, num_shells in self.num_shells.items():
            key = str(atomic_number)
            self.charge_nets[key] = nn.Sequential(
                nn.Linear(self.out_channels, self.out_channels),
                ShiftedSoftplus(),
                nn.Linear(self.out_channels, num_shells),
            )
            self.sigma_nets[key] = nn.Sequential(
                nn.Linear(self.out_channels, self.out_channels),
                ShiftedSoftplus(),
                nn.Linear(self.out_channels, num_shells),
                nn.Softplus(),
            )

        self._fixed_param_names = {}
        for raw_atomic_number, values in param.items():
            atomic_number = int(raw_atomic_number)
            if "Q" not in values or "sigma" not in values:
                raise KeyError(
                    f"Fixed Gaussian parameters for Z={atomic_number} must contain Q and sigma"
                )
            q = torch.as_tensor(values["Q"], dtype=torch.float32)
            sigma = torch.as_tensor(values["sigma"], dtype=torch.float32)
            if q.ndim != 1 or q.numel() == 0 or q.shape != sigma.shape:
                raise ValueError(
                    f"Invalid fixed Gaussian arrays for Z={atomic_number}: "
                    f"Q={tuple(q.shape)}, sigma={tuple(sigma.shape)}"
                )
            if not torch.isfinite(q).all() or not torch.isfinite(sigma).all():
                raise ValueError(f"Non-finite fixed Gaussian parameters for Z={atomic_number}")
            if torch.any(sigma <= 0):
                raise ValueError(f"Non-positive fixed Gaussian widths for Z={atomic_number}")

            q_name = f"fixed_q_{atomic_number}"
            sigma_name = f"fixed_sigma_{atomic_number}"
            self.register_buffer(q_name, q)
            self.register_buffer(sigma_name, sigma)
            self._fixed_param_names[atomic_number] = (q_name, sigma_name)

        self.supported_atomic_numbers = tuple(sorted(self._fixed_param_names))
        if set(self.supported_atomic_numbers) != set(self.num_shells):
            raise ValueError(
                "Fixed and learnable Gaussian element sets must match: "
                f"fixed={self.supported_atomic_numbers}, "
                f"learnable={tuple(sorted(self.num_shells))}"
            )

    def _get_fixed_params(self, atomic_number):
        try:
            q_name, sigma_name = self._fixed_param_names[int(atomic_number)]
        except KeyError as exc:
            raise ValueError(
                f"No fixed Gaussian parameters for Z={atomic_number}; "
                f"supported values are {self.supported_atomic_numbers}"
            ) from exc
        return getattr(self, q_name), getattr(self, sigma_name)

    def _predict_learnable_params(self, node_features, atomic_numbers):
        num_nodes = node_features.shape[0]
        charges = node_features.new_zeros((num_nodes, self.num_learnable))
        sigmas = node_features.new_full(
            (num_nodes, self.num_learnable), self.sigma_min
        )
        active_components = torch.zeros(
            (num_nodes, self.num_learnable),
            dtype=torch.bool,
            device=node_features.device,
        )

        for atomic_number, num_shells in self.num_shells.items():
            atom_mask = atomic_numbers == atomic_number
            if not atom_mask.any():
                continue
            key = str(atomic_number)
            features_z = node_features[atom_mask]
            charges[atom_mask, :num_shells] = self.charge_nets[key](features_z)
            sigmas[atom_mask, :num_shells] = (
                self.sigma_nets[key](features_z) + self.sigma_min
            )
            active_components[atom_mask, :num_shells] = True

        unsupported = torch.unique(atomic_numbers[~active_components.any(dim=1)])
        if unsupported.numel() > 0:
            raise ValueError(
                f"Unsupported atomic numbers {unsupported.tolist()}; "
                f"supported values are {tuple(sorted(self.num_shells))}"
            )
        return charges, sigmas, active_components

    def encode_atoms(self, h, x, edge_index, node_batch):
        """Compute all atom-only states and Gaussian parameters once."""
        Z = h[:, 0].long()
        s = self.elem_embedding(Z)
        v = x.new_zeros((s.shape[0], s.shape[1], 3))

        src_indices = edge_index[0]
        dst_indices = edge_index[1]

        # edge_index is sender -> receiver, so vectors point from sender to receiver.
        diff_edges = x[dst_indices] - x[src_indices]
        dist_edges = diff_edges.norm(dim=-1, keepdim=True)
        unit_edges = diff_edges / (dist_edges + 1e-8)
        rbf_edges = compute_rbf(dist_edges, rbf_dim=self.rbf_dim, r_cut=self.r_cut)

        grid_node_states = []
        for layer in self.layers:
            s, v, grid_node_s, grid_node_v = layer.forward_nodes(
                s, v, edge_index, rbf_edges, dist_edges, unit_edges
            )
            grid_node_states.append((grid_node_s, grid_node_v))

        Z_star, sigma, active_components = self._predict_learnable_params(s, Z)

        # Enforce sum(Q_fixed) + sum(Q_learned) = total electron count.
        num_graphs = int(node_batch.max().item() + 1)
        N_mol = x.new_zeros(num_graphs).scatter_add_(0, node_batch, Z.float())

        atom_fixed_Q = x.new_zeros(Z.shape[0])
        for zval in torch.unique(Z).tolist():
            q_fixed, _ = self._get_fixed_params(zval)
            atom_fixed_Q[Z == zval] = q_fixed.sum()
        Q_mol = x.new_zeros(num_graphs).scatter_add_(0, node_batch, atom_fixed_Q)

        atom_Z_star_sum = Z_star.sum(dim=-1)
        Z_star_mol = x.new_zeros(num_graphs).scatter_add_(
            0, node_batch, atom_Z_star_sum
        )
        diff_mol = N_mol - Q_mol - Z_star_mol
        shells_per_atom = active_components.sum(dim=-1).to(dtype=x.dtype)
        shells_per_mol = x.new_zeros(num_graphs).scatter_add_(
            0, node_batch, shells_per_atom
        )
        shift_mol = diff_mol / shells_per_mol
        Z_star = Z_star + (
            active_components.to(dtype=x.dtype)
            * shift_mol[node_batch].unsqueeze(-1)
        )

        return {
            "atomic_numbers": Z,
            "grid_node_states": tuple(grid_node_states),
            "learned_charges": Z_star,
            "learned_sigmas": sigma,
        }

    def get_gaussian_params(self, atom_cache, x):
        """Flatten cached learned and fixed Gaussians for analytical fields."""
        Z = atom_cache["atomic_numbers"]
        Z_star = atom_cache["learned_charges"]
        sigma = atom_cache["learned_sigmas"]
        charge_parts, sigma_parts, center_parts = [], [], []
        for atom_index, zval in enumerate(Z.tolist()):
            num_shells = self.num_shells[zval]
            charge_parts.append(Z_star[atom_index, :num_shells])
            sigma_parts.append(sigma[atom_index, :num_shells])
            center_parts.append(x[atom_index].expand(num_shells, -1))

            q_fixed, sigma_fixed = self._get_fixed_params(zval)
            charge_parts.append(q_fixed.to(dtype=x.dtype, device=x.device))
            sigma_parts.append(sigma_fixed.to(dtype=x.dtype, device=x.device))
            center_parts.append(x[atom_index].expand(q_fixed.numel(), -1))
        return (
            torch.cat(charge_parts),
            torch.cat(sigma_parts),
            torch.cat(center_parts),
        )

    def evaluate_local_potential(
        self, atom_cache, x, grid_coords, grid_edge_index,
    ):
        """Decode the local potential without recomputing atom message passing."""
        grid_idx, node_idx = grid_edge_index
        diff_grid = grid_coords[grid_idx] - x[node_idx]
        dist_grid = diff_grid.norm(dim=-1, keepdim=True)
        unit_grid = diff_grid / (dist_grid + 1e-8)
        rbf_grid = compute_rbf(
            dist_grid, rbf_dim=self.rbf_dim, r_cut=self.r_cut, grid=True
        )

        num_grids = grid_coords.shape[0]
        grid_s = grid_coords.new_zeros(num_grids, self.in_channels)
        grid_v = grid_coords.new_zeros(num_grids, self.in_channels, 3)

        for layer, (grid_node_s, grid_node_v) in zip(
            self.layers, atom_cache["grid_node_states"]
        ):
            grid_s, grid_v = layer.forward_grid(
                grid_node_s, grid_node_v, grid_s, grid_v, grid_edge_index,
                rbf_grid, dist_grid, unit_grid, num_grids,
            )
        return self.predict(grid_s).squeeze(-1)

    def _evaluate_gaussian_density(
        self, atom_cache, x, grid_coords, node_batch, grid_batch,
    ):
        """Compatibility path used by training and legacy callers."""
        Z = atom_cache["atomic_numbers"]
        Z_star = atom_cache["learned_charges"]
        sigma = atom_cache["learned_sigmas"]
        num_graphs = int(node_batch.max().item() + 1)
        num_grids = grid_coords.shape[0]
        grid_index_parts = []
        gaussian_density_parts = []
        for graph_index in range(num_graphs):
            grid_indices = torch.where(grid_batch == graph_index)[0]
            node_mask = node_batch == graph_index
            if grid_indices.numel() == 0 or not node_mask.any():
                continue

            grid_coords_graph = grid_coords[grid_indices].detach()
            x_graph = x[node_mask]
            Z_graph = Z[node_mask]
            distance_sq = (
                grid_coords_graph.unsqueeze(1) - x_graph.unsqueeze(0)
            ).square().sum(dim=-1)

            Z_star_graph = Z_star[node_mask]
            sigma_graph = sigma[node_mask]
            learned_density = grid_coords_graph.new_zeros(grid_indices.numel())
            fixed_density = grid_coords_graph.new_zeros(grid_indices.numel())
            for zval in torch.unique(Z_graph).tolist():
                num_shells = self.num_shells[zval]
                atom_mask_z = Z_graph == zval
                distance_sq_z = distance_sq[:, atom_mask_z].unsqueeze(-1)
                sigma_z = sigma_graph[atom_mask_z, :num_shells]
                charge_z = Z_star_graph[atom_mask_z, :num_shells]
                gaussian_z = torch.exp(
                    -distance_sq_z / sigma_z.unsqueeze(0).square()
                ) / (
                    math.pi ** 1.5 * sigma_z.unsqueeze(0).pow(3)
                )
                learned_density = learned_density + (
                    charge_z.unsqueeze(0) * gaussian_z
                ).sum(dim=(1, 2))

                q_fixed, sigma_fixed = self._get_fixed_params(zval)
                q_fixed = q_fixed.to(dtype=grid_coords.dtype)
                sigma_fixed = sigma_fixed.to(dtype=grid_coords.dtype)
                fixed_gaussian = torch.exp(
                    -distance_sq_z / sigma_fixed.view(1, 1, -1).square()
                ) / (
                    math.pi ** 1.5 * sigma_fixed.view(1, 1, -1).pow(3)
                )
                fixed_density = fixed_density + (
                    fixed_gaussian * q_fixed.view(1, 1, -1)
                ).sum(dim=(1, 2))

            grid_index_parts.append(grid_indices)
            gaussian_density_parts.append(learned_density + fixed_density)

        if gaussian_density_parts:
            all_grid_indices = torch.cat(grid_index_parts, dim=0)
            gaussian_density = grid_coords.new_zeros(num_grids).index_copy(
                0, all_grid_indices, torch.cat(gaussian_density_parts, dim=0)
            )
        else:
            gaussian_density = grid_coords.new_zeros(num_grids)
        return gaussian_density

    def forward(
        self, h, x, edge_index, grid_coords, grid_edge_index, node_batch,
        grid_batch, return_gaussian_params=False,
    ):
        atom_cache = self.encode_atoms(h, x, edge_index, node_batch)
        local_potential = self.evaluate_local_potential(
            atom_cache, x, grid_coords, grid_edge_index
        )
        gaussian_density = self._evaluate_gaussian_density(
            atom_cache, x, grid_coords, node_batch, grid_batch
        )
        if return_gaussian_params:
            return (
                local_potential,
                gaussian_density,
                self.get_gaussian_params(atom_cache, x),
            )

        return local_potential, gaussian_density
