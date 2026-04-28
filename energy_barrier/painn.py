import math
import numpy as np
import torch
import torch.nn as nn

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

def cutoff(dist, cutoff=8.0):
    mask = dist < cutoff
    out = torch.zeros_like(dist)
    if mask.any():
        s = dist[mask] / cutoff
        den = 1.0 - s * s
        out[mask] = torch.exp(-1.0 / den) * math.e
    return out

def stable_erf(d, sigma):
    d_safe = torch.sqrt(d**2 + (1e-8) ** 2)
    return torch.erf(d_safe / sigma) / d_safe

class PaiNNMessage(nn.Module):
    def __init__(self, channels, rbf_dim):
        super().__init__()
        self.channels = channels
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
        w = w * cutoff(dist)

        sw = self.scalar_net(s_src) * w
        sw1, sw2, sw3 = torch.split(sw, self.channels, dim=-1)

        ds = scatter_add(sw1, dst, dim=0, dim_size=num_nodes)
        v_src = v[src]
        dv_edge = v_src * sw2.unsqueeze(-1) + unit_diff.unsqueeze(1) * sw3.unsqueeze(-1)
        dv = scatter_add(dv_edge, dst, dim=0, dim_size=num_nodes)
        # deg = scatter_add(torch.ones(dst.shape[0], dtype=s.dtype, device=s.device), dst, dim=0, dim_size=num_nodes)
        # ds = ds / (deg.unsqueeze(-1) + 1)
        # dv = dv / (deg.unsqueeze(-1).unsqueeze(-1) + 1)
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
        # Two independent linear transforms on vector features (channel dim)
        Vv = self.V(v.transpose(1, 2)).transpose(1, 2)
        Uv = self.U(v.transpose(1, 2)).transpose(1, 2)

        # Compute norm of Vv as input for scalar update
        # Use stable norm computation to avoid gradient explosion (torch.norm gradient explodes near zero)
        Vv_norm = torch.sqrt(torch.sum(Vv * Vv, dim=-1) + 1e-8)  # [N, channels]
        
        s_combined = torch.cat([s, Vv_norm], dim=-1)
        sw = self.update_s(s_combined)*torch.nn.functional.tanh(self.proj(s)) # Ensures near-zero input yields near-zero output
        ass, asv, avv = torch.split(sw, self.channels, dim=-1)

        # Per-channel dot product of Vv and Uv (Inner Product)
        # inner shape: [N, channels]
        inner = torch.sum(Vv * Uv, dim=-1)

        # Scalar update: using ass and asv * inner
        ds = ass + asv * inner
        # Vector update: using avv * Uv
        dv = avv.unsqueeze(-1) * Uv
        return ds, dv

class PaiNNNodeToGrid(nn.Module):
    def __init__(self, in_channels, rbf_dim):
        super().__init__()
        self.in_channels = in_channels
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
        w = w * cutoff(dist)
        
        sw = self.scalar_net(s_src) * w
        sw1, sw2, sw3 = torch.split(sw, self.in_channels, dim=-1) #[num_edges,in_channels]
        
        ds = scatter_add(sw1, grid_idx, dim=0, dim_size=num_grids)
        v_src = v_node[node_idx] #[num_edges,in_channels,3]
        dv_edge = v_src * sw2.unsqueeze(-1) + unit_diff.unsqueeze(1) * sw3.unsqueeze(-1)
        dv = scatter_add(dv_edge, grid_idx, dim=0, dim_size=num_grids)
        # grid_deg = scatter_add(torch.ones(grid_idx.shape[0], dtype=grid_s.dtype, device=grid_s.device), grid_idx, dim=0, dim_size=num_grids)
        # ds = ds / (grid_deg.unsqueeze(-1) + 1)
        # dv = dv / (grid_deg.unsqueeze(-1).unsqueeze(-1) + 1)
        return ds, dv

class PaiNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, rbf_dim):
        super().__init__()
        self.message = PaiNNMessage(in_channels, rbf_dim)
        self.update = PaiNNUpdate(in_channels)
        
        self.node_grid = PaiNNNodeToGrid(in_channels, rbf_dim)
        self.grid_update = PaiNNUpdate(in_channels)

        self.s_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.v_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.grid_s_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.grid_v_proj = nn.Linear(in_channels, out_channels, bias=False)


    def forward(self, s, v, edge_index, rbf_edges, dist_edges, unit_edges, 
                grid_s, grid_v, grid_edge_index, rbf_grid, dist_grid, unit_grid, num_grids):
        
        ds1, dv1 = self.message(s, v, edge_index, rbf_edges, dist_edges, unit_edges)
        s = s + ds1
        
        ds2, dv2 = self.update(s, v)
        s = s + ds2
        v = v + dv1 + dv2
        
        ds_g1, dv_g1 = self.node_grid(s, v, grid_s, grid_v, grid_edge_index, rbf_grid, dist_grid, unit_grid, num_grids)
        grid_s = grid_s + ds_g1
        ds_g2, dv_g2 = self.grid_update(grid_s, grid_v)
        grid_s = grid_s + ds_g2
        grid_v = grid_v + dv_g1 + dv_g2
        
        s = self.s_proj(s)
        v = self.v_proj(v.transpose(1, 2)).transpose(1, 2)
        grid_s = self.grid_s_proj(grid_s)
        grid_v = self.grid_v_proj(grid_v.transpose(1, 2)).transpose(1, 2)
            
        return s, v, grid_s, grid_v

class DeepHartree(nn.Module):
    def __init__(self, channels_config, param, encoding_dim=8, r_cut=8.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.in_channels = int(channels_config[0][0])
        self.out_channels = int(channels_config[-1][1])
        self.rbf_dim = int(encoding_dim)
        self.r_cut = float(r_cut)

        for in_ch, out_ch in channels_config:
            self.layers.append(PaiNNLayer(int(in_ch), int(out_ch), self.rbf_dim))

        self.elem_embedding = nn.Embedding(64, self.in_channels)

        self.predict = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels, bias=False),
            ShiftedSoftplus(),
            nn.Linear(self.out_channels, 1, bias=False),
        )

        self.charge_net = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels),
            ShiftedSoftplus(),
            nn.Linear(self.out_channels, 10),
        )

        self.distribution = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels),
            ShiftedSoftplus(),
            nn.Linear(self.out_channels, 10),
            nn.Softplus(),
        )

        self.param = param

    def forward(self, h, x, edge_index, grid_coords, grid_edge_index, node_batch, grid_batch, full=True):
        Z = h[:, 0].long()
        s = self.elem_embedding(Z)
        v = x.new_zeros((s.shape[0], s.shape[1], 3))

        src_indices = edge_index[0]
        dst_indices = edge_index[1]

        diff_edges = x[src_indices] - x[dst_indices]
        dist_edges = diff_edges.norm(dim=-1, keepdim=True)
        unit_edges = diff_edges / (dist_edges + 1e-8)

        rbf_edges = compute_rbf(dist_edges, rbf_dim=self.rbf_dim, r_cut=self.r_cut)

        grid_idx, node_idx = grid_edge_index

        diff_grid = x[node_idx] - grid_coords[grid_idx]
        dist_grid = diff_grid.norm(dim=-1, keepdim=True)
        unit_grid = diff_grid / (dist_grid + 1e-8) # [num_grid_edges,3]

        rbf_grid = compute_rbf(dist_grid, rbf_dim=self.rbf_dim, r_cut=self.r_cut, grid=True)

        num_grids = grid_coords.shape[0]
        grid_s = grid_coords.new_zeros(num_grids, self.in_channels)
        grid_v = grid_coords.new_zeros(num_grids, self.in_channels, 3)

        for layer in self.layers:
            s, v, grid_s, grid_v = layer(
                s, v, edge_index, rbf_edges, dist_edges, unit_edges,
                grid_s, grid_v, grid_edge_index, rbf_grid, dist_grid, unit_grid, num_grids
            )

        local_potential = self.predict(grid_s)

        # Compute latent potential
        # Use final node features to predict charges and distributions
        sigma = self.distribution(s)  # [num_nodes, 10]
        sigma = sigma + 1e-6  # Add small value to avoid numerical issues

        # Compute soft coulomb
        x_rel_full = grid_coords.unsqueeze(1) - x.unsqueeze(0)  # [num_grids, num_nodes, 3]
        full_dist = torch.sqrt((x_rel_full**2).sum(dim=-1) + 1e-12)  # [num_grids, num_nodes]
        soft_coulomb = stable_erf(full_dist.unsqueeze(-1), sigma.unsqueeze(0))  # [num_grids, num_nodes, 10]

        Z_star = self.charge_net(s)  # [num_nodes, 10]

        # Same-graph mask: 1 for same graph, 0 otherwise
        same_graph = (grid_batch.view(-1, 1) == node_batch.view(1, -1)).float()  # [num_grids, num_nodes]

        contrib = (Z_star.unsqueeze(0) * soft_coulomb) * same_graph.unsqueeze(-1)  # [num_grids, num_nodes, 10]
        latent_potential = contrib.sum(dim=-1, keepdim=False).sum(dim=-1, keepdim=True)  # [num_grids, 1]

        # Fully-connected fixed term computation

        unique_Z = torch.unique(Z)
        fixed = grid_coords.new_zeros(num_grids)
        for zval in unique_Z.tolist():
            p = self.param[zval] if zval in self.param else (self.param[str(zval)] if str(zval) in self.param else None)
            if p is None:
                continue

            Q_np = p["Q"]
            S_np = p["sigma"]
            Q_t = torch.as_tensor(Q_np, dtype=grid_coords.dtype, device=grid_coords.device)
            S_t = torch.as_tensor(S_np, dtype=grid_coords.dtype, device=grid_coords.device)

            mask_z = (Z == zval)
            if mask_z.any():
                d = full_dist[:, mask_z]  # [num_grids, num_atoms_of_zval]
                sg = same_graph[:, mask_z]  # [num_grids, num_atoms_of_zval]
                comp = stable_erf(d.unsqueeze(-1), S_t.view(1, 1, -1))  # [num_grids, num_atoms_of_zval, 10]
                out = (comp * Q_t.view(1, 1, -1)).sum(dim=-1)  # [num_grids, num_atoms_of_zval]
                out = out * sg
                fixed = fixed + out.sum(dim=1)  # [num_grids]

        values = local_potential + latent_potential + fixed.unsqueeze(-1)
        return values.squeeze(-1)

class DeepHartreePlugin(nn.Module):
    def __init__(self, channels_config, encoding_dim=8, r_cut=8.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.in_channels = int(channels_config[0][0])
        self.out_channels = int(channels_config[-1][1])
        self.rbf_dim = int(encoding_dim)
        self.r_cut = float(r_cut)

        for in_ch, out_ch in channels_config:
            self.layers.append(PaiNNLayer(int(in_ch), int(out_ch), self.rbf_dim))

        self.elem_embedding = nn.Embedding(64, self.in_channels)

        self.predict = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels, bias=False),
            ShiftedSoftplus(),
            nn.Linear(self.out_channels, 1, bias=False),
        )

    def forward(self, h, x, edge_index, grid_coords, grid_edge_index, node_batch, grid_batch):
        # Basic feature extraction
        Z = h[:, 0].long()
        s = self.elem_embedding(Z)
        v = x.new_zeros((s.shape[0], s.shape[1], 3))

        # Build edge features
        src_indices, dst_indices = edge_index
        diff_edges = x[src_indices] - x[dst_indices]
        dist_edges = diff_edges.norm(dim=-1, keepdim=True)
        unit_edges = diff_edges / (dist_edges + 1e-8)
        rbf_edges = compute_rbf(dist_edges, rbf_dim=self.rbf_dim, r_cut=self.r_cut)

        # Build grid features
        grid_idx, node_idx = grid_edge_index
        diff_grid = x[node_idx] - grid_coords[grid_idx]
        dist_grid = diff_grid.norm(dim=-1, keepdim=True)
        unit_grid = diff_grid / (dist_grid + 1e-8)
        rbf_grid = compute_rbf(dist_grid, rbf_dim=self.rbf_dim, r_cut=self.r_cut, grid=True)

        num_grids = grid_coords.shape[0]
        grid_s = grid_coords.new_zeros(num_grids, self.in_channels)
        grid_v = grid_coords.new_zeros(num_grids, self.in_channels, 3)

        # Message passing
        for layer in self.layers:
            s, v, grid_s, grid_v = layer(
                s, v, edge_index, rbf_edges, dist_edges, unit_edges,
                grid_s, grid_v, grid_edge_index, rbf_grid, dist_grid, unit_grid, num_grids
            )

        # Output only local potential as correction term (excluding atomic Coulomb global term)
        local_potential = self.predict(grid_s)
        return local_potential.squeeze(-1)

