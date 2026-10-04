from __future__ import annotations

import math

import torch

from painn_model import DeepHartree, cutoff


def _third_derivative_sum(value: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    first = torch.autograd.grad(value.sum(), coordinates, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), coordinates, create_graph=True)[0]
    return torch.autograd.grad(second.sum(), coordinates)[0]


def test_float32_cutoff_has_finite_third_derivative_in_underflow_tail() -> None:
    r_cut = 9.448630623
    distances = torch.tensor(
        [9.0, 9.4, 9.448, math.nextafter(r_cut, 0.0)],
        dtype=torch.float32,
        requires_grad=True,
    )

    derivatives = _third_derivative_sum(cutoff(distances, r_cut), distances)

    assert torch.isfinite(derivatives).all()


def test_float32_soft_grid_radius_is_thrice_differentiable_at_nucleus() -> None:
    torch.manual_seed(7)
    model = DeepHartree(
        channels_config=[(4, 4)],
        fixed_parameters={1: {"Q": [1.0], "sigma": [0.5]}},
        num_shells={1: 1},
        encoding_dim=3,
    )
    atom_coords = torch.zeros((1, 3), dtype=torch.float32)
    grid_coords = torch.zeros((1, 3), dtype=torch.float32, requires_grad=True)
    edges = torch.zeros((2, 1), dtype=torch.long)
    cache = {
        "grid_node_states": ((
            torch.randn((1, 12), dtype=torch.float32),
            torch.randn((1, 4, 3), dtype=torch.float32),
        ),),
    }

    potential = model.evaluate_local_potential(
        cache,
        atom_coords,
        grid_coords,
        edges,
        radial_epsilon=0.03,
    )
    derivatives = _third_derivative_sum(potential, grid_coords)

    assert torch.isfinite(potential).all()
    assert torch.isfinite(derivatives).all()
