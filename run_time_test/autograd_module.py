# this file is used to write autograd funtcions

import torch

def compute_laplacian_batch(output, batch ,is_training=True):
    first_derivatives = torch.autograd.grad(
        outputs=output,
        inputs=batch['grid_coords'],
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
        allow_unused=True
    )[0]
    if first_derivatives is None:
        first_derivatives = torch.zeros_like(batch['grid_coords'])

    laplacian = torch.zeros_like(output)
    for i in range(3):
        second = torch.autograd.grad(
            outputs=first_derivatives[:, i],
            inputs=batch['grid_coords'],
            grad_outputs=torch.ones_like(first_derivatives[:, i]),
            create_graph=is_training,
            retain_graph=True if is_training else (i<2),
            allow_unused=True
        )[0]
        second_i = torch.zeros_like(output) if second is None else second[:, i]
        laplacian += second_i
    return laplacian


def compute_density_gradient_batch(laplacian, batch,is_training=False):
    """
    Compute ∇(∇²v_H), i.e., the gradient of the Laplacian w.r.t. coordinates.

    Reuses the already-computed Laplacian ∇²v_H, requiring only one autograd call.

    Parameters:
        laplacian: Pre-computed ∇²v_H (N_grids,), must retain computation graph (create_graph=True)
        batch: Batch data containing 'grid_coords'

    Returns:
        grad_laplacian: Tensor of shape (N_grids, 3), representing ∇(∇²v_H)
    """
    grad_laplacian = torch.autograd.grad(
        outputs=laplacian,
        inputs=batch['grid_coords'],
        grad_outputs=torch.ones_like(laplacian),
        create_graph=is_training,
        retain_graph=is_training,
        allow_unused=True
    )[0]
    if grad_laplacian is None:
        grad_laplacian = torch.zeros_like(batch['grid_coords'])
    return grad_laplacian
