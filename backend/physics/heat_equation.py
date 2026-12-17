import torch


# ==================================
# AEROTWIN - 3D HEAT EQUATION
# ==================================

def heat_equation_residual(model, inputs, alpha=0.002):

    # Enable gradient calculation
    inputs = inputs.clone().detach().requires_grad_(True)

    # Predict temperature
    temperature = model(inputs)

    # First derivatives
    gradients = torch.autograd.grad(
        temperature.sum(),
        inputs,
        create_graph=True
    )[0]

    dT_dx = gradients[:, 0:1]
    dT_dy = gradients[:, 1:2]
    dT_dz = gradients[:, 2:3]
    dT_dt = gradients[:, 3:4]

    # Second derivatives
    d2T_dx2 = torch.autograd.grad(
        dT_dx.sum(), inputs, create_graph=True
    )[0][:, 0:1]

    d2T_dy2 = torch.autograd.grad(
        dT_dy.sum(), inputs, create_graph=True
    )[0][:, 1:2]

    d2T_dz2 = torch.autograd.grad(
        dT_dz.sum(), inputs, create_graph=True
    )[0][:, 2:3]

    # 3D heat equation residual
    residual = dT_dt - alpha * (
        d2T_dx2 + d2T_dy2 + d2T_dz2
    )

    return residual
