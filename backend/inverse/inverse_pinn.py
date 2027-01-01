import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ==========================================
# AEROTWIN - INVERSE PINN
# Thermal Diffusivity Estimation
# ==========================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

SENSOR_FILE = os.path.join(
    PROJECT_ROOT,
    "backend",
    "data",
    "raw",
    "mock_sensor_readings.csv"
)

COLLOCATION_FILE = os.path.join(
    PROJECT_ROOT,
    "backend",
    "data",
    "raw",
    "pinn_collocation_points.csv"
)

OUTPUT_DIR = os.path.dirname(__file__)

DEVICE = torch.device("cpu")

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# 1. LOAD SENSOR DATA
# ==========================================

print("\nLoading sensor data...")

sensors = pd.read_csv(SENSOR_FILE)

input_columns = [
    "x_norm",
    "y_norm",
    "z_norm",
    "time_s"
]

X_sensor = torch.tensor(
    sensors[input_columns].values,
    dtype=torch.float32,
    device=DEVICE
)

T_sensor = torch.tensor(
    sensors["temperature_K"].values.reshape(-1, 1),
    dtype=torch.float32,
    device=DEVICE
)

TEMP_OFFSET = 300.0
TEMP_SCALE = 700.0

T_sensor_normalized = (
    T_sensor - TEMP_OFFSET
) / TEMP_SCALE


# ==========================================
# 2. LOAD COLLOCATION DATA
# ==========================================

print("Loading collocation points...")

collocation = pd.read_csv(COLLOCATION_FILE)

X_collocation = torch.tensor(
    collocation[input_columns].values,
    dtype=torch.float32,
    device=DEVICE
)


# ==========================================
# 3. DEFINE INVERSE PINN MODEL
# ==========================================

class InversePINN(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(4, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1)

        )

        # Positive trainable thermal diffusivity
        self.log_alpha = nn.Parameter(
            torch.tensor(
                np.log(0.001),
                dtype=torch.float32
            )
        )

    def forward(self, inputs):

        return self.network(inputs)

    def get_alpha(self):

        return torch.exp(self.log_alpha)


# ==========================================
# 4. CALCULATE HEAT EQUATION RESIDUAL
# ==========================================

def calculate_physics_residual(model, inputs):

    inputs = (
        inputs.clone()
        .detach()
        .requires_grad_(True)
    )

    temperature = model(inputs)

    gradients = torch.autograd.grad(
        temperature.sum(),
        inputs,
        create_graph=True
    )[0]

    dT_dx = gradients[:, 0:1]
    dT_dy = gradients[:, 1:2]
    dT_dz = gradients[:, 2:3]
    dT_dt = gradients[:, 3:4]

    d2T_dx2 = torch.autograd.grad(
        dT_dx.sum(),
        inputs,
        create_graph=True
    )[0][:, 0:1]

    d2T_dy2 = torch.autograd.grad(
        dT_dy.sum(),
        inputs,
        create_graph=True
    )[0][:, 1:2]

    d2T_dz2 = torch.autograd.grad(
        dT_dz.sum(),
        inputs,
        create_graph=True
    )[0][:, 2:3]

    alpha = model.get_alpha()

    residual = dT_dt - alpha * (
        d2T_dx2
        + d2T_dy2
        + d2T_dz2
    )

    return residual


# ==========================================
# 5. INITIALIZE TRAINING
# ==========================================

model = InversePINN().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

mse_loss = nn.MSELoss()

EPOCHS = 200
PHYSICS_WEIGHT = 1.0
COLLOCATION_BATCH_SIZE = 512

history = []

print("\n====================================")
print("AEROTWIN INVERSE PINN TRAINING")
print("====================================")

print("Device:", DEVICE)
print("Sensor readings:", len(X_sensor))
print("Collocation points:", len(X_collocation))
print("Initial alpha:", model.get_alpha().item())


# ==========================================
# 6. TRAINING LOOP
# ==========================================

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    # Sensor data loss
    sensor_predictions = model(X_sensor)

    data_loss = mse_loss(
        sensor_predictions,
        T_sensor_normalized
    )

    # Randomly select 512 physics points
    indices = torch.randperm(
        X_collocation.shape[0],
        device=DEVICE
    )[:COLLOCATION_BATCH_SIZE]

    X_collocation_batch = X_collocation[indices]

    # Physics loss
    residual = calculate_physics_residual(
        model,
        X_collocation_batch
    )

    physics_loss = torch.mean(
        residual ** 2
    )

    # Combined loss
    total_loss = (
        data_loss
        + PHYSICS_WEIGHT * physics_loss
    )

    # Backpropagation
    total_loss.backward()

    optimizer.step()

    estimated_alpha = model.get_alpha().item()

    history.append({

        "epoch": epoch + 1,

        "data_loss": data_loss.item(),

        "physics_loss": physics_loss.item(),

        "total_loss": total_loss.item(),

        "estimated_alpha": estimated_alpha

    })

    if (epoch + 1) % 20 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {total_loss.item():.6f} | "
            f"Alpha: {estimated_alpha:.8f}"
        )


# ==========================================
# 7. SENSOR PREDICTION EVALUATION
# ==========================================

model.eval()

with torch.no_grad():

    predictions_normalized = model(X_sensor)

    predictions = (
        predictions_normalized * TEMP_SCALE
        + TEMP_OFFSET
    )

    sensor_mae = torch.mean(
        torch.abs(predictions - T_sensor)
    ).item()

    sensor_rmse = torch.sqrt(
        torch.mean(
            (predictions - T_sensor) ** 2
        )
    ).item()


# ==========================================
# 8. CALCULATE ALPHA ERROR
# ==========================================

estimated_alpha = model.get_alpha().item()

REFERENCE_ALPHA = 0.002

absolute_alpha_error = abs(
    estimated_alpha - REFERENCE_ALPHA
)

relative_alpha_error = (
    absolute_alpha_error / REFERENCE_ALPHA
) * 100


# ==========================================
# 9. SAVE TRAINING HISTORY
# ==========================================

history_df = pd.DataFrame(history)

history_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)


# ==========================================
# 10. SAVE FINAL RESULTS
# ==========================================

results = {

    "estimated_alpha": estimated_alpha,

    "reference_alpha": REFERENCE_ALPHA,

    "absolute_alpha_error": absolute_alpha_error,

    "relative_alpha_error_percent": relative_alpha_error,

    "sensor_mae_K": sensor_mae,

    "sensor_rmse_K": sensor_rmse,

    "sensor_count": len(X_sensor),

    "collocation_count": len(X_collocation),

    "epochs": EPOCHS

}

results_df = pd.DataFrame([results])

results_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# 11. SAVE MODEL
# ==========================================

model_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_model.pth"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "estimated_alpha": estimated_alpha,
        "temperature_offset": TEMP_OFFSET,
        "temperature_scale": TEMP_SCALE
    },
    model_path
)


# ==========================================
# 12. DISPLAY FINAL RESULTS
# ==========================================

print("\n====================================")
print("INVERSE PINN FINAL RESULTS")
print("====================================")

print(
    f"Estimated alpha : {estimated_alpha:.8f}"
)

print(
    f"Reference alpha : {REFERENCE_ALPHA:.8f}"
)

print(
    f"Absolute error  : {absolute_alpha_error:.8f}"
)

print(
    f"Relative error  : {relative_alpha_error:.4f}%"
)

print(
    f"Sensor MAE      : {sensor_mae:.4f} K"
)

print(
    f"Sensor RMSE     : {sensor_rmse:.4f} K"
)

print("\nSaved output files:")

print(history_path)

print(results_path)

print(model_path)

print("\nInverse PINN experiment completed.")