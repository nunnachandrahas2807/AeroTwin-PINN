import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ==========================================
# AEROTWIN - INVERSE PHYSICS MODEL V2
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

x = torch.tensor(
    sensors["x_norm"].values,
    dtype=torch.float64
)

y = torch.tensor(
    sensors["y_norm"].values,
    dtype=torch.float64
)

z = torch.tensor(
    sensors["z_norm"].values,
    dtype=torch.float64
)

time = torch.tensor(
    sensors["time_s"].values,
    dtype=torch.float64
)

observed_temperature = torch.tensor(
    sensors["temperature_K"].values,
    dtype=torch.float64
)


# ==========================================
# 2. DEFINE TRAINABLE ALPHA
# ==========================================

class InversePhysicsModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.log_alpha = nn.Parameter(
            torch.tensor(
                np.log(0.001),
                dtype=torch.float64
            )
        )

    def get_alpha(self):

        return torch.exp(self.log_alpha)

    def forward(self, x, y, z, time):

        alpha = self.get_alpha()

        temperature = (
            300.0
            + 700.0
            * torch.exp(
                -3.0 * torch.pi**2 * alpha * time
            )
            * torch.sin(torch.pi * x)
            * torch.sin(torch.pi * y)
            * torch.sin(torch.pi * z)
        )

        return temperature


# ==========================================
# 3. INITIALIZE MODEL
# ==========================================

model = InversePhysicsModel().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

loss_function = nn.MSELoss()

EPOCHS = 2000

history = []

print("\n====================================")
print("AEROTWIN INVERSE PHYSICS TRAINING")
print("====================================")

print("Device:", DEVICE)
print("Sensor count:", len(x))
print("Initial alpha:", model.get_alpha().item())


# ==========================================
# 4. TRAINING
# ==========================================

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    predictions = model(x, y, z, time)

    data_loss = loss_function(
        predictions,
        observed_temperature
    )

    data_loss.backward()

    optimizer.step()

    estimated_alpha = model.get_alpha().item()

    history.append({
        "epoch": epoch + 1,
        "data_loss": data_loss.item(),
        "estimated_alpha": estimated_alpha
    })

    if (epoch + 1) % 200 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {data_loss.item():.6f} | "
            f"Alpha: {estimated_alpha:.10f}"
        )


# ==========================================
# 5. EVALUATE MODEL
# ==========================================

model.eval()

with torch.no_grad():

    predictions = model(x, y, z, time)

    sensor_mae = torch.mean(
        torch.abs(
            predictions - observed_temperature
        )
    ).item()

    sensor_rmse = torch.sqrt(
        torch.mean(
            (predictions - observed_temperature) ** 2
        )
    ).item()


# ==========================================
# 6. FINAL ALPHA EVALUATION
# ==========================================

estimated_alpha = model.get_alpha().item()

# Used only for final evaluation.
REFERENCE_ALPHA = 0.002

absolute_error = abs(
    estimated_alpha - REFERENCE_ALPHA
)

relative_error = (
    absolute_error / REFERENCE_ALPHA
) * 100


# ==========================================
# 7. SAVE TRAINING HISTORY
# ==========================================

history_df = pd.DataFrame(history)

history_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_v2_training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)


# ==========================================
# 8. SAVE FINAL RESULTS
# ==========================================

results = {
    "estimated_alpha": estimated_alpha,
    "reference_alpha": REFERENCE_ALPHA,
    "absolute_alpha_error": absolute_error,
    "relative_alpha_error_percent": relative_error,
    "sensor_mae_K": sensor_mae,
    "sensor_rmse_K": sensor_rmse,
    "sensor_count": len(x),
    "epochs": EPOCHS
}

results_df = pd.DataFrame([results])

results_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_v2_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# 9. SAVE MODEL
# ==========================================

model_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_v2_model.pth"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "estimated_alpha": estimated_alpha
    },
    model_path
)


# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n====================================")
print("INVERSE PHYSICS MODEL V2 RESULTS")
print("====================================")

print(f"Estimated alpha : {estimated_alpha:.10f}")
print(f"Reference alpha : {REFERENCE_ALPHA:.10f}")
print(f"Absolute error  : {absolute_error:.10f}")
print(f"Relative error  : {relative_error:.6f}%")
print(f"Sensor MAE      : {sensor_mae:.6f} K")
print(f"Sensor RMSE     : {sensor_rmse:.6f} K")

print("\nSaved output files:")
print(history_path)
print(results_path)
print(model_path)

print("\nInverse physics experiment V2 completed.")