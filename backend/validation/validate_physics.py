import os
import sys

import torch
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
sys.path.insert(0, PROJECT_ROOT)

from backend.models.pinn_model import AeroTwinPINN
from backend.physics.heat_equation import heat_equation_residual

# Configuration
MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "backend",
    "models",
    "aerotwin_pinn.pth"
)

device = torch.device("cpu")
alpha = 0.002
number_of_points = 500

# Load trained model
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model = AeroTwinPINN().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

temperature_scale = checkpoint["temperature_scale"]

# Generate random validation points
np.random.seed(42)

validation_points = np.column_stack([
    np.random.uniform(0, 1, number_of_points),
    np.random.uniform(0, 1, number_of_points),
    np.random.uniform(0, 1, number_of_points),
    np.random.uniform(0, 10, number_of_points)
])

inputs = torch.tensor(
    validation_points,
    dtype=torch.float32,
    device=device
)

# Calculate heat equation residual
residual = heat_equation_residual(
    model,
    inputs,
    alpha=alpha
)

# Convert residual to Kelvin per second
residual_kelvin = (
    residual.detach().cpu().numpy().flatten()
    * temperature_scale
)

absolute_residual = np.abs(residual_kelvin)

mean_residual = np.mean(absolute_residual)
max_residual = np.max(absolute_residual)
rms_residual = np.sqrt(np.mean(residual_kelvin**2))

# Display results
print("\n======================================")
print("    AEROTWIN PHYSICS VALIDATION")
print("======================================")

print("Validation points:", number_of_points)

print(f"Mean Absolute Residual: {mean_residual:.8f} K/s")
print(f"Maximum Absolute Residual: {max_residual:.8f} K/s")
print(f"RMS Residual: {rms_residual:.8f} K/s")

# Create results DataFrame
results = pd.DataFrame({
    "x": validation_points[:, 0],
    "y": validation_points[:, 1],
    "z": validation_points[:, 2],
    "time_s": validation_points[:, 3],
    "physics_residual_K_per_s": residual_kelvin,
    "absolute_residual_K_per_s": absolute_residual
})

# Save results
OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__),
    "physics_validation_results.csv"
)

results.to_csv(OUTPUT_PATH, index=False)

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nPhysics validation completed!")