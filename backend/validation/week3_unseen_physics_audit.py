import os
import sys

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
sys.path.insert(0, PROJECT_ROOT)

from backend.models.pinn_model import AeroTwinPINN
from backend.physics.heat_equation import heat_equation_residual

# Configuration
MODEL_PATH = os.path.join(
    PROJECT_ROOT, "backend", "models", "aerotwin_pinn.pth"
)
DATA_DIR = os.path.join(PROJECT_ROOT, "backend", "data", "raw")
OUTPUT_DIR = os.path.dirname(__file__)

REFERENCE_PATH = os.path.join(
    DATA_DIR, "aerotwin_reference_3d_heat_dataset.csv"
)
COLLOCATION_PATH = os.path.join(
    DATA_DIR, "pinn_collocation_points.csv"
)

NUMBER_OF_POINTS = 500
RANDOM_SEED = 20261230
ALPHA = 0.002

device = torch.device("cpu")

# Load datasets
reference = pd.read_csv(REFERENCE_PATH)
collocation = pd.read_csv(COLLOCATION_PATH)

columns = ["x_norm", "y_norm", "z_norm", "time_s"]

# Load trained model and original configuration
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model = AeroTwinPINN().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

temperature_offset = checkpoint["temperature_offset"]
temperature_scale = checkpoint["temperature_scale"]
alpha = checkpoint["alpha"]

# Generate new random validation points
rng = np.random.default_rng(RANDOM_SEED)

validation_points = np.column_stack([
    rng.uniform(0, 1, NUMBER_OF_POINTS),
    rng.uniform(0, 1, NUMBER_OF_POINTS),
    rng.uniform(0, 1, NUMBER_OF_POINTS),
    rng.uniform(0, 10, NUMBER_OF_POINTS)
])

# Check overlap with both existing datasets.
# Coordinates are rounded to 10 decimal places for comparison.
reference_keys = set(
    map(tuple, np.round(reference[columns].to_numpy(dtype=float), 10))
)

collocation_keys = set(
    map(tuple, np.round(collocation[columns].to_numpy(dtype=float), 10))
)

audit_keys = np.round(validation_points, 10)

reference_overlap = sum(
    tuple(point) in reference_keys for point in audit_keys
)

collocation_overlap = sum(
    tuple(point) in collocation_keys for point in audit_keys
)

# Convert points to model inputs
inputs = torch.tensor(
    validation_points,
    dtype=torch.float32,
    device=device
)

# Calculate PINN heat-equation residual
residual = heat_equation_residual(
    model,
    inputs,
    alpha=alpha
)

residual_kelvin = (
    residual.detach().cpu().numpy().flatten()
    * temperature_scale
)

# Calculate PINN predictions
with torch.no_grad():
    predicted_normalized = model(inputs).cpu().numpy().flatten()

predicted_temperature = (
    predicted_normalized * temperature_scale
    + temperature_offset
)

# Analytical reference temperature
x = validation_points[:, 0]
y = validation_points[:, 1]
z = validation_points[:, 2]
time = validation_points[:, 3]

analytical_temperature = (
    temperature_offset
    + temperature_scale
    * np.exp(-alpha * 3 * np.pi**2 * time)
    * np.sin(np.pi * x)
    * np.sin(np.pi * y)
    * np.sin(np.pi * z)
)

# Calculate errors
prediction_error = predicted_temperature - analytical_temperature
absolute_prediction_error = np.abs(prediction_error)
absolute_residual = np.abs(residual_kelvin)

# Save detailed results
results = pd.DataFrame({
    "x_norm": x,
    "y_norm": y,
    "z_norm": z,
    "time_s": time,
    "predicted_temperature_K": predicted_temperature,
    "analytical_temperature_K": analytical_temperature,
    "prediction_error_K": prediction_error,
    "absolute_prediction_error_K": absolute_prediction_error,
    "physics_residual_K_per_s": residual_kelvin,
    "absolute_physics_residual_K_per_s": absolute_residual
})

output_path = os.path.join(
    OUTPUT_DIR, "week3_unseen_physics_audit.csv"
)

results.to_csv(output_path, index=False)

# Display audit summary
print("\n==========================================")
print(" AEROTWIN WEEK 3 UNSEEN-POINT PHYSICS AUDIT")
print("==========================================")

print("Validation points:", NUMBER_OF_POINTS)
print("Reference dataset overlap:", reference_overlap)
print("Collocation dataset overlap:", collocation_overlap)

print("\nPhysics residual:")
print(f"Mean Absolute Residual: {np.mean(absolute_residual):.8f} K/s")
print(f"Maximum Absolute Residual: {np.max(absolute_residual):.8f} K/s")
print(f"RMS Residual: {np.sqrt(np.mean(residual_kelvin**2)):.8f} K/s")

print("\nAnalytical prediction comparison:")
print(f"MAE: {np.mean(absolute_prediction_error):.8f} K")
print(f"RMSE: {np.sqrt(np.mean(prediction_error**2)):.8f} K")
print(f"Maximum Absolute Error: {np.max(absolute_prediction_error):.8f} K")

print("\nResults saved to:")
print(output_path)

print("\nAudit completed.")
