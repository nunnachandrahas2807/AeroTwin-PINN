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

# Model settings
MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "backend",
    "models",
    "aerotwin_pinn.pth"
)

device = torch.device("cpu")
alpha = 0.002

# Load trained model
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


# Analytical heat equation
def analytical_temperature(x, y, z, time_s):

    temperature = (
        300
        + 700
        * np.exp(-alpha * 3 * np.pi**2 * time_s)
        * np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.sin(np.pi * z)
    )

    return temperature


# Generate unseen validation points
np.random.seed(123)

number_of_points = 2000

coordinates = np.random.uniform(
    0, 1, (number_of_points, 3)
)

times = np.random.uniform(
    0, 10, (number_of_points, 1)
)

validation_inputs = np.column_stack([
    coordinates,
    times
])

# Analytical temperatures
analytical_values = analytical_temperature(
    validation_inputs[:, 0],
    validation_inputs[:, 1],
    validation_inputs[:, 2],
    validation_inputs[:, 3]
)

# PINN predictions
inputs_tensor = torch.tensor(
    validation_inputs,
    dtype=torch.float32
).to(device)

with torch.no_grad():
    predictions = model(inputs_tensor).cpu().numpy().flatten()

predicted_values = (
    predictions * temperature_scale
    + temperature_offset
)

# Calculate errors
errors = predicted_values - analytical_values

mae = np.mean(np.abs(errors))
rmse = np.sqrt(np.mean(errors**2))
max_error = np.max(np.abs(errors))

# Print results
print("\n======================================")
print("       AEROTWIN MODEL VALIDATION")
print("======================================")

print("Validation points:", number_of_points)

print(f"MAE: {mae:.4f} K")
print(f"RMSE: {rmse:.4f} K")
print(f"Maximum Error: {max_error:.4f} K")

print("\nSample Temperature Comparisons")

results = pd.DataFrame({
    "x": validation_inputs[:, 0],
    "y": validation_inputs[:, 1],
    "z": validation_inputs[:, 2],
    "time_s": validation_inputs[:, 3],
    "analytical_K": analytical_values,
    "predicted_K": predicted_values,
    "absolute_error_K": np.abs(errors)
})

print(results.head(10).to_string(index=False))

# Save validation results
OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__),
    "pinn_validation_results.csv"
)

results.to_csv(OUTPUT_PATH, index=False)

print("\nValidation results saved to:")
print(OUTPUT_PATH)

print("\nAeroTwin validation completed!")