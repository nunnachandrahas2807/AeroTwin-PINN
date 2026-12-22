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

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "backend",
    "models",
    "aerotwin_pinn.pth"
)

device = torch.device("cpu")
ambient_temperature = 300.0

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

# Generate boundary points
np.random.seed(42)

number_of_points = 200

faces = []

for axis in range(3):
    for boundary_value in [0.0, 1.0]:

        points = np.random.uniform(
            0, 1, (number_of_points, 4)
        )

        points[:, axis] = boundary_value

        # Time must be between 0 and 10 seconds
        points[:, 3] = np.random.uniform(
            0, 10, number_of_points
        )

        faces.append(points)

boundary_inputs = np.vstack(faces)

# Predict boundary temperatures
inputs_tensor = torch.tensor(
    boundary_inputs,
    dtype=torch.float32,
    device=device
)

with torch.no_grad():
    predictions = model(inputs_tensor).cpu().numpy().flatten()

predicted_temperature = (
    predictions * temperature_scale
    + temperature_offset
)

# Calculate boundary errors
errors = predicted_temperature - ambient_temperature
absolute_errors = np.abs(errors)

mae = np.mean(absolute_errors)
rmse = np.sqrt(np.mean(errors**2))
max_error = np.max(absolute_errors)

print("\n======================================")
print(" AEROTWIN BOUNDARY VALIDATION")
print("======================================")

print("Total boundary points:", len(boundary_inputs))
print(f"Expected temperature: {ambient_temperature:.2f} K")
print(f"Mean Absolute Error: {mae:.4f} K")
print(f"RMSE: {rmse:.4f} K")
print(f"Maximum Error: {max_error:.4f} K")

# Save results
results = pd.DataFrame({
    "x": boundary_inputs[:, 0],
    "y": boundary_inputs[:, 1],
    "z": boundary_inputs[:, 2],
    "time_s": boundary_inputs[:, 3],
    "predicted_temperature_K": predicted_temperature,
    "absolute_error_K": absolute_errors
})

OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__),
    "boundary_validation_results.csv"
)

results.to_csv(OUTPUT_PATH, index=False)

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nBoundary validation completed!")