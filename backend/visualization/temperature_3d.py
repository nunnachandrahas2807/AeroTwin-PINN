import os
import sys

import torch
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
sys.path.insert(0, PROJECT_ROOT)

from backend.models.pinn_model import AeroTwinPINN

MODEL_PATH = os.path.join(
    PROJECT_ROOT, "backend", "models", "aerotwin_pinn.pth"
)

device = torch.device("cpu")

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

# Create a 3D coordinate grid
grid = np.linspace(0, 1, 20)

x, y, z = np.meshgrid(
    grid, grid, grid
)

time_s = 2.0

coordinates = np.column_stack([
    x.ravel(),
    y.ravel(),
    z.ravel(),
    np.full(x.size, time_s)
])

inputs = torch.tensor(
    coordinates,
    dtype=torch.float32
).to(device)

# Predict temperatures
with torch.no_grad():
    predictions = model(inputs).numpy().flatten()

temperatures = (
    predictions * temperature_scale
    + temperature_offset
)

# Create 3D temperature visualization
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    coordinates[:, 0],
    coordinates[:, 1],
    coordinates[:, 2],
    c=temperatures,
    cmap="inferno",
    s=12
)

colorbar = plt.colorbar(scatter, ax=ax, pad=0.1)
colorbar.set_label("Temperature (Kelvin)")

ax.set_xlabel("X Coordinate")
ax.set_ylabel("Y Coordinate")
ax.set_zlabel("Z Coordinate")

ax.set_title(
    f"AeroTwin 3D Temperature Distribution at t = {time_s} s"
)

plt.tight_layout()

OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__),
    "aerotwin_3d_temperature.png"
)

plt.savefig(OUTPUT_PATH, dpi=300)

print("3D temperature visualization saved successfully!")
print("Output:", OUTPUT_PATH)

plt.show()