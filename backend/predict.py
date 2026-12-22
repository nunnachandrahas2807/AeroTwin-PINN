import os
import torch
import numpy as np

from backend.models.pinn_model import AeroTwinPINN

# Project paths
MODEL_PATH = "backend/models/aerotwin_pinn.pth"

# Device
device = torch.device("cpu")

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


# Predict temperature at one location
def predict_temperature(x, y, z, time_s):

    inputs = torch.tensor(
        [[x, y, z, time_s]],
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        prediction = model(inputs)

    temperature_K = (
        prediction.item() * temperature_scale
        + temperature_offset
    )

    return temperature_K


# Predict temperatures at multiple locations
def predict_temperature_batch(points):

    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(
            "Points must have four columns: x, y, z, time_s"
        )

    inputs = torch.tensor(
        points,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        predictions = model(inputs).squeeze(-1).cpu().numpy()

    temperatures = (
        predictions * temperature_scale
        + temperature_offset
    )

    return temperatures


# Test predictions
if __name__ == "__main__":

    print("================================")
    print("       AEROTWIN PREDICTION")
    print("================================")

    test_points = [
        [0.5, 0.5, 0.5, 0.0],
        [0.5, 0.5, 0.5, 2.0],
        [0.5, 0.5, 0.5, 5.0],
        [0.5, 0.5, 0.5, 10.0],
        [0.3, 0.4, 0.6, 3.0]
    ]

    for point in test_points:

        temperature = predict_temperature(
            point[0],
            point[1],
            point[2],
            point[3]
        )

        print(
            f"Coordinates: {point[:3]} | "
            f"Time: {point[3]} seconds | "
            f"Predicted Temperature: {temperature:.2f} K"
        )

    print("\nSingle-point prediction completed!")

    # Batch prediction test
    batch_points = np.array([
        [0.5, 0.5, 0.5, 0.0],
        [0.5, 0.5, 0.5, 2.0],
        [0.5, 0.5, 0.5, 5.0],
        [0.3, 0.4, 0.6, 3.0]
    ], dtype=np.float32)

    batch_temperatures = predict_temperature_batch(
        batch_points
    )

    print("\nBATCH PREDICTION RESULTS")

    for point, temperature in zip(
        batch_points,
        batch_temperatures
    ):
        print(
            f"Coordinates: {point[:3]} | "
            f"Time: {point[3]} seconds | "
            f"Temperature: {temperature:.2f} K"
        )

    print("\nAll predictions completed successfully!")