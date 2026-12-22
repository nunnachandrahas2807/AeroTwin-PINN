import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split

from backend.models.pinn_model import AeroTwinPINN
from backend.physics.heat_equation import heat_equation_residual


# ==================================
# AEROTWIN TWO-STAGE PINN TRAINING
# ==================================

torch.manual_seed(42)
np.random.seed(42)

print("========================================")
print("     AEROTWIN TWO-STAGE PINN TRAINING")
print("========================================")

device = torch.device("cpu")
print("\nDevice:", device)


# ==================================
# LOAD DATASETS
# ==================================

reference_path = os.path.join(
    PROJECT_ROOT, "backend", "data", "raw",
    "aerotwin_reference_3d_heat_dataset.csv"
)

collocation_path = os.path.join(
    PROJECT_ROOT, "backend", "data", "raw",
    "pinn_collocation_points.csv"
)

df = pd.read_csv(reference_path)
collocation_df = pd.read_csv(collocation_path)

print("\nReference Dataset:", df.shape)
print("Collocation Dataset:", collocation_df.shape)


# ==================================
# PREPARE REFERENCE DATA
# ==================================

X = df[
    ["x_norm", "y_norm", "z_norm", "time_s"]
].values

y = df["temperature_K"].values

temperature_offset = 300.0
temperature_scale = 700.0

y = (y - temperature_offset) / temperature_scale

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(
    y_train.reshape(-1, 1), dtype=torch.float32
)

y_test = torch.tensor(
    y_test.reshape(-1, 1), dtype=torch.float32
)


# ==================================
# PREPARE COLLOCATION DATA
# ==================================

collocation_inputs = torch.tensor(
    collocation_df[
        ["x_norm", "y_norm", "z_norm", "time_s"]
    ].values,
    dtype=torch.float32
)


# ==================================
# GENERATE BOUNDARY POINTS
# ==================================

def generate_boundary_points(number_of_points):

    points = torch.rand(number_of_points, 4)

    points[:, 3] *= 10.0

    faces = torch.randint(0, 6, (number_of_points,))

    for axis in range(3):
        points[faces == axis * 2, axis] = 0.0
        points[faces == axis * 2 + 1, axis] = 1.0

    return points


# ==================================
# CREATE MODEL
# ==================================

model = AeroTwinPINN().to(device)

criterion = nn.MSELoss()

physics_weight = 5.0
boundary_weight = 0.2

batch_size = 512
stage1_epochs = 100
stage2_epochs = 50

alpha = 0.002


# ==================================
# TRAINING FUNCTION
# ==================================

def train_stage(stage_name, epochs, optimizer, use_boundary):

    print("\n========================================")
    print(stage_name)
    print("========================================")

    for epoch in range(epochs):

        model.train()

        data_order = torch.randperm(len(X_train))

        total_loss = 0.0
        total_data_loss = 0.0
        total_physics_loss = 0.0
        total_boundary_loss = 0.0

        for start in range(0, len(X_train), batch_size):

            indices = data_order[start:start + batch_size]

            inputs = X_train[indices]
            targets = y_train[indices]

            # Data loss
            predictions = model(inputs)

            data_loss = criterion(
                predictions, targets
            )

            # Physics loss
            physics_indices = torch.randint(
                0,
                len(collocation_inputs),
                (len(indices),)
            )

            physics_inputs = collocation_inputs[physics_indices]

            residual = heat_equation_residual(
                model, physics_inputs, alpha=alpha
            )

            physics_loss = torch.mean(residual ** 2)

            # Boundary loss
            if use_boundary:

                boundary_inputs = generate_boundary_points(
                    len(indices)
                )

                boundary_predictions = model(boundary_inputs)

                boundary_targets = torch.zeros_like(
                    boundary_predictions
                )

                boundary_loss = criterion(
                    boundary_predictions,
                    boundary_targets
                )

            else:
                boundary_loss = torch.zeros(
                    (), dtype=torch.float32
                )

            # Combined loss
            loss = (
                data_loss
                + physics_weight * physics_loss
                + boundary_weight * boundary_loss
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_data_loss += data_loss.item()
            total_physics_loss += physics_loss.item()
            total_boundary_loss += boundary_loss.item()

        batches = int(np.ceil(len(X_train) / batch_size))

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Total: {total_loss / batches:.6f} | "
                f"Data: {total_data_loss / batches:.6f} | "
                f"Physics: {total_physics_loss / batches:.6f} | "
                f"Boundary: {total_boundary_loss / batches:.6f}"
            )


# ==================================
# STAGE 1: DATA + PHYSICS
# ==================================

stage1_optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

train_stage(
    stage_name="STAGE 1: DATA + PHYSICS TRAINING",
    epochs=stage1_epochs,
    optimizer=stage1_optimizer,
    use_boundary=False
)


# ==================================
# STAGE 2: BOUNDARY FINE-TUNING
# ==================================

stage2_optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0002
)

train_stage(
    stage_name="STAGE 2: BOUNDARY FINE-TUNING",
    epochs=stage2_epochs,
    optimizer=stage2_optimizer,
    use_boundary=True
)


# ==================================
# MODEL EVALUATION
# ==================================

model.eval()

with torch.no_grad():

    test_predictions = model(X_test)

    test_loss = criterion(
        test_predictions, y_test
    ).item()

    predicted_kelvin = (
        test_predictions * temperature_scale
        + temperature_offset
    )

    actual_kelvin = (
        y_test * temperature_scale
        + temperature_offset
    )

    mae = torch.mean(
        torch.abs(predicted_kelvin - actual_kelvin)
    ).item()


# ==================================
# DISPLAY RESULTS
# ==================================

print("\n========================================")
print("       FINAL MODEL EVALUATION")
print("========================================")

print("Stage 1 Epochs:", stage1_epochs)
print("Stage 2 Epochs:", stage2_epochs)
print("Test Loss:", round(test_loss, 6))
print("Test MAE (Kelvin):", round(mae, 4))


# ==================================
# SAVE MODEL
# ==================================

model_directory = os.path.join(
    PROJECT_ROOT, "backend", "models"
)

os.makedirs(model_directory, exist_ok=True)

model_path = os.path.join(
    model_directory, "aerotwin_pinn.pth"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "temperature_offset": temperature_offset,
        "temperature_scale": temperature_scale,
        "physics_weight": physics_weight,
        "boundary_weight": boundary_weight,
        "stage1_epochs": stage1_epochs,
        "stage2_epochs": stage2_epochs,
        "alpha": alpha
    },
    model_path
)

print("\nModel saved successfully!")
print("Saved Location:", model_path)

print("\nAeroTwin Two-Stage Training Completed!")