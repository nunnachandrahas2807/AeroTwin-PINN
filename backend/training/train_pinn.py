import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

sys.path.insert(0, PROJECT_ROOT)

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split

from backend.models.pinn_model import AeroTwinPINN
from backend.physics.heat_equation import heat_equation_residual


# ==================================
# AEROTWIN PINN TRAINING
# ==================================

print("================================")
print("       AEROTWIN PINN TRAINING")
print("================================")

# Use CPU
device = torch.device("cpu")
print("\nDevice:", device)

# ==================================
# LOAD DATASETS
# ==================================

reference_path = (
    "backend/data/raw/aerotwin_reference_3d_heat_dataset.csv"
)

collocation_path = (
    "backend/data/raw/pinn_collocation_points.csv"
)

df = pd.read_csv(reference_path)
collocation_df = pd.read_csv(collocation_path)

print("\nReference Dataset:", df.shape)
print("Collocation Dataset:", collocation_df.shape)

# ==================================
# PREPARE REFERENCE DATA
# ==================================

X = df[["x_norm", "y_norm", "z_norm", "time_s"]].values
y = df["temperature_K"].values

# Scale temperature to approximately 0 to 1
temperature_offset = 300.0
temperature_scale = 700.0

y = (y - temperature_offset) / temperature_scale

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(
    y_train.reshape(-1, 1),
    dtype=torch.float32
)

y_test = torch.tensor(
    y_test.reshape(-1, 1),
    dtype=torch.float32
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
# CREATE MODEL
# ==================================

model = AeroTwinPINN().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

criterion = nn.MSELoss()

# Training settings
epochs = 100
batch_size = 512
physics_weight = 1.0

# ==================================
# TRAINING
# ==================================

print("\nStarting PINN Training...")

for epoch in range(epochs):

    model.train()

    data_order = torch.randperm(len(X_train))
    

    total_loss = 0.0
    total_data_loss = 0.0
    total_physics_loss = 0.0

    for start in range(0, len(X_train), batch_size):

        indices = data_order[start:start + batch_size]

        physics_indices = torch.randint(
    0,
    len(collocation_inputs),
    (len(indices),)
)

        inputs = X_train[indices]
        targets = y_train[indices]

        physics_inputs = collocation_inputs[physics_indices]

        # Predict temperature
        predictions = model(inputs)

        # Data loss
        data_loss = criterion(predictions, targets)

        # Physics loss
        residual = heat_equation_residual(
            model,
            physics_inputs,
            alpha=0.002
        )

        physics_loss = torch.mean(residual ** 2)

        # Combined PINN loss
        loss = data_loss + physics_weight * physics_loss

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_data_loss += data_loss.item()
        total_physics_loss += physics_loss.item()

    batches = int(np.ceil(len(X_train) / batch_size))

    average_loss = total_loss / batches
    average_data_loss = total_data_loss / batches
    average_physics_loss = total_physics_loss / batches

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Total Loss: {average_loss:.6f} "
            f"Data Loss: {average_data_loss:.6f} "
            f"Physics Loss: {average_physics_loss:.6f}"
        )

# ==================================
# MODEL EVALUATION
# ==================================

model.eval()

with torch.no_grad():

    test_predictions = model(X_test)

    test_loss = criterion(
        test_predictions,
        y_test
    ).item()

    # Convert predictions back to Kelvin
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

print("\n================================")
print("       MODEL EVALUATION")
print("================================")

print("Test Loss:", round(test_loss, 6))
print("Test MAE (Kelvin):", round(mae, 4))

# ==================================
# SAVE TRAINED MODEL
# ==================================

os.makedirs("backend/models", exist_ok=True)

model_path = "backend/models/aerotwin_pinn.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "temperature_offset": temperature_offset,
        "temperature_scale": temperature_scale
    },
    model_path
)

print("\nModel saved successfully!")
print("Saved Location:", model_path)

print("\nAeroTwin PINN Training Completed!")