import os
import numpy as np
import pandas as pd
import torch
from torch import nn

# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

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

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "backend",
    "inverse"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
TRAIN_FRACTION = 0.80
EPOCHS = 3000
LEARNING_RATE = 0.001

# Reference is used only for final comparison.
REFERENCE_ALPHA = 0.002

np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
dtype = torch.float64

print("=" * 60)
print("INVERSE PARAMETER VALIDATION V3")
print("Analytical Model with Independent Test Data")
print("=" * 60)

# --------------------------------------------------
# 2. LOAD SENSOR DATA
# --------------------------------------------------

print("\nLoading sensor data...")

sensor_data = pd.read_csv(SENSOR_FILE)

required_columns = [
    "sensor_id",
    "x_norm",
    "y_norm",
    "z_norm",
    "time_s",
    "temperature_K"
]

for column in required_columns:
    if column not in sensor_data.columns:
        raise ValueError(f"Missing required column: {column}")

sensor_data = sensor_data.dropna(
    subset=required_columns
).reset_index(drop=True)

print("Total sensor readings:", len(sensor_data))

if len(sensor_data) < 10:
    raise ValueError("Not enough sensor readings for validation.")

# --------------------------------------------------
# 3. SPLIT DATA INTO TRAINING AND TESTING
# --------------------------------------------------

print("\nSplitting sensor data...")

rng = np.random.default_rng(SEED)

indices = rng.permutation(len(sensor_data))

train_count = int(
    len(sensor_data) * TRAIN_FRACTION
)

train_indices = indices[:train_count]
test_indices = indices[train_count:]

train_data = sensor_data.iloc[train_indices].copy()
test_data = sensor_data.iloc[test_indices].copy()

print("Training sensors:", len(train_data))
print("Testing sensors:", len(test_data))

# --------------------------------------------------
# 4. CONVERT DATA TO PYTORCH TENSORS
# --------------------------------------------------

def convert_to_tensors(data):

    x = torch.tensor(
        data["x_norm"].to_numpy(),
        dtype=dtype,
        device=device
    ).reshape(-1, 1)

    y = torch.tensor(
        data["y_norm"].to_numpy(),
        dtype=dtype,
        device=device
    ).reshape(-1, 1)

    z = torch.tensor(
        data["z_norm"].to_numpy(),
        dtype=dtype,
        device=device
    ).reshape(-1, 1)

    time = torch.tensor(
        data["time_s"].to_numpy(),
        dtype=dtype,
        device=device
    ).reshape(-1, 1)

    temperature = torch.tensor(
        data["temperature_K"].to_numpy(),
        dtype=dtype,
        device=device
    ).reshape(-1, 1)

    return x, y, z, time, temperature


train_tensors = convert_to_tensors(train_data)
test_tensors = convert_to_tensors(test_data)

# --------------------------------------------------
# 5. INVERSE PARAMETER ESTIMATION MODEL
# --------------------------------------------------

class InverseHeatEstimator(nn.Module):

    def __init__(self):

        super().__init__()

        self.log_alpha = nn.Parameter(
            torch.tensor(
                np.log(0.001),
                dtype=dtype
            )
        )

    def forward(self, x, y, z, time):

        alpha = torch.exp(self.log_alpha)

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


model = InverseHeatEstimator().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_function = nn.MSELoss()

# --------------------------------------------------
# 6. TRAIN USING TRAINING SENSORS ONLY
# --------------------------------------------------

print("\nStarting inverse parameter estimation...")
print("Training data only will be used.")

training_history = []

x_train, y_train, z_train, t_train, temp_train = train_tensors

for epoch in range(1, EPOCHS + 1):

    model.train()

    optimizer.zero_grad()

    predicted_temperature = model(
        x_train,
        y_train,
        z_train,
        t_train
    )

    loss = loss_function(
        predicted_temperature,
        temp_train
    )

    loss.backward()

    optimizer.step()

    estimated_alpha = (
        model.log_alpha.detach().exp().item()
    )

    training_history.append({
        "epoch": epoch,
        "training_loss": loss.item(),
        "estimated_alpha": estimated_alpha
    })

    if epoch % 300 == 0:

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Loss: {loss.item():.6f} | "
            f"Alpha: {estimated_alpha:.10f}"
        )

# --------------------------------------------------
# 7. EVALUATE TRAINING AND UNSEEN TEST DATA
# --------------------------------------------------

print("\nEvaluating model...")

model.eval()

with torch.no_grad():

    train_predictions = model(
        *train_tensors[:4]
    ).cpu().numpy().flatten()

    test_predictions = model(
        *test_tensors[:4]
    ).cpu().numpy().flatten()

estimated_alpha = (
    model.log_alpha.detach().exp().item()
)

train_actual = train_tensors[4].cpu().numpy().flatten()
test_actual = test_tensors[4].cpu().numpy().flatten()

# --------------------------------------------------
# 8. CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    errors = predicted - actual

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return mae, rmse


train_mae, train_rmse = calculate_metrics(
    train_actual,
    train_predictions
)

test_mae, test_rmse = calculate_metrics(
    test_actual,
    test_predictions
)

# Reference comparison happens only after estimation.
absolute_alpha_error = abs(
    estimated_alpha - REFERENCE_ALPHA
)

relative_alpha_error = (
    absolute_alpha_error / REFERENCE_ALPHA
) * 100

# --------------------------------------------------
# 9. DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("V3 FINAL RESULTS")
print("=" * 60)

print(f"Training sensors: {len(train_data)}")
print(f"Testing sensors:  {len(test_data)}")

print(f"\nEstimated alpha: {estimated_alpha:.10f}")
print(f"Reference alpha: {REFERENCE_ALPHA:.10f}")

print(
    f"Absolute alpha error: "
    f"{absolute_alpha_error:.10f}"
)

print(
    f"Relative alpha error: "
    f"{relative_alpha_error:.6f}%"
)

print("\nTraining Performance:")
print(f"MAE:  {train_mae:.6f} K")
print(f"RMSE: {train_rmse:.6f} K")

print("\nUnseen Test Performance:")
print(f"MAE:  {test_mae:.6f} K")
print(f"RMSE: {test_rmse:.6f} K")

# --------------------------------------------------
# 10. SAVE TRAINING HISTORY
# --------------------------------------------------

history_df = pd.DataFrame(training_history)

history_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_v3_training_history.csv"
)

history_df.to_csv(history_path, index=False)

# --------------------------------------------------
# 11. SAVE FINAL RESULTS
# --------------------------------------------------

results = pd.DataFrame([{
    "total_sensors": len(sensor_data),
    "training_sensors": len(train_data),
    "testing_sensors": len(test_data),
    "train_fraction": TRAIN_FRACTION,
    "random_seed": SEED,
    "estimated_alpha": estimated_alpha,
    "reference_alpha": REFERENCE_ALPHA,
    "absolute_alpha_error": absolute_alpha_error,
    "relative_alpha_error_percent": relative_alpha_error,
    "training_MAE_K": train_mae,
    "training_RMSE_K": train_rmse,
    "testing_MAE_K": test_mae,
    "testing_RMSE_K": test_rmse
}])

results_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_v3_results.csv"
)

results.to_csv(results_path, index=False)

# --------------------------------------------------
# 12. SAVE SENSOR PREDICTIONS
# --------------------------------------------------

train_output = train_data[
    required_columns
].copy()

train_output["data_split"] = "training"

train_output["predicted_temperature_K"] = train_predictions

train_output["prediction_error_K"] = (
    train_predictions - train_actual
)

test_output = test_data[
    required_columns
].copy()

test_output["data_split"] = "testing"

test_output["predicted_temperature_K"] = test_predictions

test_output["prediction_error_K"] = (
    test_predictions - test_actual
)

prediction_output = pd.concat(
    [train_output, test_output],
    ignore_index=True
)

prediction_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_v3_predictions.csv"
)

prediction_output.to_csv(
    prediction_path,
    index=False
)

# --------------------------------------------------
# 13. SAVE MODEL CHECKPOINT
# --------------------------------------------------

checkpoint_path = os.path.join(
    OUTPUT_DIR,
    "inverse_pinn_v3_model.pth"
)

torch.save({
    "estimated_alpha": estimated_alpha,
    "model_state_dict": model.state_dict(),
    "training_sensor_count": len(train_data),
    "testing_sensor_count": len(test_data),
    "train_fraction": TRAIN_FRACTION,
    "random_seed": SEED,
    "epochs": EPOCHS
}, checkpoint_path)

# --------------------------------------------------
# 14. COMPLETION
# --------------------------------------------------

print("\nSaved output files:")

print(history_path)
print(results_path)
print(prediction_path)
print(checkpoint_path)

print("\nV3 inverse parameter validation completed.")
print("=" * 60)