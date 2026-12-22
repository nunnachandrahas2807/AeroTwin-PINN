import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from backend.predict import predict_temperature

print("=" * 45)
print("       AEROTWIN SENSOR DATA ANALYSIS")
print("=" * 45)

# Load sensor dataset
sensor_file = "backend/data/raw/mock_sensor_readings.csv"
df = pd.read_csv(sensor_file)

print("\nSensor dataset loaded:", df.shape)

# Generate PINN predictions
predictions = []

for _, row in df.iterrows():
    predicted_temp = predict_temperature(
        row["x_norm"],
        row["y_norm"],
        row["z_norm"],
        row["time_s"]
    )
    predictions.append(float(predicted_temp))

df["predicted_temperature_K"] = predictions

# Calculate errors
df["error_K"] = (
    df["predicted_temperature_K"] - df["temperature_K"]
)

df["absolute_error_K"] = df["error_K"].abs()

# Calculate performance metrics
mae = df["absolute_error_K"].mean()

rmse = np.sqrt(
    np.mean(df["error_K"] ** 2)
)

max_error = df["absolute_error_K"].max()

mean_sensor = df["temperature_K"].mean()
mean_prediction = df["predicted_temperature_K"].mean()

print("\nSENSOR ANALYSIS RESULTS")
print("-" * 40)
print(f"Total sensor readings: {len(df)}")
print(f"Mean sensor temperature: {mean_sensor:.4f} K")
print(f"Mean PINN temperature: {mean_prediction:.4f} K")
print(f"Mean Absolute Error: {mae:.4f} K")
print(f"Root Mean Squared Error: {rmse:.4f} K")
print(f"Maximum Absolute Error: {max_error:.4f} K")

# Display sample comparisons
print("\nSAMPLE SENSOR COMPARISONS")
print(
    df[[
        "sensor_id",
        "temperature_K",
        "predicted_temperature_K",
        "absolute_error_K"
    ]].head(10).to_string(index=False)
)

# Save results
output_file = (
    "backend/validation/sensor_analysis_results.csv"
)

df.to_csv(output_file, index=False)

print("\nResults saved to:", output_file)

# Create visualizations
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sensor vs PINN comparison
axes[0].scatter(
    df["temperature_K"],
    df["predicted_temperature_K"],
    alpha=0.6
)

min_temp = min(mean_sensor, mean_prediction)
max_temp = max(
    df["temperature_K"].max(),
    df["predicted_temperature_K"].max()
)

axes[0].plot(
    [min_temp, max_temp],
    [min_temp, max_temp],
    "r--",
    label="Perfect prediction"
)

axes[0].set_title("Sensor vs PINN Temperature")
axes[0].set_xlabel("Sensor Temperature (K)")
axes[0].set_ylabel("PINN Prediction (K)")
axes[0].legend()
axes[0].grid(True)

# Error distribution
axes[1].hist(
    df["absolute_error_K"],
    bins=20,
    edgecolor="black"
)

axes[1].set_title("Sensor Prediction Error Distribution")
axes[1].set_xlabel("Absolute Error (K)")
axes[1].set_ylabel("Number of Readings")
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    "backend/validation/sensor_analysis_visualization.png",
    dpi=300
)

plt.show()

print("\nSensor Data Analysis Completed!")