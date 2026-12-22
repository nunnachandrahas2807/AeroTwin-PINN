import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_graph(filename):
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {filename}")


# 1. Prediction: Actual vs Predicted
df = pd.read_csv(
    os.path.join(BASE_DIR, "pinn_validation_results.csv")
)

plt.figure(figsize=(8, 6))
plt.scatter(
    df["analytical_K"],
    df["predicted_K"],
    alpha=0.5,
    label="PINN predictions"
)

minimum = min(df["analytical_K"].min(), df["predicted_K"].min())
maximum = max(df["analytical_K"].max(), df["predicted_K"].max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Analytical Temperature (K)")
plt.ylabel("Predicted Temperature (K)")
plt.title("AeroTwin: Actual vs Predicted Temperature")
plt.legend()
save_graph("prediction_actual_vs_predicted.png")


# 2. Prediction Error by Time
df["time_group"] = pd.cut(
    df["time_s"],
    bins=[0, 2, 4, 6, 8, 10],
    include_lowest=True
)

time_metrics = df.groupby(
    "time_group",
    observed=False
)["absolute_error_K"].mean()

plt.figure(figsize=(8, 5))
plt.bar(time_metrics.index.astype(str), time_metrics.values)
plt.xlabel("Time Interval (seconds)")
plt.ylabel("Mean Absolute Error (K)")
plt.title("Prediction Error Across Time Intervals")
plt.xticks(rotation=20)
save_graph("prediction_error_by_time.png")


# 3. Physics Residual Distribution
physics = pd.read_csv(
    os.path.join(BASE_DIR, "physics_validation_results.csv")
)

plt.figure(figsize=(8, 5))
plt.hist(
    physics["absolute_residual_K_per_s"],
    bins=30
)
plt.xlabel("Absolute Physics Residual (K/s)")
plt.ylabel("Frequency")
plt.title("Heat Equation Physics Residual Distribution")
save_graph("physics_residual_distribution.png")


# 4. Boundary Error Distribution
boundary = pd.read_csv(
    os.path.join(BASE_DIR, "boundary_validation_results.csv")
)

plt.figure(figsize=(8, 5))
plt.hist(
    boundary["absolute_error_K"],
    bins=30
)
plt.xlabel("Absolute Boundary Error (K)")
plt.ylabel("Frequency")
plt.title("Boundary Condition Error Distribution")
save_graph("boundary_error_distribution.png")


# 5. Sensor: Actual vs Predicted
sensor = pd.read_csv(
    os.path.join(BASE_DIR, "sensor_analysis_results.csv")
)

sensor = sensor.sort_values("time_s")

plt.figure(figsize=(10, 5))
plt.plot(
    sensor["time_s"],
    sensor["temperature_K"],
    label="Sensor temperature"
)
plt.plot(
    sensor["time_s"],
    sensor["predicted_temperature_K"],
    label="PINN predicted temperature"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Temperature (K)")
plt.title("Sensor Temperature vs PINN Prediction")
plt.legend()
save_graph("sensor_actual_vs_predicted.png")


print("\nAll five validation graphs generated successfully.")
print("Output folder:", OUTPUT_DIR)
