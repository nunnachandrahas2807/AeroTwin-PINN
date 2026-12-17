import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

print("================================")
print("          AEROTWIN")
print("================================")

# ==================================
# LOAD DATASET
# ==================================

file_path = "backend/data/raw/aerotwin_reference_3d_heat_dataset.csv"

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Statistics:")
print(df.describe())


# ==================================
# TEMPERATURE VS TIME GRAPH
# ==================================

plt.figure(figsize=(10, 5))

plt.scatter(
    df["time_s"],
    df["temperature_K"],
    s=8,
    alpha=0.4
)

plt.xlabel("Time (seconds)")
plt.ylabel("Temperature (Kelvin)")
plt.title("AeroTwin - Temperature Distribution Over Time")

plt.grid(True)
plt.tight_layout()
plt.show()


# ==================================
# 3D TEMPERATURE VISUALIZATION
# ==================================

fig = plt.figure(figsize=(10, 7))

ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    df["x_norm"],
    df["y_norm"],
    df["z_norm"],
    c=df["temperature_K"],
    cmap="hot",
    s=5
)

ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_zlabel("Z Position")

ax.set_title("AeroTwin - 3D Temperature Distribution")

fig.colorbar(scatter, ax=ax, label="Temperature (Kelvin)")

plt.tight_layout()
plt.show()


# ==================================
# DATASET PREPROCESSING
# ==================================

print("\n================================")
print("       DATA PREPROCESSING")
print("================================")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Select input features
X = df[["x_norm", "y_norm", "z_norm", "time_s"]]

# Select target variable
y = df["temperature_K"]

print("\nInput Data Shape:")
print(X.shape)

print("\nOutput Data Shape:")
print(y.shape)

print("\nPreprocessing completed successfully!")


# ==================================
# TRAINING AND TESTING SPLIT
# ==================================

print("\n================================")
print("      TRAIN TEST SPLIT")
print("================================")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Input Shape:")
print(X_train.shape)

print("\nTesting Input Shape:")
print(X_test.shape)

print("\nTraining Output Shape:")
print(y_train.shape)

print("\nTesting Output Shape:")
print(y_test.shape)

print("\nTrain Test Split Completed!")


