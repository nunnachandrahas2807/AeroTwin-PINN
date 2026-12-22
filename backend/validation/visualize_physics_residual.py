import os
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "backend",
    "validation",
    "physics_validation_results.csv"
)

OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__),
    "physics_residual_visualization.png"
)

# Load physics validation results
data = pd.read_csv(DATA_PATH)

# Create visualization
fig = plt.figure(figsize=(14, 6))

# 3D residual scatter plot
ax1 = fig.add_subplot(121, projection="3d")

scatter = ax1.scatter(
    data["x"],
    data["y"],
    data["z"],
    c=data["absolute_residual_K_per_s"],
    cmap="inferno",
    s=18
)

ax1.set_title("3D Physics Residual Distribution")
ax1.set_xlabel("X Coordinate")
ax1.set_ylabel("Y Coordinate")
ax1.set_zlabel("Z Coordinate")

colorbar = fig.colorbar(
    scatter,
    ax=ax1,
    shrink=0.7,
    pad=0.1
)
colorbar.set_label("Absolute Residual (K/s)")

# Residual histogram
ax2 = fig.add_subplot(122)

ax2.hist(
    data["absolute_residual_K_per_s"],
    bins=30,
    edgecolor="black"
)

ax2.set_title("Physics Residual Distribution")
ax2.set_xlabel("Absolute Residual (K/s)")
ax2.set_ylabel("Number of Points")
ax2.grid(alpha=0.3)

plt.tight_layout()

# Save image
plt.savefig(OUTPUT_PATH, dpi=300)

print("Physics residual visualization created!")
print("Output:", OUTPUT_PATH)

plt.show()
