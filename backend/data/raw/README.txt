AeroTwin synthetic starter dataset
==================================

Files
-----
1. aerotwin_reference_3d_heat_dataset.csv
   20,000 analytical reference samples with x/y/z coordinates, time, and temperature.

2. mock_sensor_readings.csv
   300 synthetic sensor observations with small Gaussian measurement noise.

3. pinn_collocation_points.csv
   10,000 space-time points. These have no temperature labels; use them to evaluate
   the PINN's physics/PDE residual.

Model used
----------
The dataset is generated from the analytical 3D transient heat equation:

    dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)

with:

    T = 300 + 700 exp(-alpha * 3*pi^2*t)
            sin(pi*x) sin(pi*y) sin(pi*z)

    alpha = 0.002 normalized-coordinate^2 / second

Coordinates x, y, z are normalized to [0, 1], time is in seconds,
and temperature is in Kelvin. This analytical field satisfies the stated
constant-diffusivity heat equation in the normalized cubic domain, with
ambient-temperature boundary values.

Important limitations
---------------------
This is a synthetic educational dataset for building and testing the AeroTwin
PINN workflow. It is NOT measured turbine-blade data, does NOT represent a
specific alloy or real turbine geometry, and does NOT solve the full
Navier-Stokes equations or a complete thermo-mechanical stress model.
Use it to validate the initial heat-equation PINN. A real turbine digital twin
will later require blade geometry, material properties, boundary conditions,
and validated simulation or sensor data.
