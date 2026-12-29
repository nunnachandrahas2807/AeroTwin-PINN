# AeroTwin – Week 3 Physics Audit Report

**Project:** AeroTwin – Physics-Informed Neural Networks  
**Audit Date:** 30 December 2026  
**Audit Type:** Unseen-Point Physics Validation  
**Validation Points:** 500  
**Execution Device:** CPU (Windows ARM64)

---

## 1. Objective

The objective of this audit is to evaluate whether the trained AeroTwin PINN follows the three-dimensional transient heat equation and produces accurate temperature predictions at randomly generated space-time points that do not exactly match rows in the reference or collocation datasets.

The audit measures physics residuals and compares model predictions against the analytical temperature solution.

## 2. Governing Heat Equation

The project uses the three-dimensional transient heat equation:

    dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)

The corresponding PINN residual is:

    R = dT/dt - alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)

The analytical reference temperature is:

    T = 300 + 700 * exp(-alpha * 3*pi^2*t)
        * sin(pi*x) * sin(pi*y) * sin(pi*z)

Where:

- Thermal diffusivity (alpha) = 0.002
- Temperature offset = 300 K
- Temperature scale = 700 K
- Spatial coordinates are normalized between 0 and 1.
- Simulation time ranges from 0 to 10 seconds.

## 3. Audit Methodology

The following steps were performed:

1. Loaded the trained AeroTwin PINN checkpoint.
2. Loaded the analytical reference dataset and collocation dataset.
3. Generated 500 random space-time validation points using a fixed random seed.
4. Checked exact coordinate-time overlap with both datasets.
5. Calculated the heat-equation residual using automatic differentiation.
6. Converted normalized residuals into K/s using the stored temperature scale.
7. Generated temperature predictions from the trained PINN.
8. Calculated analytical reference temperatures.
9. Compared predicted and analytical temperatures using MAE, RMSE and maximum absolute error.
10. Saved all individual results in a CSV file.

## 4. Unseen-Point Validation Results

| Metric | Result |
|---|---:|
| Validation points | 500 |
| Reference dataset overlap | 0 |
| Collocation dataset overlap | 0 |

No exact coordinate-time row matches were found in either dataset.

## 5. Physics Residual Results

| Metric | Result |
|---|---:|
| Mean Absolute Residual | 2.68294883 K/s |
| Maximum Absolute Residual | 18.55702019 K/s |
| RMS Residual | 3.61382747 K/s |

The non-zero residual indicates that the trained neural network does not satisfy the heat equation perfectly at every tested point. These measurements quantify its remaining physics error.

## 6. Analytical Prediction Accuracy

The predicted temperatures were compared against the analytical reference solution.

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 8.75497297 K |
| Root Mean Square Error (RMSE) | 11.37361013 K |
| Maximum Absolute Error | 51.57113720 K |

The results indicate that the trained PINN approximates the analytical temperature field with an average absolute prediction error of approximately 8.75 K across the 500 validation points.

## 7. Generated Evidence

The detailed audit results are saved in:

    backend/validation/week3_unseen_physics_audit.csv

The Python validation script is:

    backend/validation/week3_unseen_physics_audit.py

The CSV contains:

- Normalized spatial coordinates.
- Simulation time.
- Predicted temperature.
- Analytical temperature.
- Prediction error.
- Absolute prediction error.
- Physics residual.
- Absolute physics residual.

## 8. Limitations

1. The audit uses a synthetic analytical dataset, not measured turbine operating data.
2. Zero exact row overlap does not prove that validation points are outside the training distribution.
3. The physics residual is non-zero, so perfect PDE satisfaction cannot be claimed.
4. The current model uses normalized spatial coordinates and constant thermal diffusivity.
5. Real turbine applications require validated geometry, material properties, realistic boundary conditions and measured or validated simulation data.

## 9. Conclusion

The Week 3 unseen-point physics audit was successfully executed using 500 randomly generated space-time points.

The audit found zero exact coordinate-time overlaps with the reference and collocation datasets. The model achieved a mean absolute physics residual of 2.68294883 K/s and an analytical prediction MAE of 8.75497297 K.

These results provide quantitative evidence of the model's physics consistency and temperature prediction accuracy on the tested synthetic validation points.

Further improvements can focus on reducing the physics residual and prediction error while maintaining stable performance across the simulation domain.

---

**AeroTwin – Week 3 Physics Audit**  
*Physics-Informed Neural Network Validation*
