\# AeroTwin – Inverse Parameter Validation V3



\## 1. Experiment Overview



\*\*Experiment:\*\* Inverse Thermal Diffusivity Estimation – V3



\*\*Project:\*\* AeroTwin – Physics-Informed Neural Networks



\*\*Objective:\*\* Estimate the thermal diffusivity parameter (alpha) from synthetic turbine blade sensor measurements and evaluate the estimator using independent test data.



V3 introduces an 80/20 training and testing split to evaluate parameter estimation without using the test measurements during optimization.



\## 2. Experimental Configuration



| Parameter | Configuration |

|---|---|

| Total sensor readings | 300 |

| Training sensor readings | 240 |

| Testing sensor readings | 60 |

| Training percentage | 80% |

| Testing percentage | 20% |

| Random seed | 42 |

| Optimization epochs | 3000 |

| Optimizer | Adam |

| Learning rate | 0.001 |

| Loss function | Mean Squared Error |

| Execution device | CPU |

| Data type | Float64 |



\## 3. Analytical Heat Equation



The estimator uses the analytical heat equation:



T(x,y,z,t) = 300 + 700 exp(-3 pi^2 alpha t)

&#x20;            sin(pi x) sin(pi y) sin(pi z)



The thermal diffusivity alpha is the trainable parameter.



The initial alpha value was 0.001.



The reference value of 0.002 was used only after optimization for final accuracy comparison.



\## 4. Data Splitting Method



The 300 sensor readings were randomly shuffled using NumPy's random generator with seed 42.



The dataset was divided into:



\- Training dataset: 240 readings (80%).

\- Testing dataset: 60 readings (20%).



Only training sensor measurements were used during parameter optimization.



The test measurements were reserved for independent performance evaluation.



\## 5. Optimization Results



| Metric | Result |

|---|---:|

| Estimated alpha | 0.0019991211 |

| Reference alpha | 0.0020000000 |

| Absolute alpha error | 0.0000008789 |

| Relative alpha error | 0.043946% |



The estimated thermal diffusivity is very close to the reference value.



\## 6. Training Performance



| Metric | Result |

|---|---:|

| Training sensor count | 240 |

| Training MAE | 1.553843 K |

| Training RMSE | 1.939964 K |



\## 7. Independent Testing Performance



| Metric | Result |

|---|---:|

| Testing sensor count | 60 |

| Testing MAE | 1.618652 K |

| Testing RMSE | 2.035127 K |



The testing errors are close to the training errors.



This provides encouraging evidence that the estimator performs consistently on the held-out synthetic sensor readings.



\## 8. Generated Output Files



The following files were generated:



1\. `inverse\_pinn\_v3.py`

&#x20;  - Python implementation of V3.



2\. `inverse\_pinn\_v3\_training\_history.csv`

&#x20;  - Optimization loss and alpha estimation across 3000 epochs.



3\. `inverse\_pinn\_v3\_results.csv`

&#x20;  - Final parameter estimation and performance metrics.



4\. `inverse\_pinn\_v3\_predictions.csv`

&#x20;  - Actual and predicted sensor temperatures, including training/testing labels.



5\. `inverse\_pinn\_v3\_model.pth`

&#x20;  - Saved model checkpoint and experiment configuration.



\## 9. Comparison with Previous Experiments



| Version | Method | Relative Alpha Error |

|---|---|---:|

| V1 | Neural inverse PINN | 44.7440% |

| V2 | Analytical inverse parameter estimator | 0.005490% |

| V3 | Analytical inverse estimator with held-out testing | 0.043946% |



V1 used a trainable neural temperature field and inverse thermal diffusivity.



V2 used the analytical heat equation with all available sensor readings.



V3 used the analytical heat equation with an independent 80/20 data split.



V3 provides a stronger generalization check than V2 because its parameter is estimated without using the held-out test measurements.



\## 10. Scientific Interpretation



The V3 experiment successfully estimated thermal diffusivity from 240 synthetic sensor readings.



The resulting relative parameter error was approximately 0.043946%.



The testing RMSE was approximately 2.035 K, compared with a training RMSE of approximately 1.940 K.



The small difference between these errors suggests consistent performance on this particular held-out dataset.



The results support the feasibility of estimating the thermal diffusivity parameter from noisy synthetic sensor observations when the analytical heat equation is known.



\## 11. Limitations



\- The experiment uses synthetic sensor measurements.

\- The analytical heat equation is assumed to be known.

\- The experiment estimates one thermal parameter.

\- The held-out test set contains 60 readings from the same synthetic dataset.

\- Independent physical turbine experiments have not yet been conducted.

\- Results do not establish performance under real turbine operating conditions.

\- V3 is an analytical-model-based inverse parameter estimator, not a general-purpose neural-network PINN.



\## 12. Conclusion



Inverse Parameter Validation V3 completed successfully.



The experiment estimated thermal diffusivity with a relative error of 0.043946% and achieved a testing RMSE of 2.035127 K on 60 held-out synthetic sensor readings.



The experiment demonstrates a useful inverse parameter estimation and validation workflow within the AeroTwin project.



Further research can investigate multiple unknown thermal parameters, different noise levels, and validation using real experimental sensor data.

