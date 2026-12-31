###### **AeroTwin – Week 3 Rendering Check Report**

##### 

Date: 31 December 2026



**1. Objective**



To verify the 3D turbine blade visualization and confirm that PINN temperature predictions are correctly displayed at different simulation times.



**2. 3D Rendering Verification**



The following features were tested:



3D turbine blade visualization.



Temperature-based colour mapping.



Smooth temperature gradients.



Mapping of 697 temperature predictions onto the blade mesh.



**Observation:** The turbine blade was visible, with temperature-based colour regions displayed across its surface.



**3. Simulation-Time Testing**



The dashboard was tested at 0, 2, 5 and 10 seconds.



Measurement



0 sec



2 sec



5 sec



10 sec



Centre Temperature (K)



1028.04



950.53



838.51



689.81



Minimum Temperature (K)



267.36



266.17



267.34



263.47



Maximum Temperature (K)



971.84



902.18



800.63



661.88



Average Temperature (K)



629.60



595.07



546.99



483.32



Total Predictions



697



697



697



697



**4. API Verification**



Centre-point prediction was successful.



Batch prediction was successful.



All 697 heatmap predictions were received.



Predictions updated when simulation time changed.



API Status: Prediction successful.



**5. Conclusion**



The 3D turbine blade rendering and simulation-time tests were successful.



The dashboard displayed temperature distributions and updated prediction values at all four tested simulation times.



**Note:** The project uses synthetic data and mock sensor readings. The results do not represent validation against a physical turbine.

