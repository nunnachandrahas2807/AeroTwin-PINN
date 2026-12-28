**🚀 AeroTwin – Physics-Informed Neural Network (PINN) 🌡️**



<p align="center">

&#x20; <b>⚡ Predict • 🔥 Visualize • 🧠 Innovate</b>

</p>



<p align="center">

&#x20; 🌟 A Smart Thermal Prediction and 3D Visualization Project 🌟

</p>



🌟 **Project Overview**



AeroTwin is a Physics-Informed Neural Network (PINN) project developed to predict temperature distribution in a turbine blade over time.



It combines deep learning, heat equation physics, model validation, and interactive 3D visualization to demonstrate time-dependent thermal prediction.



✨ **Key Features**



🧠 PINN-based turbine blade temperature prediction.



🔥 Heat equation-based physics modeling.



⏱️ Time-dependent temperature prediction.



🌀 Interactive 3D turbine blade visualization.



🌡️ Temperature heatmap with 697 prediction points.



🎚️ Simulation time slider from 0 to 10 seconds.



⚡ FastAPI backend for temperature predictions.



🖥️ React dashboard for visualization.



📊 Prediction, physics, boundary, and sensor validation.



🛠️ **Technologies Used**



🐍 **Backend and Machine Learning**



Python



PyTorch



NumPy



Pandas



Matplotlib



Scikit-learn



FastAPI



Uvicorn



💻 **Frontend and Visualization**



React



Vite



JavaScript



Three.js



React Three Fiber



Drei



CSS



📁 **Project Architecture**



AeroTwin/

│

├── backend/

│   ├── data/

│   ├── evaluation/

│   ├── models/

│   ├── physics/

│   ├── training/

│   ├── validation/

│   ├── visualization/

│   ├── api.py

│   ├── main.py

│   └── predict.py

│

├── frontend/

│   ├── public/

│   ├── src/

│   ├── package.json

│   └── vite.config.js

│

├── requirements.txt

└── README.md



🧠 **PINN Model**



The AeroTwin model predicts temperature using four input features:



📍 Normalized X coordinate



📍 Normalized Y coordinate



📍 Normalized Z coordinate



⏱️ Simulation time



The neural network incorporates physics information through a heat equation residual during training.



🔄 **Two-Stage Training Process**



📚 Data and physics-based training.



🎯 Boundary-condition fine-tuning.



🖥️ **Dashboard Features**



The interactive dashboard provides:



🌀 3D turbine blade visualization.



🌈 Blue, green, and red temperature heatmap.



🎚️ Simulation time control.



🌡️ Predicted temperature display.



📉 Minimum, maximum, and average temperature analysis.



📊 PINN model validation metrics.



🌡️ **Sample Temperature Predictions**



At coordinates (0.5, 0.5, 0.5):



⏱️ Simulation Time



🌡️ Predicted Temperature



0 seconds



1028.04 K



2 seconds



950.53 K



5 seconds



838.51 K



10 seconds



689.81 K



###### 📊 **Model Validation Results**

#### 

🎯 **Prediction Validation**



Metric



Result



Mean Absolute Error (MAE)



8.5733 K



Root Mean Square Error (RMSE)



11.2011 K



Maximum Error



61.9558 K



Validation Records



2,000



⚛️ **Physics Validation**



Metric



Result



Mean Absolute Residual



2.4987 K/s



Residual RMSE



3.2326 K/s



Maximum Residual



15.3851 K/s



Validation Records



500



📐 **Boundary Condition Validation**



Metric



Result



Boundary MAE



13.9713 K



Boundary RMSE



17.3529 K



Maximum Boundary Error



72.5865 K



Validation Records



1,200



📡 **Sensor Data Analysis**



Metric



Result



Sensor MAE



7.9541 K



Sensor RMSE



10.1351 K



Maximum Sensor Error



39.8554 K



Validation Records



300



📝 Note: Sensor validation uses simulated/mock sensor readings, not measurements from a real turbine.



⚙️ **Installation and Setup**



1️⃣ **Clone the Repository**



git clone https://github.com/nunnachandrahas2807/AeroTwin-PINN.git

cd AeroTwin-PINN



2️⃣ **Create a Python Environment**



python -m venv aerotwin\_env



Activate it on Windows:



.\\aerotwin\_env\\Scripts\\Activate.ps1



3️⃣ **Install Python Dependencies**



python -m pip install -r requirements.txt



4️⃣ **🚀 Start the Backend**



From the main project folder:



python -m uvicorn backend.api:app --reload



🔗 Backend: http://127.0.0.1:8000



📖 API Documentation: http://127.0.0.1:8000/docs



5️⃣ **🖥️ Start the Frontend**



Open another terminal:



cd frontend

npm install

npm run dev



🌐 Dashboard: http://localhost:5173



🔌 **API Endpoints**



Method



Endpoint



Description



GET



/



API status



POST



/predict



Single temperature prediction



POST



/predict/batch



Multiple temperature predictions



GET



/performance



Model validation metrics



🎯 **Project Objective**



The objective of AeroTwin is to demonstrate how physics-informed deep learning can support time-dependent thermal prediction and interactive visualization of turbine blade temperature distribution.



🔮 **Future Improvements**



📡 Validation using real turbine sensor measurements.



⚛️ Improved boundary-condition modeling.



🧠 Further PINN accuracy optimization.



🌡️ Advanced thermal analysis and visualization.



☁️ Deployment as a web-based application.




👨‍💻 **Author**



Chandrahas Nunna



🔗 GitHub: nunnachandrahas2807



<p align="center">

&#x20; ⭐ <b>AeroTwin – Smarter Simulation. Deeper Insight.</b> ⭐

</p>



<p align="center">

&#x20; 🚀 Building a Smarter, Cooler Future! 🌍

</p>

