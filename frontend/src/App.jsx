import { Canvas } from "@react-three/fiber";
import {
  OrbitControls,
  Grid,
  Environment
} from "@react-three/drei";
import { useMemo, useState, useEffect } from "react";
import * as THREE from "three";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

function clamp(value) {
  return Math.max(0, Math.min(1, value));
}

function createBladeSamplePoints(time) {
  const points = [];
  const rows = 40;
  const columns = 16;

  for (let i = 0; i <= rows; i++) {
    const t = i / rows;
    const width = 0.75 * (1 - 0.65 * t);
    const twist = t * 0.5;

    for (let j = 0; j <= columns; j++) {
      const u = (j / columns) * 2 - 1;

      const x = width * u * Math.cos(twist);
      const z = width * u * Math.sin(twist);
      const y = t * 3 - 1.5;

      const thickness =
        0.12 * Math.sin(Math.PI * (u + 1) / 2);

      const bladeZ = z + thickness;

      points.push([
        clamp(0.5 + x / 1.5),
        clamp((y + 1.5) / 3),
        clamp(0.5 + bladeZ / 1.5),
        time
      ]);
    }
  }

  return points;
}

function temperatureToColor(temperature, min, max) {
  const range = Math.max(max - min, 0.001);
  const normalized = clamp((temperature - min) / range);

  const color = new THREE.Color();

  color.setHSL(
    0.66 * (1 - normalized),
    0.95,
    0.5
  );

  return color;
}

function TurbineBlade({ temperatures }) {
  const geometry = useMemo(() => {
    const vertices = [];
    const indices = [];
    const colors = [];

    const rows = 40;
    const columns = 16;

    const validTemperatures =
      temperatures && temperatures.length === 697;

    const minTemperature = validTemperatures
      ? Math.min(...temperatures)
      : 0;

    const maxTemperature = validTemperatures
      ? Math.max(...temperatures)
      : 1;

    let pointIndex = 0;

    for (let i = 0; i <= rows; i++) {
      const t = i / rows;
      const width = 0.75 * (1 - 0.65 * t);
      const twist = t * 0.5;

      for (let j = 0; j <= columns; j++) {
        const u = (j / columns) * 2 - 1;

        const x = width * u * Math.cos(twist);
        const z = width * u * Math.sin(twist);
        const y = t * 3 - 1.5;

        const thickness =
          0.12 * Math.sin(Math.PI * (u + 1) / 2);

        vertices.push(x, y, z + thickness);

        let color;

        if (validTemperatures) {
          color = temperatureToColor(
            temperatures[pointIndex],
            minTemperature,
            maxTemperature
          );
        } else {
          color = new THREE.Color("#64748b");
        }

        colors.push(color.r, color.g, color.b);
        pointIndex++;
      }
    }

    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < columns; j++) {
        const a = i * (columns + 1) + j;
        const b = a + columns + 1;

        indices.push(a, b, a + 1);
        indices.push(b, b + 1, a + 1);
      }
    }

    const geo = new THREE.BufferGeometry();

    geo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(vertices, 3)
    );

    geo.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(colors, 3)
    );

    geo.setIndex(indices);
    geo.computeVertexNormals();

    return geo;
  }, [temperatures]);

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial
        vertexColors
        side={THREE.DoubleSide}
        metalness={0.3}
        roughness={0.4}
      />
    </mesh>
  );
}

// Reusable performance metric card
function MetricCard({ title, value, unit, count }) {
  return (
    <div className="analysis-card">
      <h3>{title}</h3>
      <p>{value !== undefined ? value : "--"} {unit}</p>
      {count !== undefined && (
        <small style={{ color: "#94a3b8" }}>
          {count.toLocaleString()} validation records
        </small>
      )}
    </div>
  );
}

function App() {
  const [time, setTime] = useState(0);
  const [temperature, setTemperature] = useState(null);
  const [heatmapTemperatures, setHeatmapTemperatures] =
    useState(null);

  const [status, setStatus] = useState("Loading prediction...");
  const [heatmapStatus, setHeatmapStatus] =
    useState("Loading heatmap...");

  // Performance dashboard state
  const [performance, setPerformance] = useState(null);
  const [performanceStatus, setPerformanceStatus] =
    useState("Loading performance data...");

  const samplePoints = useMemo(
    () => createBladeSamplePoints(time),
    [time]
  );

  // Fetch single and batch PINN predictions
  useEffect(() => {
    let active = true;

    async function getPredictions() {
      setStatus("Loading prediction...");
      setHeatmapStatus("Loading heatmap...");

      try {
        const [singleResponse, batchResponse] =
          await Promise.all([
            fetch(`${API_URL}/predict`, {
              method: "POST",
              headers: {
                "Content-Type": "application/json"
              },
              body: JSON.stringify({
                x: 0.5,
                y: 0.5,
                z: 0.5,
                time_s: time
              })
            }),

            fetch(`${API_URL}/predict/batch`, {
              method: "POST",
              headers: {
                "Content-Type": "application/json"
              },
              body: JSON.stringify({
                points: samplePoints
              })
            })
          ]);

        if (!singleResponse.ok || !batchResponse.ok) {
          throw new Error("Prediction API request failed");
        }

        const singleData = await singleResponse.json();
        const batchData = await batchResponse.json();

        if (active) {
          setTemperature(singleData.temperature_K);

          const values = batchData.predictions.map(
            (item) => item.temperature_K
          );

          setHeatmapTemperatures(values);
          setStatus("Prediction successful");

          setHeatmapStatus(
            `Heatmap updated: ${values.length} PINN predictions`
          );
        }
      } catch (error) {
        if (active) {
          setTemperature(null);
          setHeatmapTemperatures(null);
          setStatus("Unable to connect to Python API");
          setHeatmapStatus("Heatmap unavailable");
        }
      }
    }

    getPredictions();

    return () => {
      active = false;
    };
  }, [time, samplePoints]);

  // Fetch performance data from backend
  useEffect(() => {
    let active = true;

    async function getPerformance() {
      try {
        setPerformanceStatus("Loading performance data...");

        const response = await fetch(
          `${API_URL}/performance`
        );

        if (!response.ok) {
          throw new Error("Performance API request failed");
        }

        const data = await response.json();

        if (active) {
          setPerformance(data);
          setPerformanceStatus("Performance data loaded successfully");
        }
      } catch (error) {
        if (active) {
          setPerformance(null);
          setPerformanceStatus(
            "Unable to load performance data"
          );
        }
      }
    }

    getPerformance();

    return () => {
      active = false;
    };
  }, []);

  // Temperature statistics
  const temperatureStats = useMemo(() => {
    if (!heatmapTemperatures || heatmapTemperatures.length === 0) {
      return null;
    }

    const min = Math.min(...heatmapTemperatures);
    const max = Math.max(...heatmapTemperatures);

    const avg =
      heatmapTemperatures.reduce(
        (sum, value) => sum + value,
        0
      ) / heatmapTemperatures.length;

    return {
      min: min.toFixed(2),
      max: max.toFixed(2),
      avg: avg.toFixed(2),
      count: heatmapTemperatures.length
    };
  }, [heatmapTemperatures]);

  return (
    <main className="app">

      <header>
        <h1>AeroTwin</h1>
        <p>
          Physics-Informed Neural Network |
          3D Thermal Visualization
        </p>
      </header>

      {/* 3D Turbine Blade */}
      <section className="viewer">
        <Canvas camera={{ position: [3, 2.5, 4], fov: 45 }}>
          <ambientLight intensity={1.2} />

          <directionalLight
            position={[5, 5, 5]}
            intensity={2}
          />

          <TurbineBlade
            temperatures={heatmapTemperatures}
          />

          <Grid
            infiniteGrid
            cellSize={0.5}
            sectionSize={2}
            fadeDistance={12}
          />

          <OrbitControls makeDefault />
          <Environment preset="city" />
        </Canvas>
      </section>

      {/* PINN Temperature Prediction */}
      <section
        style={{
          maxWidth: "700px",
          margin: "30px auto",
          padding: "25px",
          background: "#101827",
          border: "1px solid #334155",
          borderRadius: "14px"
        }}
      >
        <h2 style={{ color: "#38bdf8" }}>
          PINN Temperature Prediction
        </h2>

        <p>
          Simulation Time:{" "}
          <strong>{time} seconds</strong>
        </p>

        <input
          type="range"
          min="0"
          max="10"
          step="0.5"
          value={time}
          onChange={(e) =>
            setTime(Number(e.target.value))
          }
          style={{
            width: "100%",
            cursor: "pointer"
          }}
        />

        <p style={{
          fontSize: "14px",
          color: "#94a3b8"
        }}>
          Move the slider to change simulation time.
        </p>

        <h3 style={{ color: "#aab8ca" }}>
          Predicted Temperature
        </h3>

        <div style={{
          fontSize: "38px",
          fontWeight: "bold",
          color: "#38bdf8",
          margin: "15px 0"
        }}>
          {temperature !== null
            ? `${temperature.toFixed(2)} K`
            : "-- K"}
        </div>

        <p style={{ color: "#94a3b8" }}>
          Coordinates: (0.5, 0.5, 0.5)
        </p>

        <p style={{
          color: temperature !== null
            ? "#4ade80"
            : "#fbbf24"
        }}>
          API Status: {status}
        </p>

        <p style={{
          color: heatmapTemperatures
            ? "#4ade80"
            : "#fbbf24"
        }}>
          3D Heatmap: {heatmapStatus}
        </p>

        <div style={{
          display: "flex",
          justifyContent: "space-between",
          marginTop: "20px",
          fontSize: "13px",
          color: "#cbd5e1"
        }}>
          <span>Blue - Cool</span>
          <span>Green - Medium</span>
          <span>Red - Hot</span>
        </div>

        <div style={{
          height: "14px",
          borderRadius: "10px",
          marginTop: "8px",
          background:
            "linear-gradient(to right, blue, cyan, lime, yellow, red)"
        }} />
      </section>

      {/* Temperature Analysis */}
      <section className="analysis-section">
        <h2>Temperature Analysis</h2>

        <div className="analysis-grid">
          <MetricCard
            title="Minimum Temperature"
            value={temperatureStats?.min}
            unit="K"
          />

          <MetricCard
            title="Maximum Temperature"
            value={temperatureStats?.max}
            unit="K"
          />

          <MetricCard
            title="Average Temperature"
            value={temperatureStats?.avg}
            unit="K"
          />

          <MetricCard
            title="Total Predictions"
            value={temperatureStats?.count}
            unit=""
          />
        </div>
      </section>

      {/* PINN Model Performance Dashboard */}
      <section className="analysis-section">
        <h2>PINN Model Performance</h2>

        <p style={{ color: "#94a3b8" }}>
          Validation results calculated from the backend CSV files.
        </p>

        <p style={{
          color: performance
            ? "#4ade80"
            : "#fbbf24",
          fontSize: "14px"
        }}>
          {performanceStatus}
        </p>

        {performance && (
          <>
            <h3 style={{ color: "#aab8ca" }}>
              Prediction Validation
            </h3>

            <div className="analysis-grid">
              <MetricCard
                title="Mean Absolute Error"
                value={performance.prediction.mae}
                unit="K"
                count={performance.prediction.count}
              />

              <MetricCard
                title="Root Mean Square Error"
                value={performance.prediction.rmse}
                unit="K"
              />

              <MetricCard
                title="Maximum Prediction Error"
                value={performance.prediction.max_error}
                unit="K"
              />
            </div>

            <h3 style={{ color: "#aab8ca", marginTop: "30px" }}>
              Physics Validation
            </h3>

            <div className="analysis-grid">
              <MetricCard
                title="Mean Absolute Residual"
                value={performance.physics.mae}
                unit="K/s"
                count={performance.physics.count}
              />

              <MetricCard
                title="Residual RMSE"
                value={performance.physics.rmse}
                unit="K/s"
              />

              <MetricCard
                title="Maximum Residual"
                value={performance.physics.max_error}
                unit="K/s"
              />
            </div>

            <h3 style={{ color: "#aab8ca", marginTop: "30px" }}>
              Boundary Condition Validation
            </h3>

            <div className="analysis-grid">
              <MetricCard
                title="Boundary MAE"
                value={performance.boundary.mae}
                unit="K"
                count={performance.boundary.count}
              />

              <MetricCard
                title="Boundary RMSE"
                value={performance.boundary.rmse}
                unit="K"
              />

              <MetricCard
                title="Maximum Boundary Error"
                value={performance.boundary.max_error}
                unit="K"
              />
            </div>

            <h3 style={{ color: "#aab8ca", marginTop: "30px" }}>
              Sensor Data Analysis
            </h3>

            <div className="analysis-grid">
              <MetricCard
                title="Sensor MAE"
                value={performance.sensor.mae}
                unit="K"
                count={performance.sensor.count}
              />

              <MetricCard
                title="Sensor RMSE"
                value={performance.sensor.rmse}
                unit="K"
              />

              <MetricCard
                title="Maximum Sensor Error"
                value={performance.sensor.max_error}
                unit="K"
              />
            </div>
          </>
        )}
      </section>

      <footer>
        AeroTwin | PINN-Based Temperature Prediction
      </footer>

    </main>
  );
}

export default App;