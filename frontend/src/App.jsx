import { Canvas } from "@react-three/fiber";
import {
  OrbitControls,
  Grid,
  Environment,
} from "@react-three/drei";
import { useMemo, useState, useEffect } from "react";
import * as THREE from "three";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const BLADE_ROWS = 40;
const BLADE_COLUMNS = 16;
const BLADE_POINT_COUNT = (BLADE_ROWS + 1) * (BLADE_COLUMNS + 1);

// Keep this geometry function shared by the API sampling and 3D mesh.
// That way, the 697 PINN predictions line up with the displayed blade.
function getBladePoint(t, u, side = 1) {
  const width = 0.75 * (1 - 0.65 * t);
  const twist = t * 0.5;

  // Airfoil-like chord profile: rounded through the middle and tapered
  // towards the leading and trailing edges.
  const chord = width * u;
  const x = chord * Math.cos(twist);
  const baseZ = chord * Math.sin(twist);

  // Gentle camber and thickness give the blade a curved, solid appearance.
  const camber = 0.10 * (1 - u * u) * Math.sin(Math.PI * t);
  const thickness = 0.15 * Math.sqrt(Math.max(0, 1 - u * u)) *
    (0.92 - 0.30 * t);

  const y = t * 3 - 1.5;
  const z = baseZ + camber + side * thickness * 0.5;

  return [x, y, z];
}

function createBladeSamplePoints(time) {
  const points = [];

  for (let i = 0; i <= BLADE_ROWS; i++) {
    const t = i / BLADE_ROWS;

    for (let j = 0; j <= BLADE_COLUMNS; j++) {
      const u = (j / BLADE_COLUMNS) * 2 - 1;
      const [x, y, z] = getBladePoint(t, u, 1);

      points.push([
        clamp(0.5 + x / 1.5),
        clamp((y + 1.5) / 3),
        clamp(0.5 + z / 1.5),
        time,
      ]);
    }
  }

  return points;
}

function clamp(value) {
  return Math.max(0, Math.min(1, value));
}

function temperatureToColor(temperature, min, max) {
  const range = Math.max(max - min, 0.001);
  const normalized = clamp((temperature - min) / range);
  const color = new THREE.Color();

  // Blue -> cyan -> green -> yellow -> red thermal scale.
  color.setHSL(0.66 * (1 - normalized), 0.95, 0.5);
  return color;
}

function TurbineBlade({ temperatures }) {
  const geometry = useMemo(() => {
    const frontVertices = [];
    const backVertices = [];
    const frontColors = [];
    const backColors = [];
    const indices = [];

    const hasTemperatures =
      Array.isArray(temperatures) &&
      temperatures.length === BLADE_POINT_COUNT;

    const minTemperature = hasTemperatures
      ? Math.min(...temperatures)
      : 0;
    const maxTemperature = hasTemperatures
      ? Math.max(...temperatures)
      : 1;

    let pointIndex = 0;

    for (let i = 0; i <= BLADE_ROWS; i++) {
      const t = i / BLADE_ROWS;

      for (let j = 0; j <= BLADE_COLUMNS; j++) {
        const u = (j / BLADE_COLUMNS) * 2 - 1;
        const front = getBladePoint(t, u, 1);
        const back = getBladePoint(t, u, -1);

        frontVertices.push(...front);
        backVertices.push(...back);

        const color = hasTemperatures
          ? temperatureToColor(
              temperatures[pointIndex],
              minTemperature,
              maxTemperature
            )
          : new THREE.Color("#64748b");

        frontColors.push(color.r, color.g, color.b);
        backColors.push(color.r, color.g, color.b);
        pointIndex++;
      }
    }

    const frontCount = BLADE_POINT_COUNT;
    const allVertices = [...frontVertices, ...backVertices];
    const allColors = [...frontColors, ...backColors];

    // Front and back surfaces.
    for (let i = 0; i < BLADE_ROWS; i++) {
      for (let j = 0; j < BLADE_COLUMNS; j++) {
        const a = i * (BLADE_COLUMNS + 1) + j;
        const b = a + BLADE_COLUMNS + 1;

        indices.push(a, b, a + 1);
        indices.push(b, b + 1, a + 1);

        const backA = a + frontCount;
        const backB = b + frontCount;

        indices.push(backA, backA + 1, backB);
        indices.push(backB, backA + 1, backB + 1);
      }
    }

    // Close the two long side edges and the blade tip/root edges.
    const addSideQuad = (a, b) => {
      const backA = a + frontCount;
      const backB = b + frontCount;
      indices.push(a, b, backA);
      indices.push(b, backB, backA);
    };

    // Left and right chord edges.
    for (let i = 0; i < BLADE_ROWS; i++) {
      const rowStart = i * (BLADE_COLUMNS + 1);
      const nextRowStart = (i + 1) * (BLADE_COLUMNS + 1);

      addSideQuad(rowStart, nextRowStart);
      addSideQuad(
        rowStart + BLADE_COLUMNS,
        nextRowStart + BLADE_COLUMNS
      );
    }

    // Root and tip edges.
    for (let j = 0; j < BLADE_COLUMNS; j++) {
      addSideQuad(j, j + 1);

      const tipStart = BLADE_ROWS * (BLADE_COLUMNS + 1);
      addSideQuad(tipStart + j, tipStart + j + 1);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(allVertices, 3)
    );
    geo.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(allColors, 3)
    );
    geo.setIndex(indices);
    geo.computeVertexNormals();

    return geo;
  }, [temperatures]);

  return (
    <group>
      {/* Main temperature-coloured turbine blade */}
      <mesh geometry={geometry} castShadow receiveShadow>
        <meshStandardMaterial
          vertexColors
          side={THREE.DoubleSide}
          metalness={0.42}
          roughness={0.34}
        />
      </mesh>

      {/* Root platform and short shaft for a clearer turbine-blade assembly */}
      <mesh position={[0, -1.58, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.30, 0.34, 0.16, 48]} />
        <meshStandardMaterial
          color="#64748b"
          metalness={0.72}
          roughness={0.28}
        />
      </mesh>
      <mesh position={[0, -1.91, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.15, 0.19, 0.52, 40]} />
        <meshStandardMaterial
          color="#475569"
          metalness={0.78}
          roughness={0.25}
        />
      </mesh>
    </group>
  );
}

// Reusable performance metric card.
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
  const [heatmapTemperatures, setHeatmapTemperatures] = useState(null);

  const [status, setStatus] = useState("Loading prediction...");
  const [heatmapStatus, setHeatmapStatus] = useState("Loading heatmap...");

  const [performance, setPerformance] = useState(null);
  const [performanceStatus, setPerformanceStatus] =
    useState("Loading performance data...");

  const samplePoints = useMemo(
    () => createBladeSamplePoints(time),
    [time]
  );

  // Fetch the centre-point prediction and all 697 blade heatmap predictions.
  useEffect(() => {
    let active = true;

    async function getPredictions() {
      setStatus("Loading prediction...");
      setHeatmapStatus("Loading heatmap...");

      try {
        const [singleResponse, batchResponse] = await Promise.all([
          fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              x: 0.5,
              y: 0.5,
              z: 0.5,
              time_s: time,
            }),
          }),
          fetch(`${API_URL}/predict/batch`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ points: samplePoints }),
          }),
        ]);

        if (!singleResponse.ok || !batchResponse.ok) {
          throw new Error("Prediction API request failed");
        }

        const singleData = await singleResponse.json();
        const batchData = await batchResponse.json();

        if (active) {
          const values = batchData.predictions.map(
            (item) => item.temperature_K
          );

          setTemperature(singleData.temperature_K);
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

  // Fetch validation metrics once when the dashboard loads.
  useEffect(() => {
    let active = true;

    async function getPerformance() {
      try {
        setPerformanceStatus("Loading performance data...");
        const response = await fetch(`${API_URL}/performance`);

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
          setPerformanceStatus("Unable to load performance data");
        }
      }
    }

    getPerformance();

    return () => {
      active = false;
    };
  }, []);

  // Calculate statistics from the current heatmap predictions.
  const temperatureStats = useMemo(() => {
    if (!heatmapTemperatures || heatmapTemperatures.length === 0) {
      return null;
    }

    const min = Math.min(...heatmapTemperatures);
    const max = Math.max(...heatmapTemperatures);
    const avg =
      heatmapTemperatures.reduce((sum, value) => sum + value, 0) /
      heatmapTemperatures.length;

    return {
      min: min.toFixed(2),
      max: max.toFixed(2),
      avg: avg.toFixed(2),
      count: heatmapTemperatures.length,
    };
  }, [heatmapTemperatures]);

  return (
    <main className="app">
      <header>
        <h1>AeroTwin</h1>
        <p>
          Physics-Informed Neural Network | 3D Thermal Visualization
        </p>
      </header>

      {/* 3D turbine blade */}
      <section className="viewer">
        <Canvas
          shadows
          camera={{ position: [3.4, 2.4, 4.4], fov: 42 }}
        >
          <color attach="background" args={["#101827"]} />
          <ambientLight intensity={0.8} />
          <directionalLight
            position={[4, 6, 5]}
            intensity={2.1}
            castShadow
          />
          <directionalLight
            position={[-4, 2, -3]}
            intensity={0.75}
            color="#93c5fd"
          />

          <TurbineBlade temperatures={heatmapTemperatures} />

          <Grid
            infiniteGrid
            cellSize={0.5}
            sectionSize={2}
            fadeDistance={12}
            sectionColor="#2563a6"
            cellColor="#1e3a5f"
          />

          <OrbitControls
            makeDefault
            enableDamping
            dampingFactor={0.08}
            minDistance={2.5}
            maxDistance={9}
          />
          <Environment preset="city" />
        </Canvas>
      </section>

      {/* PINN temperature prediction */}
      <section
        style={{
          maxWidth: "700px",
          margin: "30px auto",
          padding: "25px",
          background: "#101827",
          border: "1px solid #334155",
          borderRadius: "14px",
        }}
      >
        <h2 style={{ color: "#38bdf8" }}>
          PINN Temperature Prediction
        </h2>

        <p>
          Simulation Time: <strong>{time} seconds</strong>
        </p>

        <input
          type="range"
          min="0"
          max="10"
          step="0.5"
          value={time}
          onChange={(event) => setTime(Number(event.target.value))}
          style={{ width: "100%", cursor: "pointer" }}
        />

        <p style={{ fontSize: "14px", color: "#94a3b8" }}>
          Move the slider to change simulation time.
        </p>

        <h3 style={{ color: "#aab8ca" }}>
          Predicted Temperature
        </h3>

        <div
          style={{
            fontSize: "38px",
            fontWeight: "bold",
            color: "#38bdf8",
            margin: "15px 0",
          }}
        >
          {temperature !== null
            ? `${temperature.toFixed(2)} K`
            : "-- K"}
        </div>

        <p style={{ color: "#94a3b8" }}>
          Coordinates: (0.5, 0.5, 0.5)
        </p>

        <p style={{ color: temperature !== null ? "#4ade80" : "#fbbf24" }}>
          API Status: {status}
        </p>

        <p
          style={{
            color: heatmapTemperatures ? "#4ade80" : "#fbbf24",
          }}
        >
          3D Heatmap: {heatmapStatus}
        </p>

        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            marginTop: "20px",
            fontSize: "13px",
            color: "#cbd5e1",
          }}
        >
          <span>Blue - Cool</span>
          <span>Green - Medium</span>
          <span>Red - Hot</span>
        </div>

        <div
          style={{
            height: "14px",
            borderRadius: "10px",
            marginTop: "8px",
            background:
              "linear-gradient(to right, blue, cyan, lime, yellow, red)",
          }}
        />
      </section>

      {/* Temperature analysis */}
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

      {/* PINN model performance dashboard */}
      <section className="analysis-section">
        <h2>PINN Model Performance</h2>
        <p style={{ color: "#94a3b8" }}>
          Validation results calculated from the backend CSV files.
        </p>
        <p
          style={{
            color: performance ? "#4ade80" : "#fbbf24",
            fontSize: "14px",
          }}
        >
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
