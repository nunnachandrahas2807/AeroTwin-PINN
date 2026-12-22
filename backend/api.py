from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import csv
import math

from backend.predict import (
    predict_temperature,
    predict_temperature_batch
)

app = FastAPI(title="AeroTwin PINN API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Validation CSV folder
VALIDATION_DIR = (
    Path(__file__).resolve().parent / "validation"
)


class PredictionRequest(BaseModel):
    x: float
    y: float
    z: float
    time_s: float


class BatchPredictionRequest(BaseModel):
    points: list[list[float]]


def read_csv(filename):
    file_path = VALIDATION_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Validation file not found: {filename}"
        )

    with open(file_path, "r", newline="") as file:
        return list(csv.DictReader(file))


def calculate_metrics(errors):
    if not errors:
        raise ValueError("No validation records found.")

    absolute_errors = [abs(float(value)) for value in errors]

    return {
        "count": len(absolute_errors),
        "mae": round(
            sum(absolute_errors) / len(absolute_errors), 4
        ),
        "rmse": round(
            math.sqrt(
                sum(value ** 2 for value in absolute_errors)
                / len(absolute_errors)
            ), 4
        ),
        "max_error": round(max(absolute_errors), 4)
    }


@app.get("/")
def home():
    return {"message": "AeroTwin PINN API is running!"}


# Single-point prediction
@app.post("/predict")
def predict(request: PredictionRequest):

    temperature = predict_temperature(
        request.x,
        request.y,
        request.z,
        request.time_s
    )

    return {
        "temperature_K": round(temperature, 2),
        "coordinates": {
            "x": request.x,
            "y": request.y,
            "z": request.z
        },
        "time_s": request.time_s
    }


# Batch prediction
@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):

    temperatures = predict_temperature_batch(
        request.points
    )

    predictions = []

    for point, temperature in zip(
        request.points,
        temperatures
    ):
        predictions.append({
            "x": point[0],
            "y": point[1],
            "z": point[2],
            "time_s": point[3],
            "temperature_K": round(float(temperature), 2)
        })

    return {
        "total_predictions": len(predictions),
        "predictions": predictions
    }


# PINN model performance dashboard data
@app.get("/performance")
def get_performance():

    try:
        # Prediction validation
        prediction_data = read_csv(
            "pinn_validation_results.csv"
        )

        prediction_metrics = calculate_metrics([
            row["absolute_error_K"]
            for row in prediction_data
        ])

        # Physics residual validation
        physics_data = read_csv(
            "physics_validation_results.csv"
        )

        physics_metrics = calculate_metrics([
            row["absolute_residual_K_per_s"]
            for row in physics_data
        ])

        # Boundary condition validation
        boundary_data = read_csv(
            "boundary_validation_results.csv"
        )

        boundary_metrics = calculate_metrics([
            row["absolute_error_K"]
            for row in boundary_data
        ])

        # Sensor analysis
        sensor_data = read_csv(
            "sensor_analysis_results.csv"
        )

        sensor_metrics = calculate_metrics([
            row["absolute_error_K"]
            for row in sensor_data
        ])

        return {
            "status": "success",
            "prediction": prediction_metrics,
            "physics": physics_metrics,
            "boundary": boundary_metrics,
            "sensor": sensor_metrics
        }

    except HTTPException:
        raise

    except (KeyError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Performance calculation error: {str(error)}"
        )