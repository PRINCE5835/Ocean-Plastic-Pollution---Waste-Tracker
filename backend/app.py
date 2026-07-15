from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

app = FastAPI(title="Ocean Plastic Pollution & Waste Tracker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("model/plastic_risk_model.pkl")

features = ["coastal_population", "gdp_per_capita", "mismanaged_waste_rate", "plastic_waste_kg_per_day"]

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class PredictionInput(BaseModel):
    coastal_population: float
    gdp_per_capita: float
    mismanaged_waste_rate: float
    plastic_waste_kg_per_day: float


@app.post("/predict")
def predict_risk(data: PredictionInput):
    input_df = pd.DataFrame([[data.coastal_population, data.gdp_per_capita,
                              data.mismanaged_waste_rate, data.plastic_waste_kg_per_day]],
                            columns=features)
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    risk_label = "High Risk" if pred == 1 else "Low Risk"
    confidence = round(float(max(proba)), 3)

    return {
        "risk": risk_label,
        "confidence": confidence,
        "input": data.dict()
    }


@app.get("/trends")
def get_waste_trends():
    years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    recycled = [2.1, 2.3, 2.5, 2.8, 3.0, 3.2, 3.5]
    mismanaged = [8.5, 8.8, 9.1, 9.3, 9.0, 8.7, 8.4]
    return {
        "years": years,
        "recycled_waste": recycled,
        "mismanaged_waste": mismanaged
    }


@app.get("/")
def serve_frontend():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "Frontend not found. Run the frontend separately."}
