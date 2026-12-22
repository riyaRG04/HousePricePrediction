import json, joblib, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

model = joblib.load("models/model.joblib")
meta = json.load(open("models/metadata.json"))
app = FastAPI(title="King County House Price API")

class House(BaseModel):
    bedrooms: int = Field(3, ge=0, le=15)
    bathrooms: float = Field(2.0, ge=0, le=10)
    sqft_living: int = Field(1800, gt=0)
    sqft_lot: int = Field(7500, gt=0)
    floors: float = 1.0
    waterfront: int = Field(0, ge=0, le=1)
    view: int = Field(0, ge=0, le=4)
    condition: int = Field(3, ge=1, le=5)
    grade: int = Field(7, ge=1, le=13)
    sqft_above: int = 1500
    sqft_basement: int = 0
    yr_built: int = Field(1975, ge=1800, le=2030)
    lat: float = 47.56
    long: float = -122.21
    zipcode: str = "98103"

@app.get("/health")
def health():
    return {"status": "ok", **meta["metrics"]}

@app.get("/zipcodes")
def zipcodes():
    return meta["zipcodes"]

@app.post("/predict")
def predict(h: House):
    price = float(model.predict(pd.DataFrame([h.model_dump()]))[0])
    return {"predicted_price_usd": round(price, -2)}