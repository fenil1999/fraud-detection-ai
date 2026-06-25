from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load("models/xgboost_model.pkl")

class Transaction(BaseModel):
    data: list

@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}

@app.post("/predict")
def predict(transaction: Transaction):

    features = transaction.data

    df = pd.DataFrame(
        [features],
        columns=model.feature_names_in_
    )

    pred = model.predict(df)

    proba = model.predict_proba(df)[0][1]

    return {
        "fraud": int(pred[0]),
        "probability": float(proba)
    }