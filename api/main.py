from fastapi import FastAPI
from pydantic import BaseModel

import numpy as np
import joblib

app = FastAPI()

model = joblib.load(
    "models/xgboost_model.pkl"
)

class Transaction(BaseModel):
    data: list

@app.get("/")
def home():

    return {
        "message":
        "Fraud Detection API Running"
    }

@app.post("/predict")
def predict(transaction: Transaction):

    data = np.array(
        transaction.data
    ).reshape(1, -1)

    pred = model.predict(data)

    return {
        "fraud": int(pred[0])
    }